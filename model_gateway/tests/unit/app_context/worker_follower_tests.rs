//! A gateway under a controller (`grand_central_address`): the start follows
//! the controller's worker list into the gateway's own registry, the
//! gateway's own engine places a request on a worker only the controller was
//! told, and a worker the controller removed is sent nothing more. The
//! gateway's own engine comes to run the policy spec its controller pushes,
//! and that spec turns the two words the gateway's routes read of a spec.
//! A single request of the regular HTTP router is decided by the controller,
//! and by the gateway's own engine where the controller is gone or hangs: a
//! request that names its model, one that names none, one the router
//! streams through, and a multipart transcription. A request whose named
//! worker cannot take it is refused under a controller as in process. A
//! session keeps its worker under a sessions rule beside a match on the
//! request. A request that runs keeps its lease at the controller that
//! leads next. And the name the gateway states to its controller, and the
//! veto it says of a worker its own circuit breaker refuses. A followed
//! HTTP worker is dialed with the gateway's client settings, less its
//! client certificate, and a followed worker's breaker takes the gateway's
//! settings.
//!
//! The cases stand on the two targets that build a controller.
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

mod breaker_defaults;
mod heard_cache_events;
mod limit_count_only;
mod limit_trued_up;
mod unproven_list;

pub(crate) const MODEL: &str = "sample-model";
pub(crate) const ANSWER_WAIT_MS: i64 = 50;
/// The path a worker answers a transcription on.
const TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";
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

/// A loopback worker that answers every `/generate` and every
/// transcription, and the count of the requests it was sent.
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

/// Waits until `reached` holds, or panics with `what`: the follower's task
/// is a task of its own. The wait is the one that the cases of every
/// target read ([`placement::hold::until`]).
pub(crate) async fn until(what: &str, reached: impl FnMut() -> bool) {
    placement::hold::until(what, reached).await;
}

/// How long [`until_one_waits`] watches a request before it says that the
/// request waits.
const HELD: Duration = Duration::from_millis(300);

/// Starts requests by `start` until one waits, [`WITHIN`] at most, and
/// answers that one with the answers of the requests ahead of it. A case
/// of a controller that holds requests asks so. Its admission holds a
/// request behind one send, and a case keeps the answers ahead: each that
/// keeps a placement keeps its send. A request the hold's one ticket had
/// no room for is refused: it does not wait, and the case asks again. An
/// ask that got no answer in time ends one of two ways. Where the
/// gateway's own spec holds the request's band, the request waits on a
/// ticket of the gateway's own and asks again by itself: it is the one
/// that waits, as one on the controller's ticket is. Else the gateway's
/// own engine places it, and the case asks again.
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

/// The status of one `/generate` request of [`MODEL`] through the gateway's
/// regular HTTP router.
async fn generate(router: &Router) -> StatusCode {
    generate_of(router, MODEL).await
}

/// [`generate`], for a request that names `model`.
async fn generate_of(router: &Router, model: &str) -> StatusCode {
    generate_by(router, None, model).await
}

/// [`generate`] for a request of `caller`.
async fn generate_as(router: &Router, caller: Option<&RouteRequestMeta>) -> StatusCode {
    generate_by(router, caller, MODEL).await
}

/// One `/generate` request of `caller` that names `model`.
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

/// The status of one multipart transcription of [`MODEL`] through the
/// gateway's regular HTTP router.
async fn transcribe(router: &Router) -> StatusCode {
    transcribe_as(router, "test-tenant").await
}

/// [`transcribe`] for a request of the caller `tenant`.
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
        // The registry's cell holds the gateway's side of its controller: the
        // holder there lays the objects of the gateway's own registry.
        let under = app
            .policy_registry
            .controller()
            .expect("the registry's cell is set under an address");
        assert!(Arc::ptr_eq(under.objects.registry(), &app.worker_registry));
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
        assert!(app.policy_registry.controller().is_none());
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

#[tokio::test]
async fn a_start_that_skipped_validation_still_checks_the_controller_answer_wait() {
    for grand_central in [false, true] {
        let config = RouterConfig {
            grand_central,
            grand_central_address: grand_central.then(|| "controller:30100".to_owned()),
            grand_central_answer_wait_ms: 51,
            // Building the HTTP client would fail before the engine starts.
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
/// keeper that states it is told the first list. The bound is the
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

/// The policy spec a controller's file holds first, and the one it holds
/// next.
pub(crate) const PUSHED: [&str; 2] = [
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n",
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n",
];

/// The number and the digest of the spec in force on a gateway's own engine.
fn in_force(app: &AppContext) -> (u64, impl PartialEq + std::fmt::Debug) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    let spec = engine.spec();
    (spec.generation(), spec.digest())
}

/// What the page of a gateway's own engine shows of its spec: the number
/// the engine runs it under, the specs it put in force and the specs
/// refused.
fn spec_counted(app: &AppContext) -> (u64, u64, u64) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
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

/// A spec that binds the requests of another model alone: a request of
/// [`MODEL`] is declined under it.
const BINDS_ANOTHER_MODEL: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\nbindings:\n- match: {model: another-model}\n  profile: default\n";

/// A spec that binds the requests of [`MODEL`] alone, by a rotation: a
/// request stated under the wildcard is declined under it.
const BINDS_THE_MODEL: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n- match: {model: sample-model}\n  profile: default\n";

/// A spec whose view reads the header a gateway keeps to itself, its tenant
/// header: a controller takes it, and a gateway's own check refuses it.
const READS_THE_TENANT_HEADER: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-tenant-id]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

/// What `wanted` reads of the answers the gateways under a controller gave
/// its pushed specs, as the controller's spec read call lists them on
/// `control`, the controller's control listener. A gateway has a row there
/// while its session stands and it gave an answer, and none once its
/// session ended. The call is asked until `wanted` answers, and `what`
/// names the wait.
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

/// The reason the one gateway under a controller gave where it refused a
/// pushed spec, as the controller holds it
/// ([`acks_the_controller_holds`]): the call is asked until that gateway's
/// last answer is a refusal.
async fn refusal_the_controller_holds(control: SocketAddr) -> String {
    let refused = |acks: &[GatewayAckRow]| match acks {
        [row] if !row.accepted => Some(row.error.clone()),
        _ => None,
    };
    acks_the_controller_holds(control, "the gateway's refusal", refused).await
}

/// A spec the gateway's controller pushed is put in force with the three
/// steps a spec a worker's label builds takes
/// ([`PolicyRegistry::put_pushed`]), here by hand, on a gateway whose
/// controller is away. The gateway's own flags read no sent prefix, and the
/// pushed spec is the first to read them. The trees are lent under its
/// document, the worker's list is published again beside an empty cell,
/// and the registry stores its answer to the text question again.
///
/// No worker's label builds a spec under a controller's address, so the
/// reader of the pushes is the engine's one applier there, and no push of
/// the product meets a refused apply. A spec handed here under a number
/// that is not above the standing one is refused as the engine refuses it,
/// and the trees go back under the document they followed.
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

    // A controller's address nobody serves: the keeper dials, and waits.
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
    // What the engine keeps in the cell beside the model's list, as the
    // cell prints it: the count of its values, then each one's spec.
    let cell = || format!("{:?}", workers.get_routing_snapshot(MODEL).lent(pool).cell);
    assert!(cell().contains("values: 1,"), "{}", cell());
    let published = workers.get_routing_snapshot(MODEL);
    assert!(policies.lent_trees().is_none(), "the flags' spec");
    assert!(!policies.any_policy_needs_request_text(None));

    // What the crate's pass hands of a push: a document with its checked
    // form, under a number. Here the settings' own spec for `policy`.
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

/// A pushed spec is not made from this gateway's settings, so it can do two
/// things a spec a worker's label builds cannot. The registry meets each
/// behind the apply ([`PolicyRegistry::put_pushed`]).
///
/// It can write a model's `index` entry anew. The store of trees its
/// document names no more is let go with its timer, so a model whose entry
/// reads its first numbers again starts from a tree made anew. And it can
/// state another block size. The lent trees take it: their page moves with
/// the push, the model's next tree has the pushed page and holds no
/// prompt, and no warning is said. A push that reads no sent prefixes
/// moves the page as any other does: no tree is read under it.
#[tracing_test::traced_test]
#[tokio::test]
async fn a_pushed_spec_lets_go_of_the_trees_it_names_no_more_and_moves_their_page() {
    use std::collections::BTreeMap;

    use crate::config::types::PolicyConfig;

    // A controller's address nobody serves: the keeper dials, and waits.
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

    // A cache-aware policy whose trees are held to `max_tree_size` each
    // second, in pages of `page` tokens.
    let cached = |max_tree_size: usize, page: usize| {
        let mut policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 1, max_tree_size);
        if let PolicyConfig::CacheAware { block_size, .. } = &mut policy {
            *block_size = page;
        }
        policy
    };
    // A push of the settings' own spec for `policy`.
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
    // The next push sizes the model's trees anew, and the one behind it
    // writes the first numbers again.
    push(start + 2, cached(8192, 32));
    push(start + 3, cached(4096, 32));
    let again = trees.token_tree(MODEL);
    assert!(
        !Arc::ptr_eq(&first, &again),
        "the store the second document named no more was let go"
    );
    assert_eq!(again.page_size(), 32, "the trees' own page");

    // The settings' spec for `round_robin` reads no sent prefixes, and its
    // block size is not the trees' page: the page moves all the same.
    push(start + 4, PolicyConfig::RoundRobin);
    assert_eq!(engine.spec().block_size(), 16);
    assert!(trees.pages_by(16), "a push that reads none moves the page");

    // A push of one size and one cadence, and then of another block size
    // alone: the model's tree is one of the pushed page, with no prompt.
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

/// The retirement of the lent trees is the last step of a pushed spec's
/// put: the registry stores its answers of the spec ahead of it. A
/// retirement can wait for a store's timer and walks each tree it empties,
/// and a request reads the stored answers meanwhile. So while a retirement
/// is held at the trees' stores, the registry already answers the text
/// question as the pushed spec does. The engine answers by then that the
/// spec keeps a sample: that word turns at the apply.
#[tokio::test]
async fn the_registry_stores_its_answers_ahead_of_a_pushed_specs_retirement() {
    use std::collections::BTreeMap;

    use crate::config::types::PolicyConfig;

    // A controller's address nobody serves: the keeper dials, and waits.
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

    // The settings' own spec for `policy`, keeping every `sample`th
    // decision.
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

    // The first push is a cache-aware spec's: it lends the trees and reads
    // a request's text, and keeps no sample.
    let cached = PolicyConfig::cache_aware(0.5, 32, 1.1, 1, 4096);
    let (document, spec) = sampling(cached, start + 1, 0);
    let put = policies.put_pushed(engine, workers, document, spec);
    assert!(put.is_ok() && !engine.keeps_sample());
    assert!(policies.any_policy_needs_request_text(None));
    let trees = policies.lent_trees().expect("the pushed spec lent them");

    // The second reads no text and keeps a sample. It is put on a thread
    // of its own, with the stores held.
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

/// A push can start a sample (`explain.sample`), and end one. Under a
/// controller the gateway writes its own id on a request while the spec in
/// force keeps a sample, whatever its start's spec kept
/// (`pushed_request_id_layer` in `server.rs`). So a decision kept behind
/// such a push is found by the id the response shows, on the application
/// the gateway serves. Behind a push that ends the sample, the read of that
/// id answers that none is kept.
///
/// Each spec is put in force by hand, on a gateway whose controller is away
/// and whose one worker is laid by hand.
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

    // A controller's address nobody serves: the keeper dials, and waits.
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

    // The application the gateway serves, built once, under the start's
    // spec.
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

    // A push of the settings' own spec, keeping every `sample`th decision.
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
    // The read of the decision kept under `id`: its status.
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

/// A gateway under a controller comes to run the spec its controller runs.
/// The controller pushes its file's spec behind the session's welcome, and
/// the file's next spec while the session stands. The gateway's reader puts
/// each in force on the gateway's own engine, under that engine's next
/// number. A request is placed under each, on a worker the controller told:
/// the worker's list stood under the spec before, and stands under the next.
///
/// A pushed spec changes what the gateway answers. Under one that binds
/// another model's requests alone, the same request is declined. A spec the
/// gateway's own check refuses is answered refused, in the check's words,
/// and the spec before stands by its number and its digest. The reader
/// reads on behind that refusal: the file's next spec is put in force.
///
/// The gateway's page follows each push. Its gauge reads its own engine's
/// number, which is none of the controller's. Its count of the specs put
/// in force stands at one for its start's spec and rises by one at each
/// push it takes, and the push it refuses counts one refusal alone.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // What this gateway's own flags mean, where no controller pushes.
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

        // A worker the controller alone is told, and a request placed on it
        // under the pushed spec.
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

        // The file's next spec: the controller's watch reads it, the session
        // that stands is pushed it, and the worker's list stands under it.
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

        // A spec that binds another model's requests alone: the same request
        // is declined under it, as a request no binding takes is.
        std::fs::write(file.path(), BINDS_ANOTHER_MODEL).expect("the third spec is written");
        until("the spec that binds another model", || {
            in_force(&app).0 == own_number + 3
        })
        .await;
        assert_eq!(generate(&router).await, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        let standing = in_force(&app);

        // A spec whose view reads this gateway's tenant header. The
        // controller takes it and pushes it, and the gateway's own check
        // refuses it. The controller holds that answer in the check's words,
        // and the spec before stands at the gateway.
        std::fs::write(file.path(), READS_THE_TENANT_HEADER).expect("the fourth spec is written");
        let refusal = refusal_the_controller_holds(control).await;
        assert!(refusal.contains("x-smg-tenant-id"), "{refusal}");
        assert_eq!(in_force(&app), standing);
        assert_eq!(spec_counted(&app), (own_number + 3, 4, 1));

        // The reader reads on behind a refusal: the file's next spec is in
        // force under the gateway's next number, and the request is served.
        std::fs::write(file.path(), PUSHED[0]).expect("the fifth spec is written");
        until("the spec behind the refused one", || {
            in_force(&app).0 == own_number + 4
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

/// A spec whose first binding matches by `tenant`, with a binding behind it
/// that takes every other request.
fn matching_the_tenant(tenant: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\ntenants: {{ \"{tenant}\": {{}} }}\n\
         profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
         bindings:\n- match: {{tenant: \"{tenant}\"}}\n  profile: default\n\
         - match: {{model: \"*\"}}\n  profile: default\n"
    )
}

/// A pushed spec is checked over the table the start checks its own spec
/// over (`RouterConfig::stage_table`). So a spec that matches by a tenant
/// is taken from a push as a start takes it: this gateway states every
/// request's tenant, and its registry reads the tenant of a request from
/// then on. A spec that matches by a tenant key no request of this gateway
/// resolves to is refused as a start refuses it, by what the table says of
/// a caller. The controller holds the gateway's words, and the spec before
/// stands. The answer is one over the stock table and over a host's own.
///
/// A judge the host's table brought stays ahead of what the gateway's table
/// says: a pushed spec it refuses is refused in the host's words, and the
/// gateway's own refusal stands behind it.
///
/// The controller here is the stock one: it takes such a spec from its
/// file and pushes it.
#[tokio::test]
async fn a_pushed_spec_that_matches_by_a_caller_meets_the_starts_check() {
    for own in [None, Some(StageRegistry::builtin())] {
        Box::pin(a_push_meets_the_starts_check(own, false)).await;
    }
    let judged = StageRegistry::builtin().judged_by(hosts_judge);
    Box::pin(a_push_meets_the_starts_check(Some(judged), true)).await;
}

/// A host's own judge: it refuses a spec that matches by the tenant
/// `auth:held`, in words of its own.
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

/// The steps of the case above for a gateway started over `own`, the table
/// a host handed it, or over the stock one. `judged` says that table holds
/// [`hosts_judge`].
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

        // The tenant header is not trusted here, so no request resolves to
        // a `header:` key: the check over the gateway's table refuses the
        // spec, and the controller holds its words.
        std::fs::write(file.path(), matching_the_tenant("header:acme"))
            .expect("the next spec is written");
        let refusal = refusal_the_controller_holds(control).await;
        assert_eq!(
            refusal,
            "bindings[0].match.tenant = header:acme is not a key any request resolves to while tenant_resolution.trust_tenant_header is off: trust the header, or name an `auth:` key, an `ip:` key or `anonymous`"
        );
        assert_eq!(in_force(&app), standing);

        // A judge the host's table brought is asked ahead of what the
        // gateway's table says, at a push too: the controller holds the
        // host's words.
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

/// A gateway that leaves its controller ends its session there. The
/// controller lists the gateway's answer to its pushed spec while the
/// gateway's session stands. The step the start's exit takes behind the
/// drain ([`crate::server::leave_the_controller`]) ends the reader of the
/// pushes and the link's keeper and waits for both. The controller's list
/// then holds no gateway: the session ended at the leave, while the
/// gateway's context still stands. A second leave finds nothing to end.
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

        // The session stands: the controller lists this gateway's answer.
        let standing = |acks: &[GatewayAckRow]| (acks.len() == 1).then_some(());
        acks_the_controller_holds(control, "the gateway's answer", standing).await;

        // The leave, under a context that still stands: the session ends.
        // The leave waits with no bound of its own, so each is held to the
        // file's. The keeper's stop empties the registry's cell first, so a
        // request behind the leave asks no controller, and no clone of the
        // link is kept there.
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

/// A model a prefill and a decode serve, and nobody else.
const PAIRED: &str = "paired-model";

/// A spec of one profile for every model's pair and for its single
/// requests. `pairing` is its pair plan's word, and each `sheds` the shed
/// word of a binding's `overload` block: the pair's binding, then the
/// single requests'. `None` leaves the plan or the block out, and the spec
/// then says its default.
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

/// Tells the controller a worker of `model` at `url` in `role`, and makes
/// its row ready there as a registration makes one. Nobody probes it.
fn tell(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    model: &str,
) {
    tell_over(store, holder, url, role, model, WireModes::default());
}

/// [`tell`] for a worker that states the wires `wire_modes`: a case of
/// another route tells a worker of its own wire so.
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

/// [`tell_over`] for a worker that states who dials it too: every gateway,
/// or the one gateway whose host-local worker it is.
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

/// [`tell_reached`] for the worker's life `life`. A row's id is its key
/// and its life, so a later life of one address stands under another id,
/// as a registration door of a later term numbers it.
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

/// Tells `controller` a worker of another model ahead of its first lead,
/// so that the list it leads is proven from that lead on: a row that
/// stands at a replica's first take leaves its list proven. Over no row
/// that list is unproven, and until it is proven the controller answers
/// `Busy` to a request that finds no worker, since the worker may still
/// register. A case that stands on the refusal of such a request asks so
/// before its controller serves.
///
/// The worker is the host-local one of a gateway that is no case's: a
/// case's gateway lays no object of it, and lists the workers it listed.
pub(crate) fn proven_from_its_first_lead(controller: &Controller) {
    let (store, holder) = (controller.store(), controller.workers());
    let another = Reachability::Gateway(GatewayId(u64::MAX));
    let reached = (WireModes::default(), another);
    let url = "http://of-another-gateway.invalid:1";
    tell_reached(&store, &holder, url, Role::Single, "another-model", reached);
}

/// The two words a gateway's routes read of the spec in force: whether
/// they shed, and how strictly they pair.
fn words(app: &AppContext) -> (bool, PdPairingMode) {
    (
        app.worker_registry.overload_shed_enabled(),
        app.policy_registry.pd_pairing_mode(),
    )
}

/// Whether the gateway's own engine pairs [`PAIRED`]'s prefill with its
/// decode now. The pair's classes are derived as a pair route derives
/// them: under the pairing word the registry answers at this call. A pair
/// nobody places is refused as one no class pairs.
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

/// The spec a controller pushes turns the two words this gateway's routes
/// read of a spec, which a start reads once: whether a request is shed
/// where its workers are over their thresholds, and how strictly a prefill
/// pairs with a decode. This gateway's own settings shed and pair
/// strictly. Each of three pushed specs then rules both words, and the
/// next request this gateway decides is answered by them: a single request
/// for a worker over its thresholds, and a pair of a prefill and a decode
/// whose descriptors nobody stated. A plan or a block a spec leaves out
/// says the spec's default, never this gateway's own setting. Bindings
/// that differ on the shed word leave the routes to steer.
#[tokio::test]
async fn a_pushed_spec_turns_the_shed_word_and_the_pairing_a_start_read() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    // The first spec steers, by its blocks' default, and pairs leniently.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            worker_overload_shed: true,
            pd_pairing_mode: PdPairingMode::Strict,
            ..RouterConfig::default()
        };
        // A registry under an address whose engine is not made yet
        // answers the start's setting.
        let start = PolicyRegistry::of_config(&config);
        assert_eq!(start.pd_pairing_mode(), PdPairingMode::Strict);
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);

        // A worker for single requests, and a prefill and a decode that
        // state no descriptor: a pair under every word but the strict one.
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        tell(&store, &holder, "http://127.0.0.1:1", Role::Prefill, PAIRED);
        tell(&store, &holder, "http://127.0.0.1:2", Role::Decode, PAIRED);
        until("the three workers the controller told", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 3 && workers.iter().all(|worker| worker.is_healthy())
        })
        .await;
        // Nothing judges a followed worker under a controller: the case
        // puts the single worker over its thresholds itself.
        let over = || {
            let workers = app.worker_registry.get_all();
            let single = workers.iter().find(|worker| worker.url() == url);
            let single = single.expect("the worker for single requests");
            app.worker_registry.set_worker_overloaded(single, true);
        };
        let router = Router::new(&app).await.expect("the HTTP router");

        // Under the first spec the request is sent, and the pair is one.
        until("the first spec's two words", || {
            words(&app) == (false, PdPairingMode::Lenient)
        })
        .await;
        over();
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(pairs(&app));

        // The next spec sheds in both bindings and pairs strictly: the
        // request is shed, and no class pairs.
        std::fs::write(file.path(), spec_of(Some("strict"), Some(true), Some(true)))
            .expect("the next spec is written");
        until("the next spec's two words", || {
            words(&app) == (true, PdPairingMode::Strict)
        })
        .await;
        over();
        assert_eq!(generate(&router).await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(!pairs(&app));

        // The last spec names no pair plan, and its pair's binding alone
        // sheds. The plan's default pairs leniently, whatever this gateway's
        // own setting says. The bindings say no one shed word, so the routes
        // steer: the single request, whose binding steers, is sent.
        std::fs::write(file.path(), spec_of(None, Some(true), None))
            .expect("the last spec is written");
        until("the last spec's two words", || {
            words(&app) == (false, PdPairingMode::Lenient)
        })
        .await;
        over();
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        assert!(pairs(&app));

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A gateway under the controller at `address`, started and following the
/// one worker the controller was told at `url`, with its session standing.
pub(crate) async fn gateway_following(address: SocketAddr, url: &str) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    };
    gateway_of(config, address, url).await
}

/// [`gateway_following`], with the gateway's other settings as `settings`
/// state them.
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

/// The gateway's one link to its controller.
pub(crate) fn link(app: &AppContext) -> Link {
    let under = app.policy_registry.controller();
    under.expect("the registry's cell is set").link.clone()
}

struct Placing {
    /// The selection metric names the policy `controller` for a controller's pick.
    by_controller: bool,
    /// After an ask on a live session, even a local pick reports the request's end.
    tells_end: bool,
    url: String,
}

async fn placing(app: &AppContext) -> Placing {
    let placing = placing_stating(app, Stated::nothing()).await;
    placing.expect("a worker for the model")
}

/// [`placing`] for a request that states `stated`: `None` where nobody
/// places it.
async fn placing_stating(app: &AppContext, stated: Stated) -> Option<Placing> {
    let (placed, by_controller) = placed_stating(app, stated, None).await?;
    Some(Placing {
        by_controller,
        tells_end: placed.tells_end(),
        url: placed.worker().url().to_owned(),
    })
}

/// The placement behind [`placing_stating`] under the request's headers,
/// kept, and whether the controller's answer made it. A kept placement
/// keeps its lease.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// The two gauges a gateway's page tells of its controller, each `None`
/// where the page holds no row of it: the seconds the gateway has had no
/// session with one, and the age of its worker list's last write.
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

/// A gateway's page tells how long the gateway has had no controller, and
/// how old its worker list is. While its session stands the first gauge
/// reads 0, and the second counts from the list's last write: the first
/// list, then each change the controller tells. Once the controller is gone
/// the first gauge counts from the session's end, and the list, which
/// nobody writes now, ages on.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

        // A change the controller tells is a write of the list: its age
        // starts again there. A page read ahead of that write tells an age
        // older than the change, whatever the wait.
        tokio::time::sleep(Duration::from_millis(200)).await;
        let told = Instant::now();
        tell(&store, &holder, "http://127.0.0.1:2", Role::Single, MODEL);
        let written = || {
            let [_, age] = controller_gauges(&app);
            age.is_some_and(|age| age <= since(told))
        };
        until("the list's age behind a change", written).await;
        assert_eq!(controller_gauges(&app)[0], Some(0.0), "the session stands");

        // The controller is gone: the seconds count from the session's end.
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

/// A gateway that never reached its controller counts the seconds from its
/// own start, and tells no age of a list it never wrote. A gateway under no
/// controller tells neither gauge.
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

/// A new folder for a case's lease file and its spec, removed with the
/// value. A lease file's write returns once the file and its folder are
/// synced, and a busy filesystem holds such a sync past the renew
/// deadline: the run that elects over it then leads nobody for a time,
/// and a case that holds how soon a watch opens reads the filesystem's
/// speed. The folder stands in memory where the host has a place for one
/// (`/dev/shm`), where a sync waits on nothing. A host with none gets a
/// folder under the temp folder.
fn lease_dir() -> tempfile::TempDir {
    tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir())
        .expect("a temp dir")
}

/// A controller of the stock shape ([`controller_config`]) whose lease is
/// the file `lease`, which another replica can take, on the spec file
/// `spec`. Its gateway and control listeners take a caller's name as told.
async fn replica_over(lease: &Path, spec: &Path) -> Controller {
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

/// One address ahead of a controller's replicas, as a service's stands
/// ahead of them. Each connection it takes is carried, byte for byte, to
/// the gateway listener the case named last, `first` until it names
/// another, and ends with it.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn front_address(first: SocketAddr) -> (SocketAddr, watch::Sender<SocketAddr>) {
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

/// A loopback worker that takes every `/generate` and holds its answer
/// until the case lets one request go ([`Notify::notify_one`]), with the
/// count of the requests it took.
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

/// What `wanted` reads of the leases a controller holds, as its operator
/// reads them on `control`, the controller's control listener. The rows
/// name each side in flight: a single's lease is one row, and a pair's is
/// two rows of one id while both its sides are in flight.
/// The call is asked until `wanted` answers, and `what` names the wait.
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

/// A reader for [`leases_the_controller_holds`]: the id of the one lease on
/// the controller's file, once that lease stands there in `sides` rows and
/// each of them dispatched. A single's lease has one side, and a pair's
/// has two.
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

/// A request that runs crosses a change of leader. The gateway dials one
/// address, which stands ahead of its controller's replicas as a service's
/// does ([`front_address`]). The first controller's answer places a request
/// through the regular HTTP router, and the request's worker holds its
/// answer: the controller's operator reads the request's lease, dispatched.
///
/// The first controller stops and lets go of the lease it led under. A
/// second one, started over the same lease file, takes it and leads under a
/// later term. It follows no log, so the case tells it the worker once it
/// leads, as the first was told, and only then names it behind the
/// gateway's address. The gateway's keeper dials again, and the pages
/// behind its hello list the lease of the request that still runs. The new
/// leader's welcome counts one restored lease. Its operator reads that
/// lease as the first controller held it: under its id, for that request,
/// dispatched on that worker for that gateway.
///
/// The worker then answers. The request ends in the worker's answer, and
/// its report ends the lease at the new leader.
///
/// A request whose answer came behind the route's wait is decided by the
/// gateway's own engine. The selection series tells which request the
/// controller's answer placed ([`counted_for_the_controller`]): the case
/// lets every other one end and asks again.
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
    let served = first.serve(async {
        let _ = stopped.await;
    });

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

        // A request the controller's answer placed runs: its worker holds
        // its answer. One decided here, behind the wait, is let go.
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

        // The first controller stops and lets its lease go: the session
        // ends, and nobody stands behind the gateway's address.
        stop.send(()).expect("the first controller still serves");
        until("the session's end", || !link(&app).stands()).await;

        // The second controller takes the lease, and leads with no lease
        // of a request on file. It is told the worker, and then stands
        // behind the gateway's address.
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
        let served = second.serve(async {
            let _ = stopped.await;
        });
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            tell(&store, &holder, &url, Role::Single, MODEL);
            behind.send_replace(address);
            until("the session with the new leader", || link(&app).stands()).await;
            let link = link(&app);
            assert!(link.term_floor() > led, "a take above term {led}");
            assert_eq!(link.welcome().leases_restored, 1);

            // The new leader holds the lease as the first one held it.
            let kept = leases_the_controller_holds(control, "the restored lease", one).await;
            let of = |row: &LeaseRow| {
                let id = row.lease.as_ref().map(|lease| lease.id);
                let request = row.request_id.clone();
                (id, request, row.worker_id, row.gateway_id.clone())
            };
            assert_eq!(of(&kept), of(&held));

            // The worker answers: the request ends, and so does its lease.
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

/// A request in flight keeps its count on its worker through the list of a
/// controller that starts anew. A gateway counts a request on its worker's
/// object, by a guard, from the request's placing to its end. The first
/// controller stops while the request's worker holds its answer. A second
/// one, started over the same lease file, is told the worker under its
/// next life, as a registration door of a later term numbers it
/// ([`tell_life`]): the worker's address stands under another id there.
/// The gateway's watch takes that run's list and lays the new row's object
/// in the standing one's place.
///
/// The object that then stands for the worker's address is another one,
/// and it still reads the request in flight. The worker then answers: the
/// request ends in its answer, and both objects read no request.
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
    let served = first.serve(async {
        let _ = stopped.await;
    });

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

        // A request runs: its worker holds its answer, and the gateway's
        // object of that worker counts it.
        let mut running = Box::pin(generate(&router));
        let at_its_worker = until("the request at its worker", || {
            taken.load(Ordering::SeqCst) == 1
        });
        let Either::Right(_) = select(running.as_mut(), Box::pin(at_its_worker)).await else {
            panic!("the worker holds its answer");
        };
        let before = standing();
        assert_eq!(before.load(), 1, "the request the guard counts");

        // The first controller stops, and nobody stands behind the
        // gateway's address.
        stop.send(()).expect("the first controller still serves");
        until("the session's end", || !link(&app).stands()).await;

        // The second controller takes the lease. It is told the worker
        // under its next life, and then stands behind the gateway's
        // address.
        let second = replica_over(&lease, &spec).await;
        let addresses = second.addresses();
        let address = addresses
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut readiness = second.readiness();
        let (store, holder) = (second.store(), second.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = second.serve(async {
            let _ = stopped.await;
        });
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            let stated = (WireModes::default(), Reachability::Any);
            tell_life(&store, &holder, &url, Role::Single, MODEL, stated, 2);
            behind.send_replace(address);
            until("the session with the new run", || link(&app).stands()).await;

            // The gateway's watch lays the new run's row: another object
            // stands for the worker's address, and it reads the request.
            let laid = || !Arc::ptr_eq(&standing(), &before);
            until("the new run's row of the worker", laid).await;
            let after = standing();
            assert_eq!(after.load(), 1, "the request in flight");

            // The worker answers: the request ends, and so does its count.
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

/// The lines the case's own thread logs, each with the instant of its
/// write. A controller served on that thread writes there, and so does the
/// gateway's link keeper.
#[derive(Clone, Default)]
struct Stamped(Arc<std::sync::Mutex<Vec<(Instant, String)>>>);

impl Stamped {
    /// The first line that `says` holds of, `from` on, with the instant of
    /// its write.
    fn line(&self, from: Instant, says: impl Fn(&str) -> bool) -> Option<(Instant, String)> {
        let lines = self.0.lock().expect("the lines");
        let held = |(at, line): &&(Instant, String)| *at >= from && says(line);
        lines.iter().find(held).cloned()
    }

    /// When the first line that holds `words` was written, `from` on.
    fn at(&self, words: &str, from: Instant) -> Option<Instant> {
        self.line(from, |line| line.contains(words))
            .map(|(at, _)| at)
    }

    /// When the last line that holds `words` was written, `from` on and
    /// ahead of `to`.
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

/// A run that a starved runner kept from a bound of the host's clock says
/// so: one line, with the run's own event that told the runner. The line
/// goes to the standard error by its handle: the test harness keeps what a
/// passing case prints by the print macros, and this line is the only
/// trace of a run that held no such bound.
fn excused(case: &str, why: &str) {
    use std::io::Write as _;

    // Not the print macros: the harness captures those.
    drop(writeln!(
        std::io::stderr(),
        "{case}: a bound is not asserted in this run: {why}"
    ));
}

/// The keeper's line that it heard its controller's word to start again:
/// the watch it held, or the next it opened, lost its place by that word.
const HEARD: &str = "Lost the controller's worker watch position";

/// The keeper's line that it tries its watch again behind its wait: an open
/// of the watch failed, or the session under it ended.
const RETRYING: &str = "Retrying the controller's worker watch";

/// The words of a controller that turns a gateway away because it does not
/// lead at that instant. A run whose lease renewal lands late leads nobody
/// from its renew deadline until a renewal lands again, and says so to each
/// call that reads its fence meanwhile.
const NOT_LED: [&str; 2] = ["does not lead", "no longer leads"];

/// A controller that starts anew leads a list of workers nobody has proven.
/// It holds the watch of a gateway that followed the run before, answers no
/// request until its list is proven, and then tells that watch to start
/// again. The gateway opens its watch again at once behind that word,
/// whatever wait its failed dials left.
///
/// The case reads the two instants in the new run's own lines: the word
/// that its list is proven, and the next watch it opens. The keeper's wait
/// stands at its cap of five seconds by then. The keeper dials a controller
/// that is away each second for its first thirty seconds, and its wait
/// doubles behind them: the case lets the new run in once the keeper says
/// a wait of four seconds, and the dial behind that wait leaves the cap. A
/// gateway that slept its wait behind the word would open the watch five
/// seconds later.
///
/// The new run is told its worker once the gateway's session stands. Its
/// list holds no row until then, so it is unproven however long the run has
/// led, and it holds the gateway's watch. Its word comes the settle time
/// behind that row.
///
/// The case holds how soon the watch opens behind the word, and then one
/// request that the new run's answer places. It shows no dropped answer.
///
/// It holds the gateway's own answer too, under the same bound: from the
/// keeper's line that it heard the word to the watch it opens behind it. A
/// gateway that slept its wait breaks that span in every run.
///
/// A starved runner breaks the first span with no fault of the gateway's,
/// and the run's own lines tell it. A new run whose lease renewal lands
/// late leads nobody for a time: it ends the gateway's watch, or refuses
/// one, in those words. The keeper says that refusal in a line of its own
/// and waits its wait by right: the watch the new run opens next is the
/// keeper's next try, however long behind the word. Such a run says so in
/// one line and holds the gateway's own answer alone. A refusal counts
/// where no watch opened between it and the word: a watch that the new run
/// held at its word hears it at once.
///
/// It tells each run the worker under a life that the helper states, the
/// same in both, where a controller's door numbers a life under its
/// term. So the worker stands under one record id in both runs, as the
/// case above holds of a lease, and the gateway places by the new run's
/// answers ahead of that open too.
#[tokio::test]
async fn a_gateway_reads_a_restarted_controllers_list_at_once_behind_its_word() {
    use tracing_subscriber::{filter::LevelFilter, Layer};

    use crate::observability::logging::test_support::test_subscriber;

    const CASE: &str = "a gateway reads a restarted controller's list at once behind its word";
    // How soon a watch opens behind the word.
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
    let served = first.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (front, behind) = front_address(address).await;
        let app = gateway_following(front, &url).await;
        the_controller_places(&app).await;
        let led = link(&app).term_floor();

        // The first run stops, and nobody stands behind the gateway's
        // address: each dial of the keeper fails. It dials each second for
        // its first thirty seconds, and its wait doubles behind them.
        stop.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        // The second run takes the lease, and leads a list with no row.
        let second = replica_over(&lease, &spec).await;
        let addresses = second.addresses();
        let address = addresses
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut readiness = second.readiness();
        let (store, holder) = (second.store(), second.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = second.serve(async {
            let _ = stopped.await;
        });
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            // It stands behind the gateway's address once the keeper waits
            // four seconds for its next dial. That dial reaches it, and
            // leaves the keeper's wait at its cap. The wait of four seconds
            // comes behind the keeper's thirty seconds of a dial each second
            // and one wait of two, so it has that room beside a step's own.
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

            // The new run holds the gateway's watch, for its list has no
            // row. It is told its worker now, and says the word once that
            // row has stood for the settle time.
            let stood = Instant::now();
            tell(&store, &holder, &url, Role::Single, MODEL);
            let word = || lines.at("a held watch is told to start again", stood);
            let said = || word().is_some();
            until("the new run's word that its list is proven", said).await;
            let told = word().expect("the word's line");
            // The gateway hears the word on the watch it holds, or on the
            // next it opens, and opens one more at once behind it.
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
            // The new run's own refusal behind the last watch it opened
            // ahead of its word, up to that open: the keeper's line that
            // it tries its watch again because the run did not lead. The
            // gateway then held no watch at the word. The watch that
            // opened is the keeper's next try behind its wait, and the
            // span holds that wait.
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

/// A gateway under a controller names a followed worker's model by its own
/// aliases, as it names a registered worker's. The controller is told the
/// model alone, and the gateway's configuration holds the alias: the card
/// the gateway builds from the controller's row holds it too. So a request
/// that names the alias finds the followed worker, and the worker answers
/// it. A name that is no alias still finds no worker.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// Registers at the gateway alone a ready worker at `url` that serves
/// [`MODEL`]: one its controller was never told.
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

/// Only the gateway knows the second worker. Both policies use round robin.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // The number of the spec this gateway's own flags mean: the pushed
        // spec runs under the next.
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
        until("the controller's spec in force", || {
            in_force(&app).0 == own_number + 1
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

        // The controller stops: the session ends, and the gateway's own
        // engine takes its turns over the two workers.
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

/// A request a case sends through the regular HTTP router.
#[derive(Clone, Copy)]
enum Sent {
    /// A typed request of [`MODEL`].
    Named,
    /// A typed request that names no model.
    Unnamed,
    /// A request the router streams through: its body is not read here, and
    /// the route states the one model its workers name.
    Streamed,
    /// A multipart transcription of [`MODEL`] whose audio is outside the
    /// gateway's buffer bound: its route sends it in one attempt, which
    /// asks.
    Transcription,
    /// A multipart transcription of [`MODEL`] whose audio the gateway
    /// holds, under the default bound: its attempts run under the retry
    /// layer, and each asks.
    HeldTranscription,
}

impl Sent {
    /// The status of one such request through `router`. A streamed request
    /// the router hands back for its buffered route was placed nowhere: the
    /// case fails there.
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

/// A request the router streams through is asked under the one model the
/// gateway's workers name. The spec binds that model alone. Stated under
/// the wildcard, the request would find no binding at the controller, nor
/// at the gateway's own engine, and the router would hand it back.
#[tokio::test]
async fn a_streamed_request_is_asked_under_the_one_model_its_fleet_serves() {
    Box::pin(the_controllers_worker_leads(
        Sent::Streamed,
        BINDS_THE_MODEL,
    ))
    .await;
}

/// A typed request that names no model is asked under the one model the
/// gateway's workers name, as a request the router streams through is. The
/// spec binds that model alone. Stated under the wildcard, the request
/// found no binding at the controller, nor at the gateway's own engine, and
/// was refused.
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

/// A gateway under a controller's address that nobody serves, with `spec`
/// in force as a spec its controller pushed. No controller pushes one
/// under an address nobody serves, so the case puts the spec in force by
/// hand: checked over the table of the same settings with no address, and
/// handed to the registry's own door for a push
/// ([`PolicyRegistry::put_pushed`]) under the engine's next number. The
/// keeper dials and waits, so every ask of the controller finds no answer.
/// The gateway's own engine then decides a request of no held band, and a
/// request of a held band waits its whole wait for a turn nobody tells.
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

/// Puts `spec` in force at `app`, a gateway of `settings` under a
/// controller's address, as a spec its controller pushed: the second
/// half of [`gateway_no_controller_answers`].
fn put_as_pushed(app: &AppContext, settings: &RouterConfig, mut spec: PolicySpec) {
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    spec.generation = in_force(app).0 + 1;
    let checked = settings.hosted_policy(&spec, &settings.stage_table(None));
    let checked = checked.expect("a gateway under no controller takes the spec");
    let put = policies.put_pushed(engine, workers, spec, checked);
    assert!(put.is_ok(), "the engine's next number");
}

/// With no answer of its controller, a gateway places no request of a held
/// band: only the controller places one, and the gateway reads no load
/// limit for it. The load limit of this spec reads a load report. The
/// request of `kind` takes a ticket of the gateway's own, whose turn no
/// controller tells: it waits its whole wait in its route, is answered the
/// hold's 429, and its worker is sent nothing.
async fn a_request_no_controller_answers_waits_its_whole_wait(kind: Sent) {
    // No body is kept for a retry, so a request with a length streams.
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

/// Under a load limit of sends alone the load limit has room, and still the
/// gateway places no request where its controller gives no answer: only the
/// controller places a request of a held band, whatever a load limit reads.
/// The request takes a ticket of the gateway's own, whose turn no
/// controller tells. It waits its whole wait in its route, is answered the
/// hold's 429, and no byte of it reaches the worker.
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

/// A queue of an admission's scheduler gives its band its own longest wait
/// under a controller's address too. The spec holds every band up to zero
/// for a minute, and its queue gives the band -100 three tenths of a
/// second ([`banded_spec`]). No controller answers, so a request of the
/// class `bulk`, that band, takes a ticket of the gateway's own. It waits
/// the queue's time in its route and is answered 429 under the wait's own
/// code, with the admission's hint. A request of no class, the band zero,
/// still waits a second later: its queue waits a minute. No byte of either
/// reaches the worker.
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

/// A queue of an admission's scheduler gives its band its own cap under a
/// controller's address too. The spec keeps two tickets for a minute, and
/// its queue gives the band -100 one ([`banded_spec`]). No controller
/// answers, so each request takes a ticket of the gateway's own. The first
/// request of the class `bulk` waits. The next one of that class is
/// refused: its route answers 429 under the full hold's own code, with the
/// admission's hint. A request of no class, the band zero, still takes a
/// ticket and waits. No byte of the three reaches the worker.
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

/// A spec's `tenants` cuts a request's band where its gateway decides
/// alone. The spec holds every band up to zero for three tenths of a
/// second, and holds one tenant to the band zero ([`tenant_bound_spec`]).
/// No controller answers. That tenant's request asks the class
/// `interactive`, the band 100, and the gateway's own engine cuts it to
/// zero: it takes a ticket of the gateway's own, waits its whole wait and
/// is answered 429 under the wait's own code. No byte of it reaches the
/// worker. Another tenant's request of the same class is held by nothing:
/// the gateway's own engine places it, and the worker answers it.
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

/// A request its controller holds waits its band's own longest wait. The
/// controller's spec holds every band up to zero for a minute, and its
/// queue of the band -100 gives it one second ([`banded_spec`]). The
/// gateway takes that spec. A placement ahead keeps the worker's one send,
/// so a request of the class `bulk` takes a ticket and waits on it: the
/// controller's, or one of the gateway's own where the controller's
/// answer came late. Either states the queue's time. At that time the
/// request's route answers 429 under the wait's own code, with the
/// admission's hint, and no byte of it reaches the worker.
#[tokio::test]
async fn a_request_its_controller_holds_waits_its_bands_own_wait() {
    let spec = banded_spec(serde_json::json!({ "timeout_ms": 1_000 }));
    let pushed = spec.digest().expect("the spec's digest");
    // The file's reader takes JSON as it takes YAML.
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let app = gateway_of(RouterConfig::default(), apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || engine.spec().digest() == Some(pushed);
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

/// The engine reads the priority header for its ask, and the controller
/// cuts the requested band by its own spec. It holds every band up to
/// zero for a second, and holds one tenant to the band zero
/// ([`tenant_bound_spec`]). The gateway takes that spec. A placement ahead
/// keeps the worker's one send, so that tenant's request of the class
/// `interactive` is cut to the band zero and takes a ticket: the
/// controller's, or one of the gateway's own where the controller's
/// answer came late. Either reads the cut band. The request waits its
/// wait, its route answers 429 under the wait's own code, and no byte of
/// it reaches the worker.
#[tokio::test]
async fn a_request_its_controller_holds_is_cut_to_its_tenants_highest_band() {
    let spec = tenant_bound_spec(1_000, FLEET_TENANT, false);
    let pushed = spec.digest().expect("the spec's digest");
    // The file's reader takes JSON as it takes YAML.
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let app = gateway_of(RouterConfig::default(), apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || engine.spec().digest() == Some(pushed);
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

/// A spec that holds comes into force between a route's making of its
/// hold and its placing. A route makes its hold for every request, ahead
/// of its first ask: here under a spec with no admission. The push that
/// turns an admission on comes next, and a placement ahead keeps the
/// worker's one send. Its priority header asks for a band above the ones
/// the admission holds, so the gateway's own engine places it whatever
/// answer its controller gives. The hold made ahead of the push keeps
/// the ticket, and the request waits for its turn. A ticket that met no
/// hold would be given up at once.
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

/// Keep the controller's lease for one request of `MODEL`.
pub(crate) async fn kept_by_the_controller(app: &AppContext) -> placement::Placed {
    kept_with_headers(app, None).await
}

/// [`kept_by_the_controller`] for a request carrying `headers`.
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

/// `spec` with one binding more, ahead of its own: the requests of one
/// tenant that a `header:` key names, to the same profile and admission. A
/// controller takes it. A gateway that does not trust the tenant header
/// resolves no request to such a key, and refuses the spec by that binding.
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

/// A gateway that rejects the spec's tenant header still waits on the controller's ticket.
async fn a_request_its_controller_holds_waits_for_its_turn(kind: Sent, takes: bool) {
    let spec = holding_spec(60_000, false);
    let spec = if takes {
        spec
    } else {
        bound_by_a_header_key(spec)
    };
    let pushed = spec.digest().expect("the spec's digest");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    // The file's reader takes JSON as it takes YAML.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        // No body is kept for a retry, so a request with a length streams.
        let settings = RouterConfig {
            max_buffered_request_bytes: 0,
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            ..RouterConfig::default()
        };
        let app = gateway_of(settings, address, &url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
        if takes {
            until("the controller's spec in force", taken).await;
        }
        let router = Router::new(&app).await.expect("the HTTP router");
        let ahead = kept_by_the_controller(&app).await;
        // A streamed request that the router hands back was refused a
        // ticket: its buffered route would answer it 429.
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
        assert_eq!(taken(), takes, "the spec in force at the gateway");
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

/// A request its controller holds waits for its turn where this gateway's
/// own spec holds nothing. The gateway refuses the pushed spec and keeps
/// its start's, so its own word says that nothing holds, as in the time
/// before a push reaches it. Its controller holds the request by its own
/// spec all the same, and the gateway says on each ask that it holds
/// requests. So its route makes the hold and keeps the controller's
/// ticket, and the request is placed at its turn.
#[tokio::test]
async fn a_request_its_controller_holds_waits_where_this_gateways_spec_holds_nothing() {
    Box::pin(a_request_its_controller_holds_waits_for_its_turn(
        Sent::Named,
        false,
    ))
    .await;
}

/// [`holding_spec`] behind a load limit of two sends a worker, at a `share` of
/// one quarter: a host that reads the share places one request there, and
/// holds the second, since one request beside it is over a quarter of that
/// room. At a half it would place both, its half and one request more.
fn holding_spec_at_a_quarter_share() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    batch["load_limits"]["single"][0]["limit"] = 2.into();
    batch["share"] = 0.25.into();
    serde_json::from_value(text).expect("a policy spec")
}

/// A controller judges an admission's load limit at the whole `share`, whatever
/// its spec states: it keeps one room for every gateway. Its spec holds a
/// request behind two sends on a worker at a `share` of one quarter
/// ([`holding_spec_at_a_quarter_share`]), and the gateway takes that spec. A
/// host that reads the share holds a request behind one send there. The
/// controller places two requests and holds both leases at once: each
/// placement keeps its send. The next request is answered the
/// controller's ticket and waits on it, and no byte of it reaches the
/// worker. Once one placement is let go the controller tells the turn,
/// and the worker answers the request.
///
/// A placement that is kept waits for its dispatch, and its lease ends at
/// that deadline. So a controller that held the second request would
/// place it once the first lease had ended: the case reads both leases
/// on the controller's file together.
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
    // The control listener takes the case's name as told too: it reads
    // the leases there.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_following(address, &url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", taken).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        // The load limit's whole room: two placements of the controller's,
        // whose leases stand on its file together.
        let first = kept_by_the_controller(&app).await;
        let second = kept_by_the_controller(&app).await;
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

/// [`holding_spec`] behind a load limit of two sends a worker, whose queue
/// of the band zero alone reserves half of it: the band -100 reads one of
/// the two sends. The bands under zero wait in a queue of their own, on
/// the same ticket and for the same minute. The queues are laid into the
/// spec's text and the text is read back, so a build that does not know
/// the word refuses the spec here.
fn reserving_spec() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    batch["load_limits"]["single"][0]["limit"] = 2.into();
    let under = serde_json::json!({ "priority": -1, "size": 1, "timeout_ms": 60_000 });
    let own = serde_json::json!({
        "priority": 0,
        "size": 1,
        "timeout_ms": 60_000,
        "reserved_share": 0.5,
    });
    batch["scheduler"]["size"] = 1.into();
    batch["scheduler"]["queues"] = serde_json::json!([under, own]);
    serde_json::from_value(text).expect("a spec with a reserve")
}

/// A controller keeps a queue's reserve from the bands under the queue.
/// Its spec holds a request behind two sends on a worker, and its queue of
/// the band zero alone reserves half of that load limit
/// ([`reserving_spec`]). The gateway takes that spec. A placement of the
/// band -100 keeps one send, so a request of the class `bulk` takes a
/// ticket and waits on it, with one of the worker's two sends free. A
/// request of no class, the band zero, is answered by the worker
/// meanwhile: it takes the reserve's send. Once the placement ahead is let
/// go the held request's turn comes, and the worker answers it.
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
    let taken = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", taken).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    // One placement of the band -100 fills that band's part of the load
    // limit: one send of the two.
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

/// The spec of a fleet's controller: [`holding_spec`] with a ticket's
/// longest wait at two seconds and a queue of 512 tickets, the cap of the
/// whole fleet's held requests.
fn fleet_spec() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(2_000, false)).expect("the spec's text");
    let size = &mut text["admissions"]["batch"]["scheduler"]["queues"][0]["size"];
    assert_eq!(*size, 1, "the queue the helper writes");
    *size = 512.into();
    serde_json::from_value(text).expect("a policy spec")
}

/// The tenant of [`generate_asking`]'s requests.
const FLEET_TENANT: &str = "auth:fleet";

/// The answer to one `/generate` request of [`MODEL`] that the tenant
/// `tenant` sends and that asks the class `class`, through the gateway's
/// regular HTTP router.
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

/// [`generate_asking_as`] for the tenant [`FLEET_TENANT`].
async fn generate_asking(router: &Router, class: &'static str) -> Response {
    generate_asking_as(router, FLEET_TENANT, class).await
}

/// The status of one such request that asks the class `interactive`.
async fn generate_in_a_higher_band(router: &Router) -> StatusCode {
    generate_asking(router, "interactive").await.status()
}

/// A fleet of four gateways under one controller, each bounded at 256
/// requests in flight. The controller's spec holds the bands up to zero on
/// a queue of 512 tickets ([`fleet_spec`]): the fleet's cap, which no
/// gateway's own bound reads. Each gateway takes that spec, which lets
/// every tenant ask for `interactive`. Its worker answers such a request
/// while a send ahead keeps the admission's load limit crossed. Each
/// gateway sends eight, since an ask of that band with no
/// answer in time is the gateway's own engine's and says nothing of the
/// controller's.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let mut fleet = Vec::new();
        for _ in 0..4 {
            // Under port 0 each gateway states a name of its own.
            let settings = RouterConfig {
                port: 0,
                max_concurrent_requests: 256,
                ..RouterConfig::default()
            };
            fleet.push(gateway_of(settings, address, &url).await);
        }
        let all_took = || {
            fleet.iter().all(|app| {
                let engine = app.policy_registry.engine().expect("the engine runs");
                engine.spec().digest() == Some(pushed)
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

/// One address ahead of a controller's gateway listener that a case can
/// end. Each connection it takes is carried to `behind`, byte for byte,
/// until the case says the word (`send_replace(true)`). Every carried
/// connection ends then, and each later one is dropped as it is taken,
/// with no byte carried. So a gateway that dials this address reads to
/// its controller as a process that is gone: its streams end with no word
/// of it, and it does not come back.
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
                // The word is asked first: no byte crosses behind it.
                let gone = ended.wait_for(|ended| *ended);
                select(Box::pin(gone), Box::pin(carried)).await;
            });
        }
    });
    (address, end)
}

/// A link keeper that says `Hello` to the controller at `address` under
/// `name`, as the start of the gateway of that name would once its process
/// started again. A keeper is the part of a gateway that says its `Hello`.
/// This one holds nothing, and its `Hello` says so. It is answered once its
/// session stands: the controller's welcome counts no restored lease.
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

/// A gateway that starts again under its name gives its controller's load
/// limit back the send that the process before left. The controller's spec
/// holds a request behind one send on a worker ([`holding_spec`]). A first
/// gateway's request runs: its worker holds its answer, and the controller
/// holds its lease, dispatched. A second gateway's request then waits on
/// the controller's ticket, behind that send.
///
/// The first gateway goes with no word: the address it dialed ends its
/// streams ([`front_that_ends`]), so the controller hears no end of its
/// request. Inside the grace period a link keeper says `Hello` under the
/// name the first gateway stated, as that gateway's start would once its
/// process started again. It holds nothing, and its `Hello` says so. The
/// controller releases the lease that the process before left, which ends
/// its send. The request that waited is told its turn and reaches the
/// worker, and its lease stands alone on the controller's file.
///
/// The case shows no second whole gateway under the first one's name. A
/// gateway makes its name of its host's name and its port, so no case
/// starts two whole ones under one name. The process that starts again is
/// a keeper, the part of a gateway that says its `Hello`, and the request
/// that passes is another gateway's.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, taken, let_go) = holding_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let took = |app: &AppContext| {
            let engine = app.policy_registry.engine().expect("the engine runs");
            engine.spec().digest() == Some(pushed)
        };
        let at_the_worker = || taken.load(Ordering::SeqCst);
        // The id of the one lease on the controller's file, once that
        // lease stands dispatched.
        let dispatched = dispatched_whole(1);

        // The process before: its request runs on the worker, and the
        // controller holds the request's lease, dispatched.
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

        // Another gateway's request waits behind that send. Under port 0
        // that gateway states a name of its own.
        let settings = RouterConfig {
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

        // The first gateway goes with no word. Inside the grace period a
        // keeper says `Hello` under its name, and holds nothing.
        end.send_replace(true);
        let again = keeper_under(address, name).await;

        // The controller released the lease that the process before left,
        // and its send ended there: the request that waited is told its
        // turn and reaches the worker, and its lease stands alone on file.
        // That request asks again as its own future runs.
        let passed = until("the request that waited, at its worker", || {
            at_the_worker() == 2
        });
        let Either::Right(_) = select(held.as_mut(), Box::pin(passed)).await else {
            panic!("the worker holds this answer too");
        };
        let later = leases_the_controller_holds(control, "the later lease", &dispatched).await;
        assert_ne!(later, left, "the lease of the process before is gone");

        // The worker answers both.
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

/// The application the gateway of `context` serves, with bodies up to
/// `size`: its front door bounds the requests in flight, with no queue
/// behind the bound.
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

/// The status of one `/generate` request of [`MODEL`] through the
/// application `app`, of `class` where it asks one.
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

/// A gateway bounded at two requests in flight keeps one of the two places
/// for a request no admission holds. Its controller's spec holds the bands
/// up to zero behind one send ([`holding_spec`]), and a send ahead keeps
/// that load limit crossed. A request of band zero comes through the front
/// door, the bound's own layer, and waits: the gateway keeps one held
/// request. The next request, of the band 100, finds the other place at
/// the front door, reaches its route and is answered by its worker.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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
                // A request that is placed all the same is asked again:
                // the case reads one that is held or refused.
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

/// A controller served on a thread of its own, leading: what a case holds
/// of it. The case can hold that thread still, so that the controller's
/// session stands and no ask is answered.
pub(crate) struct Apart {
    /// The address of the controller's gateway listener.
    pub(crate) address: SocketAddr,
    /// The controller's store.
    pub(crate) store: Arc<MemoryStore>,
    /// The holder of the controller's worker objects.
    pub(crate) holder: Arc<Objects<worker_host::Members>>,
    /// The runtime of the controller's one thread.
    its_thread: tokio::runtime::Handle,
    /// The word that stops the controller.
    stop: oneshot::Sender<()>,
    /// The controller's thread.
    serving: std::thread::JoinHandle<()>,
    /// The file of the controller's spec, kept as long as it serves.
    _spec: tempfile::NamedTempFile,
}

impl Apart {
    /// Serves a controller on a thread of its own over the spec `written`,
    /// and waits until it leads.
    pub(crate) async fn serving(written: Vec<u8>) -> Self {
        Self::serving_behind(written, |_| {}).await
    }

    /// [`Self::serving`] for a controller whose list of workers is proven
    /// from its first lead ([`proven_from_its_first_lead`]).
    pub(crate) async fn serving_proven(written: Vec<u8>) -> Self {
        Self::serving_behind(written, proven_from_its_first_lead).await
    }

    /// [`Self::serving`] behind `ahead`, which is handed the controller
    /// once it is bound, before it serves.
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
                let served = controller.serve(async {
                    let _ = stopped.await;
                });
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

    /// Stops the controller and waits for its thread's end. Joined off this
    /// thread: the gateway's side of the session's end runs here.
    pub(crate) async fn stopped(self) {
        let Self { stop, serving, .. } = self;
        stop.send(()).expect("the controller still serves");
        let joined = tokio::task::spawn_blocking(move || serving.join());
        let ended = joined.await.expect("the join is waited for");
        ended.expect("the controller's thread ends");
    }
}

/// Keep the session open without answering, even if the gateway advances its own clock.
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

/// Under a controller that answers nothing a gateway's held requests never
/// pass its room. The gateway is bounded at two requests in flight, so it
/// keeps one held request. Its controller's thread is held still: the
/// session stands, and no ask is answered. A
/// request of band zero takes a ticket of the gateway's own that keeps
/// its first ask, and asks again with the ticket: no frame leaves, and
/// it waits for the first one's answer for as long as the ticket has
/// left. It keeps its place all that time. So the next request of band
/// zero is one too many and reads the full hold's 429 at once, and the
/// front door keeps a place: a request of the band 100, which the
/// gateway's own engine places, is answered by its worker.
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
    let taken = || engine.spec().digest() == Some(pushed);
    until("the controller's spec in force", taken).await;
    let app = front_door(&context, size).await;
    let let_go = apart.held().await;

    // Band zero: a ticket of the gateway's own that keeps its ask, and the ask again.
    let mut first = Box::pin(generate_at_the_front_door(&app, None));
    let past_its_pause = Duration::from_millis(1_300);
    let waits = tokio::time::timeout(past_its_pause, &mut first).await;
    assert!(waits.is_err(), "the first request is held");
    // One too many, while the first one asks again.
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

/// A streamed request that waited is answered where it misses. The
/// controller's spec holds a request behind one send on a worker
/// ([`holding_spec`]), and a placement ahead keeps that send: the streamed
/// request is answered the controller's ticket and waits on it. While it
/// waits the worker leaves: the controller removes its row, and the
/// gateway's registry lets it go. A pool left with no worker gives every
/// ticket its turn at once, so the request asks again, over a registry that
/// holds no worker. The route answers that miss itself, by the typed
/// route's judge: the 404 of a model nobody serves. Its words name the
/// model the request was placed under, the one this fleet served: the
/// body is not read. A request handed back there would be asked again on
/// the buffered route, under a new hold where one can be had.
///
/// The request is not polled while the worker leaves, so it meets its turn
/// behind the gateway's own removal.
///
/// The controller's list is proven from its first lead
/// ([`proven_from_its_first_lead`]). Under an unproven list a pool left
/// with no worker is answered `Busy`, and its tickets keep waiting.
#[tokio::test]
async fn a_streamed_request_that_waited_is_answered_where_it_misses() {
    let spec = holding_spec(60_000, false);
    let pushed = spec.digest().expect("the spec's digest");
    // The file's reader takes JSON as it takes YAML.
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving_proven(written).await;
    let (store, holder) = (&apart.store, &apart.holder);
    let (url, sent) = counting_worker().await;
    tell(store, holder, &url, Role::Single, MODEL);
    // No body is kept for a retry, so a request with a length streams.
    let settings = RouterConfig {
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let app = gateway_of(settings, apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || engine.spec().digest() == Some(pushed);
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

/// A spec whose admission holds every band up to zero behind a load limit that
/// reads a worker's queue beside its sends. A ticket waits three tenths of
/// a second at the longest.
const HOLDS_BY_A_REPORT: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "view":{"max_report_age_ms":15000},
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"single":[{"limit":4,"metrics":[{"name":"load.queued"},{"name":"sent.requests"}]}]},
        "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":0,"size":1,"timeout_ms":300}]}}},
    "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;

/// With no answer of its controller, a gateway places no request of a
/// band that its own spec holds. The request takes a ticket of the
/// gateway's own, whatever the admission's load limits read, and no controller
/// tells its turn: it waits its whole wait in its route and is answered
/// the hold's 429, and its worker is sent nothing. The controller is
/// stopped here, so the ask finds no answer.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_following(address, &url).await;
        let spec: PolicySpec = serde_json::from_str(HOLDS_BY_A_REPORT).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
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

/// A controller's shed is the request's answer. The controller holds a
/// spec and no worker of the model, and the gateway holds a ready worker
/// its controller was never told. A request the controller sheds inside the
/// wait is answered 503 and sent to nobody: the gateway's own engine is not
/// asked. A shed is no decline of an unbound request, which answers 501. A
/// request whose answer came behind the wait is decided here and answered
/// by that worker, so the case asks until one is shed, and every 200 is one
/// request at the worker. The controller's list is proven from its first
/// lead ([`proven_from_its_first_lead`]): under an unproven list it would
/// answer `Busy`, and shed nothing for want of a worker.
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

/// A spec that reads the worker a request names, by its number, from the
/// header `x-smg-target-worker`. Its one profile scores by the hash ring,
/// and the view names the target header.
const READS_THE_NAMED_WORKER: &str = "apiVersion: smg.policy/v1\nview:\n  routing_key:\n    sources:\n    - header: x-smg-routing-key\n    - header: x-smg-target-worker\n      target: true\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n- match: {model: \"*\"}\n  profile: default\n";

/// A request whose named worker cannot take it is answered under a
/// controller as it is in process. The spec sheds a request whose number
/// reaches no worker under the engine's own name `target-worker`, and a
/// route answers that shed by the name. The controller knows one worker
/// and the gateway holds a second. So the number `1` reaches no worker at
/// the controller, and the second of two at the gateway: a request the
/// controller decides is refused, and one whose answer came behind the
/// wait is sent to a worker. The case asks until one is refused. Once the
/// controller is gone the gateway's own engine decides, and the number `2`
/// reaches none of its two workers. The two refusals read alike: the
/// status, and the reason the refusal's line names.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // The number of the spec this gateway's own flags mean: the pushed
        // spec runs under the next, and the gateway reads a request's
        // number by the spec in force on its own engine.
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
        until("the controller's spec in force", || {
            in_force(&app).0 == own_number + 1
        })
        .await;
        let (own_url, own) = counting_worker().await;
        hold_here(&app, &own_url);
        let router = Router::new(&app).await.expect("the HTTP router");

        // What a request that names the worker of `number` is answered: its
        // status, and the reason its refusal's line names.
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

        // The controller stops: the session ends, and the gateway's own
        // engine decides under the spec its controller pushed.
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

/// A binding names its sessions rule beside a match on a fact of the
/// request, the prompt's size. A long prompt's rule reads `x-talk`, and
/// every other request's reads `x-chat`. Neither rule has a cap, and the
/// one profile takes turns.
const KEYS_BY_BINDING: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk, x-chat]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  long: {sticky_header: x-talk, inflight_cap: 65535}\n  short: {sticky_header: x-chat, inflight_cap: 65535}\nbindings:\n- match: {prompt_tokens: {min: 8}}\n  profile: default\n  sessions: long\n- profile: default\n  sessions: short\n";

/// The regular HTTP router of a gateway under a controller, beside the two
/// workers its controller was told and the selection series as the case's
/// thread records it: what a case reads of each request it sends.
struct Watched<'a> {
    router: &'a Router,
    sent: [&'a AtomicUsize; 2],
    series: metrics_exporter_prometheus::PrometheusHandle,
}

/// How many requests the controller's answers placed so far, as `series`
/// counted them. The selection series counts each under the policy value
/// `controller` ([`Placing`]).
fn counted_for_the_controller(series: &metrics_exporter_prometheus::PrometheusHandle) -> u64 {
    let counted = series.render();
    let rows = counted.lines().filter(|line| {
        line.starts_with("smg_worker_selection_total{") && line.contains("policy=\"controller\"")
    });
    rows.filter_map(|row| row.rsplit(' ').next()?.parse::<u64>().ok())
        .sum()
}

impl Watched<'_> {
    /// How many requests the controller's answers placed so far
    /// ([`counted_for_the_controller`]).
    fn by_controller(&self) -> u64 {
        counted_for_the_controller(&self.series)
    }

    /// Sends one `/generate` request of [`MODEL`] with `text` under
    /// `headers` through the router. It answers which of the two workers
    /// took the request, and whether the controller's answer placed it.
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

    /// Sends such requests until the controller's answers placed `wanted`
    /// of them, [`WITHIN`] at most, and answers the workers those went to.
    /// A request whose answer came behind the wait is decided here, by the
    /// gateway's own pin: it is sent, and nothing is read of it.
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

/// The headers `stated` names, each with its value.
fn headers_of(stated: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in stated {
        headers.insert(*name, HeaderValue::from_static(value));
    }
    headers
}

/// A session keeps its worker through a gateway under a controller, under
/// a sessions rule beside a match on a fact of the request. The controller
/// takes such a spec and pushes it, and the gateway's check takes the push.
/// The controller is told two workers, and its one profile takes turns
/// over them.
///
/// Each ask states the key of the binding that takes its request, and the
/// controller pins by that key. So every long prompt of one session that
/// the controller's answer placed went to one worker. A short prompt's
/// binding reads another header. With the two headers' values swapped it
/// states the same key, and goes to that worker too. A short prompt that
/// carries the long binding's header alone states no key: the controller's
/// turns send such a request to the other worker, and the session's pin
/// stands behind it.
///
/// The selection series tells which requests the controller's answers
/// placed. A request whose answer came behind the wait is decided here, by
/// the gateway's own pin, and the case reads nothing of it. Neither rule
/// has a cap: a lease whose answer came late counts for its key until the
/// controller hears its release.
///
/// Once the controller is gone the gateway's own engine decides under the
/// pushed spec, by its own pin: the session's long and short prompts all
/// reach one worker.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // The number of the spec this gateway's own flags mean: the pushed
        // spec runs under the next, where the gateway's check took it.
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
        until("the controller's spec in force", || {
            in_force(&app).0 == own_number + 1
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

        let session = headers_of(&[("x-talk", "s-1"), ("x-chat", "s-2")]);
        let swapped = headers_of(&[("x-talk", "s-2"), ("x-chat", "s-1")]);
        let no_key = headers_of(&[("x-talk", "s-1")]);
        // A prompt of text alone is sized by its bytes over four.
        let (long, short) = ("a prompt of some length ".repeat(8), "hello");

        let of_long = watched.placed_by_the_controller(6, &long, &session).await;
        let pinned = of_long[0];
        assert_eq!(of_long, [pinned; 6], "the session's long prompts");
        let of_short = watched.placed_by_the_controller(4, short, &swapped).await;
        assert_eq!(of_short, [pinned; 4], "keyed by their own binding's header");

        // With no key the controller's turns place the request: one of
        // them goes to the other worker.
        let elsewhere = async { while watched.one(short, &no_key).await != (1 - pinned, true) {} };
        tokio::time::timeout(WITHIN, elsewhere)
            .await
            .unwrap_or_else(|_| panic!("no request with no key left the session's worker"));
        let behind = watched.placed_by_the_controller(1, &long, &session).await;
        assert_eq!(behind, [pinned], "the pin stands behind them");

        // The controller stops: the session ends, and the gateway's own
        // engine decides under the pushed spec, by its own pin.
        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let placed = watched.by_controller();
        let mut here = Vec::new();
        for (text, headers) in [(long.as_str(), &session), (short, &swapped)] {
            for _ in 0..4 {
                here.push(watched.one(text, headers).await.0);
            }
        }
        assert_eq!(here, [here[0]; 8], "the gateway's own pin");
        assert_eq!(watched.by_controller(), placed, "nobody was asked");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A spec whose one profile is the plain hash ring. A request's routing
/// key is the value of its `x-smg-routing-key` header, and the ring places
/// the request by where that text stands on it.
const KEYED_BY_THE_RING: &str = "apiVersion: smg.policy/v1\nview:\n  routing_key: {sources: [{header: x-smg-routing-key}]}\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n- match: {model: sample-model}\n  profile: default\n";

/// A routing key has one worker in a gateway's own process and under its
/// controller. The controller's spec places a request by the plain hash
/// ring, keyed by a header, and the controller is told two workers. Each
/// ask states where its key's text stands on the gateway's ring, and the
/// controller walks its own ring over the two workers from that place.
/// Keys are sent until each worker took one that the controller's answer
/// placed.
///
/// Once the controller is gone the gateway's own engine decides under the
/// pushed spec, on the gateway's own ring. Every key reaches the worker
/// the controller's answer gave it, and nobody is asked.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        // The number of the spec this gateway's own flags mean: the pushed
        // spec runs under the next, where the gateway's check took it.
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
        until("the controller's spec in force", || {
            in_force(&app).0 == own_number + 1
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

        // Under the controller: its answer places each key.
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

        // The controller stops: the session ends, and the gateway's own
        // engine places each key on its own ring.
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

/// The settings of a gateway of round robin that pairs by `pairing`: of
/// many routers (`many_routers`), whose settings plan a pair, or a regular
/// gateway of one router, whose settings plan none.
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

/// A gateway that pairs strictly by its settings ([`pairing_by`]), under a
/// controller's address nobody serves: the keeper dials, and waits, and no
/// spec is pushed.
async fn strict_under_an_absent_controller(many_routers: bool) -> AppContext {
    let config = RouterConfig {
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..pairing_by(PdPairingMode::Strict, many_routers)
    };
    AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts")
}

/// Puts in force on `app`'s engine, by hand, the settings' own spec of a
/// gateway of many routers that pairs by `pairing`: a spec that plans a
/// pair, and so states the word.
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

/// Under a controller's address the pairing word in force is the engine's
/// own word of its spec in force. Until the first push that spec is the
/// start's. A gateway of many routers plans a pair, so its start's spec
/// states this gateway's own setting: one that pairs strictly by its
/// settings reads strict off its engine ahead of any push. A pushed spec
/// then says its own word.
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

/// A regular gateway of one router plans no pair. Its start's spec states
/// no pairing word and says the plan's default, whatever this gateway's own
/// setting says: under an address such a gateway reads lenient ahead of any
/// push, beside a setting that pairs strictly. No route of such a gateway
/// reads the word, and its readiness judges nothing by it: a pipeline is
/// judged in the encode mode alone, whose start plans a pair. A pushed spec
/// says its own word there as everywhere.
#[tokio::test]
async fn a_start_that_plans_no_pair_says_the_plans_default_until_the_first_push() {
    let app = strict_under_an_absent_controller(false).await;
    let policies = &app.policy_registry;
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Lenient);

    push_a_spec_that_pairs_by(&app, PdPairingMode::Strict);
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Strict);
}

/// A loopback worker that takes every connection and answers none.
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

/// What the client of a followed worker is made of, with the gateway's
/// client certificate set: no certificate and no key of it, and each other
/// setting as the gateway's own clients take it. The gateway did not write
/// the list it follows, so it presents its identity to no worker of it.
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

/// A loopback worker that answers every `/generate` over HTTP/1.1, and
/// over HTTP/2 by prior knowledge. Beside its address: the HTTP version of
/// each request it was sent, in the order they came.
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

/// A gateway under `--upstream-http2` speaks HTTP/2 to a followed worker on
/// a clear-text URL whose row states that the worker answered it. A gateway
/// without the switch speaks HTTP/1.1 to the same worker. The controller is
/// told the worker and the version, as its own registration states one,
/// and two gateways follow it, the second under the switch. Each sends the
/// worker one request. The first gateway's own object says HTTP/1.1, and
/// the worker reads its request so. The second's says HTTP/2, and the
/// worker reads that request over HTTP/2.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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
            // Each gateway under a port of its own, and so under its own name.
            let settings = RouterConfig {
                upstream_http2: switch,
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

/// A followed HTTP worker is dialed with the gateway's own request timeout,
/// as a worker the gateway registers is. The controller tells a worker that
/// takes a request and never answers it, and the gateway's request timeout
/// is one second: the request ends in the gateway's 504, behind that second
/// and well inside the case's own bound. The gateway's key for its workers
/// is set, and the followed worker's object holds none.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// The breaker of the one worker a gateway started with `settings` follows
/// from a controller of its own: its settings, and how many failed ends in
/// a row opened it. None where it stood closed behind twelve.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// How many failed ends in a row open the breaker of the worker a gateway
/// started with `settings` follows. Its settings are those a registration
/// with no words of its own resolves from `settings`: the breaker of a
/// worker the gateway registers.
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

/// A followed worker's breaker takes its gateway's settings, as the breaker
/// of a worker the gateway registers does. With no flag that is the
/// gateway's default: ten failures in a row open it.
#[tokio::test]
async fn a_followed_workers_breaker_takes_the_gateways_default_with_no_flag() {
    let opened = Box::pin(opens_as_a_registered_workers(RouterConfig::default())).await;
    assert_eq!(opened, Some(10));
}

/// A stated threshold opens a followed worker's breaker there, and the
/// other three stated settings reach it with it.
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

/// The gateway's off switch reaches a followed worker's breaker: no count
/// of failures opens it, as none opens a registered worker's.
#[tokio::test]
async fn the_gateways_off_switch_reaches_a_followed_workers_breaker() {
    let off = RouterConfig {
        disable_circuit_breaker: true,
        ..RouterConfig::default()
    };
    let opened = Box::pin(opens_as_a_registered_workers(off)).await;
    assert_eq!(opened, None);
}

/// A spec whose one binding takes the requests of `tenant`: a request of
/// any other caller is bound to nothing.
pub(crate) fn binding_the_tenant_alone(tenant: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\ntenants: {{ \"{tenant}\": {{}} }}\n\
         profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
         bindings:\n- match: {{tenant: \"{tenant}\"}}\n  profile: default\n"
    )
}

/// A request the router streams through for the caller `tenant`, with the
/// meta its tenant resolution leaves on a request: its answer whole, or
/// the request handed back for the buffered route.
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

/// The status of [`streamed_answer_as`]'s answer.
async fn streamed_as(router: &Router, tenant: &str) -> Result<StatusCode, Request<Body>> {
    let streamed = streamed_answer_as(router, tenant);
    streamed.await.map(|response| response.status())
}

/// A request the gateway asks its controller about states its caller, as
/// one its own placer decides does. The controller's spec binds the tenant
/// `auth:acme` alone, so a request is sent to the worker where that binding
/// is found, and a request no binding takes is answered 501 or, streamed,
/// handed back.
///
/// `answered` says who decides. A controller that serves finds the binding
/// by the tenant the ask's frame states: its own answer places that
/// tenant's request, and no other caller's. With the controller gone the
/// ask finds no answer, and the gateway's own engine decides behind it by
/// what the ask stated.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        // No body is kept for a retry, so a request with a length streams.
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
        until("the spec that binds the tenant", || {
            states(&acme).tenant != 0
        })
        .await;

        if answered {
            // The controller's own answer places the tenant's request, and
            // no other caller's.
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
        // Whoever decided, the binding takes its tenant's request alone.
        assert!(placing_stating(&app, states(&acme)).await.is_some());
        assert!(placing_stating(&app, states(&other)).await.is_none());

        // The router's three requests that ask state their caller.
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

/// How many vetoes of gateways stand at the controller, summed over its
/// workers. Its snapshot counts them in each worker's health row, read on
/// `control`, the controller's control listener.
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

/// The workers the controller's answers place `count` requests of [`MODEL`]
/// on at `app` ([`placing`]), [`WITHIN`] at most. A request whose answer
/// came behind the wait is decided here and counts for nothing, so no
/// count of a case depends on an answer inside the wait.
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

/// Asks at `app` until the controller's answer places a request of
/// [`MODEL`] on the worker at `url` ([`workers_the_controller_names`]).
async fn the_controller_names(app: &AppContext, url: &str) {
    let asked = async { while workers_the_controller_names(app, 1).await[0] != url {} };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for an answer that names {url}"));
}

/// The open window the case gives a breaker: far longer than the case
/// runs, so a veto that ends inside it ended by the gateway's lift.
const WINDOW: Duration = Duration::from_secs(60);

/// Fails `object`, a gateway's own object of a worker, until its circuit
/// breaker opens.
fn fails_until_its_breaker_opens(object: &Arc<dyn Worker>) {
    for _ in 0..64 {
        if !object.circuit_breaker_can_execute() {
            break;
        }
        object.record_circuit_breaker_outcome(false);
    }
    assert!(!object.circuit_breaker_can_execute(), "the breaker is open");
}

/// A gateway under a controller says the veto of its own circuit breaker.
/// The controller is told two workers, and two gateways follow both. One
/// worker fails the first gateway until the breaker of that gateway's own
/// object opens. The next answer that names the worker is passed over, and
/// the gateway says its veto: the controller's snapshot counts one. Inside
/// the breaker's window the controller answers that worker to this gateway
/// no more, though the gateway's own breaker would let it through again,
/// and it answers the worker to the other gateway. The controller then
/// writes the worker's row again. The gateway lays it, and behind that lay
/// it lifts the veto of a worker its breaker lets through: far inside the
/// window the snapshot counts none, and the controller answers the worker
/// to the first gateway again.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (refused, _) = counting_worker().await;
        tell(&store, &holder, &refused, Role::Single, MODEL);
        let app = gateway_following(address, &refused).await;
        let (other, _) = counting_worker().await;
        tell(&store, &holder, &other, Role::Single, MODEL);
        // A second gateway, under another port and so under another name.
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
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

        // The worker fails the first gateway until its breaker opens: the
        // breaker of that gateway's own object, here with the case's window.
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

        // The next answer that names the worker is passed over, and the
        // gateway says its veto: the controller counts it. The wait ends
        // inside the window, while the breaker still refuses the worker.
        let said = async {
            while vetoes_the_controller_holds(control).await == 0 {
                let placed = placing(&app).await;
                assert_eq!(placed.url, other, "the breaker refuses the worker");
            }
        };
        tokio::time::timeout(WINDOW / 2, said)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the gateway's veto"));

        // Inside the window the controller answers the worker to this
        // gateway no more, though the gateway's own breaker would let it
        // through again, and it answers the worker to the other gateway.
        object.reset_circuit_breaker();
        let here = workers_the_controller_names(&app, 6).await;
        the_controller_names(&elsewhere, &refused).await;
        let standing = vetoes_the_controller_holds(control).await;
        assert_eq!(standing, 1, "the counts were read inside the window");
        assert!(here.iter().all(|url| *url == other), "{here:?}");

        // The controller writes the worker's row again, and the gateway's
        // follower lays it. The gateway's breaker lets the worker through,
        // so behind that lay it lifts its veto: far inside the window the
        // controller counts none, and it answers the worker to the first
        // gateway again.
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

/// A gateway says no veto of a worker that the veto would leave alone. The
/// controller is told one worker of the model, and a gateway follows it.
/// The worker fails the gateway until the breaker of the gateway's own
/// object opens, under the gateway's own settings. Each answer that names
/// the worker is passed over with nothing said, and the gateway's own
/// engine refuses the request, as with no controller: the controller's
/// snapshot counts no veto. The worker's status then turns away and back,
/// by the registry's write that a followed status takes, and the open
/// breaker goes on trial ahead of its window. The next answer places its
/// request on the worker, inside that window. A veto would have stood to
/// the window's end, and the controller's shed would have been the
/// request's answer.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (alone, _) = counting_worker().await;
        tell(&store, &holder, &alone, Role::Single, MODEL);
        let app = gateway_following(address, &alone).await;
        the_controller_places(&app).await;

        // The breaker of the gateway's own object opens, with the window
        // the gateway's settings give it.
        let workers = app.worker_registry.get_all();
        let object = &workers[0];
        let basic = object.as_any().downcast_ref::<BasicWorker>();
        let basic = basic.expect("a followed object is the worker crate's own");
        let window = basic.circuit_breaker_config().timeout_duration;
        let opened = Instant::now();
        fails_until_its_breaker_opens(object);

        // Each answer that names the worker is passed over, and nothing is
        // said: the gateway's own engine refuses the request, and the
        // controller counts no veto.
        for _ in 0..16 {
            let refused = placing_stating(&app, Stated::nothing()).await;
            assert!(refused.is_none(), "the breaker refuses the one worker");
        }
        let said = vetoes_the_controller_holds(control).await;
        assert_eq!(said, 0, "a veto would leave the gateway no worker");

        // The worker's status turns away and back, and the registry puts
        // the open breaker on trial at the return, ahead of its window.
        let registry = &app.worker_registry;
        let id = registry.get_id_by_url(&alone).expect("the worker's id");
        let away = registry.transition_status(&id, WorkerStatus::NotReady);
        away.expect("the worker stands, and its status turns away");
        // Back by this write, or by the follower's own copy of the row.
        let _ = registry.transition_status(&id, WorkerStatus::Ready);
        let on_trial = || object.circuit_breaker_state() == CircuitState::HalfOpen;
        until("the breaker on trial", on_trial).await;

        // The trial request is placed on the worker by the controller's
        // answer, inside the window a veto would have stood for.
        the_controller_names(&app, &alone).await;
        assert!(opened.elapsed() < window, "inside the breaker's window");
        assert_eq!(vetoes_the_controller_holds(control).await, 0);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A gateway says no veto of the one worker it dials where the model's
/// other worker is another gateway's own. The controller is told two
/// workers of the model: one every gateway dials, and a host-local one
/// that another gateway alone dials. The gateway follows both rows. Its
/// holder was told the gateway's own name where its watch opened, so it
/// keeps the second row and puts no object of it in the registry: the
/// gateway's lists hold the first worker alone. That worker fails the
/// gateway until the breaker of the gateway's own object opens. Each
/// answer that names it is passed over with nothing said: the
/// controller's snapshot counts no veto. A veto would have left this
/// gateway none, and the controller's shed would have been each request's
/// answer to the window's end. The worker's status then turns away and
/// back, the open breaker goes on trial ahead of its window, and the next
/// answer places its request on the worker.
///
/// The crate's own cases hold the guard's test of who dials a worker: a
/// host whose holder was told no name holds such a worker's object.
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
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (dialed, _) = counting_worker().await;
        let (theirs, _) = counting_worker().await;
        tell(&store, &holder, &dialed, Role::Single, MODEL);
        let app = gateway_following(address, &dialed).await;
        // The other worker is told behind the gateway's start, which waits
        // for one row. Its key is of a gateway that is not this one: no
        // name's key is it.
        let another = Reachability::Gateway(GatewayId(u64::MAX));
        let reached = (WireModes::default(), another);
        tell_reached(&store, &holder, &theirs, Role::Single, MODEL, reached);
        let registry = &app.worker_registry;
        // The gateway's holder keeps the row and lays no object of it: the
        // registry reserves the row's address, and lists the dialed worker
        // alone.
        let kept = || registry.get_id_by_url_or_reservation(&theirs).is_some();
        until("both rows followed", kept).await;
        assert_eq!(registry.get_all().len(), 1, "no object of another's worker");
        the_controller_places(&app).await;

        // The breaker of the gateway's own object of the worker it dials
        // opens, with the window the gateway's settings give it.
        let workers = registry.get_all();
        let dials = |worker: &&Arc<dyn Worker>| worker.url() == dialed;
        let object = workers.iter().find(dials).expect("the dialed worker");
        let basic = object.as_any().downcast_ref::<BasicWorker>();
        let basic = basic.expect("a followed object is the worker crate's own");
        let window = basic.circuit_breaker_config().timeout_duration;
        let opened = Instant::now();
        fails_until_its_breaker_opens(object);

        // Each answer names the dialed worker and is passed over, and
        // nothing is said: the controller counts no veto. What the
        // gateway's own engine makes of the request is not this case's.
        for _ in 0..16 {
            let _ = placing_stating(&app, Stated::nothing()).await;
        }
        let said = vetoes_the_controller_holds(control).await;
        assert_eq!(said, 0, "a veto would leave the gateway no worker");

        // The worker's status turns away and back, and the registry puts
        // the open breaker on trial at the return, ahead of its window.
        let id = registry.get_id_by_url(&dialed).expect("the worker's id");
        let away = registry.transition_status(&id, WorkerStatus::NotReady);
        away.expect("the worker stands, and its status turns away");
        // Back by this write, or by the follower's own copy of the row.
        let _ = registry.transition_status(&id, WorkerStatus::Ready);
        let on_trial = || object.circuit_breaker_state() == CircuitState::HalfOpen;
        until("the breaker on trial", on_trial).await;

        // The trial request is placed on the worker by the controller's
        // answer, inside the window a veto would have stood for.
        the_controller_names(&app, &dialed).await;
        assert!(opened.elapsed() < window, "inside the breaker's window");
        assert_eq!(vetoes_the_controller_holds(control).await, 0);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// The stock single spec under one limit of its one admission
/// ([`placement::hold::limited_spec`]): `amount` of `unit` a minute by
/// admission, in `enforce`.
pub(crate) fn limited_to(unit: &str, amount: u32) -> PolicySpec {
    limited_by("admission", unit, amount)
}

/// [`limited_to`], whose limit counts by `by`: `admission` keeps one budget
/// for every request, and `tenant` one for each tenant.
fn limited_by(by: &str, unit: &str, amount: u32) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([{ "by": by, unit: amount, "mode": "enforce" }]);
    placement::hold::limited_spec(document, limits)
}

/// What the gateway's own engine counted of the one limit of the admission
/// `batch` under `result`, as that engine's page of series says it. `None`
/// while the spec in force states no such limit. A request its controller
/// judges is counted at the controller, and adds nothing here.
pub(crate) fn counted_here(app: &AppContext, result: &str) -> Option<u64> {
    let mut page = String::new();
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    engine.render_series(&mut page);
    limit_rows(&page, result)
}

/// The sum of the rows that `page` tells of the one limit of the admission
/// `batch` under `result`, and `None` where it tells none. Under `refused`
/// and `would-refuse` the series holds a row for each amount that the
/// limit states.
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

/// The requests that the one limit of a controller's admission `batch`
/// answered `result`, as the controller's admin page tells the series its
/// engine keeps: `admin` is that listener. Zero while the page holds no such
/// row. The controller counts each request it judges, whether its answer
/// reaches the gateway in time or late.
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

/// What a refusal says: its status, its code and its `Retry-After`.
pub(crate) type Refusal = (StatusCode, String, Option<String>);

/// What one `/generate` request of [`MODEL`] through the gateway's regular
/// HTTP router is answered: its status, the code of a refusal, and its
/// `Retry-After`, with the message an error's body says beside them. The
/// request is `caller`'s, or states no caller.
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

/// Asks `/generate` requests of `caller` ([`generate_read_as`]) until the
/// gateway's controller refuses one, [`WITHIN`] at most. Answers that
/// refusal with the message it says, and how many requests were answered
/// ahead of it and how many were asked ahead of it, refused here or not.
///
/// The gateway's own engine counts what it decides alone, a request whose
/// answer came behind the wait, against a budget of its own. That is no
/// fault. The worker answers such a request, or that engine refuses it and
/// counts the refusal ([`counted_here`]): the loop passes it over, waits a
/// moment and asks on, since a request that asks nobody never waits. So the
/// refusal this answers moved no count of the gateway's own engine: it is
/// the controller's. A wait that runs out says its counts.
///
/// The controller counts such a late ask too, and may have passed it while
/// this engine refused it. So the controller's budget is spent by the asks
/// ahead of its refusal, answered or passed over, and not by the answered
/// ones alone.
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
                // Decided here behind the wait, and refused by this
                // engine's own budget.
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

/// The requests ahead of a controller's refusal ([`generated_until_refused`]).
struct Asked {
    /// Those answered, by the controller or by the gateway's own engine.
    answered: u64,
    /// Every one asked: the answered ones and those this engine refused.
    asked: u64,
}

/// The 429 of a limit's refusal, read for its code and its hint: the
/// seconds until the limit has room, a minute at the most.
pub(crate) fn limits_refusal((status, code, hint): Refusal) {
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(code, placement::POLICY_RATE_LIMIT_CODE);
    let secs = hint.expect("a hint").parse::<u16>();
    let secs = secs.expect("whole seconds");
    assert!((1..=60).contains(&secs), "{secs}");
}

/// The sides of a pair's first decision, as a controller's page names
/// them.
pub(crate) const SIDES: [&str; 2] = ["prefill", "decode"];

/// A spec, in a spec's words, whose one pair binding names a shadow on
/// each side: `twin`, a twin of its live profile `live`. Where `canary`
/// gives a canary's rule, the binding names a canary by it too: its
/// profile `next` takes each side of the pairs that rule names, and each
/// side's shadow is asked beside every pair the canary does not decide.
/// Each profile takes its workers in turn. The binding is under the plan
/// `pd-pair`, or under `epd` where `epd` says so: its encode side then
/// runs the live profile.
pub(crate) fn shadowed_pair(epd: bool, canary: Option<serde_json::Value>) -> serde_json::Value {
    let in_turn = || serde_json::json!({ "filter": ["healthy"], "pick": "round-robin" });
    let on_each_side = |profile: &str| serde_json::json!({ "prefill": profile, "decode": profile });
    let mut profiles = serde_json::json!({ "live": in_turn(), "twin": in_turn() });
    let mut binding = serde_json::json!({
        "match": { "model": "*" },
        "plan": if epd { "epd" } else { "pd-pair" },
        "profile": on_each_side("live"),
        "shadow": on_each_side("twin"),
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

/// What `page`, a read of a controller's admin page, tells of the series
/// family `family`: the sum of the family's rows that hold every label of
/// `labels`.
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

/// The shadow decisions `page` tells of the first binding's `single` side
/// ([`side_shadows_in`]).
pub(crate) fn shadows_in(page: &str, kind: Option<&str>) -> u64 {
    side_shadows_in(page, "single", kind)
}

/// The shadow decisions `page` tells of the first binding's side `side`
/// ([`counted_in`]): under `kind` where one is named, and else under every
/// kind.
pub(crate) fn side_shadows_in(page: &str, side: &str, kind: Option<&str>) -> u64 {
    let side = format!(r#"side="{side}""#);
    let kind = kind.map(|kind| format!(r#"kind="{kind}""#));
    let mut labels = vec![r#"binding="0""#, side.as_str()];
    labels.extend(kind.as_deref());
    counted_in(page, "smg_policy_shadow_decisions_total{", &labels)
}

/// Holds what `page` tells of each side's shadow of a pair: one decision
/// for each pair the controller decided, `least` at the least and `asked`
/// at the most, and none that picked another worker or made another
/// outcome.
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

/// A controller that holds `spec`, bound and not served yet, with the
/// addresses of its gateway scope and of its admin listener, and the file
/// its spec stands in: a case keeps the file for the controller's time.
async fn controller_limiting(
    spec: &PolicySpec,
) -> (Controller, [SocketAddr; 2], tempfile::NamedTempFile) {
    // The file's reader takes JSON as it takes YAML.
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

/// A gateway that follows the worker at `url` under the controller at
/// `address`, once its own engine runs the spec that controller pushed,
/// with its regular HTTP router. The pushed spec runs under the number
/// behind the one this gateway's own flags mean, where the gateway's check
/// took it.
async fn gateway_under_the_limit(address: SocketAddr, url: &str) -> (Arc<AppContext>, Router) {
    let flags = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let alone = AppContext::from_config(flags, 60, None, None)
        .await
        .expect("a gateway of its own flags starts");
    let own_number = in_force(&alone).0;
    let app = gateway_following(address, url).await;
    until("the controller's spec in force", || {
        in_force(&app).0 == own_number + 1
    })
    .await;
    let router = Router::new(&app).await.expect("the HTTP router");
    (app, router)
}

/// A limit its controller counts refuses a single request of the regular
/// HTTP router. The controller's spec takes three requests a minute by
/// admission, in `enforce`, and the controller charges every ask of the
/// gateway. So its answers place three requests at the most, and an ask
/// behind its budget is refused: the request is answered the limit's 429
/// under the limit's own code, with the seconds until the limit has room as
/// its `Retry-After`, and it is sent to nobody. The refusal the case reads
/// is the controller's ([`generated_until_refused`]).
#[tokio::test]
async fn a_request_over_a_limit_its_controller_counts_is_answered_429_with_the_hint() {
    const BUDGET: u32 = 3;
    let spec = limited_to("requests_per_minute", BUDGET);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// The refusal of a limit its controller counts says the amount that had
/// no room. The controller's engine names that amount in the shed that
/// answers the ask, the wire carries it (`Shed.amount`), and the gateway
/// writes it in its 429 by the word a limit's series labels the amount by,
/// as it does where its own engine refuses. The controller's spec takes
/// one request a minute by admission, in `enforce`, and the refusal the
/// case reads is the controller's ([`generated_until_refused`]).
#[tokio::test]
async fn a_refusal_of_a_limit_its_controller_counts_says_the_amount_with_no_room() {
    let spec = limited_to("requests_per_minute", 1);
    let (controller, [address, _], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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

/// A limit by tenant its controller counts refuses the tenant over it, and
/// that tenant alone. The controller's spec takes three requests a minute
/// for each tenant, in `enforce`, and under such a spec the gateway states
/// each request's tenant in its ask. So the controller counts one tenant's
/// requests together: an ask behind that tenant's budget is answered the
/// limit's 429 ([`generated_until_refused`]). The controller's admin page
/// then counts that budget as passed and no ask more, and the refused
/// request is sent to nobody. Another tenant's request is answered behind
/// it: its budget is its own.
///
/// A request whose route hands no caller states no tenant. It passes the
/// limit uncounted, and the controller's admin page counts it under
/// `no-tenant` ([`limit_counted`]). A gateway that stated no tenant would
/// have every request pass so, and its controller would refuse nobody.
#[tokio::test]
async fn a_limit_by_tenant_its_controller_counts_refuses_the_tenant_over_it_alone() {
    const BUDGET: u32 = 3;
    let spec = limited_by("tenant", "requests_per_minute", BUDGET);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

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
        assert_eq!(limit_counted(admin, "no-tenant").await, 0, "a tenant each");
        assert_eq!(generate_as(&router, None).await, StatusCode::OK);
        let local = placed_without_controller(&app, &[]);
        assert_eq!(answered + 2, counted_for_the_controller(&series) + local);
        let uncounted = tokio::time::timeout(WITHIN, async {
            loop {
                let uncounted = limit_counted(admin, "no-tenant").await;
                if uncounted != 0 {
                    break uncounted;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let uncounted = uncounted.await;
        let uncounted = uncounted.expect("the controller counts a request of no tenant");
        assert_eq!(uncounted, 1, "one request stated no tenant");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
