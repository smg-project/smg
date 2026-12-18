//! Routing under the rules of `grpcs://` workers. A worker whose
//! certificate the gateway comes to refuse is never chosen, not by a policy
//! and not by the fallback for a pool whose every worker is vetoed; it is
//! chosen again once a health probe's handshake passes; an engine whose
//! certificate names another model never serves; and a model left with no
//! worker for this reason answers 503 `no_trusted_workers`.
//!
//! The dial of `grpcs://` workers is the process's, set once: every case
//! here shares one set of rules (one authority, the gateway's files), and
//! each has engines of its own under it, with serial numbers of their own.
//! A change of the lists is written and read under one lock, so two cases
//! never write the files across each other, and the read is the case's own
//! call: no case waits for a file watch.
//!
//! Each engine is the mock engine on a loopback port, behind a listener
//! that takes the gateway's connections by the peer rules and relays their
//! bytes: HTTP/2 reads the same under TLS and without it.

use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock, PoisonError,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{body::to_bytes, response::Response};
use openai_protocol::{
    completion::CompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg::{
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::backend_client::{fronting, BackendConnector, BasicWorkerBuilder, Fronted},
        RouterFactory, RouterTrait,
    },
    tenant::TenantKey,
    worker_peer_tls,
};
use smg_grpc_client::{set_tls_dial, TLS_ALPN};
use smg_peer_tls::{
    testing::{check_dates_ahead, lines, Authority, Issued, PlainFiles, H2, ROUTER},
    Acceptor, Names, PeerTrust,
};
use smg_worker::{
    connection::engine::{EngineConnection, EngineConnector, HealthAnswer, ZmqLink},
    health::manager::{WorkerManager, WorkerManagerConfig},
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    test_support::ScriptedAnswers,
};
use tokio::net::{TcpListener, TcpStream};

use crate::common::{
    self,
    grpc_harness::{serve_canned_worker, Canned},
    metrics_capture,
};

const MODEL: &str = "peer-rule-model";

/// The names the gateway takes of its workers: an engine, and the model it
/// is an engine of.
const ENGINE_NAMES: &str = "spiffe://example/engine/{model}";

/// A probe's cadence and bound: a promotion is one passing probe away.
const PROBE: Duration = Duration::from_secs(1);
/// How long a promotion may take: a few probes, on a loaded machine.
const PROMOTION_BOUND: Duration = Duration::from_secs(20);
/// How long a worker that must stay out is watched: three probes.
const WATCHED: Duration = Duration::from_secs(3);

/// The serial numbers the gateway's two lists hold.
#[derive(Default)]
struct Lists {
    allowed: BTreeSet<String>,
    denied: BTreeSet<String>,
}

/// The rules of `grpcs://` workers this process dials by.
struct Rules {
    authority: Authority,
    gateway: Issued,
    files: PlainFiles,
    trust: PeerTrust,
    lists: Mutex<Lists>,
}

#[expect(
    clippy::expect_used,
    reason = "test fixture: rules that do not build fail every case"
)]
fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| {
        let authority = Authority::new();
        let gateway = authority.issue(ROUTER);
        let files = PlainFiles::new(&authority, &gateway, &[]);
        let trust = files.trust();
        let dial = trust
            .connector(
                Names::one_of([ENGINE_NAMES]).expect("a name rule"),
                TLS_ALPN,
            )
            .expect("a dial");
        set_tls_dial(dial).expect("the one TLS dial of this process");
        Rules {
            authority,
            gateway,
            files,
            trust,
            lists: Mutex::default(),
        }
    })
}

impl Rules {
    /// Changes the lists, writes both files and reads them: the change is
    /// in force, and every worker it refuses is out of service, when this
    /// returns.
    fn change(&self, change: impl FnOnce(&mut Lists)) {
        let mut lists = self.lists.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut lists);
        let file = |serials: &BTreeSet<String>| {
            lines(&serials.iter().map(String::as_str).collect::<Vec<_>>())
        };
        self.files.put("allow.txt", &file(&lists.allowed));
        self.files.put("deny.txt", &file(&lists.denied));
        self.trust.reload();
    }

    fn deny(&self, engine: &Engine) {
        self.change(|lists| {
            lists.denied.insert(engine.issued.serial.clone());
        });
    }

    fn deny_no_more(&self, engine: &Engine) {
        self.change(|lists| {
            lists.denied.remove(&engine.issued.serial);
        });
    }
}

/// A mock engine of [`MODEL`] behind a TLS listener of its own.
struct Engine {
    port: u16,
    issued: Issued,
    /// How long the engine waits before it takes a connection's handshake,
    /// in milliseconds ([`Self::take_handshakes_after`]).
    handshake_wait: Arc<AtomicU64>,
    /// The engine's own rules, and the files they are read from, for as
    /// long as it serves.
    trust: PeerTrust,
    files: PlainFiles,
}

impl Engine {
    /// An engine whose certificate names the model `named_for`, on the
    /// gateway's allow list.
    async fn start(named_for: &str) -> Self {
        Self::start_answering(named_for, 3).await
    }

    /// [`Self::start`] for an engine that answers every request with
    /// `output_tokens` tokens: the answer's usage says which engine served.
    #[expect(
        clippy::expect_used,
        clippy::disallowed_methods,
        reason = "test fixture: the listener's task serves for the test process's lifetime"
    )]
    async fn start_answering(named_for: &str, output_tokens: u32) -> Self {
        let rules = rules();
        let issued = rules
            .authority
            .issue(&format!("spiffe://example/engine/{named_for}"));
        let files = PlainFiles::new(
            &rules.authority,
            &issued,
            &[&rules.gateway.serial, &issued.serial],
        );
        let trust = files.trust();
        let acceptor = trust
            .acceptor(Names::one_of([ROUTER]).expect("a name rule"), H2)
            .expect("an acceptor");
        let engine = serve_canned_worker(Canned {
            model: MODEL,
            gen_delay: Duration::ZERO,
            output_tokens,
        })
        .await;
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let port = listener.local_addr().expect("the port").port();
        let handshake_wait = Arc::new(AtomicU64::new(0));
        tokio::spawn(relay(
            listener,
            acceptor,
            engine,
            Arc::clone(&handshake_wait),
        ));
        rules.change(|lists| {
            lists.allowed.insert(issued.serial.clone());
        });
        Self {
            port,
            issued,
            handshake_wait,
            trust,
            files,
        }
    }

    /// From here on the engine's own rules refuse the gateway's
    /// certificate, or admit it again. The gateway's handshake passes all
    /// the same: in TLS 1.3 it is over before the engine has read the
    /// gateway's certificate. An engine that refuses the gateway ends the
    /// connection there, and serves it no call.
    fn refuse_the_gateway(&self, refuses: bool) {
        let denied: &[&str] = if refuses {
            &[&rules().gateway.serial]
        } else {
            &[]
        };
        self.files.put("deny.txt", &lines(denied));
        self.trust.reload();
    }

    /// From here on the engine takes each connection's handshake `wait`
    /// after the connection: a dial of it lasts that long at least.
    fn take_handshakes_after(&self, wait: Duration) {
        let wait = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
        self.handshake_wait.store(wait, Ordering::Release);
    }

    /// The gateway's record of the engine as a worker of [`MODEL`]: one
    /// probe that passes promotes it, one that fails demotes it.
    fn worker(&self) -> Arc<dyn Worker> {
        self.worker_with_health_checks(true)
    }

    /// [`Self::worker`], with its health checks on or off. A worker with
    /// them off is ready from the start and is never probed.
    fn worker_with_health_checks(&self, checked: bool) -> Arc<dyn Worker> {
        Arc::new(self.builder(checked).build())
    }

    /// [`Self::worker_with_health_checks`] for a worker whose connection an
    /// embedding host makes ([`Hosts`]).
    fn hosted_worker(&self, checked: bool) -> Arc<dyn Worker> {
        Arc::new(
            self.builder(checked)
                .engine_connector(Arc::new(Hosts))
                .build(),
        )
    }

    /// [`Self::hosted_worker`] for a host that hands over its own
    /// connection alone ([`HostsFront`]), under the gateway's wrap of a
    /// host's connector: the gateway makes the client the requests go
    /// through, under the first of them.
    fn fronted_worker(&self, checked: bool) -> Arc<dyn Worker> {
        Arc::new(
            self.builder(checked)
                .engine_connector(fronting(Arc::new(HostsFront)))
                .build(),
        )
    }

    fn builder(&self, checked: bool) -> BasicWorkerBuilder {
        BasicWorkerBuilder::new(format!("grpcs://127.0.0.1:{}", self.port))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                timeout_secs: PROBE.as_secs(),
                check_interval_secs: PROBE.as_secs(),
                success_threshold: 1,
                failure_threshold: 1,
                disable_health_check: !checked,
                drain_settle_secs: 0,
            })
    }
}

/// An embedding host's connector. The host answers the worker runtime on a
/// connection of its own, which reads healthy whatever the rules say, and
/// hands over the gateway's client it holds as the back the requests go
/// through. The back alone is under the rules of `grpcs://` workers.
#[derive(Debug)]
struct Hosts;

#[async_trait]
impl EngineConnector for Hosts {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        let back = BackendConnector.connect_grpc(base_url, runtime).await?;
        Fronted::over(Arc::new(healthy_front()), back)
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        BackendConnector.connect_zmq(link).await
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        BackendConnector.dial_grpc(base_url, timeout).await
    }
}

/// A host's own connection: it answers healthy whatever the rules say.
fn healthy_front() -> ScriptedAnswers {
    ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    }))
}

/// An embedding host's connector that hands over its own connection and no
/// more. It dials no engine: the gateway makes its own client behind the
/// connection, under the first request, and that client alone is under the
/// rules of `grpcs://` workers.
#[derive(Debug)]
struct HostsFront;

#[async_trait]
impl EngineConnector for HostsFront {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(healthy_front()))
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        BackendConnector.connect_zmq(link).await
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        BackendConnector.dial_grpc(base_url, timeout).await
    }
}

/// Takes each connection to `listener` by the peer rules of `acceptor` and
/// relays its bytes to the plain engine on `engine`, until either side
/// ends or the engine's own rules come to refuse the peer. A connection's
/// handshake is taken `handshake_wait` milliseconds after the connection.
#[expect(
    clippy::disallowed_methods,
    reason = "test fixture: one task per connection, ended with the connection"
)]
async fn relay(
    listener: TcpListener,
    acceptor: Acceptor,
    engine: u16,
    handshake_wait: Arc<AtomicU64>,
) {
    while let Ok((tcp, _)) = listener.accept().await {
        let acceptor = acceptor.clone();
        let wait = Duration::from_millis(handshake_wait.load(Ordering::Acquire));
        tokio::spawn(async move {
            tokio::time::sleep(wait).await;
            let Ok((mut tls, live)) = acceptor.accept(tcp).await else {
                return;
            };
            let Ok(mut plain) = TcpStream::connect(("127.0.0.1", engine)).await else {
                return;
            };
            tokio::select! {
                _ = tokio::io::copy_bidirectional(&mut tls, &mut plain) => {}
                _ = live.refused() => {}
            }
        });
    }
}

/// A gRPC router over `workers` under round robin and no retry, the health
/// probes running, the workers following the rules. The manager is the
/// probes: the case holds it.
#[expect(
    clippy::expect_used,
    reason = "test fixture: a router that does not build fails the case"
)]
async fn router_over(
    workers: &[Arc<dyn Worker>],
) -> (Box<dyn RouterTrait>, Arc<WorkerRegistry>, WorkerManager) {
    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .round_robin_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .disable_retries()
        // No threshold: a load limit written from one would judge a worker
        // in place of the overload flag a case sets.
        .worker_overload_waiting_requests(None)
        .worker_overload_token_usage(None)
        .build_unchecked();
    config.health_check.disable_health_check = false;
    let app_context = common::create_test_context_with_mock_tokenizer(config, MODEL).await;
    let registry = Arc::clone(&app_context.worker_registry);
    worker_peer_tls::follow(&rules().trust, &registry);
    for worker in workers {
        registry
            .register(Arc::clone(worker))
            .expect("register the worker");
    }
    let manager = WorkerManager::start(
        Arc::clone(&registry),
        WorkerManagerConfig {
            default_check_interval_secs: PROBE.as_secs(),
            remove_unhealthy: smg::config::UnhealthyRemovalScope::Disabled,
        },
        None,
    );
    let router = RouterFactory::create_router(&app_context)
        .await
        .expect("a gRPC router");
    (router, registry, manager)
}

async fn promoted(worker: &Arc<dyn Worker>) {
    common::wait_until("the worker's promotion", PROMOTION_BOUND, || {
        worker.status() == WorkerStatus::Ready
    })
    .await;
}

#[expect(
    clippy::expect_used,
    reason = "test helper: a malformed fixture request fails the case"
)]
async fn request(router: &dyn RouterTrait) -> Response {
    let request: CompletionRequest = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "prompt": "Hello world",
        "max_tokens": 4,
        "stream": false,
    }))
    .expect("a completion request");
    let tenant = TenantRequestMeta::new(TenantKey::new("peer-rule-tenant"));
    router.route_completion(None, &tenant, request, MODEL).await
}

async fn status_of(router: &dyn RouterTrait) -> u16 {
    request(router).await.status().as_u16()
}

/// The completion tokens of a request `router` answers 200: the count the
/// engine that served it answers every request with.
#[expect(
    clippy::expect_used,
    reason = "test helper: an answer that does not read fails the case"
)]
async fn served_by(router: &dyn RouterTrait) -> u64 {
    let response = request(router).await;
    assert_eq!(response.status().as_u16(), 200);
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("the answer's body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON answer");
    body["usage"]["completion_tokens"]
        .as_u64()
        .expect("the answer's usage")
}

/// The status of `response`, its `Retry-After` and its error code.
#[expect(
    clippy::expect_used,
    reason = "test helper: an answer that does not read fails the case"
)]
async fn refusal_of(response: Response) -> (u16, Option<String>, String) {
    let status = response.status().as_u16();
    let retry_after = response
        .headers()
        .get("retry-after")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let body = to_bytes(response.into_body(), 64 * 1024)
        .await
        .expect("the answer's body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON answer");
    let code = body["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    (status, retry_after, code)
}

/// Two engines serve a model. The gateway's deny list takes one: from the
/// read of the list on, every request is served by the other, and none is
/// lost to the one refused. With the other over its overload threshold,
/// the fallback for a pool whose every worker is vetoed steers to it, and
/// never to the one refused. Each of those requests is counted as one
/// fallback: none of them went by a selection that found the worker free.
#[test]
fn a_worker_that_no_longer_passes_is_never_chosen() {
    const REFUSED: u64 = 2;
    const KEPT: u64 = 3;
    const BY_THE_FALLBACK: usize = 10;
    let rendered = metrics_capture::render_after(|| async {
        let (refused, kept) = (
            Engine::start_answering(MODEL, 2).await,
            Engine::start_answering(MODEL, 3).await,
        );
        let (refused_worker, kept_worker) = (refused.worker(), kept.worker());
        let (router, registry, _probes) =
            router_over(&[Arc::clone(&refused_worker), Arc::clone(&kept_worker)]).await;
        promoted(&refused_worker).await;
        promoted(&kept_worker).await;
        let mut served = BTreeSet::new();
        for _ in 0..4 {
            served.insert(served_by(router.as_ref()).await);
        }
        assert_eq!(
            served,
            BTreeSet::from([REFUSED, KEPT]),
            "round robin serves by both while both pass"
        );

        rules().deny(&refused);
        assert_eq!(
            refused_worker.status(),
            WorkerStatus::NotReady,
            "the read of the list takes the worker out before it returns"
        );
        assert_eq!(refused_worker.peer_refusal(), Some("denied"));
        assert_eq!(kept_worker.peer_refusal(), None);
        for _ in 0..20 {
            assert_eq!(
                served_by(router.as_ref()).await,
                KEPT,
                "the refused worker served a request"
            );
        }

        // The fallback routes to a worker over its thresholds when every
        // routable worker is. The refused worker is not among them.
        assert!(registry.set_worker_overloaded(&kept_worker, true));
        for _ in 0..BY_THE_FALLBACK {
            assert_eq!(
                served_by(router.as_ref()).await,
                KEPT,
                "the fallback chose the refused worker"
            );
        }
        assert_eq!(
            refused_worker.status(),
            WorkerStatus::NotReady,
            "a probe promoted a worker whose certificate is refused"
        );
    });
    let counted: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_worker_overload_fallback_total{"))
        .collect();
    assert!(
        counted.iter().any(|line| {
            line.contains("stage=\"selection\"") && line.ends_with(&format!(" {BY_THE_FALLBACK}"))
        }),
        "the requests sent while the kept worker was over its thresholds did not all go by \
         the fallback: {counted:?}"
    );
}

/// A worker taken off the deny list is chosen again: its next health probe
/// dials, the handshake passes, and the worker is promoted. Until then its
/// probes fail by the rule, and it stays out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_is_chosen_again_after_a_handshake_that_passes() {
    let engine = Engine::start(MODEL).await;
    let worker = engine.worker();
    let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
    promoted(&worker).await;
    assert_eq!(status_of(router.as_ref()).await, 200);

    rules().deny(&engine);
    let watched = tokio::time::Instant::now();
    while watched.elapsed() < WATCHED {
        assert_ne!(
            worker.status(),
            WorkerStatus::Ready,
            "a probe promoted a worker whose certificate is refused"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(worker.peer_refusal(), Some("denied"));
    assert_eq!(status_of(router.as_ref()).await, 503);

    rules().deny_no_more(&engine);
    promoted(&worker).await;
    assert_eq!(worker.peer_refusal(), None);
    assert_eq!(status_of(router.as_ref()).await, 200);
}

/// A worker whose health checks are off has no probe to bring it back. The
/// rules' follower asks its engine instead: while the deny list holds it,
/// it stays out, and off the list it is chosen again at the first call its
/// engine answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_without_health_checks_is_chosen_again_after_a_handshake_that_passes() {
    let engine = Engine::start(MODEL).await;
    let worker = engine.worker_with_health_checks(false);
    let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
    promoted(&worker).await;
    assert_eq!(status_of(router.as_ref()).await, 200);

    rules().deny(&engine);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    let watched = tokio::time::Instant::now();
    while watched.elapsed() < WATCHED {
        assert_ne!(
            worker.status(),
            WorkerStatus::Ready,
            "a worker whose certificate is refused was put back"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(worker.peer_refusal(), Some("denied"));
    assert_eq!(status_of(router.as_ref()).await, 503);

    rules().deny_no_more(&engine);
    promoted(&worker).await;
    assert_eq!(worker.peer_refusal(), None);
    assert_eq!(status_of(router.as_ref()).await, 200);
}

/// A worker behind an embedding host's connection has two channels: the
/// host's own, which answers the health calls, and the gateway's client
/// behind it, which the requests go through. The deny list takes the
/// engine, and the gateway's client is refused: the worker is out for as
/// long, though the host's connection reads healthy all the while. Off the
/// list, the worker's health call dials the gateway's client again, the
/// handshake passes, the engine answers the call, and the worker is chosen
/// again. So it is with the worker's health checks on, by its probes, and
/// off, by the rules' follower.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_is_chosen_again_once_its_back_passes() {
    for checked in [true, false] {
        let engine = Engine::start(MODEL).await;
        let worker = engine.hosted_worker(checked);
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        assert_eq!(status_of(router.as_ref()).await, 200, "checked: {checked}");

        rules().deny(&engine);
        assert_eq!(
            worker.status(),
            WorkerStatus::NotReady,
            "checked: {checked}"
        );
        let watched = tokio::time::Instant::now();
        while watched.elapsed() < WATCHED {
            assert_ne!(
                worker.status(),
                WorkerStatus::Ready,
                "checked: {checked}: a worker whose back is refused was put back"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(worker.peer_refusal(), Some("denied"), "checked: {checked}");
        assert_eq!(status_of(router.as_ref()).await, 503, "checked: {checked}");

        rules().deny_no_more(&engine);
        promoted(&worker).await;
        assert_eq!(worker.peer_refusal(), None, "checked: {checked}");
        assert_eq!(status_of(router.as_ref()).await, 200, "checked: {checked}");
    }
}

/// A host's connector may hand over its own connection and no more. The
/// gateway then makes its own client for the engine under the first
/// request. Here the gateway holds the engine on its deny list from the
/// start, as after a restart. The host's connection reads healthy, so the
/// worker is ready, and the first request finds the refusal as the client
/// is made. From there the worker is out of service and no request is
/// placed on it, though no client stands and the host's connection reads
/// healthy all the while. Off the list, the worker's health call makes the
/// client, and the worker is chosen again. So it is with the worker's
/// health checks on, by its probes, and off, by the rules' follower.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_refused_at_its_first_request_leaves_routing() {
    for checked in [true, false] {
        let engine = Engine::start(MODEL).await;
        rules().deny(&engine);
        let worker = engine.fronted_worker(checked);
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        assert_eq!(worker.peer_refusal(), None, "checked: {checked}");

        // The first request makes the gateway's client, and is refused.
        assert_ne!(status_of(router.as_ref()).await, 200, "checked: {checked}");
        common::wait_until("the refused worker's way out", PROMOTION_BOUND, || {
            worker.status() == WorkerStatus::NotReady
        })
        .await;
        assert_eq!(worker.peer_refusal(), Some("denied"), "checked: {checked}");
        let watched = tokio::time::Instant::now();
        while watched.elapsed() < WATCHED {
            assert_ne!(
                worker.status(),
                WorkerStatus::Ready,
                "checked: {checked}: a worker whose engine is refused was put back"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(status_of(router.as_ref()).await, 503, "checked: {checked}");

        rules().deny_no_more(&engine);
        promoted(&worker).await;
        assert_eq!(worker.peer_refusal(), None, "checked: {checked}");
        assert_eq!(status_of(router.as_ref()).await, 200, "checked: {checked}");
    }
}

/// A worker behind a host's connection comes off the gateway's deny list
/// while its engine's own rules refuse the gateway. The handshake of the
/// gateway's client passes this side's rules, and the engine ends that
/// connection under the call. The host's connection reads healthy all the
/// while. The worker stays out: its requests go through the gateway's
/// client, and the engine serves that client no call. Once the engine
/// admits the gateway, the client's next call is answered, and the worker
/// is chosen again. So it is for the client a host hands over, with the
/// worker's health checks off, by the rules' follower, and for the one the
/// gateway makes, with them on, by the worker's probes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_stays_out_until_its_engine_answers_the_back() {
    for handed in [true, false] {
        let engine = Engine::start(MODEL).await;
        let worker = if handed {
            engine.hosted_worker(false)
        } else {
            rules().deny(&engine);
            engine.fronted_worker(true)
        };
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        if handed {
            assert_eq!(status_of(router.as_ref()).await, 200);
            rules().deny(&engine);
        } else {
            assert_ne!(status_of(router.as_ref()).await, 200);
        }
        common::wait_until("the refused worker's way out", PROMOTION_BOUND, || {
            worker.status() == WorkerStatus::NotReady
        })
        .await;
        assert_eq!(worker.peer_refusal(), Some("denied"), "handed: {handed}");

        // The engine's rules refuse the gateway, and this side's pass the
        // engine again.
        engine.refuse_the_gateway(true);
        rules().deny_no_more(&engine);
        let watched = tokio::time::Instant::now();
        while watched.elapsed() < WATCHED {
            assert_ne!(
                worker.status(),
                WorkerStatus::Ready,
                "handed: {handed}: a worker whose engine serves the gateway's client no call \
                 was put back"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            worker.peer_refusal(),
            None,
            "handed: {handed}: this side's handshake passed"
        );
        assert_eq!(status_of(router.as_ref()).await, 503, "handed: {handed}");

        engine.refuse_the_gateway(false);
        promoted(&worker).await;
        assert_eq!(status_of(router.as_ref()).await, 200, "handed: {handed}");
    }
}

/// A handshake with the engine takes longer than a health call of the
/// worker may, and longer than the bound of the dial under it: an engine
/// whose first address does not answer is one. The dial of a refused
/// engine behind a host's connection runs on past the call that started
/// it, so it passes, and the worker is chosen again. A dial that ended
/// with its call would be cut at each probe and never pass. So it is for
/// the client a host hands over, which stands refused, and for the one the
/// gateway makes, which was refused as it was made.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_is_chosen_again_after_a_slow_handshake() {
    /// Longer than a probe's bound, and than the bound of the back's ask
    /// (2 s).
    const HANDSHAKE: Duration = Duration::from_millis(2500);
    assert!(HANDSHAKE > PROBE);

    for handed in [true, false] {
        let engine = Engine::start(MODEL).await;
        let worker = if handed {
            engine.hosted_worker(true)
        } else {
            rules().deny(&engine);
            engine.fronted_worker(true)
        };
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        if handed {
            assert_eq!(status_of(router.as_ref()).await, 200);
            rules().deny(&engine);
        } else {
            assert_ne!(status_of(router.as_ref()).await, 200);
        }
        common::wait_until("the refused worker's way out", PROMOTION_BOUND, || {
            worker.status() == WorkerStatus::NotReady
        })
        .await;
        assert_eq!(worker.peer_refusal(), Some("denied"), "handed: {handed}");

        engine.take_handshakes_after(HANDSHAKE);
        rules().deny_no_more(&engine);
        promoted(&worker).await;
        assert_eq!(worker.peer_refusal(), None, "handed: {handed}");
        assert_eq!(status_of(router.as_ref()).await, 200, "handed: {handed}");
    }
}

/// An engine's certificate runs out of date with the gateway connected to
/// it, and the engine holds a certificate in date by then, as one that
/// renews in time does. The worker is refused at no point: it stays in
/// service, and the next request dials and is served.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_whose_certificate_ran_out_of_date_stays_in_service() {
    // The certificates of the engines are good for an hour.
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let engine = Engine::start(MODEL).await;
    let worker = engine.worker();
    let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
    promoted(&worker).await;
    assert_eq!(status_of(router.as_ref()).await, 200);

    // The check of the dates finds the connection's certificate out of
    // date. A dial of now finds the engine's certificate in date.
    check_dates_ahead(&rules().trust, OUT_OF_DATE);
    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "the check of the dates took the worker out"
    );
    assert_eq!(worker.peer_refusal(), None);
    let watched = tokio::time::Instant::now();
    while watched.elapsed() < WATCHED {
        assert_eq!(status_of(router.as_ref()).await, 200);
        assert_eq!(worker.status(), WorkerStatus::Ready);
        assert_eq!(worker.peer_refusal(), None);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// An engine whose certificate passes every rule but names another model
/// never serves the worker's model: each dial of the worker is refused for
/// the name, so no probe passes and the worker is never ready.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_named_for_another_model_is_refused() {
    let engine = Engine::start("another-model").await;
    let worker = engine.worker();
    let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;

    let watched = tokio::time::Instant::now();
    while watched.elapsed() < WATCHED {
        assert_ne!(worker.status(), WorkerStatus::Ready);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(worker.peer_refusal(), Some("wrong_name"));
    let (status, _, code) = refusal_of(request(router.as_ref()).await).await;
    assert_eq!((status, code.as_str()), (503, "no_trusted_workers"));
}

/// The one engine of a model goes on the deny list: the next request is
/// answered 503 `no_trusted_workers`, paced by a `Retry-After`, and the
/// router's error counter counts it under that reason.
#[test]
fn revoking_the_last_engine_gives_503_no_trusted_workers() {
    let rendered = metrics_capture::render_after(|| async {
        let engine = Engine::start(MODEL).await;
        let worker = engine.worker();
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        assert_eq!(status_of(router.as_ref()).await, 200);

        rules().deny(&engine);
        let (status, retry_after, code) = refusal_of(request(router.as_ref()).await).await;
        assert_eq!((status, code.as_str()), (503, "no_trusted_workers"));
        assert_eq!(retry_after.as_deref(), Some("1"));
    });
    let counted: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert!(
        counted.iter().any(|line| {
            line.contains("reason=\"no_trusted_workers\"")
                && line.contains("error_type=\"unavailable\"")
                && line.ends_with(" 1")
        }),
        "the refusal is not counted under its reason: {counted:?}"
    );
}
