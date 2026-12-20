//! The dial of `grpcs://` workers is the process's, set once: every case here shares one set of
//! rules, with engines and serial numbers of its own. A change of the lists is written and read
//! under one lock, and the read is the case's own call.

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

const ENGINE_NAMES: &str = "spiffe://example/engine/{model}";

const PROBE: Duration = Duration::from_secs(1);
const PROMOTION_BOUND: Duration = Duration::from_secs(20);
const WATCHED: Duration = Duration::from_secs(3);

#[derive(Default)]
struct Lists {
    allowed: BTreeSet<String>,
    denied: BTreeSet<String>,
}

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

struct Engine {
    port: u16,
    issued: Issued,
    handshake_wait: Arc<AtomicU64>,
    trust: PeerTrust,
    files: PlainFiles,
}

impl Engine {
    async fn start(named_for: &str) -> Self {
        Self::start_answering(named_for, 3).await
    }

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

    fn refuse_the_gateway(&self, refuses: bool) {
        let denied: &[&str] = if refuses {
            &[&rules().gateway.serial]
        } else {
            &[]
        };
        self.files.put("deny.txt", &lines(denied));
        self.trust.reload();
    }

    fn take_handshakes_after(&self, wait: Duration) {
        let wait = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
        self.handshake_wait.store(wait, Ordering::Release);
    }

    fn worker(&self) -> Arc<dyn Worker> {
        self.worker_with_health_checks(true)
    }

    fn worker_with_health_checks(&self, checked: bool) -> Arc<dyn Worker> {
        Arc::new(self.builder(checked).build())
    }

    fn hosted_worker(&self, checked: bool) -> Arc<dyn Worker> {
        Arc::new(
            self.builder(checked)
                .engine_connector(Arc::new(Hosts))
                .build(),
        )
    }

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

fn healthy_front() -> ScriptedAnswers {
    ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    }))
}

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_refused_at_its_first_request_leaves_routing() {
    for checked in [true, false] {
        let engine = Engine::start(MODEL).await;
        rules().deny(&engine);
        let worker = engine.fronted_worker(checked);
        let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
        promoted(&worker).await;
        assert_eq!(worker.peer_refusal(), None, "checked: {checked}");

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_behind_a_hosts_connection_is_chosen_again_after_a_slow_handshake() {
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_whose_certificate_ran_out_of_date_stays_in_service() {
    const OUT_OF_DATE: Duration = Duration::from_secs(2 * 60 * 60);

    let engine = Engine::start(MODEL).await;
    let worker = engine.worker();
    let (router, _registry, _probes) = router_over(&[Arc::clone(&worker)]).await;
    promoted(&worker).await;
    assert_eq!(status_of(router.as_ref()).await, 200);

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
