//! K8s service discovery integration tests against a scripted fake API
//! server: the real watcher/reflector/reconciler, JobQueue, registration
//! workflow, and worker registry run end to end; only the Kubernetes API
//! and the engine servers are test doubles.
#![allow(clippy::unwrap_used, clippy::allow_attributes)]

use std::{
    collections::BTreeMap,
    convert::Infallible,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    body::{Body, Bytes},
    extract::{RawQuery, State},
    http::{header, StatusCode},
    response::Response,
    routing::any,
    Router,
};
use common::mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType};
use k8s_openapi::{
    api::core::v1::{Pod, PodCondition, PodStatus},
    apimachinery::pkg::apis::meta::v1::{ObjectMeta, Time},
};
use smg::{
    app_context::AppContext,
    mesh::discovery::{start_mesh_discovery_on, MeshDiscoveryConfig},
    routers::grpc::backend_client::BasicWorkerBuilder,
};
use smg_service_discovery::{
    start_service_discovery_on, DiscoveryHost, ServiceDiscoveryConfig, DISCOVERY_ID_LABEL,
    DISCOVERY_PROVIDER_LABEL, POD_UID_LABEL,
};
use smg_worker::test_support::RefusedAddress;
use tokio::{
    sync::{broadcast, mpsc},
    task::JoinHandle,
};

use super::{start_mock_engine, test_context_with_drain};
use crate::common;

// ========== Fake Kubernetes API server ==========

#[derive(Clone)]
struct FakeState {
    pods: Arc<Mutex<BTreeMap<String, Pod>>>,
    resource_version: Arc<AtomicU64>,
    watch_tx: Arc<Mutex<broadcast::Sender<String>>>,
    /// Whether the next LIST is refused.
    refuse_next_list: Arc<AtomicBool>,
    /// LIST calls answered, a refused one too.
    lists: Arc<AtomicU64>,
}

/// Minimal pods endpoint: LIST returns the current pod set, or refuses as
/// scripted; WATCH streams scripted line-delimited events; a 410 ERROR event
/// forces a re-LIST.
struct FakeK8s {
    state: FakeState,
    base_url: String,
}

impl FakeK8s {
    #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
    async fn start() -> Self {
        let state = FakeState {
            pods: Arc::new(Mutex::new(BTreeMap::new())),
            resource_version: Arc::new(AtomicU64::new(1)),
            watch_tx: Arc::new(Mutex::new(broadcast::channel(64).0)),
            refuse_next_list: Arc::default(),
            lists: Arc::default(),
        };
        let app = Router::new()
            .route("/api/v1/pods", any(pods_handler))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            state,
            base_url: format!("http://{addr}"),
        }
    }

    /// The client configuration that names this API server, as a served
    /// gateway infers the one of its cluster.
    fn config(&self) -> kube::Config {
        kube::Config::new(self.base_url.parse().unwrap())
    }

    /// Worker discovery on this API server, started as a served gateway
    /// starts it on the configuration it infers.
    fn start_workers(
        &self,
        config: ServiceDiscoveryConfig,
        host: Arc<dyn DiscoveryHost>,
    ) -> JoinHandle<()> {
        start_service_discovery_on(self.config(), config, host).unwrap()
    }

    /// Refuse the next LIST with 503 and a `Retry-After` of an hour.
    fn refuse_the_next_list(&self) {
        self.state.refuse_next_list.store(true, Ordering::SeqCst);
    }

    /// The LIST calls answered so far, and whether a refusal is still owed.
    fn lists_and_refusal_owed(&self) -> (u64, bool) {
        (
            self.state.lists.load(Ordering::SeqCst),
            self.state.refuse_next_list.load(Ordering::SeqCst),
        )
    }

    fn apply_pod(&self, pod: Pod) {
        let mut pod = pod;
        pod.metadata.resource_version = Some(self.next_rv());
        let name = pod.metadata.name.clone().unwrap();
        let replaced = self
            .state
            .pods
            .lock()
            .unwrap()
            .insert(name, pod.clone())
            .is_some();
        self.send_event(if replaced { "MODIFIED" } else { "ADDED" }, &pod);
    }

    fn delete_pod(&self, name: &str) {
        let removed = self.state.pods.lock().unwrap().remove(name);
        if let Some(mut pod) = removed {
            pod.metadata.resource_version = Some(self.next_rv());
            self.send_event("DELETED", &pod);
        }
    }

    fn next_rv(&self) -> String {
        (self.state.resource_version.fetch_add(1, Ordering::SeqCst) + 1).to_string()
    }

    /// Remove a pod without emitting a watch event (only visible via re-LIST).
    fn silently_remove_pod(&self, name: &str) {
        self.state.pods.lock().unwrap().remove(name);
        self.state.resource_version.fetch_add(1, Ordering::SeqCst);
    }

    /// Sever every open watch stream without a 410: the watcher re-WATCHes
    /// (no re-LIST). Returns once a new watch has subscribed.
    async fn sever_watch_and_await_reconnect(&self) {
        *self.state.watch_tx.lock().unwrap() = broadcast::channel(64).0;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if self.state.watch_tx.lock().unwrap().receiver_count() > 0 {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "watcher never reconnected after severed stream"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Returns once a watch has subscribed. An event sent ahead of that
    /// reaches no stream: a watcher opens its watch behind its first list.
    async fn await_a_watch(&self) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while self.state.watch_tx.lock().unwrap().receiver_count() == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the watcher opened no watch behind its list"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Expire every open watch: send a 410 Gone ERROR event (the "too old
    /// resource version" desync) and end the streams, forcing a re-LIST.
    fn expire_watch(&self) {
        let status = serde_json::json!({
            "type": "ERROR",
            "object": {
                "kind": "Status",
                "apiVersion": "v1",
                "metadata": {},
                "status": "Failure",
                "message": "too old resource version",
                "reason": "Expired",
                "code": 410,
            },
        });
        let _ = self
            .state
            .watch_tx
            .lock()
            .unwrap()
            .send(format!("{status}\n"));
        *self.state.watch_tx.lock().unwrap() = broadcast::channel(64).0;
    }

    fn send_event(&self, event_type: &str, pod: &Pod) {
        let line = format!(
            "{}\n",
            serde_json::json!({ "type": event_type, "object": pod })
        );
        let _ = self.state.watch_tx.lock().unwrap().send(line);
    }
}

async fn pods_handler(State(state): State<FakeState>, RawQuery(query): RawQuery) -> Response {
    let query = query.unwrap_or_default();
    if query.contains("watch=true") {
        let rx = state.watch_tx.lock().unwrap().subscribe();
        let stream = futures::stream::unfold(rx, |mut rx| async move {
            loop {
                match rx.recv().await {
                    Ok(line) => return Some((Ok::<Bytes, Infallible>(Bytes::from(line)), rx)),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return None,
                }
            }
        });
        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from_stream(stream))
            .unwrap()
    } else {
        state.lists.fetch_add(1, Ordering::SeqCst);
        if state.refuse_next_list.swap(false, Ordering::SeqCst) {
            let status = serde_json::json!({
                "kind": "Status",
                "apiVersion": "v1",
                "metadata": {},
                "status": "Failure",
                "message": "the server is currently unable to handle the request",
                "reason": "ServiceUnavailable",
                "code": 503,
            });
            return Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .header(header::RETRY_AFTER, "3600")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(status.to_string()))
                .unwrap();
        }
        let items: Vec<Pod> = state.pods.lock().unwrap().values().cloned().collect();
        let list = serde_json::json!({
            "kind": "PodList",
            "apiVersion": "v1",
            "metadata": {
                "resourceVersion": state.resource_version.load(Ordering::SeqCst).to_string()
            },
            "items": items,
        });
        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(list.to_string()))
            .unwrap()
    }
}

// ========== Test fixtures ==========

fn worker_pod(name: &str, uid: &str, ports: &str, ready: bool) -> Pod {
    let labels: BTreeMap<String, String> = [("app".to_string(), "smg-it".to_string())].into();
    let annotations: BTreeMap<String, String> =
        [("smg.ai/worker-ports".to_string(), ports.to_string())].into();
    Pod {
        metadata: ObjectMeta {
            name: Some(name.to_string()),
            uid: Some(uid.to_string()),
            labels: Some(labels),
            annotations: Some(annotations),
            ..Default::default()
        },
        spec: None,
        status: Some(PodStatus {
            pod_ip: Some("127.0.0.1".to_string()),
            phase: Some("Running".to_string()),
            conditions: Some(vec![PodCondition {
                type_: "Ready".to_string(),
                status: if ready { "True" } else { "False" }.to_string(),
                last_probe_time: None,
                last_transition_time: None,
                message: None,
                reason: None,
                observed_generation: None,
            }]),
            ..Default::default()
        }),
    }
}

fn discovery_config() -> ServiceDiscoveryConfig {
    ServiceDiscoveryConfig {
        selector: [("app".to_string(), "smg-it".to_string())].into(),
        check_interval: Duration::from_millis(300),
        ..Default::default()
    }
}

/// The Ready router Pod `r-0`, which names its mesh port 7100.
fn router_pod() -> Pod {
    let mut router = worker_pod("r-0", "uid-r-0", "1", true);
    router.metadata.labels = Some([("role".to_string(), "router".to_string())].into());
    router.metadata.annotations = Some(
        [("sglang.ai/mesh-port".to_string(), "7100".to_string())]
            .into_iter()
            .collect(),
    );
    router
}

/// A second router pod, `r-1`, that is not ready yet.
fn starting_router_pod() -> Pod {
    let mut starting = worker_pod("r-1", "uid-r-1", "1", false);
    starting.metadata.labels = Some([("role".to_string(), "router".to_string())].into());
    starting
}

/// Router discovery by the label of [`router_pod`].
fn router_discovery_config() -> MeshDiscoveryConfig {
    MeshDiscoveryConfig {
        router_selector: [("role".to_string(), "router".to_string())].into(),
        ..Default::default()
    }
}

async fn test_context() -> Arc<AppContext> {
    test_context_with_drain(0).await
}

/// Poll until the registry satisfies `predicate` or fail with its contents.
async fn wait_for(
    app_context: &AppContext,
    what: &str,
    timeout: Duration,
    predicate: impl Fn(&[String]) -> bool,
) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let urls = app_context.worker_registry.get_all_urls();
        if predicate(&urls) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}; registry: {urls:?}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn has_url(urls: &[String], port: u16) -> bool {
    urls.iter()
        .any(|url| url.ends_with(&format!("127.0.0.1:{port}")))
}

// ========== Scenarios ==========

#[tokio::test]
async fn multi_port_pod_registers_and_removes_all_workers() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine_a, port_a) = start_mock_engine().await;
    let (_engine_b, port_b) = start_mock_engine().await;

    fake.apply_pod(worker_pod(
        "multi-0",
        "uid-multi-0",
        &format!("{port_a},{port_b}"),
        true,
    ));

    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );

    wait_for(
        &app_context,
        "both engine workers registered",
        Duration::from_secs(15),
        |urls| has_url(urls, port_a) && has_url(urls, port_b),
    )
    .await;

    // Every discovery-created worker carries the pod ownership labels.
    for worker in app_context.worker_registry.get_all() {
        assert_eq!(
            worker.metadata().spec.labels.get(POD_UID_LABEL),
            Some(&"uid-multi-0".to_string()),
            "worker {} missing pod-uid label",
            worker.url()
        );
    }

    fake.delete_pod("multi-0");
    wait_for(
        &app_context,
        "workers removed after pod deletion",
        Duration::from_secs(15),
        |urls| !has_url(urls, port_a) && !has_url(urls, port_b),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn terminating_pod_drains_before_final_deletion() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;

    fake.apply_pod(worker_pod("term-0", "uid-term-0", &port.to_string(), true));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for(
        &app_context,
        "worker registered",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;

    // Graceful termination: deletion_timestamp set, pod object still live and
    // Ready. The worker must drain now, not when the object finally goes.
    let mut terminating = worker_pod("term-0", "uid-term-0", &port.to_string(), true);
    terminating.metadata.deletion_timestamp = Some(Time(k8s_openapi::jiff::Timestamp::now()));
    fake.apply_pod(terminating);

    wait_for(
        &app_context,
        "worker removed at grace-period start",
        Duration::from_secs(15),
        |urls| !has_url(urls, port),
    )
    .await;
    assert!(
        fake.state.pods.lock().unwrap().contains_key("term-0"),
        "pod object should still exist while its worker is already gone"
    );

    handle.abort();
}

#[tokio::test]
async fn zombie_worker_removed_and_manual_worker_kept() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;

    // A worker registered for a pod that no longer exists (e.g. by a
    // registration workflow that outlived its pod). It carries the Kubernetes
    // provider label, which is what makes it the reconciler's to remove; the
    // Pod UID label is only the compatibility label it also wrote.
    let zombie = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:19")
            .label(DISCOVERY_PROVIDER_LABEL, "kubernetes")
            .label(DISCOVERY_ID_LABEL, "uid-ghost:19")
            .label(POD_UID_LABEL, "uid-ghost")
            .build(),
    );
    // An operator-added worker without the label — never touched.
    let manual = Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:21").build());
    app_context.worker_registry.register(zombie).unwrap();
    app_context.worker_registry.register(manual).unwrap();

    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );

    wait_for(
        &app_context,
        "zombie worker removed",
        Duration::from_secs(15),
        |urls| !has_url(urls, 19),
    )
    .await;

    // Give the reconciler further passes to prove the manual worker survives.
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert!(
        has_url(&app_context.worker_registry.get_all_urls(), 21),
        "manually added worker must never be removed by discovery"
    );

    handle.abort();
}

#[tokio::test]
async fn watch_interruption_relists_and_converges() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;

    fake.apply_pod(worker_pod("re-0", "uid-re-0", &port.to_string(), true));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for(
        &app_context,
        "worker registered",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;

    // Force-delete while the watch stream is down: the deletion is only
    // observable through the re-LIST the watcher performs after the 410.
    fake.silently_remove_pod("re-0");
    fake.expire_watch();

    wait_for(
        &app_context,
        "worker removed after re-list",
        Duration::from_secs(20),
        |urls| !has_url(urls, port),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn drain_window_is_honored_despite_reconcile_passes() {
    use openai_protocol::worker::WorkerStatus;

    let fake = FakeK8s::start().await;
    let app_context = test_context_with_drain(2).await;
    let (_engine, port) = start_mock_engine().await;

    fake.apply_pod(worker_pod(
        "drain-0",
        "uid-drain-0",
        &port.to_string(),
        true,
    ));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for(
        &app_context,
        "worker registered",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;

    // The drain path only settles Ready workers; promote if the registration
    // left it in another state (no health-check loop runs in tests).
    let registry = &app_context.worker_registry;
    let worker = registry
        .get_all()
        .into_iter()
        .find(|worker| worker.url().ends_with(&format!(":{port}")))
        .unwrap();
    if worker.status() != WorkerStatus::Ready {
        let worker_id = registry.get_id_by_url(worker.url()).unwrap();
        registry.transition_status_if_revision(&worker_id, worker.revision(), WorkerStatus::Ready);
    }
    assert_eq!(
        registry.get_by_url(worker.url()).unwrap().status(),
        WorkerStatus::Ready,
        "worker must be Ready to exercise the drain path"
    );

    // Ready=False must enter the same drain workflow as deletion. The 300ms
    // check interval guarantees several reconcile passes during the 2s drain;
    // none may cut it short. Anchor on the observed Draining transition so
    // discovery latency does not pad the measurement.
    fake.apply_pod(worker_pod(
        "drain-0",
        "uid-drain-0",
        &port.to_string(),
        false,
    ));
    let url = worker.url().to_string();
    let drain_started = {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            match registry.get_by_url(&url) {
                Some(current) if current.status() == WorkerStatus::Draining => {
                    break std::time::Instant::now();
                }
                Some(_) => {}
                None => panic!("worker removed without ever draining"),
            }
            assert!(
                std::time::Instant::now() < deadline,
                "worker never started draining"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    wait_for(
        &app_context,
        "worker removed after drain",
        Duration::from_secs(20),
        |urls| !has_url(urls, port),
    )
    .await;
    let drained_for = drain_started.elapsed();
    assert!(
        drained_for >= Duration::from_millis(1800),
        "drain window collapsed: worker removed {drained_for:?} after draining began (settle is 2s)"
    );
    assert!(
        fake.state.pods.lock().unwrap().contains_key("drain-0"),
        "Ready=False must drain workers while the Pod still exists"
    );

    handle.abort();
}

/// Poll until the worker at `port` carries the given pod-uid label.
async fn wait_for_pod_uid(app_context: &AppContext, port: u16, uid: &str, what: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let found = app_context.worker_registry.get_all().into_iter().any(|w| {
            w.url().ends_with(&format!(":{port}"))
                && w.metadata()
                    .spec
                    .labels
                    .get(POD_UID_LABEL)
                    .map(String::as_str)
                    == Some(uid)
        });
        if found {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}; registry: {:?}",
            app_context.worker_registry.get_all_urls()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn wait_for_ready_pod_uid(app_context: &AppContext, port: u16, uid: &str, what: &str) {
    use openai_protocol::worker::WorkerStatus;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let found = app_context.worker_registry.get_all().into_iter().any(|w| {
            w.url().ends_with(&format!(":{port}"))
                && w.status() == WorkerStatus::Ready
                && w.metadata()
                    .spec
                    .labels
                    .get(POD_UID_LABEL)
                    .map(String::as_str)
                    == Some(uid)
        });
        if found {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}; registry: {:?}",
            app_context.worker_registry.get_all_urls()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn failed_registration_retries_until_engine_appears() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;

    // A port nothing answers at, held by this case: no other test of the
    // binary can be handed it while the engine is down.
    let reserved = RefusedAddress::reserve();
    let port = reserved.port();

    fake.apply_pod(worker_pod("late-0", "uid-late-0", &port.to_string(), true));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );

    // Many reconcile passes with the engine down: registration keeps failing
    // and must never leave a phantom worker behind.
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert!(
        !has_url(&app_context.worker_registry.get_all_urls(), port),
        "no worker may exist while the engine is unreachable"
    );

    // Engine comes up on the annotated port, on the held socket itself: a
    // later pass must register it.
    let mut engine = MockWorker::new(MockWorkerConfig {
        port,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    });
    engine.start_on(reserved.listen()).await.unwrap();
    wait_for(
        &app_context,
        "worker registered once the engine came up",
        Duration::from_secs(30),
        |urls| has_url(urls, port),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn pod_added_after_start_registers_only_once_ready() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;

    // Discovery starts against an empty cluster; everything below arrives
    // through watch events, not the initial LIST.
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );

    fake.apply_pod(worker_pod("flip-0", "uid-flip-0", &port.to_string(), false));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(
        !has_url(&app_context.worker_registry.get_all_urls(), port),
        "unready pod must not register"
    );

    fake.apply_pod(worker_pod("flip-0", "uid-flip-0", &port.to_string(), true));
    wait_for(
        &app_context,
        "worker registered after pod became Ready",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn ready_pod_becoming_unready_removes_all_workers_and_recovers() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine_a, port_a) = start_mock_engine().await;
    let (_engine_b, port_b) = start_mock_engine().await;
    let ports = format!("{port_a},{port_b}");

    fake.apply_pod(worker_pod("ready-flip-0", "uid-ready-flip-0", &ports, true));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for_ready_pod_uid(
        &app_context,
        port_a,
        "uid-ready-flip-0",
        "first worker routable before readiness change",
    )
    .await;
    wait_for_ready_pod_uid(
        &app_context,
        port_b,
        "uid-ready-flip-0",
        "second worker routable before readiness change",
    )
    .await;

    fake.apply_pod(worker_pod(
        "ready-flip-0",
        "uid-ready-flip-0",
        &ports,
        false,
    ));
    wait_for(
        &app_context,
        "all workers removed while pod remains unready",
        Duration::from_secs(15),
        |urls| !has_url(urls, port_a) && !has_url(urls, port_b),
    )
    .await;
    assert!(
        fake.state.pods.lock().unwrap().contains_key("ready-flip-0"),
        "unready pod should still exist after its workers are removed"
    );

    fake.apply_pod(worker_pod("ready-flip-0", "uid-ready-flip-0", &ports, true));
    wait_for(
        &app_context,
        "all workers re-registered after readiness recovery",
        Duration::from_secs(15),
        |urls| has_url(urls, port_a) && has_url(urls, port_b),
    )
    .await;
    wait_for_ready_pod_uid(
        &app_context,
        port_a,
        "uid-ready-flip-0",
        "first recovered worker routable",
    )
    .await;
    wait_for_ready_pod_uid(
        &app_context,
        port_b,
        "uid-ready-flip-0",
        "second recovered worker routable",
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn same_url_pod_replacement_reregisters_with_new_uid() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;

    let mut first = worker_pod("stable-0", "uid-gen1", &port.to_string(), true);
    first.metadata.annotations.as_mut().unwrap().extend([
        (
            "smg.ai/kv-connector".to_string(),
            "NixlConnector".to_string(),
        ),
        ("smg.ai/kv-engine-id".to_string(), "engine-gen1".to_string()),
    ]);
    fake.apply_pod(first);
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for_pod_uid(
        &app_context,
        port,
        "uid-gen1",
        "first generation registered",
    )
    .await;
    let first = app_context.worker_registry.get_all().pop().unwrap();
    assert_eq!(
        first.metadata().spec.kv_connector.as_deref(),
        Some("NixlConnector")
    );
    assert_eq!(
        first.metadata().spec.kv_engine_id.as_deref(),
        Some("engine-gen1")
    );

    // Stable-IP restart: same name and URL, new uid.
    fake.delete_pod("stable-0");
    let mut replacement = worker_pod("stable-0", "uid-gen2", &port.to_string(), true);
    replacement.metadata.annotations.as_mut().unwrap().extend([
        (
            "smg.ai/kv-connector".to_string(),
            "MooncakeConnector".to_string(),
        ),
        ("smg.ai/kv-engine-id".to_string(), "engine-gen2".to_string()),
    ]);
    fake.apply_pod(replacement);

    wait_for_pod_uid(&app_context, port, "uid-gen2", "replacement re-registered").await;
    let replacement = app_context.worker_registry.get_all().pop().unwrap();
    assert_eq!(
        replacement.metadata().spec.kv_connector.as_deref(),
        Some("MooncakeConnector")
    );
    assert_eq!(
        replacement.metadata().spec.kv_engine_id.as_deref(),
        Some("engine-gen2")
    );

    handle.abort();
}

fn with_annotation(mut pod: Pod, key: &str, value: &str) -> Pod {
    pod.metadata
        .annotations
        .get_or_insert_with(BTreeMap::new)
        .insert(key.to_string(), value.to_string());
    pod
}

/// The KV connector of every registered worker at `port`.
fn kv_connectors_at(app_context: &AppContext, port: u16) -> Vec<Option<String>> {
    app_context
        .worker_registry
        .get_all()
        .into_iter()
        .filter(|worker| worker.url().ends_with(&format!(":{port}")))
        .map(|worker| worker.metadata().spec.kv_connector.clone())
        .collect()
}

/// Editing a live Pod's KV annotation keeps its UID, so the instance is the
/// same, but its configuration is not: the worker is updated to the new
/// connector instead of keeping the old one until the Pod is recreated.
///
/// It must stay registered throughout. The drain window is real here and the
/// worker is Ready before the edit: a removal submitted beside the update
/// would drain the worker, then delete whatever sits at its URL once the
/// drain ends, which by then is the updated worker.
#[tokio::test]
async fn kv_annotation_edit_on_a_live_pod_updates_its_worker_in_place() {
    const DRAIN: Duration = Duration::from_secs(2);
    let fake = FakeK8s::start().await;
    let app_context = test_context_with_drain(DRAIN.as_secs()).await;
    let (_engine, port) = start_mock_engine().await;
    let pod = |connector: &str| {
        with_annotation(
            worker_pod("kv-0", "uid-kv-0", &port.to_string(), true),
            "smg.ai/kv-connector",
            connector,
        )
    };
    let mooncake = || vec![Some("MooncakeConnector".to_string())];
    let nixl = || vec![Some("NixlConnector".to_string())];

    fake.apply_pod(pod("MooncakeConnector"));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for_ready_pod_uid(&app_context, port, "uid-kv-0", "the Ready worker").await;
    assert_eq!(kv_connectors_at(&app_context, port), mooncake());

    fake.apply_pod(pod("NixlConnector"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let current = kv_connectors_at(&app_context, port);
        if current == nixl() {
            break;
        }
        assert!(
            current == mooncake(),
            "the worker left the registry while being updated: {current:?}"
        );
        assert!(
            tokio::time::Instant::now() < deadline,
            "the edited annotation never reached the worker: {current:?}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // Past the drain window and several passes, it is still there.
    let settled = tokio::time::Instant::now() + DRAIN + Duration::from_secs(1);
    while tokio::time::Instant::now() < settled {
        assert_eq!(
            kv_connectors_at(&app_context, port),
            nixl(),
            "the updated worker did not stay registered"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    wait_for_pod_uid(&app_context, port, "uid-kv-0", "the same Pod UID").await;

    handle.abort();
}

#[tokio::test]
async fn annotation_port_change_reconciles_worker_set() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine_a, port_a) = start_mock_engine().await;
    let (_engine_b, port_b) = start_mock_engine().await;
    let (_engine_c, port_c) = start_mock_engine().await;

    fake.apply_pod(worker_pod(
        "resize-0",
        "uid-resize-0",
        &format!("{port_a},{port_b}"),
        true,
    ));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for(
        &app_context,
        "initial two workers",
        Duration::from_secs(15),
        |urls| has_url(urls, port_a) && has_url(urls, port_b),
    )
    .await;

    // Shrink then grow the annotated port set on the live pod.
    fake.apply_pod(worker_pod(
        "resize-0",
        "uid-resize-0",
        &port_a.to_string(),
        true,
    ));
    wait_for(
        &app_context,
        "removed worker for dropped port",
        Duration::from_secs(15),
        |urls| has_url(urls, port_a) && !has_url(urls, port_b),
    )
    .await;

    fake.apply_pod(worker_pod(
        "resize-0",
        "uid-resize-0",
        &format!("{port_a},{port_c}"),
        true,
    ));
    wait_for(
        &app_context,
        "added worker for new port",
        Duration::from_secs(15),
        |urls| has_url(urls, port_a) && has_url(urls, port_c) && !has_url(urls, port_b),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn severed_watch_reconnects_and_converges_without_relist() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;

    fake.apply_pod(worker_pod("re2-0", "uid-re2-0", &port.to_string(), true));
    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );
    wait_for(
        &app_context,
        "worker registered",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;

    // Drop the stream mid-watch (no 410): the watcher must reconnect and
    // process events delivered on the new stream.
    fake.sever_watch_and_await_reconnect().await;
    fake.delete_pod("re2-0");

    wait_for(
        &app_context,
        "worker removed after reconnect",
        Duration::from_secs(20),
        |urls| !has_url(urls, port),
    )
    .await;

    handle.abort();
}

#[tokio::test]
async fn mesh_router_discovery_runs_without_worker_discovery() {
    use smg_mesh::gossip::NodeStatus;

    let fake = FakeK8s::start().await;
    let app_context = test_context().await;

    // Mesh router discovery runs on its own lifecycle: no worker discovery
    // is started here, and none of these router pods may become workers.
    let cluster_state: smg_mesh::ClusterState = Arc::default();
    fake.apply_pod(router_pod());

    let handle = start_mesh_discovery_on(
        fake.config(),
        router_discovery_config(),
        Some(cluster_state.clone()),
        7000,
        None,
    )
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        let alive = cluster_state
            .read()
            .get("r-0")
            .map(|node| (node.status, node.address.clone()));
        if let Some((status, address)) = alive {
            assert_eq!(address, "127.0.0.1:7100");
            if status == NodeStatus::Alive as i32 {
                break;
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "router node never became Alive: {:?}",
            cluster_state.read().get("r-0")
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    assert!(
        app_context.worker_registry.get_all().is_empty(),
        "mesh router discovery must not register workers"
    );

    fake.delete_pod("r-0");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    loop {
        if cluster_state.read().get("r-0").map(|node| node.status) == Some(NodeStatus::Down as i32)
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "router node never marked Down: {:?}",
            cluster_state.read().get("r-0")
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    handle.abort();
}

/// The watch of router pods states the count of gateways to its feed: every
/// router pod that has not ended, ready or not. Once behind the first list,
/// and at each change: here a peer that goes. The gateway runs no mesh: the
/// watch counts alone.
#[tokio::test]
async fn the_router_watch_states_its_count_of_gateways() {
    let fake = FakeK8s::start().await;
    fake.apply_pod(router_pod());
    fake.apply_pod(starting_router_pod());
    let (stated, mut counts) = mpsc::unbounded_channel();
    let hosts: Box<dyn Fn(NonZeroU32) + Send> = Box::new(move |count| {
        let _ = stated.send(count.get());
    });
    let handle = start_mesh_discovery_on(
        fake.config(),
        router_discovery_config(),
        None,
        7000,
        Some(hosts),
    )
    .unwrap();

    let wait = Duration::from_secs(15);
    let first = tokio::time::timeout(wait, counts.recv()).await;
    assert_eq!(first.expect("the first count"), Some(2));
    fake.await_a_watch().await;
    fake.delete_pod("r-0");
    let next = tokio::time::timeout(wait, counts.recv()).await;
    assert_eq!(next.expect("the count behind a delete"), Some(1));

    handle.abort();
}

/// A watch's client sends a call once: the client library's own retry, on by
/// default since its 4.0 release, is off. A LIST the API server refuses with
/// 503 comes back to the watcher, whose own backoff sends the next one within
/// seconds. A client that sent the call again by itself would first wait out
/// the hour the answer's `Retry-After` names, and the worker would not show.
#[tokio::test]
async fn a_worker_watch_lists_again_by_its_own_backoff_after_a_refusal() {
    let fake = FakeK8s::start().await;
    let app_context = test_context().await;
    let (_engine, port) = start_mock_engine().await;
    fake.apply_pod(worker_pod(
        "refused-0",
        "uid-refused-0",
        &port.to_string(),
        true,
    ));
    fake.refuse_the_next_list();

    let handle = fake.start_workers(
        discovery_config(),
        Arc::clone(&app_context) as Arc<dyn DiscoveryHost>,
    );

    wait_for(
        &app_context,
        "the worker of the LIST that follows the refused one",
        Duration::from_secs(15),
        |urls| has_url(urls, port),
    )
    .await;
    assert_eq!(
        fake.lists_and_refusal_owed(),
        (2, false),
        "one refused LIST, then the watcher's own"
    );

    handle.abort();
}

/// The router watch runs on the same client: its refused LIST is followed by
/// the watcher's own too. The one watch feeds the mesh's members and the
/// count of gateways, and both come behind the refusal. The first count the
/// watch states is the whole list's, two pods: the refusal states none.
#[tokio::test]
async fn a_router_watch_lists_again_by_its_own_backoff_after_a_refusal() {
    let fake = FakeK8s::start().await;
    let cluster_state: smg_mesh::ClusterState = Arc::default();
    fake.apply_pod(router_pod());
    fake.apply_pod(starting_router_pod());
    fake.refuse_the_next_list();
    let (stated, mut counts) = mpsc::unbounded_channel();
    let hosts: Box<dyn Fn(NonZeroU32) + Send> = Box::new(move |count| {
        let _ = stated.send(count.get());
    });

    let handle = start_mesh_discovery_on(
        fake.config(),
        router_discovery_config(),
        Some(cluster_state.clone()),
        7000,
        Some(hosts),
    )
    .unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    while cluster_state.read().get("r-0").is_none() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "no LIST followed the refused one; answered, and a refusal still owed: {:?}",
            fake.lists_and_refusal_owed()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        fake.lists_and_refusal_owed(),
        (2, false),
        "one refused LIST, then the watcher's own"
    );
    let count = tokio::time::timeout(Duration::from_secs(15), counts.recv()).await;
    assert_eq!(count.expect("the count behind the refused LIST"), Some(2));

    handle.abort();
}
