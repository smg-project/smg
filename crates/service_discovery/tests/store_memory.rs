//! Live heap footprint of watched Kubernetes pods in the discovery store and last desired state.
#![cfg(feature = "kubernetes")]
#![expect(
    clippy::expect_used,
    reason = "integration test harness stops immediately on broken setup"
)]

use std::{
    collections::HashMap,
    convert::Infallible,
    ffi::OsString,
    fmt::Write as _,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    body::{Body, Bytes},
    extract::{RawQuery, State},
    http::header,
    response::Response,
    routing::any,
    Router,
};
use k8s_openapi::api::core::v1::Pod;
use openai_protocol::worker::WorkerSpec;
use smg_service_discovery::{
    start_service_discovery, DiscoveryHost, PodInfo, RuntimeDiscoveryConfig, ServiceDiscoveryConfig,
};
use smg_worker::{
    identity::basic::Worker,
    jobs::{WorkerJobAsker, WorkerJobs, WorkerRegistrationMode},
    registry::{WorkerId, WorkerOrigin},
};
use tempfile::NamedTempFile;
use tokio::{
    net::TcpListener,
    sync::{watch, Mutex, Notify},
    task::{JoinError, JoinHandle},
    time,
};

#[expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to read live heap bytes across the process"
)]
mod counting_alloc {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicUsize, Ordering},
    };

    pub static LIVE: AtomicUsize = AtomicUsize::new(0);

    pub struct Counting;

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwards the caller's layout contract unchanged to System.
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                LIVE.fetch_add(layout.size(), Ordering::Relaxed);
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwards the caller's layout contract unchanged to System.
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                LIVE.fetch_add(layout.size(), Ordering::Relaxed);
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            // SAFETY: `ptr` was allocated by System with `layout`.
            unsafe { System.dealloc(ptr, layout) };
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: `ptr` came from System with `layout`; the caller upholds `new_size`.
            let next = unsafe { System.realloc(ptr, layout, new_size) };
            if !next.is_null() {
                if new_size >= layout.size() {
                    LIVE.fetch_add(new_size - layout.size(), Ordering::Relaxed);
                } else {
                    LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
                }
            }
            next
        }
    }
}

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

static ONE_AT_A_TIME: Mutex<()> = Mutex::const_new(());

const ROUNDS: usize = 5;
const SMOKE_FLEET: usize = 16;
const FIRST_FLEET: usize = 1_000;
const SECOND_FLEET: usize = 2_000;
const SYNC_TIMEOUT: Duration = Duration::from_secs(30);
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(10);
const DRAIN_YIELDS: usize = 16;
const MAX_EXPECTED_BYTES_PER_POD: usize = 1_000_000;
const KUBECONFIG_CLEAR_VARS: [&str; 5] = [
    "HTTPS_PROXY",
    "https_proxy",
    "KUBE_RS_DEBUG_OVERRIDE_URL",
    "KUBE_RS_DEBUG_IMPERSONATE_USER",
    "KUBE_RS_DEBUG_IMPERSONATE_GROUP",
];

struct KubeconfigEnv {
    previous: Vec<(&'static str, Option<OsString>)>,
    _file: NamedTempFile,
}

impl KubeconfigEnv {
    fn install(server_url: &str) -> Self {
        let file = NamedTempFile::new().expect("create temporary kubeconfig file");
        let yaml = format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: test\n  cluster:\n    server: {server_url}\ncontexts:\n- name: test\n  context:\n    cluster: test\n    user: test\ncurrent-context: test\nusers:\n- name: test\n  user: {{}}\n"
        );
        std::fs::write(file.path(), yaml).expect("write temporary kubeconfig");

        let mut previous = Vec::with_capacity(1 + KUBECONFIG_CLEAR_VARS.len());
        previous.push(("KUBECONFIG", std::env::var_os("KUBECONFIG")));
        std::env::set_var("KUBECONFIG", file.path());
        for name in KUBECONFIG_CLEAR_VARS {
            previous.push((name, std::env::var_os(name)));
            std::env::remove_var(name);
        }
        Self {
            previous,
            _file: file,
        }
    }
}

impl Drop for KubeconfigEnv {
    fn drop(&mut self) {
        for (name, value) in self.previous.drain(..) {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

struct CountingJobs {
    added: AtomicUsize,
    removed: AtomicUsize,
}

impl CountingJobs {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            added: AtomicUsize::new(0),
            removed: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl WorkerJobs for CountingJobs {
    async fn remove_workers_at(
        &self,
        _url: String,
        guards: Vec<(WorkerId, u64)>,
        _asker: WorkerJobAsker,
    ) -> Result<(), String> {
        self.removed
            .fetch_add(guards.len().max(1), Ordering::SeqCst);
        Ok(())
    }

    async fn refresh_worker_labels(
        &self,
        _url: String,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn add_worker(
        &self,
        _spec: WorkerSpec,
        _mode: WorkerRegistrationMode,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        self.added.fetch_add(1, Ordering::SeqCst);
        Ok(true)
    }

    fn job_in_flight(&self, _url: &str) -> bool {
        false
    }
}

struct CountingHost {
    passes: AtomicUsize,
    finished_passes: AtomicUsize,
    pass_done: Notify,
    jobs: Arc<CountingJobs>,
}

impl CountingHost {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            passes: AtomicUsize::new(0),
            finished_passes: AtomicUsize::new(0),
            pass_done: Notify::new(),
            jobs: CountingJobs::new(),
        })
    }

    fn added_workers(&self) -> usize {
        self.jobs.added.load(Ordering::SeqCst)
    }

    fn removed_workers(&self) -> usize {
        self.jobs.removed.load(Ordering::SeqCst)
    }

    async fn wait_for_first_pass(&self) {
        let notified = self.pass_done.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.finished_passes.load(Ordering::SeqCst) >= 1 {
            return;
        }
        time::timeout(SYNC_TIMEOUT, notified)
            .await
            .expect("provider did not complete its first reconcile pass before timeout");
        assert!(
            self.passes.load(Ordering::SeqCst) >= 1,
            "host recorded no reconcile pass"
        );
    }
}

impl DiscoveryHost for CountingHost {
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        self.passes.fetch_add(1, Ordering::SeqCst);
        Vec::new()
    }

    fn origin_of(&self, _worker_id: &WorkerId) -> Option<WorkerOrigin> {
        None
    }

    fn stamp(&self, _spec: &mut WorkerSpec) {}

    fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
        // A pass calls `jobs()`, `workers()`, then `jobs()` again, even on empty state.
        if self.passes.load(Ordering::SeqCst) >= 1
            && self.finished_passes.fetch_add(1, Ordering::SeqCst) == 0
        {
            self.pass_done.notify_waiters();
        }
        Some(Arc::clone(&self.jobs) as Arc<dyn WorkerJobs>)
    }
}

#[derive(Clone)]
struct ServerState {
    payloads: Arc<Vec<Bytes>>,
    active_slot: Arc<AtomicUsize>,
    watches_opened: Arc<AtomicUsize>,
    active_watches: Arc<AtomicUsize>,
    watch_opened: Arc<Notify>,
    watch_closed: Arc<Notify>,
    close_tx: Arc<watch::Sender<u64>>,
}

struct WatchGuard {
    active_watches: Arc<AtomicUsize>,
    watch_closed: Arc<Notify>,
}

impl Drop for WatchGuard {
    fn drop(&mut self) {
        if self.active_watches.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.watch_closed.notify_waiters();
        }
    }
}

struct ScriptedApiServer {
    state: ServerState,
    task: JoinHandle<()>,
    _kubeconfig: KubeconfigEnv,
}

impl ScriptedApiServer {
    #[expect(
        clippy::disallowed_methods,
        reason = "test API server task is aborted before the test returns"
    )]
    async fn start(payloads: Vec<Bytes>) -> Self {
        let (close_tx, _close_rx) = watch::channel(0_u64);
        let state = ServerState {
            payloads: Arc::new(payloads),
            active_slot: Arc::new(AtomicUsize::new(0)),
            watches_opened: Arc::new(AtomicUsize::new(0)),
            active_watches: Arc::new(AtomicUsize::new(0)),
            watch_opened: Arc::new(Notify::new()),
            watch_closed: Arc::new(Notify::new()),
            close_tx: Arc::new(close_tx),
        };
        let app = Router::new()
            .route("/api/v1/pods", any(pods_handler))
            .with_state(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener for scripted Kubernetes API server");
        let addr = listener
            .local_addr()
            .expect("read local address of scripted Kubernetes API server");
        let kubeconfig = KubeconfigEnv::install(&format!("http://{addr}"));
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            state,
            task,
            _kubeconfig: kubeconfig,
        }
    }

    fn select_slot(&self, slot: usize) {
        self.state.active_slot.store(slot, Ordering::SeqCst);
    }

    fn watches_opened(&self) -> usize {
        self.state.watches_opened.load(Ordering::SeqCst)
    }

    fn active_watches(&self) -> usize {
        self.state.active_watches.load(Ordering::SeqCst)
    }

    async fn wait_for_watch(&self, expected: usize) {
        time::timeout(SYNC_TIMEOUT, async {
            loop {
                let notified = self.state.watch_opened.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.state.watches_opened.load(Ordering::SeqCst) >= expected {
                    return;
                }
                notified.await;
            }
        })
        .await
        .expect("watcher did not open a watch stream after its initial list");
    }

    async fn close_active_watches(&self) {
        let next = self.state.close_tx.borrow().wrapping_add(1);
        let _ = self.state.close_tx.send(next);
        time::timeout(TEARDOWN_TIMEOUT, async {
            loop {
                let notified = self.state.watch_closed.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if self.state.active_watches.load(Ordering::SeqCst) == 0 {
                    return;
                }
                notified.await;
            }
        })
        .await
        .expect("scripted API server watch stream did not close on teardown");
    }

    async fn stop(self) {
        self.close_active_watches().await;
        self.task.abort();
        assert_aborted(self.task.await, "scripted API server task");
        drop(self._kubeconfig);
    }
}

fn assert_aborted(result: Result<(), JoinError>, task_name: &str) {
    assert!(
        matches!(&result, Err(err) if err.is_cancelled()),
        "{task_name} teardown expected cancellation, got {result:?}"
    );
}

async fn pods_handler(State(state): State<ServerState>, RawQuery(query): RawQuery) -> Response {
    if query.unwrap_or_default().contains("watch=true") {
        let rx = state.close_tx.subscribe();
        state.active_watches.fetch_add(1, Ordering::SeqCst);
        state.watches_opened.fetch_add(1, Ordering::SeqCst);
        state.watch_opened.notify_waiters();
        let guard = WatchGuard {
            active_watches: Arc::clone(&state.active_watches),
            watch_closed: Arc::clone(&state.watch_closed),
        };
        let stream = futures::stream::unfold((rx, guard), |(mut rx, guard)| async move {
            let _ = rx.changed().await;
            drop(guard);
            None::<(Result<Bytes, Infallible>, _)>
        });
        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from_stream(stream))
            .expect("build scripted watch response")
    } else {
        let slot = state.active_slot.load(Ordering::SeqCst);
        let payload = state.payloads[slot].clone();
        // Close the list connection so its HTTP/1 read buffer is freed before watch sampling.
        Response::builder()
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONNECTION, "close")
            .body(Body::from(payload))
            .expect("build scripted pod list response")
    }
}

fn realistic_pod_json(index: usize) -> String {
    let pod_name = format!("worker-{index:04}");
    let uid = format!("00000000-0000-4000-8000-{index:012x}");
    let node_id = index % 64;
    let host_octet = 10 + (node_id % 240);
    let ip_c = 1 + (index / 250);
    let ip_d = 1 + (index % 250);
    let pod_ip = format!("10.42.{ip_c}.{ip_d}");
    let rv = 10_000 + index;
    format!(
        r#"{{"apiVersion":"v1","kind":"Pod","metadata":{{"name":"{pod_name}","namespace":"inference","uid":"{uid}","resourceVersion":"{rv}","creationTimestamp":"2026-12-01T00:00:00Z","labels":{{"app":"worker","app.kubernetes.io/name":"inference-worker","app.kubernetes.io/component":"server","app.kubernetes.io/instance":"pool-a","app.kubernetes.io/part-of":"serving","pod-template-hash":"7d9f8c6b54","smg.ai/role":"regular","smg.ai/pairing-protocol":"http"}},"annotations":{{"smg.ai/worker-ports":"8000","smg.ai/kv-connector":"mooncake","smg.ai/kv-engine-id":"worker-core-{index:04}","prometheus.io/scrape":"true","prometheus.io/port":"9100","prometheus.io/path":"/metrics","kubectl.kubernetes.io/restartedAt":"2026-12-01T00:00:00Z"}},"ownerReferences":[{{"apiVersion":"apps/v1","kind":"ReplicaSet","name":"inference-worker-7d9f8c6b54","uid":"00000000-0000-4000-8000-000000000001","controller":true,"blockOwnerDeletion":true}}],"managedFields":[{{"manager":"kube-controller-manager","operation":"Update","apiVersion":"v1","time":"2026-12-01T00:00:01Z","fieldsType":"FieldsV1","fieldsV1":{{"f:metadata":{{"f:annotations":{{".":{{}},"f:kubectl.kubernetes.io/restartedAt":{{}},"f:prometheus.io/path":{{}},"f:prometheus.io/port":{{}},"f:prometheus.io/scrape":{{}},"f:smg.ai/kv-connector":{{}},"f:smg.ai/kv-engine-id":{{}},"f:smg.ai/worker-ports":{{}}}},"f:labels":{{".":{{}},"f:app":{{}},"f:app.kubernetes.io/component":{{}},"f:app.kubernetes.io/instance":{{}},"f:app.kubernetes.io/name":{{}},"f:app.kubernetes.io/part-of":{{}},"f:pod-template-hash":{{}},"f:smg.ai/pairing-protocol":{{}},"f:smg.ai/role":{{}}}},"f:ownerReferences":{{".":{{}},"k:{{\"uid\":\"00000000-0000-4000-8000-000000000001\"}}":{{}}}}}},"f:spec":{{"f:containers":{{"k:{{\"name\":\"worker\"}}":{{".":{{}},"f:args":{{}},"f:command":{{}},"f:env":{{".":{{}},"k:{{\"name\":\"CUDA_VISIBLE_DEVICES\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"MODEL_CACHE_DIR\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"NCCL_DEBUG\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"NCCL_IB_DISABLE\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"NODE_NAME\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"OMP_NUM_THREADS\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"POD_IP\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"POD_NAME\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"POD_NAMESPACE\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}},"k:{{\"name\":\"RUST_LOG\"}}":{{".":{{}},"f:name":{{}},"f:value":{{}}}}}},"f:image":{{}},"f:imagePullPolicy":{{}},"f:livenessProbe":{{}},"f:name":{{}},"f:ports":{{}},"f:readinessProbe":{{}},"f:resources":{{"f:limits":{{}},"f:requests":{{}}}},"f:terminationMessagePath":{{}},"f:terminationMessagePolicy":{{}},"f:volumeMounts":{{}}}}}},"f:dnsPolicy":{{}},"f:restartPolicy":{{}},"f:schedulerName":{{}},"f:serviceAccountName":{{}},"f:terminationGracePeriodSeconds":{{}},"f:volumes":{{}}}}}}}},{{"manager":"kubelet","operation":"Update","apiVersion":"v1","subresource":"status","time":"2026-12-01T00:00:10Z","fieldsType":"FieldsV1","fieldsV1":{{"f:status":{{"f:conditions":{{"k:{{\"type\":\"ContainersReady\"}}":{{".":{{}},"f:lastProbeTime":{{}},"f:lastTransitionTime":{{}},"f:status":{{}},"f:type":{{}}}},"k:{{\"type\":\"Initialized\"}}":{{".":{{}},"f:lastProbeTime":{{}},"f:lastTransitionTime":{{}},"f:status":{{}},"f:type":{{}}}},"k:{{\"type\":\"PodReadyToStartContainers\"}}":{{".":{{}},"f:lastProbeTime":{{}},"f:lastTransitionTime":{{}},"f:status":{{}},"f:type":{{}}}},"k:{{\"type\":\"Ready\"}}":{{".":{{}},"f:lastProbeTime":{{}},"f:lastTransitionTime":{{}},"f:status":{{}},"f:type":{{}}}}}},"f:containerStatuses":{{}},"f:hostIP":{{}},"f:phase":{{}},"f:podIP":{{}},"f:podIPs":{{}},"f:startTime":{{}}}}}}}}]}},"spec":{{"nodeName":"gpu-node-{node_id:03}","serviceAccountName":"inference-worker","restartPolicy":"Always","terminationGracePeriodSeconds":30,"dnsPolicy":"ClusterFirst","schedulerName":"default-scheduler","containers":[{{"name":"worker","image":"registry.example.com/inference/worker:v1.0.0","imagePullPolicy":"IfNotPresent","command":["/usr/local/bin/inference-server"],"args":["--host","0.0.0.0","--port","8000","--metrics-port","9100","--tp-size","8","--max-model-len","32768","--mem-fraction-static","0.88","--model-path","/models/default"],"ports":[{{"name":"http","containerPort":8000,"protocol":"TCP"}},{{"name":"metrics","containerPort":9100,"protocol":"TCP"}}],"env":[{{"name":"POD_NAME","value":"{pod_name}"}},{{"name":"POD_NAMESPACE","value":"inference"}},{{"name":"POD_IP","value":"{pod_ip}"}},{{"name":"NODE_NAME","value":"gpu-node-{node_id:03}"}},{{"name":"RUST_LOG","value":"info"}},{{"name":"CUDA_VISIBLE_DEVICES","value":"0,1,2,3,4,5,6,7"}},{{"name":"NCCL_DEBUG","value":"WARN"}},{{"name":"NCCL_IB_DISABLE","value":"0"}},{{"name":"OMP_NUM_THREADS","value":"8"}},{{"name":"MODEL_CACHE_DIR","value":"/models/cache"}}],"resources":{{"limits":{{"cpu":"64","memory":"256Gi","nvidia.com/gpu":"8"}},"requests":{{"cpu":"64","memory":"256Gi","nvidia.com/gpu":"8"}}}},"volumeMounts":[{{"name":"model-cache","mountPath":"/models","readOnly":true}},{{"name":"dshm","mountPath":"/dev/shm"}}],"readinessProbe":{{"httpGet":{{"path":"/health","port":8000,"scheme":"HTTP"}},"initialDelaySeconds":10,"periodSeconds":5,"timeoutSeconds":2,"failureThreshold":3}},"livenessProbe":{{"httpGet":{{"path":"/health","port":8000,"scheme":"HTTP"}},"initialDelaySeconds":30,"periodSeconds":10,"timeoutSeconds":2,"failureThreshold":3}},"terminationMessagePath":"/dev/termination-log","terminationMessagePolicy":"File"}}],"volumes":[{{"name":"model-cache","emptyDir":{{}}}},{{"name":"dshm","emptyDir":{{"medium":"Memory","sizeLimit":"32Gi"}}}}]}},"status":{{"phase":"Running","hostIP":"10.20.0.{host_octet}","podIP":"{pod_ip}","podIPs":[{{"ip":"{pod_ip}"}}],"qosClass":"Guaranteed","startTime":"2026-12-01T00:00:05Z","conditions":[{{"type":"PodReadyToStartContainers","status":"True","lastProbeTime":null,"lastTransitionTime":"2026-12-01T00:00:06Z"}},{{"type":"Initialized","status":"True","lastProbeTime":null,"lastTransitionTime":"2026-12-01T00:00:06Z"}},{{"type":"Ready","status":"True","lastProbeTime":null,"lastTransitionTime":"2026-12-01T00:00:10Z"}},{{"type":"ContainersReady","status":"True","lastProbeTime":null,"lastTransitionTime":"2026-12-01T00:00:10Z"}},{{"type":"PodScheduled","status":"True","lastProbeTime":null,"lastTransitionTime":"2026-12-01T00:00:05Z"}}],"containerStatuses":[{{"name":"worker","state":{{"running":{{"startedAt":"2026-12-01T00:00:08Z"}}}},"ready":true,"restartCount":0,"image":"registry.example.com/inference/worker:v1.0.0","imageID":"docker-pullable://registry.example.com/inference/worker@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","containerID":"containerd://abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789","started":true}}]}}}}"#
    )
}

fn pod_list_json(count: usize) -> String {
    let mut json = String::with_capacity(128 + count * 6_400);
    let _ = write!(
        json,
        r#"{{"kind":"PodList","apiVersion":"v1","metadata":{{"resourceVersion":"{}"}},"items":["#,
        20_000 + count
    );
    for index in 0..count {
        if index > 0 {
            json.push(',');
        }
        json.push_str(&realistic_pod_json(index));
    }
    json.push_str("]}");
    json
}

fn pad_payloads_to_equal_len(payloads: Vec<String>) -> Vec<Bytes> {
    // Equal body lengths keep hyper's adaptive HTTP/1 read buffer identical across fleet sizes.
    let target_len = payloads.iter().map(String::len).max().unwrap_or(0);
    payloads
        .into_iter()
        .map(|payload| {
            let mut bytes = payload.into_bytes();
            bytes.resize(target_len, b' ');
            Bytes::from(bytes)
        })
        .collect()
}

fn discovery_config() -> ServiceDiscoveryConfig {
    ServiceDiscoveryConfig {
        selector: HashMap::from([("app".to_string(), "worker".to_string())]),
        check_interval: Duration::from_secs(3_600),
        port: 8000,
        ..ServiceDiscoveryConfig::default()
    }
}

async fn drain_runtime_tasks() {
    for _ in 0..DRAIN_YIELDS {
        tokio::task::yield_now().await;
    }
}

async fn measure_live_bytes(
    server: &ScriptedApiServer,
    slot: usize,
    expected_pods: usize,
) -> usize {
    server.select_slot(slot);
    server.close_active_watches().await;
    drain_runtime_tasks().await;

    let expected_watch = server.watches_opened() + 1;
    let host = CountingHost::new();
    let before = counting_alloc::LIVE.load(Ordering::SeqCst);

    let handle = start_service_discovery(
        RuntimeDiscoveryConfig::Kubernetes(Box::new(discovery_config())),
        Arc::clone(&host) as Arc<dyn DiscoveryHost>,
    )
    .await
    .expect("start Kubernetes discovery provider against scripted API server");

    host.wait_for_first_pass().await;
    server.wait_for_watch(expected_watch).await;
    drain_runtime_tasks().await;

    assert_eq!(
        host.added_workers(),
        expected_pods,
        "first reconcile pass must project one worker per fixture pod"
    );
    assert_eq!(
        host.removed_workers(),
        0,
        "first reconcile pass must not remove workers from an empty host"
    );
    assert_eq!(
        server.active_watches(),
        1,
        "watch stream must remain open immediately before sampling live heap bytes"
    );

    let after = counting_alloc::LIVE.load(Ordering::SeqCst);
    assert!(
        after >= before,
        "live heap bytes dropped while provider stayed alive (before={before}, after={after})"
    );
    let held = after - before;

    handle.abort();
    assert_aborted(handle.await, "Kubernetes discovery task");
    server.close_active_watches().await;
    drain_runtime_tasks().await;
    held
}

fn median_and_spread(samples: &mut [f64]) -> (f64, f64) {
    assert!(!samples.is_empty(), "samples must not be empty");
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    let median = if samples.len().is_multiple_of(2) {
        f64::midpoint(samples[mid - 1], samples[mid])
    } else {
        samples[mid]
    };
    let spread = samples[samples.len() - 1] - samples[0];
    (median, spread)
}

#[tokio::test]
async fn fixture_pod_is_ready_and_watched_provider_retains_live_bytes() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let pod_raw = realistic_pod_json(0);
    let pod: Pod = serde_json::from_str(&pod_raw).expect("pod fixture must deserialize as v1 Pod");
    assert_eq!(
        pod.metadata.managed_fields.as_ref().map(Vec::len),
        Some(2),
        "pod fixture must include managedFields from two writers"
    );
    let config = discovery_config();
    assert!(
        PodInfo::should_include(&pod, &config),
        "pod fixture must match the discovery selector"
    );
    let info = PodInfo::from_pod(&pod, Some(&config))
        .expect("pod fixture must project into a valid PodInfo");
    assert!(info.is_healthy(), "pod fixture must be Ready and Running");

    let payloads = pad_payloads_to_equal_len(vec![pod_list_json(0), pod_list_json(SMOKE_FLEET)]);
    let server = ScriptedApiServer::start(payloads).await;
    let _ = measure_live_bytes(&server, 0, 0).await;
    let _ = measure_live_bytes(&server, 1, SMOKE_FLEET).await;
    let held_0 = measure_live_bytes(&server, 0, 0).await;
    let held_16 = measure_live_bytes(&server, 1, SMOKE_FLEET).await;
    server.stop().await;

    assert!(
        held_16 > held_0,
        "16 watched pods should hold more live bytes than 0 (held_0={held_0}, held_16={held_16})"
    );
}

#[tokio::test]
#[ignore = "measures live heap bytes per watched pod across 0, 1,000, and 2,000 Ready pods"]
#[expect(
    clippy::print_stdout,
    reason = "emits the RESULT line required by the memory harness"
)]
async fn bytes_a_watched_pod_costs() {
    let _guard = ONE_AT_A_TIME.lock().await;
    let pod_json_bytes = realistic_pod_json(0).len();
    let payloads = pad_payloads_to_equal_len(vec![
        pod_list_json(0),
        pod_list_json(FIRST_FLEET),
        pod_list_json(SECOND_FLEET),
    ]);
    let server = ScriptedApiServer::start(payloads).await;

    // Warm up one-time allocator, client, and runtime state before counting rounds.
    let _ = measure_live_bytes(&server, 0, 0).await;
    let _ = measure_live_bytes(&server, 1, FIRST_FLEET).await;

    let mut held_zero = Vec::with_capacity(ROUNDS);
    let mut first_thousand = Vec::with_capacity(ROUNDS);
    let mut second_thousand = Vec::with_capacity(ROUNDS);

    for _ in 0..ROUNDS {
        let h0 = measure_live_bytes(&server, 0, 0).await;
        let h1 = measure_live_bytes(&server, 1, FIRST_FLEET).await;
        let h2 = measure_live_bytes(&server, 2, SECOND_FLEET).await;
        assert!(
            h1 > h0 && h2 > h1,
            "live bytes must increase with fleet size (h0={h0}, h1={h1}, h2={h2})"
        );
        held_zero.push(h0 as f64);
        first_thousand.push((h1 - h0) as f64 / FIRST_FLEET as f64);
        second_thousand.push((h2 - h1) as f64 / (SECOND_FLEET - FIRST_FLEET) as f64);
    }

    server.stop().await;

    let (held_zero_med, _) = median_and_spread(&mut held_zero);
    let (first_med, first_spread) = median_and_spread(&mut first_thousand);
    let (second_med, second_spread) = median_and_spread(&mut second_thousand);
    let value = first_med.round() as usize;
    let spread = first_spread.ceil() as usize;

    assert!(
        value > 0 && value < MAX_EXPECTED_BYTES_PER_POD,
        "bytes per watched pod out of bounds: {value}"
    );
    assert!(
        second_med > 0.0,
        "second thousand pods must add positive live bytes: {second_med:.1}"
    );

    println!(
        "pod_json_bytes={pod_json_bytes} held_0={held_zero_med:.0} per_pod_0_1000={first_med:.1} (spread={first_spread:.1}) per_pod_1000_2000={second_med:.1} (spread={second_spread:.1})"
    );
    println!("RESULT metric=pod_bytes value={value} unit=bytes spread={spread}");
}
