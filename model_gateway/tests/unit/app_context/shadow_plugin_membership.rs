use std::{
    path::PathBuf,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use futures::stream;
use openai_protocol::worker::HealthCheckConfig;
use smg_grand_central::{
    document::{Needs, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    plugins::{
        grpc::{GrpcPluginSpec, Plugin as GrpcPlugin, Runtime as GrpcRuntime, Transport},
        shared::OpenDecisions,
    },
    service::proto::{
        self,
        policy_plugin_server::{PolicyPlugin, PolicyPluginServer},
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{EventKind, EventSet, Membership},
};
use smg_worker::identity::basic::{ConnectionMode, Worker};
use tokio::{
    net::UnixListener,
    sync::{mpsc, Notify},
};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{transport::Server, Request, Response, Status, Streaming};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[derive(Clone)]
struct MinimalPluginServer;

#[tonic::async_trait]
impl PolicyPlugin for MinimalPluginServer {
    type DecideStream = ReceiverStream<Result<proto::PluginResponse, Status>>;

    async fn decide(
        &self,
        request: Request<Streaming<proto::PluginRequest>>,
    ) -> Result<Response<Self::DecideStream>, Status> {
        let mut inbound = request.into_inner();
        let (tx, rx) = mpsc::channel(8);
        #[expect(
            clippy::disallowed_methods,
            reason = "test gRPC plugin stream ends when the test client drops"
        )]
        tokio::spawn(async move {
            while let Ok(Some(message)) = inbound.message().await {
                if let Some(proto::plugin_request::Request::Hello(_)) = message.request {
                    let mut ack = proto::PluginHelloAck::default();
                    ack.protocol = 2;
                    ack.ok = true;
                    ack.stages = (proto::Stage::Filter as u32)
                        | (proto::Stage::Score as u32)
                        | (proto::Stage::Pick as u32);
                    let mut resp = proto::PluginResponse::default();
                    resp.response = Some(proto::plugin_response::Response::Hello(ack));
                    if tx.send(Ok(resp)).await.is_err() {
                        break;
                    }
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn observe(
        &self,
        request: Request<Streaming<proto::ObserveRequest>>,
    ) -> Result<Response<proto::Ack>, Status> {
        let mut inbound = request.into_inner();
        let mut frames = 0;
        while inbound.message().await?.is_some() {
            frames += 1;
        }
        let mut ack = proto::Ack::default();
        ack.frames = frames;
        ack.accepted = frames;
        Ok(Response::new(ack))
    }
}

struct ServedGrpcPlugin {
    socket: PathBuf,
    _dir: tempfile::TempDir,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Drop for ServedGrpcPlugin {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl ServedGrpcPlugin {
    fn start() -> Self {
        let dir = tempfile::tempdir().expect("tempdir for plugin socket");
        let socket = dir.path().join("plugin.sock");
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("plugin server runtime");
        let listener = {
            let _guard = runtime.enter();
            UnixListener::bind(&socket).expect("bind plugin unix socket")
        };
        let incoming = Box::pin(stream::unfold(listener, |listener| async move {
            let next = listener.accept().await.map(|(stream, _)| stream);
            Some((next, listener))
        }))
            as Pin<Box<dyn futures::Stream<Item = std::io::Result<tokio::net::UnixStream>> + Send>>;
        runtime.spawn(async move {
            let _ = Server::builder()
                .add_service(PolicyPluginServer::new(MinimalPluginServer))
                .serve_with_incoming(incoming)
                .await;
        });
        Self {
            socket,
            _dir: dir,
            runtime: Some(runtime),
        }
    }

    fn load(&self, runtime: &Arc<GrpcRuntime>, name: &str) -> Arc<GrpcPlugin> {
        let mut spec = GrpcPluginSpec::new(
            name,
            Transport::Unix {
                path: self.socket.clone(),
                peer_uid: None,
            },
        );
        spec.connect_micros = 5_000_000;
        spec.budget_micros = 5_000_000;
        spec.observes = EventSet::of([EventKind::Membership]);
        GrpcPlugin::load(runtime, spec).expect("load gRPC plugin")
    }
}

#[derive(Debug)]
struct ProbeCounters {
    snapshots: AtomicUsize,
    added: AtomicUsize,
    removed: AtomicUsize,
    notify: Notify,
}

impl ProbeCounters {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            snapshots: AtomicUsize::new(0),
            added: AtomicUsize::new(0),
            removed: AtomicUsize::new(0),
            notify: Notify::new(),
        })
    }

    async fn wait_for(counter: &AtomicUsize, notify: &Notify, expected: usize, kind: &str) {
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let notified = notify.notified();
                if counter.load(Ordering::Acquire) >= expected {
                    return;
                }
                notified.await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {expected} probe {kind} notifications"));
    }

    async fn wait_snapshots(&self, expected: usize) {
        Self::wait_for(&self.snapshots, &self.notify, expected, "Snapshot").await;
    }

    async fn wait_added(&self, expected: usize) {
        Self::wait_for(&self.added, &self.notify, expected, "Added").await;
    }

    async fn wait_removed(&self, expected: usize) {
        Self::wait_for(&self.removed, &self.notify, expected, "Removed").await;
    }
}

#[derive(Debug)]
struct ProbeScorer(Arc<ProbeCounters>);

impl Lifecycle for ProbeScorer {
    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Membership])
    }

    fn on_membership(&self, change: &Membership<'_>) {
        match change {
            Membership::Snapshot(_) => {
                self.0.snapshots.fetch_add(1, Ordering::Release);
                self.0.notify.notify_waiters();
            }
            Membership::Added(_) => {
                self.0.added.fetch_add(1, Ordering::Release);
                self.0.notify.notify_waiters();
            }
            Membership::Removed(_) => {
                self.0.removed.fetch_add(1, Ordering::Release);
                self.0.notify.notify_waiters();
            }
            _ => {}
        }
    }
}

impl Scorer for ProbeScorer {
    fn name(&self) -> &'static str {
        "probe-scorer"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Needs::default()
    }
}

fn test_worker(url: &str, lane: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Http)
            .label("lane", lane)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embedded_gateway_shared_live_and_shadow_plugin_notifies_membership_once() {
    let served = ServedGrpcPlugin::start();
    let runtime = GrpcRuntime::new(&OpenDecisions::new()).expect("gRPC plugin runtime");
    let shared = served.load(&runtime, "shared-p");
    let live_only = served.load(&runtime, "live-only-p");
    let probe = ProbeCounters::new();

    let mut stages = StageRegistry::builtin();
    stages.plugin(&shared).expect("register shared plugin");
    stages
        .plugin(&live_only)
        .expect("register live-only plugin");
    let probe_ref = Arc::clone(&probe);
    stages
        .scorer("probe-scorer", move || {
            Box::new(ProbeScorer(Arc::clone(&probe_ref)))
        })
        .expect("register probe scorer");

    let doc: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
  live-only-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [live-only-p]
    pick: best
  shadowed:
    score: [shared-p, probe-scorer]
    pick: best
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: live-only
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("valid policy spec");

    let mut config = RouterConfig {
        grand_central: true,
        policy_spec: Some(doc),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;

    let app = Box::pin(AppContextBuilder::from_config_with_extensions(
        config,
        30,
        None,
        None,
        None,
        Some(stages),
    ))
    .await
    .expect("gateway starts")
    .build()
    .expect("app context builds");

    probe.wait_snapshots(2).await;
    assert_eq!(
        shared.stats().observed,
        1,
        "shared live+shadow plugin must observe initial Snapshot once in embedded gateway"
    );
    assert_eq!(
        live_only.stats().observed,
        1,
        "distinct live-only plugin must observe initial Snapshot once in embedded gateway"
    );

    app.worker_registry
        .register(test_worker("http://127.0.0.1:18001", "live"))
        .expect("register worker");

    probe.wait_added(2).await;
    assert_eq!(
        shared.stats().observed,
        2,
        "shared live+shadow plugin must observe Added once (1 snapshot + 1 add)"
    );
    assert_eq!(
        live_only.stats().observed,
        2,
        "distinct live-only plugin must observe Added once (1 snapshot + 1 add)"
    );

    assert!(app
        .worker_registry
        .remove_by_url("http://127.0.0.1:18001")
        .is_some());
    probe.wait_removed(2).await;
    assert_eq!(
        shared.stats().observed,
        3,
        "shared live+shadow plugin must observe Removed once (1 snapshot + 1 add + 1 remove)"
    );
    assert_eq!(
        live_only.stats().observed,
        3,
        "distinct live-only plugin must observe Removed once (1 snapshot + 1 add + 1 remove)"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embedded_gateway_live_reload_swapping_live_plugin_keeps_shared_deduplicated() {
    let served = ServedGrpcPlugin::start();
    let runtime = GrpcRuntime::new(&OpenDecisions::new()).expect("gRPC plugin runtime");
    let shared = served.load(&runtime, "shared-p");
    let live_a = served.load(&runtime, "live-a");
    let live_b = served.load(&runtime, "live-b");
    let probe = ProbeCounters::new();

    let mut stages = StageRegistry::builtin();
    stages.plugin(&shared).expect("register shared-p");
    stages.plugin(&live_a).expect("register live-a");
    stages.plugin(&live_b).expect("register live-b");
    let probe_ref = Arc::clone(&probe);
    stages
        .scorer("probe-scorer", move || {
            Box::new(ProbeScorer(Arc::clone(&probe_ref)))
        })
        .expect("register probe scorer");

    let doc_yaml = |live_plugin: &str| {
        format!(
            "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {{}}
  {live_plugin}: {{}}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [{live_plugin}]
    pick: best
  shadowed:
    score: [shared-p, probe-scorer]
    pick: best
bindings:
  - match: {{ model: \"small-*\" }}
    labels: [lane=live]
    profile: live-only
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: shadowed
    shadow: {{ labels: [lane=trial], percent: 100 }}
"
        )
    };
    let doc1: PolicySpec = serde_yaml::from_str(&doc_yaml("live-a")).expect("valid gen 1");
    let mut config = RouterConfig {
        grand_central: true,
        policy_spec: Some(doc1),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;

    let mut reload_stages = StageRegistry::builtin();
    reload_stages.plugin(&shared).expect("register shared-p");
    reload_stages.plugin(&live_a).expect("register live-a");
    reload_stages.plugin(&live_b).expect("register live-b");
    let reload_probe = Arc::clone(&probe);
    reload_stages
        .scorer("probe-scorer", move || {
            Box::new(ProbeScorer(Arc::clone(&reload_probe)))
        })
        .expect("register probe scorer");
    let reload_table = config.stage_table(Some(reload_stages));

    let app = Box::pin(AppContextBuilder::from_config_with_extensions(
        config.clone(),
        30,
        None,
        None,
        None,
        Some(stages),
    ))
    .await
    .expect("gateway starts")
    .build()
    .expect("app context builds");

    probe.wait_snapshots(2).await;
    app.worker_registry
        .register(test_worker("http://127.0.0.1:18011", "live"))
        .expect("register w1");
    probe.wait_added(2).await;
    assert_eq!(shared.stats().observed, 2);
    assert_eq!(live_a.stats().observed, 2);
    assert_eq!(live_b.stats().observed, 0);

    // Reload live engine swapping live-a -> live-b while shadow (for_copies) stays unchanged.
    let mut doc2: PolicySpec = serde_yaml::from_str(&doc_yaml("live-b")).expect("valid gen 2");
    doc2.generation = 2;
    let spec2 = config
        .hosted_policy(&doc2, &reload_table)
        .expect("valid reload spec");
    let engine = app.policy_registry.engine().expect("live engine");
    engine.apply(spec2).expect("apply gen 2");

    // Wait for the post-apply whole-registry read so no further snapshot runs on later ticks.
    probe.wait_snapshots(4).await;
    let base_added = probe.added.load(Ordering::Acquire);
    let shared_before = shared.stats().observed;
    let live_a_before = live_a.stats().observed;
    let live_b_before = live_b.stats().observed;

    for port in 18012..18017 {
        app.worker_registry
            .register(test_worker(&format!("http://127.0.0.1:{port}"), "live"))
            .expect("register worker");
    }
    probe.wait_added(base_added + 10).await;

    assert_eq!(
        live_a.stats().observed,
        live_a_before,
        "swapped-out live-a must receive no further membership events"
    );
    assert_eq!(
        live_b.stats().observed - live_b_before,
        5,
        "swapped-in live-b must observe each new worker once"
    );
    assert_eq!(
        shared.stats().observed - shared_before,
        5,
        "shared plugin must observe each new worker once across live and shadow after reload"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn embedded_gateway_same_registry_reload_retains_shared_plugin_without_reannouncing_worker() {
    let served = ServedGrpcPlugin::start();
    let runtime = GrpcRuntime::new(&OpenDecisions::new()).expect("gRPC plugin runtime");
    let shared = served.load(&runtime, "shared-p");
    let live_a = served.load(&runtime, "live-a");
    let live_b = served.load(&runtime, "live-b");
    let probe = ProbeCounters::new();

    let mut stages = StageRegistry::builtin();
    stages.plugin(&shared).expect("register shared-p");
    stages.plugin(&live_a).expect("register live-a");
    stages.plugin(&live_b).expect("register live-b");
    let probe_ref = Arc::clone(&probe);
    stages
        .scorer("probe-scorer", move || {
            Box::new(ProbeScorer(Arc::clone(&probe_ref)))
        })
        .expect("register probe scorer");

    let doc_yaml = |live_plugin: &str| {
        format!(
            "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {{}}
  {live_plugin}: {{}}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [{live_plugin}]
    pick: best
  shadowed:
    score: [shared-p, probe-scorer]
    pick: best
bindings:
  - match: {{ model: \"small-*\" }}
    labels: [lane=live]
    profile: live-only
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: shadowed
    shadow: {{ labels: [lane=trial], percent: 100 }}
"
        )
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let spec_path = dir.path().join("policy.yaml");
    let yaml1 = doc_yaml("live-a");
    std::fs::write(&spec_path, &yaml1).expect("write gen 1");
    let doc1: PolicySpec = serde_yaml::from_str(&yaml1).expect("valid gen 1");

    let mut config = RouterConfig {
        grand_central: true,
        policy_spec_path: Some(spec_path.display().to_string()),
        policy_spec: Some(doc1),
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;

    let app = Box::pin(AppContextBuilder::from_config_with_extensions(
        config,
        30,
        None,
        None,
        None,
        Some(stages),
    ))
    .await
    .expect("gateway starts")
    .build()
    .expect("app context builds");

    probe.wait_snapshots(2).await;
    app.worker_registry
        .register(test_worker("http://127.0.0.1:18021", "live"))
        .expect("register w1");
    probe.wait_added(2).await;
    assert_eq!(shared.stats().observed, 2);
    assert_eq!(live_a.stats().observed, 2);
    assert_eq!(live_b.stats().observed, 0);
    let snapshots_before = probe.snapshots.load(Ordering::Acquire);
    let added_before = probe.added.load(Ordering::Acquire);

    // Atomically replace the watched spec file so the gateway reloads with its startup registry.
    let staged = dir.path().join("staged.yaml");
    std::fs::write(&staged, doc_yaml("live-b")).expect("write staged gen 2");
    std::fs::rename(&staged, &spec_path).expect("rename gen 2 into place");

    let engine = app.policy_registry.engine().expect("live engine");
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if engine.spec().generation() >= 2 && live_b.stats().observed >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("same-registry reload applies gen 2 and notifies live-b");

    // Wait for the single post-apply registry refresh scheduled by `apply` so assertions are race-free.
    probe.wait_snapshots(snapshots_before + 1).await;

    assert_eq!(
        probe.added.load(Ordering::Acquire),
        added_before,
        "retained shadowed profile must not be rebuilt or re-announced the existing worker on reload"
    );
    assert_eq!(
        probe.snapshots.load(Ordering::Acquire),
        snapshots_before + 1,
        "unchanged shadowed profile must receive only the single post-apply refresh snapshot"
    );
    assert_eq!(
        live_b.stats().observed,
        3,
        "newly added live-b must receive Added(w1), reload catch-up Snapshot, and post-apply refresh Snapshot"
    );
    assert_eq!(
        shared.stats().observed,
        3,
        "retained shared-p must receive only the post-apply refresh snapshot across live and shadow"
    );

    for port in 18022..18027 {
        app.worker_registry
            .register(test_worker(&format!("http://127.0.0.1:{port}"), "live"))
            .expect("register worker");
    }
    probe.wait_added(added_before + 10).await;

    assert_eq!(
        live_a.stats().observed,
        2,
        "swapped-out live-a must receive no further membership events"
    );
    assert_eq!(
        live_b.stats().observed,
        8,
        "swapped-in live-b must observe reload catch-up, refresh snapshot, and each new worker once"
    );
    assert_eq!(
        shared.stats().observed,
        8,
        "retained shared-p must observe refresh snapshot and each new worker once across live and shadow"
    );
}
