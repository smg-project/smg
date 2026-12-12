//! The start of the rules of `grpcs://` workers: the starts that are
//! refused, and the one that has nothing to start. A start that passes sets
//! the dial of the whole process, so it is tested where a process is the
//! test's own: with the gateway's `grpcs://` routing tests.
//!
//! The wait that puts back a worker whose health checks are off
//! ([`readmit`]) is tested here over a scripted engine: its cases are
//! orders of events that no real handshake gives on demand.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::Duration,
};

use async_trait::async_trait;
use openai_protocol::{
    model_card::ModelCard,
    worker::{ProfileOptions, WorkerLoadResponse, WorkerStatus},
};
use smg_grpc_client::common_proto::KvEventBatch;
use smg_worker::{
    connection::engine::{AdminAnswer, EngineConnection, HealthAnswer},
    identity::basic::{ConnectionMode, Worker, WorkerType},
    registry::WorkerId,
    test_support::{no_health_check, NoEngine},
};
use tokio::sync::Notify;

use super::{demote_refused, put_back, Dialled, WorkerPeerRules};
use crate::{
    config::{PeerRules, RouterConfig, WorkerTlsCaSource, WorkerTlsSourcePaths},
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
};

/// A configuration whose three TLS files are under `directory`, with
/// `names` as the names of its workers.
fn config_with(directory: &std::path::Path, names: &[&str]) -> RouterConfig {
    let path = |name: &str| directory.join(name).to_string_lossy().into_owned();
    RouterConfig {
        worker_tls_source_paths: Some(Box::new(WorkerTlsSourcePaths {
            client_cert_path: Some(path("client.pem")),
            client_key_path: Some(path("client-key.pem")),
            ca_certs: vec![WorkerTlsCaSource::new(path("ca.pem"), b"ca")],
            peer_rules: PeerRules {
                names: names.iter().map(|name| (*name).to_string()).collect(),
                ..PeerRules::default()
            },
        })),
        ..RouterConfig::default()
    }
}

#[tokio::test]
async fn a_configuration_without_the_dial_starts_no_rules() {
    let plain = WorkerPeerRules::start(&RouterConfig::default()).expect("nothing to start");
    assert!(plain.is_none());

    // The three files without a name are the HTTP workers' mTLS alone.
    let directory = tempfile::tempdir().expect("a directory");
    let no_name = WorkerPeerRules::start(&config_with(directory.path(), &[]))
        .expect("nothing to start without a name");
    assert!(no_name.is_none());
}

#[tokio::test]
async fn files_that_do_not_read_refuse_the_start() {
    let directory = tempfile::tempdir().expect("a directory");
    let config = config_with(directory.path(), &["spiffe://example/engine/{model}"]);

    let missing = WorkerPeerRules::start(&config).expect_err("no file is there");
    assert!(
        missing.starts_with("the TLS files of grpcs:// workers: "),
        "{missing}"
    );
    assert!(missing.contains("client.pem"), "{missing}");

    for name in ["client.pem", "client-key.pem", "ca.pem"] {
        std::fs::write(directory.path().join(name), b"no certificate").expect("a file");
    }
    let unreadable = WorkerPeerRules::start(&config).expect_err("no file holds a certificate");
    assert!(
        unreadable.starts_with("the TLS files of grpcs:// workers: "),
        "{unreadable}"
    );
}

#[tokio::test]
async fn a_name_that_is_no_rule_refuses_the_start() {
    let directory = tempfile::tempdir().expect("a directory");
    let config = config_with(directory.path(), &["spiffe://example/*/engine"]);
    let refused = WorkerPeerRules::start(&config).expect_err("a star inside the name");
    assert!(refused.starts_with("--worker-peer-names: "), "{refused}");
}

/// The connection of a worker to its engine, as a case scripts it: whether
/// this side refuses the engine's certificate as things stand, and whether
/// a handshake with it passes the rules in use.
#[derive(Clone, Default)]
struct Engine(Arc<Script>);

#[derive(Default)]
struct Script {
    refusal: Mutex<Option<&'static str>>,
    passes: AtomicBool,
    dials: AtomicUsize,
}

impl Engine {
    /// An engine the rules refuse: its connection was closed for it, and
    /// its next handshake does not pass.
    fn refused() -> Self {
        let engine = Self::default();
        engine.refuse();
        engine
    }

    /// A read of the files refuses the engine.
    fn refuse(&self) {
        self.0.passes.store(false, Ordering::Release);
        self.stand(Some("denied"));
    }

    /// The rules admit the engine again: its next handshake passes.
    fn admit(&self) {
        self.0.passes.store(true, Ordering::Release);
    }

    fn stand(&self, refusal: Option<&'static str>) {
        *self
            .0
            .refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = refusal;
    }

    fn dials(&self) -> usize {
        self.0.dials.load(Ordering::Acquire)
    }
}

#[async_trait]
impl EngineConnection for Engine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    fn peer_refusal(&self) -> Option<&'static str> {
        *self
            .0
            .refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// A health call dials. A handshake that passes clears the refusal, as
    /// the channel's does, and the engine then refuses the call itself:
    /// its method list for the gateway holds no health check.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        self.0.dials.fetch_add(1, Ordering::AcqRel);
        if !self.0.passes.load(Ordering::Acquire) {
            return Err(tonic::Status::unavailable(
                "the engine's certificate is refused",
            ));
        }
        self.stand(None);
        Err(tonic::Status::permission_denied(
            "the gateway may not call the health check",
        ))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        NoEngine.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.server_labels().await
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        NoEngine.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_load_records(
        &self,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        NoEngine.subscribe_load_records().await
    }
}

/// A gRPC worker over `engine` whose health checks are off.
fn unchecked_worker(engine: &Engine) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("model"))
            .health_config(no_health_check())
            .engine_connection(engine.clone())
            .build(),
    )
}

/// A registry whose one worker is ready, over `engine`, with its health
/// checks off: no probe moves it.
fn registry_over(engine: &Engine) -> (Arc<WorkerRegistry>, WorkerId, Arc<dyn Worker>) {
    let worker = unchecked_worker(engine);
    let registry = Arc::new(WorkerRegistry::new());
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the registry's first worker");
    registry.transition_status(&id, WorkerStatus::Ready);
    assert_eq!(worker.status(), WorkerStatus::Ready);
    (registry, id, worker)
}

/// The time between two dials of `worker` by the wait that puts it back.
fn every(worker: &Arc<dyn Worker>) -> Duration {
    Duration::from_secs(worker.metadata().health_config.check_interval_secs.max(1))
}

/// Whether `worker` is ready `within` that time, on the test's clock.
async fn is_put_back(worker: &Arc<dyn Worker>, within: Duration) -> bool {
    tokio::time::timeout(within, async {
        while worker.status() != WorkerStatus::Ready {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok()
}

/// A worker whose health checks are off is put back by the first handshake
/// that passes, whatever its engine then answers: here the engine refuses
/// the health call itself. The worker is back at that handshake, and not
/// one interval later. While this side refuses the engine's certificate,
/// each dial leaves the worker out.
#[tokio::test(start_paused = true)]
async fn a_handshake_that_passes_puts_the_worker_back_whatever_its_engine_answers() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let changed = Arc::new(Notify::new());
    demote_refused(&registry, &changed);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    assert!(!is_put_back(&worker, 5 * every(&worker)).await);
    assert!(engine.dials() >= 2, "{} dials", engine.dials());

    // The rules change, which wakes the wait: its one dial passes.
    let dials = engine.dials();
    engine.admit();
    changed.notify_waiters();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "the worker stayed out after a handshake that passed"
    );
    assert_eq!(engine.dials(), dials + 1);
    assert_eq!(worker.peer_refusal(), None);
}

/// The mesh raises the revision of a worker in place while the wait runs,
/// and the worker goes on as it is: the wait follows the worker, and puts
/// it back.
#[tokio::test(start_paused = true)]
async fn a_worker_whose_revision_is_raised_in_place_is_still_put_back() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let changed = Arc::new(Notify::new());
    demote_refused(&registry, &changed);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(engine.dials() >= 1, "the wait runs");

    worker.raise_revision_to(worker.revision() + 7);
    engine.admit();
    assert!(
        is_put_back(&worker, 2 * every(&worker)).await,
        "the wait gave the worker up at its new revision"
    );
}

/// Another worker laid in the place of the one that waits ends the wait:
/// its connection is its own, and was not judged here.
#[tokio::test(start_paused = true)]
async fn a_worker_laid_in_the_place_of_the_one_that_waits_is_left_alone() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let changed = Arc::new(Notify::new());
    demote_refused(&registry, &changed);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);

    let other = unchecked_worker(&Engine::default());
    assert!(registry.replace(&id, Arc::clone(&other)));
    registry.transition_status(&id, WorkerStatus::NotReady);
    engine.admit();
    changed.notify_waiters();
    assert!(!is_put_back(&other, 5 * every(&other)).await);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
}

/// A read of the files refuses the worker again while it is dialled: the
/// dial passed under the rules of before, and the refusal stands by the
/// time the worker's lock is taken. The worker waits on. With no refusal
/// by then it is put back, and a worker that is ready is moved no more.
#[test]
fn a_worker_refused_again_while_it_was_dialled_waits_on() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    registry.transition_status(&id, WorkerStatus::NotReady);

    // The dial passed: no refusal stands when the step begins.
    engine.stand(None);
    let dialled = registry.with_another_write_before_the_lock(
        |registry| put_back(registry, &id, &worker),
        |_| engine.refuse(),
    );
    assert_eq!(dialled, Dialled::Waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    engine.stand(None);
    assert_eq!(put_back(&registry, &id, &worker), Dialled::PutBack);
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert_eq!(put_back(&registry, &id, &worker), Dialled::Moved);
}
