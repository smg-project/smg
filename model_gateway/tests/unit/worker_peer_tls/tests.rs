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
        mpsc, Arc, Mutex, PoisonError,
    },
    thread,
    time::Duration,
};

use async_trait::async_trait;
use openai_protocol::{
    model_card::ModelCard,
    worker::{ProfileOptions, WorkerLoadResponse, WorkerStatus},
};
use smg_grpc_client::common_proto::KvEventBatch;
use smg_worker::{
    connection::engine::{AdminAnswer, EngineConnection, HealthAnswer, LoadRecordStream},
    identity::basic::{ConnectionMode, Worker, WorkerType},
    registry::WorkerId,
    runtime::StallReason,
    test_support::{no_health_check, NoEngine},
};
use tokio::sync::{watch, Notify};
use tracing_test::traced_test;

use super::{
    demote_if_refused, demote_refused, interval_of, keep_refused_out, put_back, readmit, Dialled,
    Waits, WorkerPeerRules,
};
use crate::{
    config::{PeerRules, RouterConfig, WorkerTlsCaSource, WorkerTlsSourcePaths},
    routers::{
        common::{
            placement::{
                miss_failure, PlacementFailure, SingleMiss, Unnamed, NO_TRUSTED_WORKERS_CODE,
            },
            snapshot::WorkerRegistry,
        },
        error,
        grpc::backend_client::BasicWorkerBuilder,
    },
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
/// this side refuses the engine's certificate as things stand, whether a
/// handshake with it passes the rules in use, and whether the engine then
/// serves the gateway.
#[derive(Clone, Default)]
struct Engine(Arc<Script>);

#[derive(Default)]
struct Script {
    refusal: Mutex<Option<&'static str>>,
    passes: AtomicBool,
    dials: AtomicUsize,
    /// Whether a dial waits for [`Engine::let_go`] before it answers.
    held: AtomicBool,
    let_go: Notify,
    /// Whether the next dial panics.
    panics: AtomicBool,
    /// Whether the next look at the refusal clears it.
    cleared_at_a_look: AtomicBool,
    /// Whether the engine refuses the gateway's certificate.
    refuses_the_gateway: AtomicBool,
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

    /// From here on a dial waits for [`Self::let_go`] before it answers.
    fn hold(&self) {
        self.0.held.store(true, Ordering::Release);
    }

    /// Lets the dial that waits answer, and holds no dial after it.
    fn let_go(&self) {
        self.0.held.store(false, Ordering::Release);
        self.0.let_go.notify_one();
    }

    /// The next dial panics, and the dials after it answer again.
    fn panic_at_the_next_dial(&self) {
        self.0.panics.store(true, Ordering::Release);
    }

    /// The next look at the refusal finds it, and the looks after it find
    /// none: a handshake passes in the moment after that look.
    fn admit_after_the_next_look(&self) {
        self.0.cleared_at_a_look.store(true, Ordering::Release);
    }

    /// Whether the engine refuses the gateway's certificate from here on.
    /// Its rules are its own: this side's handshake passes all the same,
    /// and the engine ends the connection under the call.
    fn refuse_the_gateway(&self, refuses: bool) {
        self.0.refuses_the_gateway.store(refuses, Ordering::Release);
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
        let mut refusal = self
            .0
            .refusal
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.0.cleared_at_a_look.swap(false, Ordering::AcqRel) {
            refusal.take()
        } else {
            *refusal
        }
    }

    /// A health call dials. A handshake that passes clears the refusal, as
    /// the channel's does. An engine that refuses the gateway then ends
    /// the connection under the call. One that serves it refuses the call
    /// itself: its method list for the gateway holds no health check.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        self.0.dials.fetch_add(1, Ordering::AcqRel);
        assert!(
            !self.0.panics.swap(false, Ordering::AcqRel),
            "the dial panics, as the case asked"
        );
        // A handshake is judged by the rules in use when it runs: a held
        // dial answers by the rules of its start.
        let passes = self.0.passes.load(Ordering::Acquire);
        if self.0.held.load(Ordering::Acquire) {
            self.0.let_go.notified().await;
        }
        if !passes {
            return Err(tonic::Status::unavailable(
                "the engine's certificate is refused",
            ));
        }
        self.stand(None);
        if self.0.refuses_the_gateway.load(Ordering::Acquire) {
            return Err(tonic::Status::unavailable(
                "the connection was closed under the call",
            ));
        }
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

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        NoEngine.subscribe_load_records().await
    }
}

/// A gRPC worker over `engine` whose health checks are off.
fn unchecked_worker(engine: &Engine) -> Arc<dyn Worker> {
    unchecked_worker_stated(engine, WorkerStatus::Pending)
}

/// [`unchecked_worker`], built with `status`: an update builds the worker
/// it lays in another's place with the status it means it to have.
fn unchecked_worker_stated(engine: &Engine, status: WorkerStatus) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("model"))
            .health_config(no_health_check())
            .engine_connection(engine.clone())
            .status(status)
            .build(),
    )
}

/// An update of a worker whose health checks are off, as the registry makes
/// it: `updated` is laid in the place of `replaced` and stated ready under
/// the worker's lock. One `Replaced` event says it, the worker ready in it.
fn update(
    registry: &WorkerRegistry,
    id: &WorkerId,
    replaced: &Arc<dyn Worker>,
    updated: &Arc<dyn Worker>,
) {
    let revision = replaced.revision();
    assert!(registry.replace_claiming_local(id, Arc::clone(updated), revision));
}

/// Starts the watch that takes out a worker stated ready while refused
/// ([`keep_refused_out`]), as [`super::follow`] does. The rules live for as
/// long as the sender returned does.
fn watched(registry: &Arc<WorkerRegistry>) -> (Arc<Waits>, tokio::task::JoinHandle<()>) {
    watched_over(registry, &watch::Sender::new(()))
}

/// [`watched`], told by `backs` of each back that is refused as it is made
/// where the watch [`super::follow`] starts is told by the process's own.
#[expect(
    clippy::disallowed_methods,
    reason = "the watch is the test's own: it ends with the rules, or the test aborts it"
)]
fn watched_over(
    registry: &Arc<WorkerRegistry>,
    backs: &watch::Sender<()>,
) -> (Arc<Waits>, tokio::task::JoinHandle<()>) {
    let waits = Arc::new(Waits::new());
    let watch = tokio::spawn(keep_refused_out(
        registry.subscribe_events(),
        backs.subscribe(),
        Arc::downgrade(registry),
        Arc::downgrade(&waits),
        waits.changed.subscribe(),
    ));
    (waits, watch)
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

/// A worker whose health checks are off is put back by the first call its
/// engine answers over a handshake that passes, whatever the answer: here
/// the engine refuses the health call itself. The worker is back at that
/// call, and not one interval later. While this side refuses the engine's
/// certificate, each dial leaves the worker out.
#[tokio::test(start_paused = true)]
async fn a_handshake_that_passes_puts_the_worker_back_whatever_its_engine_answers() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    assert!(!is_put_back(&worker, 5 * every(&worker)).await);
    assert!(engine.dials() >= 2, "{} dials", engine.dials());

    // The rules change, which wakes the wait: its one dial passes.
    let dials = engine.dials();
    engine.admit();
    waits.rules_changed();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "the worker stayed out after a handshake that passed"
    );
    assert_eq!(engine.dials(), dials + 1);
    assert_eq!(worker.peer_refusal(), None);
}

/// A dial that this side refuses fails as a lost connection does, for
/// whoever dialled: the worker's event stream and its load poll among them.
/// So a refusal of a few seconds leaves the worker vetoed as unreachable.
/// The answer that puts the worker back ends that veto, or the worker
/// would be ready and never chosen: this engine sends nothing unasked and
/// refuses the gateway's health call, so nothing else is heard from it. The
/// same holds where another's handshake passed first: the wait finds no
/// refusal, and asks the engine all the same.
#[tokio::test(start_paused = true)]
async fn a_worker_put_back_is_no_longer_vetoed_as_unreachable() {
    for passed_at_anothers_dial in [false, true] {
        let engine = Engine::refused();
        let (registry, _id, worker) = registry_over(&engine);
        let waits = Arc::new(Waits::new());
        demote_refused(&registry, &waits);
        assert!(!is_put_back(&worker, 2 * every(&worker)).await);
        assert!(worker.set_stall(Some(StallReason::Unreachable)));
        assert!(!worker.is_available());

        let dials = engine.dials();
        engine.admit();
        if passed_at_anothers_dial {
            engine.stand(None);
        }
        waits.rules_changed();
        assert!(is_put_back(&worker, every(&worker) / 2).await);
        assert_eq!(engine.dials() - dials, 1);
        assert_eq!(
            worker.stall_reason(),
            None,
            "the veto the refused dials left outlived the refusal"
        );
        assert!(worker.is_available());
    }
}

/// This side's rules pass the engine again, and the engine refuses the
/// gateway: its own rules ask for another certificate. In TLS 1.3 this
/// side's handshake passes all the same, and clears the refusal. The engine
/// ends the connection under the call, which fails as a lost connection
/// does. Nothing was heard from the engine: the worker stays out and
/// vetoed, and is asked again at each round. The first call the engine
/// answers puts the worker back and ends the veto.
#[tokio::test(start_paused = true)]
async fn an_engine_that_refuses_the_gateway_leaves_its_worker_out_until_it_answers() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    engine.admit();
    engine.refuse_the_gateway(true);
    let dials = engine.dials();
    waits.rules_changed();
    assert!(
        !is_put_back(&worker, 3 * every(&worker)).await,
        "the worker is back in service, and its engine serves the gateway no call"
    );
    assert_eq!(worker.peer_refusal(), None, "this side's handshake passed");
    assert!(engine.dials() - dials >= 3, "the engine is asked again");
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));

    // The engine's rules are corrected: no file of this side changes, and
    // the wait's next round finds the answer.
    engine.refuse_the_gateway(false);
    assert!(is_put_back(&worker, 2 * every(&worker)).await);
    assert_eq!(worker.stall_reason(), None);
    assert!(worker.is_available());
}

/// The mesh states the worker ready while the wait's call runs, after a
/// handshake passed at another's dial. The engine then answers the wait.
/// The worker is the wait's no more, and the status is the mesh's word.
/// The answer is heard all the same: it ends the veto the refused dials
/// left, which nothing else would end for an engine that sends nothing
/// unasked.
#[tokio::test(start_paused = true)]
async fn an_answer_ends_the_veto_of_a_worker_another_put_in_service() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    // The wait's call is held on its way.
    let dials = engine.dials();
    engine.admit();
    engine.hold();
    waits.rules_changed();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(engine.dials() - dials, 1);

    // Another's handshake passes, and the mesh's pass states the worker
    // ready, before the engine answers the wait.
    engine.stand(None);
    registry.transition_status(&id, WorkerStatus::Ready);
    assert!(!worker.is_available(), "ready, and vetoed still");
    engine.let_go();
    tokio::time::sleep(Duration::from_millis(10)).await;

    assert_eq!(
        worker.stall_reason(),
        None,
        "the engine answered, and its worker is vetoed as unreachable still"
    );
    assert!(worker.is_available());
    assert!(
        waits.waiting.lock().is_empty(),
        "the wait goes on over a worker another put in service"
    );
}

/// A handshake passes this side's rules, and the engine gives no answer:
/// it refuses the gateway. The mesh then states the worker ready at its
/// next pass, as its owner calls it healthy. Nothing refuses the worker,
/// and the veto of the refused dials stands: this engine sends nothing
/// unasked, so nothing else ends it. The wait asks on, and writes no
/// status. The first call the engine answers ends the veto, and the wait.
#[tokio::test(start_paused = true)]
async fn a_worker_another_puts_in_service_before_its_engine_answers_is_asked_on() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    // The handshake passes, and the call gets no answer.
    engine.admit();
    engine.refuse_the_gateway(true);
    waits.rules_changed();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(worker.peer_refusal(), None, "this side's handshake passed");
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    // The mesh's pass.
    registry.transition_status(&id, WorkerStatus::Ready);
    let dials = engine.dials();
    tokio::time::sleep(3 * every(&worker)).await;
    assert!(
        engine.dials() - dials >= 3,
        "the wait ended on a worker whose engine has not answered: {} calls",
        engine.dials() - dials
    );
    assert_eq!(worker.stall_reason(), Some(StallReason::Unreachable));
    assert!(!worker.is_available(), "ready, and vetoed still");

    // The engine's rules are corrected: the next round finds the answer.
    engine.refuse_the_gateway(false);
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    assert_eq!(
        worker.stall_reason(),
        None,
        "the engine answered, and its worker is vetoed as unreachable still"
    );
    assert!(worker.is_available());
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert!(
        waits.waiting.lock().is_empty(),
        "the wait goes on past its engine's answer"
    );
}

/// As above, and the mesh takes the worker out for its health before the
/// engine answers. The status is the mesh's word by then: the answer ends
/// the veto and the wait, and puts no worker back.
#[tokio::test(start_paused = true)]
async fn a_worker_the_mesh_takes_out_before_its_engine_answers_is_not_put_back() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    engine.admit();
    engine.refuse_the_gateway(true);
    waits.rules_changed();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(worker.peer_refusal(), None, "this side's handshake passed");

    // The mesh's pass, and a round of the wait, which finds the worker in
    // service by another's word.
    registry.transition_status(&id, WorkerStatus::Ready);
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    // The owner calls the worker unhealthy.
    registry.transition_status(&id, WorkerStatus::NotReady);

    engine.refuse_the_gateway(false);
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    assert_eq!(
        worker.stall_reason(),
        None,
        "the engine answered, and its worker is vetoed as unreachable still"
    );
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "the engine's answer undid the mesh's word"
    );
    assert!(waits.waiting.lock().is_empty());
}

/// A handshake passes and the engine gives no answer. An update then lays
/// another worker in the place of the one that waits, over the same
/// connection, and states it ready: its health checks are off. That worker
/// takes on the runtime of the one it replaces, and with it the veto of the
/// refused dials. The wait passes to it: its engine is asked on, and the
/// answer ends the veto.
#[tokio::test(start_paused = true)]
async fn a_worker_laid_in_the_place_of_one_that_waits_is_asked_in_its_stead() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let (waits, _watch) = watched(&registry);
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));

    engine.admit();
    engine.refuse_the_gateway(true);
    waits.rules_changed();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(worker.peer_refusal(), None, "this side's handshake passed");

    // The update.
    let updated = unchecked_worker_stated(&engine, WorkerStatus::Ready);
    update(&registry, &id, &worker, &updated);
    drop(worker);
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(updated.status(), WorkerStatus::Ready, "nothing refuses it");
    assert_eq!(
        updated.stall_reason(),
        Some(StallReason::Unreachable),
        "the two share their runtime"
    );

    let dials = engine.dials();
    tokio::time::sleep(2 * every(&updated)).await;
    assert!(
        engine.dials() > dials,
        "no wait asks the worker laid in the place of the one that waited"
    );
    assert_eq!(updated.stall_reason(), Some(StallReason::Unreachable));

    engine.refuse_the_gateway(false);
    tokio::time::sleep(every(&updated) + Duration::from_millis(10)).await;
    assert_eq!(
        updated.stall_reason(),
        None,
        "the engine answered, and its worker is vetoed as unreachable still"
    );
    assert!(updated.is_available());
    assert_eq!(updated.status(), WorkerStatus::Ready);
    assert!(waits.waiting.lock().is_empty());
}

/// An update lays another worker in the place of the one that waits while
/// the wait's call runs: one that serves over a connection of its own, as a
/// worker of other models does. It takes on the runtime of the worker it
/// replaces, and with it the veto of the refused dials. The answer that
/// then comes over the replaced worker's connection says nothing of the
/// connection the requests will use: the veto stands, until the engine
/// answers over that one.
#[tokio::test(start_paused = true)]
async fn an_answer_over_a_replaced_workers_connection_ends_no_veto_of_the_one_that_stands() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(worker.set_stall(Some(StallReason::Unreachable)));
    tokio::time::sleep(Duration::from_millis(10)).await;

    // The wait's call is held on its way.
    let dials = engine.dials();
    engine.admit();
    engine.hold();
    waits.rules_changed();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(engine.dials() - dials, 1);

    // The update: its own connection passes this side's rules, and its
    // engine gives the gateway no answer over it.
    let its_engine = Engine::default();
    its_engine.admit();
    its_engine.refuse_the_gateway(true);
    let updated = unchecked_worker_stated(&its_engine, WorkerStatus::Ready);
    update(&registry, &id, &worker, &updated);
    assert_eq!(
        updated.stall_reason(),
        Some(StallReason::Unreachable),
        "the two share their runtime"
    );

    engine.let_go();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(
        updated.stall_reason(),
        Some(StallReason::Unreachable),
        "an answer over the replaced worker's connection ended the veto of the one that stands"
    );
    assert!(!updated.is_available());

    // The wait passed to the worker that stands, and its own engine's
    // answer is the one that counts.
    its_engine.refuse_the_gateway(false);
    tokio::time::sleep(every(&updated) + Duration::from_millis(10)).await;
    assert_eq!(updated.stall_reason(), None);
    assert!(updated.is_available());
    assert!(waits.waiting.lock().is_empty());
}

/// A round that gets no answer says why. While this side refuses the
/// engine's certificate, the warning that took the worker out said it, and
/// the rounds warn no more. Once a handshake passes and the engine gives no
/// answer, one warning says so, with the reason, however many rounds
/// follow: an operator tells an engine that does not answer the gateway
/// from a certificate that is refused still.
#[tokio::test(start_paused = true)]
#[traced_test]
async fn an_engine_that_gives_no_answer_is_said_once() {
    const SAID: &str = "its engine gave the gateway no answer";
    let warnings = |lines: &[&str]| {
        lines
            .iter()
            .filter(|line| line.contains("WARN") && line.contains(SAID))
            .count()
    };
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    registry.transition_status(&id, WorkerStatus::NotReady);
    let waits = Arc::new(Waits::new());
    let counted = waits.begins(&id, &worker).expect("the worker's wait");
    // The wait runs in this task: its lines are this case's own.
    let wait = readmit(
        Arc::downgrade(&registry),
        Arc::downgrade(&worker),
        counted,
        waits.changed.subscribe(),
        interval_of(&worker),
    );
    tokio::pin!(wait);
    let rounds = 3 * every(&worker) + Duration::from_millis(10);

    // Refused still: each round dials, and none warns.
    assert!(tokio::time::timeout(rounds, &mut wait).await.is_err());
    assert_eq!(engine.dials(), 3);
    logs_assert(|lines| match warnings(lines) {
        0 => Ok(()),
        said => Err(format!("said {said} times of a certificate refused still")),
    });

    // The handshake passes, and the engine ends the connection under each
    // call.
    engine.admit();
    engine.refuse_the_gateway(true);
    assert!(tokio::time::timeout(rounds, &mut wait).await.is_err());
    assert_eq!(engine.dials(), 6);
    logs_assert(|lines| match warnings(lines) {
        1 => Ok(()),
        said => Err(format!(
            "said {said} times over three rounds with no answer"
        )),
    });
    assert!(
        logs_contain("the connection was closed under the call"),
        "the warning names no reason"
    );
}

/// The mesh raises the revision of a worker in place while the wait runs,
/// and the worker goes on as it is: the wait follows the worker, and puts
/// it back.
#[tokio::test(start_paused = true)]
async fn a_worker_whose_revision_is_raised_in_place_is_still_put_back() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);
    assert!(engine.dials() >= 1, "the wait runs");

    worker.raise_revision_to(worker.revision() + 7);
    engine.admit();
    assert!(
        is_put_back(&worker, 2 * every(&worker)).await,
        "the wait gave the worker up at its new revision"
    );
}

/// Another worker laid in the place of the one that waits is put back by
/// no wait: its connection is its own, and whoever laid it there stated its
/// status. Its engine is asked in the other's stead until it answers, and
/// the answer writes no status.
#[tokio::test(start_paused = true)]
async fn a_worker_laid_in_the_place_of_the_one_that_waits_is_left_alone() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert!(!is_put_back(&worker, 2 * every(&worker)).await);

    let its_engine = Engine::default();
    let other = unchecked_worker(&its_engine);
    assert!(registry.replace(&id, Arc::clone(&other)));
    registry.transition_status(&id, WorkerStatus::NotReady);
    engine.admit();
    its_engine.admit();
    waits.rules_changed();
    assert!(!is_put_back(&other, 5 * every(&other)).await);
    assert_eq!(
        its_engine.dials(),
        1,
        "asked until its engine answered, and no more"
    );
    assert_eq!(worker.status(), WorkerStatus::NotReady);
}

/// The rules change while the wait dials. That dial began under the rules
/// of before and leaves the worker out. The wait was told of the change
/// all the same: it dials again at once, and does not sleep an interval
/// first.
#[tokio::test(start_paused = true)]
async fn a_change_of_the_rules_during_a_dial_is_heard_when_the_dial_is_over() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    // The wait's first dial comes at its interval, and is held there.
    engine.hold();
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    assert_eq!(engine.dials(), 1);

    // The files are corrected while that dial runs.
    engine.admit();
    waits.rules_changed();
    engine.let_go();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "the wait slept an interval over a change that came while it dialled"
    );
    assert_eq!(engine.dials(), 2);
}

/// An update of a worker whose health checks are off lays a ready worker
/// in its place, over the same connection, and states it ready, whatever
/// the worker was. The rules took this worker out for its certificate, and
/// they refuse it still: the worker that stands in its place is taken out
/// again, and the wait goes on over that one.
#[tokio::test(start_paused = true)]
async fn a_refused_worker_an_update_states_ready_is_taken_out_again() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let (waits, _watch) = watched(&registry);
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    let updated = unchecked_worker_stated(&engine, WorkerStatus::Ready);
    update(&registry, &id, &worker, &updated);
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(
        updated.status(),
        WorkerStatus::NotReady,
        "an update put a worker the rules refuse back into routing"
    );

    // The same again where the worker is stated ready in place.
    registry.transition_status(&id, WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(updated.status(), WorkerStatus::NotReady);

    // The wait goes on over the worker that stands now.
    engine.admit();
    waits.rules_changed();
    assert!(
        is_put_back(&updated, every(&updated) / 2).await,
        "no wait dials the worker the update laid in the place of the one that waited"
    );
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(
        updated.status(),
        WorkerStatus::Ready,
        "a worker that passes stays in"
    );
}

/// The gateway makes its own client for an engine behind a host's
/// connection under the first request, and finds there that the rules
/// refuse the engine. The worker was ready and stays so by the registry: no
/// event says the refusal. The watch is told of it, and the worker is taken
/// out and dialled until a handshake passes.
#[tokio::test(start_paused = true)]
async fn a_worker_whose_engine_is_refused_under_a_request_is_taken_out() {
    let engine = Engine::default();
    let (registry, _id, worker) = registry_over(&engine);
    let backs = watch::Sender::new(());
    let (waits, _watch) = watched_over(&registry, &backs);

    engine.refuse();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::Ready,
        "nothing told the watch yet"
    );
    backs.send_replace(());
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "a worker refused as its client was made stayed in routing"
    );

    engine.admit();
    waits.rules_changed();
    assert!(is_put_back(&worker, every(&worker) / 2).await);
}

/// A worker that passes is left where it is stated ready, and the watch
/// ends with the rules: it holds nothing of them.
#[tokio::test(start_paused = true)]
async fn the_watch_of_the_registry_leaves_a_worker_that_passes_and_ends_with_the_rules() {
    let engine = Engine::default();
    let (registry, id, worker) = registry_over(&engine);
    let (waits, watch) = watched(&registry);
    registry.transition_status(&id, WorkerStatus::NotReady);
    registry.transition_status(&id, WorkerStatus::Ready);
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert_eq!(engine.dials(), 0);

    drop(waits);
    tokio::time::timeout(Duration::from_secs(1), watch)
        .await
        .expect("the watch outlived the rules")
        .expect("the watch ended in a panic");
}

/// The mesh states a worker ready at each of its passes, for as long as the
/// gateway that owns the worker calls it healthy, and the worker is taken
/// out each time. One wait dials it through all of that, at its own
/// interval: no wait more for each pass, and none begun anew.
#[tokio::test(start_paused = true)]
async fn a_refused_worker_stated_ready_at_every_pass_has_one_wait() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let (waits, _watch) = watched(&registry);
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    for pass in 0..20 {
        registry.transition_status(&id, WorkerStatus::Ready);
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(worker.status(), WorkerStatus::NotReady, "after pass {pass}");
    }
    assert_eq!(engine.dials(), 0, "no interval is over yet");

    // One interval after the worker was first taken out, and one dial.
    tokio::time::sleep(every(&worker)).await;
    assert_eq!(
        engine.dials(),
        1,
        "the engine is dialled by a wait for each pass"
    );

    // The wait dials on at its interval, and puts the worker back.
    engine.admit();
    assert!(
        is_put_back(&worker, every(&worker)).await,
        "no wait dials the worker at its interval"
    );
    assert_eq!(engine.dials(), 2);
}

/// A wait may wake in the moment between the turn that states its worker
/// ready and the look that takes the worker out again. This side refuses
/// the certificate still, so the worker is the wait's still: the wait
/// dials, and does not end there with its dial undone.
#[tokio::test(start_paused = true)]
async fn a_wait_that_wakes_on_a_worker_stated_ready_and_refused_still_goes_on() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);

    // No watch runs here: the worker stays as the turn left it.
    registry.transition_status(&id, WorkerStatus::Ready);
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    assert_eq!(
        engine.dials(),
        1,
        "the wait ended on a worker the rules refuse still"
    );

    // The look that follows the turn takes the worker out, and starts no
    // second wait: the change of the rules is one dial.
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    engine.admit();
    waits.rules_changed();
    assert!(is_put_back(&worker, every(&worker) / 2).await);
    assert_eq!(engine.dials(), 2);
}

/// A worker that was put back has no wait: one starts when the rules
/// refuse it again.
#[tokio::test(start_paused = true)]
async fn a_worker_put_back_and_refused_again_is_dialled_again() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    engine.admit();
    waits.rules_changed();
    assert!(is_put_back(&worker, every(&worker) / 2).await);

    engine.refuse();
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    engine.admit();
    waits.rules_changed();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "the wait that was over is counted still: no wait dials the worker"
    );
}

/// The registry tells of a worker that another has replaced by the time
/// the watch looks. The two share their status and their revision, so the
/// worker that stands is known by itself: it is not taken out for the
/// refusal of the one it replaced, and no wait is counted for that one. Its
/// own turn takes it out, where this side refuses its own certificate.
#[tokio::test(start_paused = true)]
async fn the_event_of_a_replaced_worker_leaves_the_one_that_stands() {
    let refused = Engine::refused();
    let (registry, id, replaced) = registry_over(&refused);
    let waits = Arc::new(Waits::new());

    // Laid in its place with a connection of its own, which passes.
    let passing = unchecked_worker_stated(&Engine::default(), WorkerStatus::Ready);
    assert!(registry.replace(&id, Arc::clone(&passing)));
    assert_eq!(replaced.status(), WorkerStatus::Ready, "one status");
    assert_eq!(replaced.revision(), passing.revision(), "one revision");

    demote_if_refused(&registry, &waits, &id, &replaced);
    assert_eq!(
        passing.status(),
        WorkerStatus::Ready,
        "a worker that passes was taken out for the one it replaced"
    );
    assert!(
        waits.waiting.lock().is_empty(),
        "a wait was counted for a worker that stands no more"
    );

    // Laid there over the refused connection: its own turn takes it out,
    // and the wait is its own.
    let adopting = unchecked_worker_stated(&refused, WorkerStatus::Ready);
    assert!(registry.replace(&id, Arc::clone(&adopting)));
    demote_if_refused(&registry, &waits, &id, &passing);
    assert_eq!(adopting.status(), WorkerStatus::Ready);
    demote_if_refused(&registry, &waits, &id, &adopting);
    assert_eq!(adopting.status(), WorkerStatus::NotReady);
    assert!(
        waits.begins(&id, &adopting).is_none(),
        "no wait was counted for the worker that was taken out"
    );
}

/// The mesh raises a worker's revision in place while the worker is looked
/// at, between the read of that revision and the worker's lock. The worker
/// goes on as it is, and this side refuses its certificate still: it is
/// taken out all the same.
#[test]
fn a_revision_raised_before_the_lock_keeps_no_refused_worker_in() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());

    registry.with_another_write_before_the_lock(
        |_| demote_if_refused(&registry, &waits, &id, &worker),
        |_| worker.raise_revision_to(worker.revision() + 7),
    );
    assert_eq!(
        worker.status(),
        WorkerStatus::NotReady,
        "a refused worker stayed in routing over a revision raised in place"
    );
}

/// A wait that ends in a panic under its dial is counted no more: its count
/// goes with it. The worker stays out, as the wait left it. The next turn
/// that states it ready takes it out again and starts a wait, which puts it
/// back at the handshake that passes. A count left behind would keep every
/// later wait away, and the worker out for as long as the gateway runs.
#[tokio::test(start_paused = true)]
async fn a_wait_that_ends_in_a_panic_leaves_the_next_one_to_start() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);

    engine.panic_at_the_next_dial();
    tokio::time::sleep(every(&worker) + Duration::from_millis(10)).await;
    assert_eq!(engine.dials(), 1, "the wait dialled, and ended there");
    tokio::time::sleep(3 * every(&worker)).await;
    assert_eq!(engine.dials(), 1, "a wait that panicked dials on");

    // The mesh states the worker ready at its next pass, and the look that
    // follows takes it out again.
    registry.transition_status(&id, WorkerStatus::Ready);
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    engine.admit();
    waits.rules_changed();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "the count of a wait that ended in a panic kept the next wait away"
    );
    assert_eq!(engine.dials(), 2);
}

/// A wait dropped with its runtime, before it ran to its end, is counted no
/// more either.
#[test]
fn a_wait_dropped_with_its_runtime_is_counted_no_more() {
    let engine = Engine::refused();
    let (registry, _id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a runtime");

    runtime.block_on(async { demote_refused(&registry, &waits) });
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    assert_eq!(
        waits.waiting.lock().len(),
        1,
        "the wait is counted while its runtime lives"
    );
    drop(runtime);
    assert!(
        waits.waiting.lock().is_empty(),
        "the count of a wait outlived the wait"
    );
}

/// The count of the waits: a worker has one until that one is over. Each
/// count is known by its number: the end of a wait leaves the count of the
/// next wait for its worker, and the wait of a worker that stands no more
/// leaves the count of the worker laid in its place.
#[test]
fn a_worker_has_one_wait_until_that_wait_is_over() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    registry.transition_status(&id, WorkerStatus::NotReady);
    let waits = Arc::new(Waits::new());

    let first = waits.begins(&id, &worker).expect("the worker's first wait");
    assert!(
        waits.begins(&id, &worker).is_none(),
        "a second wait for a worker that has one"
    );

    // Out of service, or stated ready while refused still: the wait goes
    // on, and is counted.
    assert!(!first.is_over(&registry, &worker));
    registry.transition_status(&id, WorkerStatus::Ready);
    assert!(!first.is_over(&registry, &worker));
    assert!(waits.begins(&id, &worker).is_none());

    // Ready with a certificate that passes: the status is another's word,
    // and the wait goes on until its engine answers. The answer ends it,
    // and the next refusal starts one.
    engine.stand(None);
    assert!(!first.is_over(&registry, &worker));
    assert_eq!(put_back(&registry, &first, &worker), Dialled::Moved);
    assert!(first.is_over(&registry, &worker));
    let second = waits
        .begins(&id, &worker)
        .expect("a worker whose wait was over is counted still");

    // The first wait goes, and leaves the count of the second.
    drop(first);
    assert!(
        waits.begins(&id, &worker).is_none(),
        "the end of a wait took the count of the next wait for its worker"
    );

    // Another worker laid in its place has a wait of its own.
    let other = unchecked_worker(&engine);
    assert!(registry.replace(&id, Arc::clone(&other)));
    let of_the_other = waits
        .begins(&id, &other)
        .expect("a wait for the worker that stands");
    assert!(
        second.is_over(&registry, &worker),
        "the wait of a worker that stands no more goes on"
    );
    drop(second);
    assert!(
        waits.begins(&id, &other).is_none(),
        "the end of another worker's wait took this one's count"
    );
    drop(of_the_other);
    assert!(waits.waiting.lock().is_empty());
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
    let waits = Arc::new(Waits::new());
    let counted = waits.begins(&id, &worker).expect("the worker's wait");

    // The dial passed: no refusal stands when the step begins.
    engine.stand(None);
    let dialled = registry.with_another_write_before_the_lock(
        |registry| put_back(registry, &counted, &worker),
        |_| engine.refuse(),
    );
    assert_eq!(dialled, Dialled::Waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    assert!(!counted.is_over(&registry, &worker), "the wait goes on");

    engine.stand(None);
    assert_eq!(put_back(&registry, &counted, &worker), Dialled::PutBack);
    assert_eq!(worker.status(), WorkerStatus::Ready);
    assert_eq!(put_back(&registry, &counted, &worker), Dialled::Moved);
}

/// A wait looks at its worker while that worker is taken out again. The
/// step has counted no second wait, as this one runs, and has not written
/// the worker's status yet. A request's dial passes in that moment, and
/// clears the refusal. A wait that saw its worker then, ready and refused
/// no more, would end, and the status written after it would leave the
/// worker out of service with no wait to dial it. The wait looks under the
/// worker's lock: it sees the worker taken out, goes on, and puts it back.
#[test]
fn a_wait_looks_at_its_worker_after_the_step_that_takes_it_out() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    // The wait runs, and another stated its worker ready, refused still.
    let counted = waits.begins(&id, &worker).expect("the worker's wait");

    let (looked, look) = mpsc::channel();
    thread::scope(|scope| {
        // The step of `demote_if_refused`, under the worker's lock.
        let taken_out = registry.apply_if_revision(&id, worker.revision(), |standing| {
            assert!(standing.peer_refusal().is_some());
            assert!(
                waits.begins(&id, &worker).is_none(),
                "a second wait for a worker that has one"
            );
            engine.stand(None);
            scope.spawn(|| looked.send(counted.is_over(&registry, &worker)));
            assert!(
                look.recv_timeout(Duration::from_millis(200)).is_err(),
                "the wait looked at its worker before the step that takes it out was over"
            );
            ((), Some(WorkerStatus::NotReady))
        });
        assert!(taken_out.is_some(), "the worker stands, at its revision");
    });
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    assert_eq!(
        look.recv_timeout(Duration::from_secs(10)),
        Ok(false),
        "the wait ended for a worker that is out of service"
    );
    assert!(
        waits.begins(&id, &worker).is_none(),
        "the wait that goes on is counted no more"
    );
    assert_eq!(put_back(&registry, &counted, &worker), Dialled::PutBack);
    assert_eq!(worker.status(), WorkerStatus::Ready);
}

/// The step that puts a worker back ends its wait, under the worker's lock.
/// The mesh takes the worker out for its health in the moment after, before
/// the wait looks at it again. The worker is the wait's no more: a wait
/// that went on would put it back at its next round, where its engine
/// answers and nothing refuses its certificate. And when the rules refuse the
/// worker again, no count is left of the wait that ended: one starts.
#[tokio::test(start_paused = true)]
async fn the_step_that_puts_a_worker_back_ends_its_wait() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    registry.transition_status(&id, WorkerStatus::NotReady);
    let waits = Arc::new(Waits::new());
    let counted = waits.begins(&id, &worker).expect("the worker's wait");

    // The dial passed.
    engine.stand(None);
    assert_eq!(put_back(&registry, &counted, &worker), Dialled::PutBack);
    assert!(
        waits.waiting.lock().is_empty(),
        "the wait is counted past the step that put its worker back"
    );

    // The mesh's word, before the wait looks again.
    registry.transition_status(&id, WorkerStatus::NotReady);
    assert!(
        counted.is_over(&registry, &worker),
        "the wait goes on over a worker it put back: its next round undoes the mesh's word"
    );

    // Refused again, while the wait that ended is not gone yet: a wait
    // starts, and the end of the first leaves its count.
    registry.transition_status(&id, WorkerStatus::Ready);
    engine.refuse();
    demote_refused(&registry, &waits);
    assert_eq!(worker.status(), WorkerStatus::NotReady);
    drop(counted);
    engine.admit();
    waits.rules_changed();
    assert!(
        is_put_back(&worker, every(&worker) / 2).await,
        "no wait dials a worker refused after its wait ended"
    );
}

/// Another puts the worker in service while its wait dials it. The dial
/// passed and cleared the refusal, and the mesh stated the worker ready
/// before the wait took the worker's lock, at the same revision or at one
/// it raised. The worker is the wait's no more, and the look that finds it
/// so ends the wait, under that lock. The mesh takes the worker out for its
/// health in the moment after. A wait that ended at its next look only
/// would find a worker out of service that nothing refuses, go on, and put
/// it back at its next round: the mesh's word would be undone.
#[test]
fn the_look_that_finds_a_worker_put_in_service_by_another_ends_its_wait() {
    for raised in [false, true] {
        let engine = Engine::refused();
        let (registry, id, worker) = registry_over(&engine);
        registry.transition_status(&id, WorkerStatus::NotReady);
        let waits = Arc::new(Waits::new());
        let counted = waits.begins(&id, &worker).expect("the worker's wait");

        // The dial passed: no refusal stands when the step begins.
        engine.stand(None);
        let dialled = registry.with_another_write_before_the_lock(
            |registry| put_back(registry, &counted, &worker),
            |registry| {
                registry.transition_status(&id, WorkerStatus::Ready);
                if raised {
                    worker.raise_revision_to(worker.revision() + 7);
                }
            },
        );
        assert_eq!(dialled, Dialled::Moved, "raised={raised}");
        assert_eq!(worker.status(), WorkerStatus::Ready, "raised={raised}");
        assert!(
            waits.waiting.lock().is_empty(),
            "raised={raised}: the wait is counted past the look that found its worker in service"
        );

        // The mesh's word, before the wait looks again.
        registry.transition_status(&id, WorkerStatus::NotReady);
        assert!(
            counted.is_over(&registry, &worker),
            "raised={raised}: the wait goes on over a worker another put in service"
        );
    }
}

/// A wait puts its worker back and is over. The mesh then takes the worker
/// out for its health. No wait is left to dial it, and it stays out: it is
/// its health checks' owner, and not the rules, that put it back.
#[tokio::test(start_paused = true)]
async fn a_worker_taken_out_for_its_health_after_its_wait_stays_out() {
    let engine = Engine::refused();
    let (registry, id, worker) = registry_over(&engine);
    let waits = Arc::new(Waits::new());
    demote_refused(&registry, &waits);
    engine.admit();
    waits.rules_changed();
    assert!(is_put_back(&worker, every(&worker) / 2).await);
    let dials = engine.dials();

    registry.transition_status(&id, WorkerStatus::NotReady);
    waits.rules_changed();
    assert!(
        !is_put_back(&worker, 5 * every(&worker)).await,
        "a wait that was over put back a worker the mesh took out"
    );
    assert_eq!(engine.dials(), dials);
    assert!(waits.waiting.lock().is_empty());
}

/// A model whose every worker this side refuses answers 503
/// `no_trusted_workers`, whatever its placement said of placing nobody:
/// nothing, or the stage that emptied the pool. One worker that passes
/// leaves the answer to the placement.
#[test]
fn a_pool_refused_whole_answers_no_trusted_workers_under_any_miss() {
    let refused = Engine::refused();
    let passing = Engine::default();
    let out = |engine: &Engine| unchecked_worker_stated(engine, WorkerStatus::NotReady);
    let whole = [out(&refused), out(&refused)];
    let part = [out(&refused), out(&passing)];
    let code = |miss: &SingleMiss, pool: &[Arc<dyn Worker>], shedding: bool| match miss_failure(
        miss.clone(),
        pool,
        "model",
        shedding,
    ) {
        PlacementFailure::Refused(answer) => {
            Some(error::extract_error_code_from_response(&answer).to_owned())
        }
        _ => None,
    };
    let classic = |said: Unnamed| SingleMiss::Unnamed(Some(Box::new(said)));
    for miss in [
        SingleMiss::UNSAID,
        classic(Unnamed::ClassicOverloaded),
        classic(Unnamed::ClassicDeclined),
        SingleMiss::Shed("healthy"),
        SingleMiss::Shed("not-overloaded"),
    ] {
        for shedding in [false, true] {
            assert_eq!(
                code(&miss, &whole, shedding).as_deref(),
                Some(NO_TRUSTED_WORKERS_CODE),
                "{miss:?}, shedding={shedding}"
            );
            assert_eq!(
                code(&miss, &part, shedding),
                None,
                "{miss:?}, shedding={shedding}"
            );
        }
    }
}

/// A miss is answered of one look at its pool. The pool's one worker is
/// refused at that look, and its wait puts it back in the moment after. A
/// second look would find a pool that is refused no more, and judge it by
/// its load under the stage that emptied it: a miss at the health stage
/// would be answered as an overload, with shedding off too.
#[test]
fn a_miss_is_answered_of_one_look_at_its_pool() {
    for shedding in [false, true] {
        let engine = Engine::refused();
        engine.admit_after_the_next_look();
        let pool = [unchecked_worker_stated(&engine, WorkerStatus::Ready)];
        let failure = miss_failure(SingleMiss::Shed("healthy"), &pool, "model", shedding);
        let code = match &failure {
            PlacementFailure::Refused(answer) => {
                Some(error::extract_error_code_from_response(answer))
            }
            _ => None,
        };
        assert_eq!(
            code,
            Some(NO_TRUSTED_WORKERS_CODE),
            "shedding={shedding}: {failure:?}"
        );
    }
}
