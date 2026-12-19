use std::{
    sync::{atomic::AtomicBool, Arc},
    time::Duration,
};

use dashmap::DashSet;
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::queue::{testing::QueueTest, JobHost, JobRun},
    registry::{RemoteWorkerState, WorkerId},
};

use super::spawn_worker_event_reactions;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::{
        note_tokenizer_load_outcome, note_tokenizer_removed,
        tokenizer_registration::test_support::tokenizer_dir, Job, TokenizerConfigRequest,
        TokenizerLoadFailure, WorkflowEngines,
    },
};

const WAIT: Duration = Duration::from_secs(5);

struct Harness {
    app: Arc<AppContext>,
    next_job: Box<dyn FnMut() -> Option<Job>>,
    sentinel_seq: usize,
}

impl Harness {
    async fn new(config: RouterConfig) -> Self {
        let app = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
        Self::from_app(app).await
    }

    async fn from_app(app: Arc<AppContext>) -> Self {
        let (queue, next_job) = QueueTest::recording(&app);
        app.worker_job_queue.set(queue).ok();
        spawn_worker_event_reactions(&app);
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        let mut harness = Self {
            app,
            next_job: Box::new(next_job),
            sentinel_seq: 0,
        };
        let _ = harness.drain_tokenizer_jobs().await;
        harness
    }

    /// Push a sentinel mesh import behind earlier registry events and drain every
    /// `AddTokenizer` job queued before it. Because the event loop reads events
    /// sequentially, seeing the sentinel guarantees all prior events finished.
    async fn drain_tokenizer_jobs(&mut self) -> Vec<TokenizerConfigRequest> {
        self.sentinel_seq += 1;
        let seq = self.sentinel_seq;
        let sentinel_model = format!("__sync_sentinel_{seq}__");
        let sentinel_worker =
            BasicWorkerBuilder::new(format!("grpc://sync-sentinel.invalid:{}", 40000 + seq))
                .model(ModelCard::new(&sentinel_model))
                .label("tokenizer_path", "/sentinel/tok")
                .connection_mode(ConnectionMode::Grpc)
                .build();
        self.app
            .worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: format!("sync-sentinel-{seq}"),
                model_id: sentinel_model.clone(),
                url: sentinel_worker.url().to_owned(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&sentinel_worker.metadata().spec)
                    .expect("sentinel spec serializes"),
            });

        let mut jobs = Vec::new();
        tokio::time::timeout(WAIT, async {
            loop {
                if let Some(Job::AddTokenizer { config }) = (self.next_job)() {
                    if config.name == sentinel_model {
                        return;
                    }
                    if !config.name.starts_with("__sync_sentinel_") {
                        jobs.push(*config);
                    }
                } else {
                    tokio::task::yield_now().await;
                }
            }
        })
        .await
        .expect("worker event reactions task reached sentinel");
        // Remove the sentinel worker afterward so it leaves no state in the registry.
        self.app
            .worker_registry
            .remove_remote(&WorkerId::from_string(format!("sync-sentinel-{seq}")));
        jobs
    }

    fn import_mesh_worker(
        &self,
        worker_id: &str,
        url: &str,
        model: &str,
        tokenizer_path: Option<&str>,
        chat_template: Option<&str>,
        health: bool,
    ) {
        let mut card = ModelCard::new(model);
        if let Some(tpl) = chat_template {
            card = card.with_chat_template(tpl);
        }
        let mut builder = BasicWorkerBuilder::new(url)
            .model(card)
            .connection_mode(ConnectionMode::Grpc);
        if let Some(path) = tokenizer_path {
            builder = builder.label("tokenizer_path", path);
        }
        let worker = builder.build();
        self.app
            .worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: worker_id.to_owned(),
                model_id: model.to_owned(),
                url: worker.url().to_owned(),
                health,
                version: 1,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("worker spec serializes"),
            });
    }

    async fn execute_tokenizer_job(
        &self,
        config: TokenizerConfigRequest,
    ) -> Result<String, String> {
        let job = Job::AddTokenizer {
            config: Box::new(config),
        };
        let marks = DashSet::new();
        self.app
            .execute(
                &job,
                &JobRun {
                    cancelled_before_start: &marks,
                    own_id: None,
                    ended_by_delete: &AtomicBool::new(false),
                },
            )
            .await
    }
}

fn default_config() -> RouterConfig {
    RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked()
}

/// Issue #12946: NotReady -> Ready promotion retries after an exhausted load.
#[tokio::test]
async fn not_ready_to_ready_promotion_retries_after_exhausted_load() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-1",
        "grpc://127.0.0.1:31001",
        "model-a",
        Some("/worker-only/model-a"),
        None,
        false,
    );

    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1, "initial import submits one tokenizer job");
    assert_eq!(initial[0].name, "model-a");

    let exhausted = Err(
        "No ready or pending gRPC worker available to fetch tokenizer for model 'model-a'"
            .to_string(),
    );
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "model-a",
        &exhausted,
    );
    assert!(matches!(
        h.app.tokenizer_load_failures.get("model-a"),
        Some(TokenizerLoadFailure::Failed(_))
    ));

    // Mesh health refresh promotes the imported worker NotReady -> Ready.
    h.import_mesh_worker(
        "mesh-1",
        "grpc://127.0.0.1:31001",
        "model-a",
        Some("/worker-only/model-a"),
        None,
        true,
    );

    let retried = h.drain_tokenizer_jobs().await;
    assert_eq!(
        retried.len(),
        1,
        "NotReady -> Ready promotion must retry the failed tokenizer load"
    );
    assert_eq!(retried[0].name, "model-a");
    assert_eq!(retried[0].source, "/worker-only/model-a");
}

/// Issue #13055: controller Pending -> Ready promotion retries after a failed GetTokenizer.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn pending_to_ready_controller_promotion_retries_after_failed_load() {
    use std::collections::BTreeMap;

    use smg_grand_central::{
        engine::{Role, WireModes},
        service::controller::{Controller, Scope, State},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };
    use smg_worker::test_support::RefusedAddress;
    use tokio::sync::oneshot;

    use crate::app_context::worker_follower_tests::controller_config;

    const MODEL: &str = "ctrl-pending-model";

    let mut controller = Controller::bind(controller_config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut leads = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let unserved = RefusedAddress::reserve();
    let url = format!("grpc://{}", unserved.addr());

    let scenario = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));

        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("gateway starts"),
        );
        let mut h = Harness::from_app(app).await;

        let stated = WorkerFacts {
            key: url.clone(),
            engine: url.clone(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            labels: BTreeMap::from([(
                "tokenizer_path".to_owned(),
                "/worker-only/ctrl-model".to_owned(),
            )]),
            health: HealthPolicy {
                probes: false,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        let id = holder
            .upsert(&store, stated, Registrant::Control)
            .expect("controller accepts pending worker")
            .id();

        // Wait until the follower registers the worker in Pending status.
        tokio::time::timeout(WAIT, async {
            while !h
                .app
                .worker_registry
                .get_by_url(&url)
                .is_some_and(|w| w.status() == WorkerStatus::Pending)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("follower registered Pending worker");

        let initial = h.drain_tokenizer_jobs().await;
        assert_eq!(
            initial.len(),
            1,
            "initial controller Pending import submits once"
        );
        assert_eq!(initial[0].name, MODEL);

        let rpc_err = Err(format!(
            "Failed to fetch tokenizer for model '{MODEL}' from 1 ready or pending gRPC worker(s), first failure: unavailable"
        ));
        note_tokenizer_load_outcome(
            &h.app.tokenizer_load_failures,
            &h.app.tokenizer_registry,
            &h.app.worker_registry,
            MODEL,
            &rpc_err,
        );
        assert!(matches!(
            h.app.tokenizer_load_failures.get(MODEL),
            Some(TokenizerLoadFailure::Failed(_))
        ));

        // Controller promotes Pending -> Ready.
        let revision = holder.read_row(id).expect("row stands").revision;
        holder.connect_row(&store, id, revision);
        tokio::time::timeout(WAIT, async {
            while !h
                .app
                .worker_registry
                .get_by_url(&url)
                .is_some_and(|w| w.status() == WorkerStatus::Ready)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("follower promoted worker Pending -> Ready");

        let retried = h.drain_tokenizer_jobs().await;
        assert_eq!(
            retried.len(),
            1,
            "Pending -> Ready controller promotion must retry the failed tokenizer load"
        );
        assert_eq!(retried[0].name, MODEL);
        assert_eq!(retried[0].source, "/worker-only/ctrl-model");
        let _ = stop.send(());
    };

    let (served, ()) = tokio::join!(serve, scenario);
    served.expect("controller serves");
}

/// An in-flight Ready promotion arms one post-failure recheck and never spins.
#[tokio::test]
async fn promotion_during_in_flight_load_rechecks_once_without_spinning() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-inflight",
        "grpc://127.0.0.1:31002",
        "model-b",
        Some("/worker-only/model-b"),
        None,
        false,
    );

    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    let job1 = initial.into_iter().next().expect("job1");

    // Promote NotReady -> Ready while job1 is still in flight.
    h.import_mesh_worker(
        "mesh-inflight",
        "grpc://127.0.0.1:31002",
        "model-b",
        Some("/worker-only/model-b"),
        None,
        true,
    );
    let during_flight = h.drain_tokenizer_jobs().await;
    assert!(
        during_flight.is_empty(),
        "promotion during an in-flight load must not queue a concurrent duplicate"
    );

    // Execute job1 through AppContext::execute; without workflow engines it fails
    // immediately and triggers one post-failure recheck.
    assert!(h.execute_tokenizer_job(job1).await.is_err());
    let rechecked = h.drain_tokenizer_jobs().await;
    assert_eq!(
        rechecked.len(),
        1,
        "failed completion must reconcile once after an in-flight Ready promotion"
    );
    let job2 = rechecked.into_iter().next().expect("job2");
    assert_eq!(job2.name, "model-b");

    // Executing job2 also fails with no new promotion: it must not spin.
    assert!(h.execute_tokenizer_job(job2).await.is_err());
    let after_second_failure = h.drain_tokenizer_jobs().await;
    assert!(
        after_second_failure.is_empty(),
        "a failed recheck with no new promotion must not spin"
    );
    assert!(matches!(
        h.app.tokenizer_load_failures.get("model-b"),
        Some(TokenizerLoadFailure::Failed(_))
    ));
}

/// Removing the last canonical worker clears stale failures even when another model aliases it.
#[tokio::test]
async fn last_worker_removal_clears_stale_load_failure() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-gone",
        "grpc://127.0.0.1:31003",
        "model-c",
        Some("/worker-only/model-c"),
        None,
        false,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "model-c",
        &Err("boom".to_string()),
    );
    assert!(matches!(
        h.app.tokenizer_load_failures.get("model-c"),
        Some(TokenizerLoadFailure::Failed(_))
    ));

    // Remove the last canonical worker and immediately install another model
    // aliasing "model-c" before yielding to the event listener: the cleanup
    // must use canonical membership (`model_has_workers`), not alias-aware
    // `contains_model`.
    h.app
        .worker_registry
        .remove_remote(&WorkerId::from_string("mesh-gone".to_string()))
        .expect("remove mesh worker");
    let aliasing: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31099")
            .model(ModelCard::new("other-model").with_aliases(["model-c"]))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    h.app.worker_registry.register(aliasing).expect("register");
    assert!(
        h.app.worker_registry.contains_model("model-c"),
        "alias 'model-c' must be installed"
    );
    assert!(
        !h.app.worker_registry.model_has_workers("model-c"),
        "no canonical worker serves 'model-c'"
    );
    let _ = h.drain_tokenizer_jobs().await;
    assert_eq!(
        h.app.tokenizer_load_failures.get("model-c"),
        None,
        "removing the last canonical worker must clear stale load failures"
    );
}

/// Template precedence follows each live worker's local vs imported origin.
#[tokio::test]
async fn local_and_imported_template_precedence_follow_each_live_workers_origin() {
    let dir = tempfile::tempdir().expect("tempdir");
    let router_tpl = dir.path().join("router.jinja");
    let existing_peer_tpl = dir.path().join("peer_present.jinja");
    std::fs::write(&router_tpl, "router-template").expect("write router template");
    std::fs::write(&existing_peer_tpl, "peer-template").expect("write peer template");
    let router_tpl_str = router_tpl.to_str().expect("utf8").to_owned();
    let existing_peer_tpl_str = existing_peer_tpl.to_str().expect("utf8").to_owned();

    let config = RouterConfig::builder()
        .round_robin_policy()
        .chat_template(router_tpl_str.clone())
        .build_unchecked();
    let mut h = Harness::new(config).await;

    // 1. Local worker with a missing local card template: promotion retry keeps
    // the explicit local card template rather than falling back to router_config.
    let local_missing = "/nonexistent/local_card.jinja";
    let local_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31010")
            .model(ModelCard::new("local-model").with_chat_template(local_missing))
            .label("tokenizer_path", "/worker-only/local")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let local_id = h
        .app
        .worker_registry
        .register(local_worker)
        .expect("register local");
    h.app.tokenizer_load_failures.load_started("local-model");
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "local-model",
        &Err("pending rpc failed".to_string()),
    );
    h.app
        .worker_registry
        .transition_status(&local_id, WorkerStatus::Ready);

    let local_jobs = h.drain_tokenizer_jobs().await;
    assert_eq!(local_jobs.len(), 1);
    assert_eq!(local_jobs[0].name, "local-model");
    assert_eq!(
        local_jobs[0].chat_template_path.as_deref(),
        Some(local_missing),
        "local worker retry must keep explicit local card template over router_config"
    );

    // 2. Imported worker with a peer path absent on this node: falls back to
    // router_config on both initial import and Ready promotion retry.
    h.import_mesh_worker(
        "mesh-absent-tpl",
        "grpc://127.0.0.1:31011",
        "imported-absent",
        Some("/worker-only/imported-absent"),
        Some("/only/on/peer.jinja"),
        false,
    );
    let jobs_absent = h.drain_tokenizer_jobs().await;
    assert_eq!(jobs_absent.len(), 1);
    assert_eq!(
        jobs_absent[0].chat_template_path.as_deref(),
        Some(router_tpl_str.as_str()),
        "imported worker with absent peer template must fall back to router_config"
    );
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "imported-absent",
        &Err("not ready".to_string()),
    );
    h.import_mesh_worker(
        "mesh-absent-tpl",
        "grpc://127.0.0.1:31011",
        "imported-absent",
        Some("/worker-only/imported-absent"),
        Some("/only/on/peer.jinja"),
        true,
    );
    let jobs_absent_retry = h.drain_tokenizer_jobs().await;
    assert_eq!(jobs_absent_retry.len(), 1);
    assert_eq!(
        jobs_absent_retry[0].chat_template_path.as_deref(),
        Some(router_tpl_str.as_str()),
        "imported promotion retry with absent peer template must fall back to router_config"
    );

    // 3. Imported worker whose card template exists on this node: keeps the card template.
    h.import_mesh_worker(
        "mesh-present-tpl",
        "grpc://127.0.0.1:31012",
        "imported-present",
        Some("/worker-only/imported-present"),
        Some(&existing_peer_tpl_str),
        false,
    );
    let jobs_present = h.drain_tokenizer_jobs().await;
    assert_eq!(jobs_present.len(), 1);
    assert_eq!(
        jobs_present[0].chat_template_path.as_deref(),
        Some(existing_peer_tpl_str.as_str()),
        "imported worker with locally present card template must keep it"
    );
}

/// Promotions skip Removed, NoSource, and unfailed local activations.
#[tokio::test]
async fn promotion_skips_removed_no_source_and_unfailed_local_activation() {
    let mut h = Harness::new(default_config()).await;

    // 1. Removed: promotion must not override DELETE /v1/tokenizers/{id}.
    h.import_mesh_worker(
        "mesh-removed",
        "grpc://127.0.0.1:31020",
        "removed-model",
        Some("/worker-only/removed"),
        None,
        false,
    );
    let _ = h.drain_tokenizer_jobs().await;
    assert!(h.app.tokenizer_load_failures.load_ended("removed-model"));
    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "removed-model",
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("removed-model"),
        Some(TokenizerLoadFailure::Removed)
    );
    h.import_mesh_worker(
        "mesh-removed",
        "grpc://127.0.0.1:31020",
        "removed-model",
        Some("/worker-only/removed"),
        None,
        true,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "promotion must not override TokenizerLoadFailure::Removed"
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("removed-model"),
        Some(TokenizerLoadFailure::Removed)
    );

    // 2. NoSource: promotion must not re-attempt or clear NoSource.
    h.import_mesh_worker(
        "mesh-nosrc",
        "grpc://127.0.0.1:31021",
        "nosrc-model",
        None,
        None,
        false,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());
    assert_eq!(
        h.app.tokenizer_load_failures.get("nosrc-model"),
        Some(TokenizerLoadFailure::NoSource)
    );
    h.import_mesh_worker(
        "mesh-nosrc",
        "grpc://127.0.0.1:31021",
        "nosrc-model",
        None,
        None,
        true,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "promotion must skip TokenizerLoadFailure::NoSource"
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("nosrc-model"),
        Some(TokenizerLoadFailure::NoSource)
    );

    // 3. Local Pending -> Ready with no prior failure and no in-flight load:
    // SubmitTokenizerJobStep handles initial local loads, so no duplicate job.
    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31022")
            .model(ModelCard::new("fresh-local"))
            .label("tokenizer_path", "/worker-only/fresh-local")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let local_id = h.app.worker_registry.register(local).expect("register");
    h.app
        .worker_registry
        .transition_status(&local_id, WorkerStatus::Ready);
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "unfailed local activation must not duplicate SubmitTokenizerJobStep"
    );
}

/// A delayed StatusChanged reads the live replacement instead of its stale event Arc.
#[tokio::test]
async fn delayed_status_changed_uses_live_replacement_not_stale_event_worker() {
    let mut h = Harness::new(default_config()).await;
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31030")
            .model(ModelCard::new("replaced-model").with_chat_template("/stale.jinja"))
            .label("tokenizer_path", "/stale/source")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let id = h
        .app
        .worker_registry
        .register(old_worker)
        .expect("register old");
    h.app.tokenizer_load_failures.load_started("replaced-model");
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "replaced-model",
        &Err("rpc error".to_string()),
    );

    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31030")
            .model(ModelCard::new("replaced-model").with_chat_template("/fresh.jinja"))
            .label("tokenizer_path", "/fresh/source")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    // Emit StatusChanged carrying old_worker, then immediately replace with new_worker
    // before the event task wakes up.
    h.app
        .worker_registry
        .transition_status(&id, WorkerStatus::Ready);
    assert!(h.app.worker_registry.replace(&id, new_worker));

    let jobs = h.drain_tokenizer_jobs().await;
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].source, "/fresh/source");
    assert_eq!(jobs[0].chat_template_path.as_deref(), Some("/fresh.jinja"));
}

/// An untried worker's Ready promotion retries after another worker's RPC failure.
#[tokio::test]
async fn second_worker_promotion_retries_after_first_workers_rpc_failure() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-a",
        "grpc://127.0.0.1:31040",
        "two-worker-model",
        Some("/worker-only/shared"),
        None,
        false,
    );
    h.import_mesh_worker(
        "mesh-b",
        "grpc://127.0.0.1:31041",
        "two-worker-model",
        Some("/worker-only/shared"),
        None,
        false,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert!(!initial.is_empty());
    // End every queued initial load with an error.
    for _ in &initial {
        note_tokenizer_load_outcome(
            &h.app.tokenizer_load_failures,
            &h.app.tokenizer_registry,
            &h.app.worker_registry,
            "two-worker-model",
            &Err("No ready or pending gRPC worker".to_string()),
        );
    }

    // Worker B promotes first and fails with an arbitrary RPC error.
    h.import_mesh_worker(
        "mesh-b",
        "grpc://127.0.0.1:31041",
        "two-worker-model",
        Some("/worker-only/shared"),
        None,
        true,
    );
    let retry_b = h.drain_tokenizer_jobs().await;
    assert_eq!(retry_b.len(), 1);
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "two-worker-model",
        &Err("worker grpc://127.0.0.1:31041 get_tokenizer failed: Unavailable".to_string()),
    );

    // Worker A promotes later: any Failed(_) retries, regardless of error text.
    h.import_mesh_worker(
        "mesh-a",
        "grpc://127.0.0.1:31040",
        "two-worker-model",
        Some("/worker-only/shared"),
        None,
        true,
    );
    let retry_a = h.drain_tokenizer_jobs().await;
    assert_eq!(
        retry_a.len(),
        1,
        "second worker's promotion must retry after first worker's RPC failure"
    );
}

/// Promoting the last remaining sourceless worker replaces stale Failed with NoSource.
#[tokio::test]
async fn remaining_sourceless_worker_promotion_replaces_stale_failed_with_no_source() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-sourced",
        "grpc://127.0.0.1:31050",
        "shrinking-model",
        Some("/worker-only/sourced"),
        None,
        false,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "shrinking-model",
        &Err("No ready or pending gRPC worker".to_string()),
    );

    h.import_mesh_worker(
        "mesh-sourceless",
        "grpc://127.0.0.1:31051",
        "shrinking-model",
        None,
        None,
        false,
    );
    for _ in h.drain_tokenizer_jobs().await {
        note_tokenizer_load_outcome(
            &h.app.tokenizer_load_failures,
            &h.app.tokenizer_registry,
            &h.app.worker_registry,
            "shrinking-model",
            &Err("No ready or pending gRPC worker".to_string()),
        );
    }

    // Remove the sourced worker while the sourceless worker stays NotReady.
    h.app
        .worker_registry
        .remove_remote(&WorkerId::from_string("mesh-sourced".to_string()))
        .expect("remove sourced");
    // Ensure a Failed state is present before sourceless promotes.
    let _ = h.drain_tokenizer_jobs().await;
    assert!(matches!(
        h.app.tokenizer_load_failures.get("shrinking-model"),
        Some(TokenizerLoadFailure::Failed(_))
    ));

    h.import_mesh_worker(
        "mesh-sourceless",
        "grpc://127.0.0.1:31051",
        "shrinking-model",
        None,
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());
    assert_eq!(
        h.app.tokenizer_load_failures.get("shrinking-model"),
        Some(TokenizerLoadFailure::NoSource),
        "promotion with only sourceless live workers must replace stale Failed with NoSource"
    );
}

/// An in-flight promotion whose active load succeeds queues no follow-up recheck.
#[tokio::test]
async fn in_flight_promotion_that_succeeds_submits_no_recheck() {
    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let source = dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();
    h.import_mesh_worker(
        "mesh-ok",
        "grpc://127.0.0.1:31060",
        "ok-model",
        Some(&source),
        None,
        false,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    let job1 = initial.into_iter().next().expect("job1");

    // Promote NotReady -> Ready while job1 is in flight.
    h.import_mesh_worker(
        "mesh-ok",
        "grpc://127.0.0.1:31060",
        "ok-model",
        Some(&source),
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    assert!(h.execute_tokenizer_job(job1).await.is_ok());
    assert!(h.app.tokenizer_registry.contains("ok-model"));
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "successful completion must clear recheck_on_end without submitting a retry"
    );
}

/// Mixed local and imported Ready workers prefer the local worker's template precedence.
#[tokio::test]
async fn mixed_local_and_imported_ready_workers_prefer_local_template_precedence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let router_tpl = dir.path().join("router.jinja");
    std::fs::write(&router_tpl, "router-template").expect("write router template");
    let router_tpl_str = router_tpl.to_str().expect("utf8").to_owned();

    let config = RouterConfig::builder()
        .round_robin_policy()
        .chat_template(router_tpl_str)
        .build_unchecked();
    let mut h = Harness::new(config).await;

    h.import_mesh_worker(
        "mesh-mixed",
        "grpc://127.0.0.1:31070",
        "mixed-model",
        Some("/worker-only/peer"),
        Some("/missing/peer.jinja"),
        true,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "mixed-model",
        &Err("peer failed".to_string()),
    );

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31071")
            .model(ModelCard::new("mixed-model").with_chat_template("/missing/local.jinja"))
            .label("tokenizer_path", "/worker-only/local")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let local_id = h
        .app
        .worker_registry
        .register(local)
        .expect("register local");
    h.app
        .worker_registry
        .transition_status(&local_id, WorkerStatus::Ready);

    let retried = h.drain_tokenizer_jobs().await;
    assert_eq!(retried.len(), 1);
    assert_eq!(retried[0].source, "/worker-only/local");
    assert_eq!(
        retried[0].chat_template_path.as_deref(),
        Some("/missing/local.jinja")
    );
}

/// A later Ready import with a valid source loads even after an earlier Ready worker failed.
#[tokio::test]
async fn later_ready_import_with_valid_source_loads_after_earlier_ready_worker_failed() {
    use smg_worker::test_support::RefusedAddress;

    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();
    let addr_a = RefusedAddress::reserve();
    let addr_b = RefusedAddress::reserve();

    h.import_mesh_worker(
        "mesh-bad",
        &format!("grpc://{}", addr_a.addr()),
        "fallback-model",
        Some("/missing/worker-a"),
        None,
        true,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].source, "/missing/worker-a");
    note_tokenizer_load_outcome(
        &h.app.tokenizer_load_failures,
        &h.app.tokenizer_registry,
        &h.app.worker_registry,
        "fallback-model",
        &Err("worker A failed".to_string()),
    );

    h.import_mesh_worker(
        "mesh-good",
        &format!("grpc://{}", addr_b.addr()),
        "fallback-model",
        Some(&valid_source),
        None,
        true,
    );
    let retry = h.drain_tokenizer_jobs().await;
    assert_eq!(retry.len(), 1);
    assert!(
        h.execute_tokenizer_job(retry.into_iter().next().expect("retry job"))
            .await
            .is_ok(),
        "later Ready import's autoload job must load from the live peer's usable source"
    );
    let entry = h
        .app
        .tokenizer_registry
        .get_by_name("fallback-model")
        .expect("tokenizer loaded from worker B");
    assert_eq!(entry.source, valid_source);
    assert_eq!(h.app.tokenizer_load_failures.get("fallback-model"), None);
}

/// A Ready promotion arriving during an in-flight failure loads its valid source on recheck.
#[tokio::test]
async fn in_flight_promotion_with_valid_source_is_picked_on_post_failure_recheck() {
    use smg_worker::test_support::RefusedAddress;

    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    let addr_a = RefusedAddress::reserve();
    let addr_b = RefusedAddress::reserve();

    // Register local Ready worker A first (so registry order tries A first) with an in-flight load.
    let local_bad: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{}", addr_a.addr()))
            .model(ModelCard::new("flight-fallback"))
            .label("tokenizer_path", "/missing/worker-a")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    h.app
        .worker_registry
        .register(local_bad)
        .expect("register local bad");
    h.app
        .tokenizer_load_failures
        .load_started("flight-fallback");
    let job1 = TokenizerConfigRequest {
        id: "tok-flight-a".to_owned(),
        name: "flight-fallback".to_owned(),
        source: "/missing/worker-a".to_owned(),
        chat_template_path: None,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker: true,
    };

    // Local worker B promotes to Ready while worker A's load is still in flight.
    let local_good: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{}", addr_b.addr()))
            .model(ModelCard::new("flight-fallback"))
            .label("tokenizer_path", &valid_source)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let local_id = h
        .app
        .worker_registry
        .register(local_good)
        .expect("register local peer");
    h.app
        .worker_registry
        .transition_status(&local_id, WorkerStatus::Ready);
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    assert!(h.execute_tokenizer_job(job1).await.is_err());
    let rechecked = h.drain_tokenizer_jobs().await;
    assert_eq!(rechecked.len(), 1);
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();
    assert!(
        h.execute_tokenizer_job(rechecked.into_iter().next().expect("recheck job"))
            .await
            .is_ok(),
        "post-failure recheck must load from the newly Ready peer's live source"
    );
    let entry = h
        .app
        .tokenizer_registry
        .get_by_name("flight-fallback")
        .expect("tokenizer loaded on recheck");
    assert_eq!(entry.source, valid_source);
    assert_eq!(h.app.tokenizer_load_failures.get("flight-fallback"), None);
}

/// Removing or replacing a multi-model import clears stale Removed on secondary models.
#[tokio::test]
async fn removing_and_replacing_multi_model_import_clears_secondary_removed_failure() {
    let mut h = Harness::new(default_config()).await;
    let multi = BasicWorkerBuilder::new("grpc://127.0.0.1:31084")
        .models(vec![
            ModelCard::new("primary-m"),
            ModelCard::new("secondary-m"),
        ])
        .label("tokenizer_path", "/worker-only/multi")
        .connection_mode(ConnectionMode::Grpc)
        .build();
    h.app
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "mesh-multi".to_owned(),
            model_id: "primary-m".to_owned(),
            url: multi.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&multi.metadata().spec).expect("multi spec"),
        });
    let _ = h.drain_tokenizer_jobs().await;
    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "secondary-m",
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("secondary-m"),
        Some(TokenizerLoadFailure::Removed)
    );

    // Replace mesh-multi (version 2) with a worker advertising only primary-m.
    let single = BasicWorkerBuilder::new("grpc://127.0.0.1:31084")
        .model(ModelCard::new("primary-m"))
        .label("tokenizer_path", "/worker-only/multi")
        .connection_mode(ConnectionMode::Grpc)
        .build();
    h.app
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "mesh-multi".to_owned(),
            model_id: "primary-m".to_owned(),
            url: single.url().to_owned(),
            health: true,
            version: 2,
            spec: serde_json::to_vec(&single.metadata().spec).expect("single spec"),
        });
    assert!(
        !h.app.worker_registry.model_has_workers("secondary-m"),
        "version-2 replacement must drop secondary-m from the registry"
    );
    let _ = h.drain_tokenizer_jobs().await;
    assert_eq!(
        h.app.tokenizer_load_failures.get("secondary-m"),
        None,
        "replacing a multi-model import must clear stale Removed for dropped secondary models"
    );

    // Re-add a multi-model import, mark secondary-m Removed, then remove it completely.
    let multi2 = BasicWorkerBuilder::new("grpc://127.0.0.1:31085")
        .models(vec![
            ModelCard::new("primary-m"),
            ModelCard::new("secondary-m"),
        ])
        .label("tokenizer_path", "/worker-only/multi")
        .connection_mode(ConnectionMode::Grpc)
        .build();
    h.app
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "mesh-multi-2".to_owned(),
            model_id: "primary-m".to_owned(),
            url: multi2.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&multi2.metadata().spec).expect("multi2 spec"),
        });
    let _ = h.drain_tokenizer_jobs().await;
    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "secondary-m",
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("secondary-m"),
        Some(TokenizerLoadFailure::Removed)
    );
    h.app
        .worker_registry
        .remove_remote(&WorkerId::from_string("mesh-multi-2".to_owned()))
        .expect("remove multi-model import");
    let _ = h.drain_tokenizer_jobs().await;
    assert_eq!(
        h.app.tokenizer_load_failures.get("secondary-m"),
        None,
        "removing the last multi-model import must clear stale Removed for secondary models"
    );

    // A subsequent import of secondary-m must load normally.
    h.import_mesh_worker(
        "mesh-sec-fresh",
        "grpc://127.0.0.1:31086",
        "secondary-m",
        Some("/worker-only/sec"),
        None,
        true,
    );
    let fresh = h.drain_tokenizer_jobs().await;
    assert_eq!(fresh.len(), 1);
    assert_eq!(fresh[0].name, "secondary-m");
}

/// A fresh Registered import skips a model in Removed state while it remains served.
#[tokio::test]
async fn fresh_import_skips_removed_tokenizer() {
    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-rem-1",
        "grpc://127.0.0.1:31087",
        "removed-import",
        Some("/worker-only/rem-1"),
        None,
        true,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    assert!(h.app.tokenizer_load_failures.load_ended("removed-import"));
    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "removed-import",
    );

    h.import_mesh_worker(
        "mesh-rem-2",
        "grpc://127.0.0.1:31088",
        "removed-import",
        Some("/worker-only/rem-2"),
        None,
        true,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "a fresh import must not reload a tokenizer explicitly removed with DELETE"
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("removed-import"),
        Some(TokenizerLoadFailure::Removed)
    );
}

/// An auto-released Ok load followed by a deferred promotion reconciles on completion.
#[tokio::test]
async fn auto_released_ok_load_reconciles_deferred_promotion() {
    use super::{reconcile_model_tokenizer, ReconcileMode};

    let mut h = Harness::new(default_config()).await;
    h.import_mesh_worker(
        "mesh-auto-1",
        "grpc://127.0.0.1:31089",
        "auto-rel",
        Some("/worker-only/v1"),
        None,
        true,
    );
    assert_eq!(h.drain_tokenizer_jobs().await.len(), 1);

    // Worker 1 leaves and its load auto-releases (no entry in tokenizer_registry),
    // then local worker 2 promotes to Ready before finish_load runs and defers behind in_flight == 1.
    h.app
        .worker_registry
        .remove_remote(&WorkerId::from_string("mesh-auto-1".to_owned()))
        .expect("remove worker 1");
    let local_v2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31090")
            .model(ModelCard::new("auto-rel"))
            .label("tokenizer_path", "/worker-only/v2")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let id_v2 = h
        .app
        .worker_registry
        .register(local_v2)
        .expect("register worker 2");
    h.app
        .worker_registry
        .transition_status(&id_v2, WorkerStatus::Ready);
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "promotion while in_flight == 1 must defer and arm recheck_on_end"
    );

    assert!(
        h.app.tokenizer_load_failures.finish_load(
            &h.app.tokenizer_registry,
            &h.app.worker_registry,
            "auto-rel",
            &Ok("loaded then auto-released".to_owned()),
        ),
        "final Ok completion with no registered tokenizer must trigger post-load recheck"
    );
    reconcile_model_tokenizer(&h.app, "auto-rel", ReconcileMode::PostLoadRecheck).await;

    let retried = h.drain_tokenizer_jobs().await;
    assert_eq!(retried.len(), 1);
    assert_eq!(retried[0].source, "/worker-only/v2");
}

/// Post-load recheck ranks a newly Ready worker ahead of a NotReady peer.
#[tokio::test]
async fn post_load_recheck_prefers_ready_worker_over_not_ready_peer() {
    let mut h = Harness::new(default_config()).await;

    h.import_mesh_worker(
        "mesh-a",
        "grpc://127.0.0.1:31091",
        "recheck-rank",
        Some("/worker-only/a"),
        None,
        false,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    let job1 = initial.into_iter().next().expect("job1");

    // A NotReady peer with a missing template joins while job1 is in flight,
    // and worker A promotes to Ready; both coalesce into the single recheck bit.
    h.import_mesh_worker(
        "mesh-b",
        "grpc://127.0.0.1:31092",
        "recheck-rank",
        Some("/worker-only/b"),
        Some("/peer-only/missing.jinja"),
        false,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "overlapping import while a load is in flight must coalesce behind recheck_on_end"
    );

    h.import_mesh_worker(
        "mesh-a",
        "grpc://127.0.0.1:31091",
        "recheck-rank",
        Some("/worker-only/a"),
        None,
        true,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "Ready promotion during in-flight loads must arm recheck instead of queueing a duplicate"
    );

    assert!(h.execute_tokenizer_job(job1).await.is_err());
    let rechecked = h.drain_tokenizer_jobs().await;
    assert_eq!(rechecked.len(), 1);
    assert_eq!(
        (
            rechecked[0].source.as_str(),
            rechecked[0].chat_template_path.as_deref()
        ),
        ("/worker-only/a", None),
        "Ready worker must outrank NotReady peer on PostLoadRecheck"
    );
}

/// Overlapping Ready imports (bad B, valid C) during A's failing load still load C's valid source.
#[tokio::test]
async fn overlapping_ready_imports_load_third_workers_valid_source() {
    use smg_worker::test_support::RefusedAddress;

    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();

    let addr_a = RefusedAddress::reserve();
    let addr_b = RefusedAddress::reserve();
    let addr_c = RefusedAddress::reserve();

    h.import_mesh_worker(
        "mesh-3w-a",
        &format!("grpc://{}", addr_a.addr()),
        "three-worker-model",
        Some("/missing/worker-a"),
        None,
        true,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    let job_a = initial.into_iter().next().expect("job_a");

    // Ready workers B (bad path) and C (valid path) join in order while job_a is in flight.
    h.import_mesh_worker(
        "mesh-3w-b",
        &format!("grpc://{}", addr_b.addr()),
        "three-worker-model",
        Some("/missing/worker-b"),
        None,
        true,
    );
    h.import_mesh_worker(
        "mesh-3w-c",
        &format!("grpc://{}", addr_c.addr()),
        "three-worker-model",
        Some(&valid_source),
        None,
        true,
    );
    assert!(
        h.drain_tokenizer_jobs().await.is_empty(),
        "overlapping imports coalesce while a worker autoload is already in flight"
    );

    assert!(
        h.execute_tokenizer_job(job_a).await.is_ok(),
        "worker autoload resolves all live workers under lock and loads C's valid source"
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    let entry = h
        .app
        .tokenizer_registry
        .get_by_name("three-worker-model")
        .expect("third overlapping import with valid source must load");
    assert_eq!(
        entry.source, valid_source,
        "registered entry must record the winning worker's source"
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("three-worker-model"),
        None
    );
}

/// An overlapping worker autoload queued before DELETE does not reload the removed tokenizer.
#[tokio::test]
async fn queued_overlapping_import_skips_after_explicit_delete() {
    use std::collections::HashMap;

    use crate::workflow::steps::local::submit_tokenizer_job::submit_tokenizer_job;

    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();

    h.import_mesh_worker(
        "mesh-del-a",
        "grpc://127.0.0.1:31096",
        "del-overlap-model",
        Some(&valid_source),
        None,
        true,
    );
    let job_a = h
        .drain_tokenizer_jobs()
        .await
        .into_iter()
        .next()
        .expect("job_a");

    // Overlapping mesh import coalesces; a concurrent local registration queues a second job.
    h.import_mesh_worker(
        "mesh-del-b",
        "grpc://127.0.0.1:31097",
        "del-overlap-model",
        Some(&valid_source),
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());
    let labels = HashMap::from([("tokenizer_path".to_owned(), valid_source.clone())]);
    submit_tokenizer_job(
        &h.app,
        h.app.worker_job_queue.get().expect("queue"),
        "del-overlap-model",
        &labels,
        None,
    )
    .await;
    let job_b = h
        .drain_tokenizer_jobs()
        .await
        .into_iter()
        .next()
        .expect("job_b");

    assert!(h.execute_tokenizer_job(job_a).await.is_ok());
    let entry = h
        .app
        .tokenizer_registry
        .get_by_name("del-overlap-model")
        .expect("job_a loaded tokenizer");
    assert!(h.app.tokenizer_registry.remove_by_id(&entry.id).is_some());
    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "del-overlap-model",
    );

    assert!(h.execute_tokenizer_job(job_b).await.is_err());
    assert!(h.drain_tokenizer_jobs().await.is_empty());
    assert!(
        !h.app.tokenizer_registry.contains("del-overlap-model"),
        "queued worker autoload must not resurrect an explicitly deleted tokenizer"
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("del-overlap-model"),
        Some(TokenizerLoadFailure::Removed)
    );
}

/// A sourceless primary import reconciles from a live multi-model peer that advertises the model.
#[tokio::test]
async fn sourceless_import_reconciles_from_multi_model_peer_source() {
    let mut h = Harness::new(default_config()).await;
    let multi = BasicWorkerBuilder::new("grpc://127.0.0.1:31098")
        .models(vec![ModelCard::new("peer-a"), ModelCard::new("peer-b")])
        .label("tokenizer_path", "/tok/peer-ab")
        .connection_mode(ConnectionMode::Grpc)
        .build();
    h.app
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "mesh-multi-src".to_owned(),
            model_id: "peer-a".to_owned(),
            url: multi.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&multi.metadata().spec).expect("multi spec serializes"),
        });
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].name, "peer-a");

    h.import_mesh_worker(
        "mesh-sourceless-b",
        "grpc://127.0.0.1:31099",
        "peer-b",
        None,
        None,
        true,
    );
    let jobs = h.drain_tokenizer_jobs().await;
    assert_eq!(
        jobs.len(),
        1,
        "sourceless primary-b import must reconcile from multi-model peer source"
    );
    assert_eq!(jobs[0].name, "peer-b");
    assert_eq!(jobs[0].source, "/tok/peer-ab");
}

/// An import blocked in queue capacity reservation preserves an explicit DELETE once accepted.
#[tokio::test]
async fn queued_worker_autoload_waiting_for_slot_preserves_explicit_delete() {
    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();
    let queue = Arc::clone(h.app.worker_job_queue.get().expect("queue"));

    let mut held = Vec::new();
    for _ in 0..QueueTest::capacity(&queue) {
        held.push(QueueTest::reserve_slot(&queue).await.expect("slot"));
    }

    h.import_mesh_worker(
        "mesh-slot-wait",
        "grpc://127.0.0.1:31100",
        "slot-wait-model",
        Some(&valid_source),
        None,
        true,
    );
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    note_tokenizer_removed(
        &h.app.tokenizer_load_failures,
        &h.app.worker_registry,
        "slot-wait-model",
    );
    assert_eq!(
        h.app.tokenizer_load_failures.get("slot-wait-model"),
        Some(TokenizerLoadFailure::Removed)
    );
    drop(held);

    let jobs = h.drain_tokenizer_jobs().await;
    assert_eq!(
        jobs.len(),
        1,
        "import must have passed pre-submit check and waited on tx.reserve"
    );
    assert!(
        h.execute_tokenizer_job(jobs.into_iter().next().expect("job"))
            .await
            .is_err(),
        "worker autoload accepted after DELETE must skip instead of publishing"
    );
    assert!(!h.app.tokenizer_registry.contains("slot-wait-model"));
    assert_eq!(
        h.app.tokenizer_load_failures.get("slot-wait-model"),
        Some(TokenizerLoadFailure::Removed)
    );
}

/// A deferred Ready promotion loads from the promoted worker even when an earlier peer has a missing template.
#[tokio::test]
async fn deferred_promotion_loads_promoted_ready_worker_despite_failed_peer_template() {
    use smg_worker::test_support::RefusedAddress;

    let mut h = Harness::new(default_config()).await;
    let dir = tokenizer_dir();
    let valid_source = dir.path().to_str().expect("utf8").to_owned();
    let addr_a = RefusedAddress::reserve();
    let addr_b = RefusedAddress::reserve();

    h.import_mesh_worker(
        "mesh-def-a",
        &format!("grpc://{}", addr_a.addr()),
        "deferred-promo-model",
        Some("/worker-only/a"),
        Some("/peer-only/missing.jinja"),
        true,
    );
    let initial = h.drain_tokenizer_jobs().await;
    assert_eq!(initial.len(), 1);
    let job_a = initial.into_iter().next().expect("job_a");

    // NotReady worker B joins while Ready worker A is in flight, then promotes to Ready.
    h.import_mesh_worker(
        "mesh-def-b",
        &format!("grpc://{}", addr_b.addr()),
        "deferred-promo-model",
        Some(&valid_source),
        None,
        false,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    h.import_mesh_worker(
        "mesh-def-b",
        &format!("grpc://{}", addr_b.addr()),
        "deferred-promo-model",
        Some(&valid_source),
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    // A's in-flight load fails before engines run; the single recheck resolves both live workers and loads B.
    assert!(h.execute_tokenizer_job(job_a).await.is_err());
    let rechecked = h.drain_tokenizer_jobs().await;
    assert_eq!(rechecked.len(), 1);
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();
    assert!(
        h.execute_tokenizer_job(rechecked.into_iter().next().expect("recheck"))
            .await
            .is_ok(),
        "recheck must load newly Ready worker B without A's missing template blocking it"
    );
    let entry = h
        .app
        .tokenizer_registry
        .get_by_name("deferred-promo-model")
        .expect("tokenizer loaded from B");
    assert_eq!(entry.source, valid_source);
    assert_eq!(
        h.app.tokenizer_load_failures.get("deferred-promo-model"),
        None
    );
}

/// A later Ready promotion during a failing load must not starve an earlier Ready peer's source.
#[tokio::test]
async fn later_ready_promotion_does_not_starve_earlier_promoted_ready_worker() {
    use std::collections::VecDeque;

    use smg_worker::test_support::RefusedAddress;

    let mut h = Harness::new(default_config()).await;
    let valid_dir = tokenizer_dir();
    let staged_dir = tempfile::tempdir().expect("tempdir");
    let staged_source = staged_dir.path().to_str().expect("utf8").to_owned();
    h.app
        .workflow_engines
        .set(WorkflowEngines::new(&h.app.router_config))
        .ok();

    let addr_a = RefusedAddress::reserve();
    let addr_b = RefusedAddress::reserve();
    const MODEL: &str = "overwrite-promo-model";

    h.import_mesh_worker(
        "mesh-ow-a",
        &format!("grpc://{}", addr_a.addr()),
        MODEL,
        Some("/missing/worker-a"),
        None,
        false,
    );
    let job_a = h
        .drain_tokenizer_jobs()
        .await
        .into_iter()
        .next()
        .expect("job_a");

    h.import_mesh_worker(
        "mesh-ow-b",
        &format!("grpc://{}", addr_b.addr()),
        MODEL,
        Some(&staged_source),
        None,
        false,
    );
    for job in h.drain_tokenizer_jobs().await {
        assert!(h.execute_tokenizer_job(job).await.is_err());
    }

    // B promotes to Ready first, then A promotes to Ready while A's load is still in flight.
    h.import_mesh_worker(
        "mesh-ow-b",
        &format!("grpc://{}", addr_b.addr()),
        MODEL,
        Some(&staged_source),
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());
    h.import_mesh_worker(
        "mesh-ow-a",
        &format!("grpc://{}", addr_a.addr()),
        MODEL,
        Some("/missing/worker-a"),
        None,
        true,
    );
    assert!(h.drain_tokenizer_jobs().await.is_empty());

    // A's slow load finishes with an error and schedules the post-load recheck.
    assert!(h.execute_tokenizer_job(job_a).await.is_err());
    std::fs::copy(
        valid_dir.path().join("tokenizer.json"),
        staged_dir.path().join("tokenizer.json"),
    )
    .expect("stage tokenizer.json");

    let mut pending: VecDeque<_> = h.drain_tokenizer_jobs().await.into();
    assert_eq!(pending.len(), 1, "post-load recheck must queue one job");
    for _ in 0..8 {
        let Some(job) = pending.pop_front() else {
            break;
        };
        let _ = h.execute_tokenizer_job(job).await;
        pending.extend(h.drain_tokenizer_jobs().await);
    }

    let entry = h.app.tokenizer_registry.get_by_name(MODEL).expect(
        "earlier promoted Ready worker's valid source must load after later Ready promotion",
    );
    assert_eq!(entry.source, staged_source);
    assert_eq!(h.app.tokenizer_load_failures.get(MODEL), None);
}
