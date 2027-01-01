use openai_protocol::model_card::ModelCard;
use smg_worker::{jobs::WorkerJobAsker, labels::SHADOW_LABEL};

use super::*;
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[path = "cleanup_wait.rs"]
mod cleanup_wait;

fn worker_at(url: &str, model_id: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model_id))
            .build(),
    )
}

fn worker(model_id: &str) -> Arc<dyn Worker> {
    worker_at("http://worker:8080", model_id)
}

#[tokio::test]
async fn registration_yields_to_cleanup_and_cancels_without_a_late_write() {
    use std::time::Duration;

    use openai_protocol::worker::WorkerSpec;
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        workflow::create_worker_workflow_data,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let app = app_context_for_tests(RouterConfig::default(), registry.clone());
    let url = "http://rejoin:8080";
    let id = registry.reserve_id_for_url(url);
    let post = |workers| {
        let mut data = create_worker_workflow_data(
            WorkerSpec::new(url),
            WorkerRegistrationMode::CreateOnly,
            app.clone(),
            WorkerJobAsker::Api,
        );
        data.actual_workers = Some(workers);
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    // A blocking poll would prevent even this current-thread runtime's deadline
    // from firing. Bound the hold independently so that regression fails, not hangs.
    let (ready, started) = tokio::sync::oneshot::channel();
    let (release, hold) = std::sync::mpsc::channel();
    let cleanup = tokio::task::spawn_blocking({
        let registry = registry.clone();
        move || {
            let _claim = registry.claim_url_cleanup(url).unwrap();
            ready.send(()).unwrap();
            hold.recv_timeout(Duration::from_secs(5)).unwrap();
        }
    });
    started.await.unwrap();
    let other = "http://first-in-batch:8080";
    let mut cancelled = post(vec![worker_at(other, "m"), worker_at(url, "m")]);
    assert!(tokio::time::timeout(
        Duration::from_millis(10),
        RegisterWorkersStep.execute(&mut cancelled)
    )
    .await
    .is_err());
    assert!(registry.get_id_by_url_or_reservation(other).is_none());
    assert_eq!(
        registry.get_id_by_url_or_reservation(url).as_ref(),
        Some(&id)
    );

    let next = worker_at(url, "next");
    let mut retry = post(vec![next.clone()]);
    let mut commit = RegisterWorkersStep.execute(&mut retry);
    assert!(futures::poll!(&mut commit).is_pending());
    release.send(()).unwrap();
    cleanup.await.unwrap();
    commit.await.unwrap();
    assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &next));
    assert!(registry.get_id_by_url_or_reservation(other).is_none());
}

#[test]
fn the_registry_names_what_a_registration_left_in_it() {
    use openai_protocol::worker::WorkerSpec;
    use wfaas::{WorkflowId, WorkflowInstanceId};

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::steps::create_worker_workflow_data,
    };
    let url = "http://worker:8080";
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::CreateOnly,
        app_context_for_tests(RouterConfig::default(), Arc::clone(&registry)),
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![Arc::clone(&worker)]);
    let state = WorkflowState::new(
        WorkflowInstanceId::new(),
        WorkflowId::new("worker_registration"),
        data,
    );
    assert_eq!(
        registered_entries(&registry, &state),
        HashMap::from([(id.as_str().to_string(), Some(worker.revision()))]),
        "the registration's worker is the entry under its URL"
    );
    registry.remove(&id);
    let other: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    registry.register(other).expect("another worker registers");
    assert!(
        registered_entries(&registry, &state).is_empty(),
        "the worker under the URL is not this registration's"
    );
}

#[tokio::test]
async fn registered_entries_keeps_same_id_rebuilds_and_excludes_fresh_ids() {
    use openai_protocol::worker::WorkerSpec;
    use wfaas::{WorkflowContext, WorkflowId, WorkflowInstanceId};

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::steps::create_worker_workflow_data,
    };
    let base = "http://worker:8080";
    let make_rank = |rank| -> Arc<dyn Worker> {
        Arc::new(BasicWorkerBuilder::new(base).dp_config(rank, 2).build())
    };
    let registry = Arc::new(WorkerRegistry::new());
    let app_context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(base),
        WorkerRegistrationMode::CreateOnly,
        app_context,
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![make_rank(0), make_rank(1)]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RegisterWorkersStep
        .execute(&mut ctx)
        .await
        .expect("both ranks register");
    let r0 = registry.get_id_by_url(&format!("{base}@0")).unwrap();
    let r1 = registry.get_id_by_url(&format!("{base}@1")).unwrap();
    let state = WorkflowState::new(
        WorkflowInstanceId::new(),
        WorkflowId::new("worker_registration"),
        ctx.data,
    );
    // Both ranks rebuilt under their acquired ids still match with no revision guard.
    assert!(registry.replace_claiming_local(&r0, make_rank(0), 0));
    assert!(registry.replace_claiming_local(&r1, make_rank(1), 0));
    assert_eq!(
        registered_entries(&registry, &state),
        HashMap::from([
            (r0.as_str().to_string(), None),
            (r1.as_str().to_string(), None),
        ])
    );
    // Rank 1 removed and claimed under a fresh id is excluded while rebuilt rank 0 stays.
    registry.remove(&r1);
    let r1_fresh = registry.register(make_rank(1)).expect("fresh owner claims");
    assert_ne!(r1_fresh, r1);
    assert_eq!(
        registered_entries(&registry, &state),
        HashMap::from([(r0.as_str().to_string(), None)])
    );
}

#[test]
fn a_terminal_state_says_whether_its_registry_step_landed() {
    use openai_protocol::worker::WorkerSpec;
    use wfaas::{StepState, WorkflowId, WorkflowInstanceId, WorkflowStatus};

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::steps::create_worker_workflow_data,
    };
    let data = create_worker_workflow_data(
        WorkerSpec::new("http://worker:8080"),
        WorkerRegistrationMode::CreateOnly,
        app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new())),
        WorkerJobAsker::Api,
    );
    let mut state = WorkflowState::new(
        WorkflowInstanceId::new(),
        WorkflowId::new("worker_registration"),
        data,
    );
    state.status = WorkflowStatus::Cancelled;
    assert!(
        !registered_in(&state),
        "no record of the step, nothing landed"
    );
    let step = StepId::new(REGISTER_WORKERS_STEP);
    for status in [
        StepStatus::Pending,
        StepStatus::Running,
        StepStatus::Failed,
        StepStatus::Skipped,
    ] {
        state.step_states.insert(
            step.clone(),
            StepState {
                status,
                ..StepState::default()
            },
        );
        assert!(
            !registered_in(&state),
            "a {status:?} registry step landed nothing"
        );
    }
    state.step_states.insert(
        step,
        StepState {
            status: StepStatus::Succeeded,
            ..StepState::default()
        },
    );
    assert!(
        registered_in(&state),
        "a cancelled workflow whose registry step succeeded left its workers"
    );
}

fn replace_by_id(worker_id: &WorkerId, expected_revision: u64) -> WorkerRegistrationMode {
    WorkerRegistrationMode::ReplaceById {
        worker_id: worker_id.as_str().to_string(),
        expected_revision,
    }
}

#[test]
fn create_only_rejects_duplicate_url_and_keeps_existing_worker() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();

    let result = register_worker(
        &registry,
        worker("replacement-model"),
        &WorkerRegistrationMode::CreateOnly,
    );

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
    assert_eq!(
        registry.get_id_by_url("http://worker:8080"),
        Some(original_id)
    );
    assert_eq!(registry.get_by_model("original-model").len(), 1);
    assert!(registry.get_by_model("replacement-model").is_empty());
}

#[test]
fn upsert_replaces_the_worker_at_the_same_url() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();

    let new_id = register_worker(
        &registry,
        worker("replacement-model"),
        &WorkerRegistrationMode::Upsert,
    )
    .unwrap();

    assert_eq!(new_id, original_id);
    assert_eq!(registry.get_id_by_url("http://worker:8080"), Some(new_id));
    assert_eq!(registry.get_by_model("replacement-model").len(), 1);
    assert!(registry.get_by_model("original-model").is_empty());
}

#[test]
fn upsert_puts_no_live_worker_at_a_shadow_workers_address() {
    let registry = WorkerRegistry::new();
    let built = |url: &str| BasicWorkerBuilder::new(url).model(ModelCard::new("m"));
    let shadow = |url: &str| built(url).label(SHADOW_LABEL, "new");
    registry.register(Arc::new(shadow("http://alone:8000").build()));
    let rank = shadow("http://ranks:8000").dp_config(1, 2).build();
    registry.register(Arc::new(rank));

    let upsert = |worker: BasicWorkerBuilder| {
        let batch: [Arc<dyn Worker>; 1] = [Arc::new(worker.build())];
        check_batch(&registry, &batch, &WorkerRegistrationMode::Upsert, None)
    };
    for url in ["http://alone:8000", "http://ranks:8000"] {
        let refused = upsert(built(url));
        assert!(
            matches!(refused, Err(WorkflowError::StepFailed { .. })),
            "{url}"
        );
        assert!(upsert(shadow(url)).is_ok(), "{url} stays in a set");
    }
    assert!(upsert(built("http://other:8000")).is_ok());
}

#[test]
fn a_batch_waits_for_the_last_write_of_another_at_the_same_address() {
    use std::{sync::mpsc, thread, time::Duration};

    let base = "http://race:8000";
    let ranks = |shadow: bool| -> [Arc<dyn Worker>; 2] {
        [0, 1].map(|rank| {
            let mut built = BasicWorkerBuilder::new(base).dp_config(rank, 2);
            if shadow {
                built = built.label(SHADOW_LABEL, "new");
            }
            Arc::new(built.build()) as Arc<dyn Worker>
        })
    };
    let upsert = |registry: &Arc<WorkerRegistry>, batch: &[Arc<dyn Worker>]| {
        write_batch(registry, batch, &WorkerRegistrationMode::Upsert, None, None).is_ok()
    };
    for shadow_first in [false, true] {
        let registry = Arc::new(WorkerRegistry::new());
        let (sender, receiver) = mpsc::channel();
        let (second, other) = (ranks(!shadow_first), Arc::clone(&registry));
        registration_hold::on_after_register(&format!("{base}@0"), move || {
            let ((begun, began), (done, end)) = (mpsc::channel(), mpsc::channel());
            let thread = thread::spawn(move || {
                assert!(WRITES.try_lock().is_none(), "the first batch holds it");
                let _ = begun.send(());
                let written = upsert(&other, &second);
                let _ = done.send(());
                written
            });
            began.recv().expect("the thread runs");
            let waits = end.recv_timeout(Duration::from_millis(300)).is_err();
            sender.send((thread, waits)).expect("the test listens");
        });
        assert!(upsert(&registry, &ranks(shadow_first)));
        let (thread, waits) = receiver.try_recv().expect("the hook ran");
        let written = thread.join().expect("the second batch ends");
        assert!(waits, "a batch wrote between two writes of another");
        assert_eq!(written, !shadow_first, "no live worker replaces a shadow");
        for worker in ranks(true) {
            let left = registry.get_by_url(worker.url()).expect("a rank");
            assert!(left.metadata().spec.labels.contains_key(SHADOW_LABEL));
        }
    }
}

#[test]
fn create_only_rejects_the_batch_before_registering_any_worker() {
    let registry = WorkerRegistry::new();
    registry
        .register(worker_at("http://rank1:8080", "taken"))
        .unwrap();

    // A data-parallel spec expands to several workers. Rank 0 is free and
    // rank 1 is taken, so the whole batch must be refused untouched.
    let batch = vec![
        worker_at("http://rank0:8080", "new-model"),
        worker_at("http://rank1:8080", "new-model"),
    ];
    let result = check_batch(&registry, &batch, &WorkerRegistrationMode::CreateOnly, None);

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
    assert!(registry.get_by_url("http://rank0:8080").is_none());
    assert_eq!(registry.get_by_model("taken").len(), 1);
    assert!(registry.get_by_model("new-model").is_empty());
}

#[test]
fn replace_by_id_refuses_a_multi_worker_batch() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();

    let batch = vec![
        worker_at("http://worker:8080", "new-model"),
        worker_at("http://worker:8081", "new-model"),
    ];
    let result = check_batch(&registry, &batch, &replace_by_id(&original_id, 0), None);

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
}

#[test]
fn replace_by_id_applies_the_new_spec() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();

    let new_id = register_worker(
        &registry,
        worker("replacement-model"),
        &replace_by_id(&original_id, 0),
    )
    .unwrap();

    assert_eq!(new_id, original_id);
    assert_eq!(registry.get_by_model("replacement-model").len(), 1);
    assert!(registry.get_by_model("original-model").is_empty());
}

#[test]
fn replace_by_id_does_not_restore_an_older_spec_over_a_newer_one() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();

    // Two PUTs are accepted while the worker sits at revision 0, and the
    // newer one finishes first. Replacing bumps the revision.
    register_worker(
        &registry,
        worker("newer-model"),
        &replace_by_id(&original_id, 0),
    )
    .unwrap();

    let result = register_worker(
        &registry,
        worker("older-model"),
        &replace_by_id(&original_id, 0),
    );

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
    assert_eq!(registry.get_by_model("newer-model").len(), 1);
    assert!(registry.get_by_model("older-model").is_empty());
}

#[tokio::test]
async fn create_only_rejects_a_batch_that_repeats_a_url() {
    use openai_protocol::worker::WorkerSpec;
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        workflow::create_worker_workflow_data,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let app = app_context_for_tests(RouterConfig::default(), registry.clone());
    let urls = ["http://rank0:8080", "http://rank1:8080"];
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(urls[0]),
        WorkerRegistrationMode::CreateOnly,
        app,
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![
        worker_at(urls[0], "new-model"),
        worker_at(urls[0], "new-model"),
        worker_at(urls[1], "new-model"),
    ]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let result = RegisterWorkersStep.execute(&mut ctx).await;
    assert!(matches!(
        result,
        Err(WorkflowError::StepFailed { message, .. }) if message.contains("appears twice")
    ));

    // Admission precedes validation. A failed batch must leave both URLs
    // vacant and available for cleanup, including the one claimed twice.
    let (done, result) = tokio::sync::oneshot::channel();
    let cleanup = std::thread::spawn(move || {
        let _ = done.send(
            urls.iter()
                .all(|url| registry.claim_url_cleanup(url).is_some()),
        );
    });
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(5), result)
            .await
            .expect("failed registration leaked a publication claim")
            .unwrap()
    );
    cleanup.join().unwrap();
}

#[test]
fn replace_by_id_does_not_resurrect_a_removed_worker() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();
    assert!(registry.remove(&original_id).is_some());

    let result = register_worker(
        &registry,
        worker("replacement-model"),
        &replace_by_id(&original_id, 0),
    );

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
    assert!(registry.get_by_url("http://worker:8080").is_none());
}

#[test]
fn replace_by_id_does_not_overwrite_a_recreated_worker() {
    let registry = WorkerRegistry::new();
    let original_id = registry.register(worker("original-model")).unwrap();
    assert!(registry.remove(&original_id).is_some());
    let recreated_id = registry.register(worker("recreated-model")).unwrap();
    assert_ne!(recreated_id, original_id);

    let result = register_worker(
        &registry,
        worker("replacement-model"),
        &replace_by_id(&original_id, 0),
    );

    assert!(matches!(result, Err(WorkflowError::StepFailed { .. })));
    assert_eq!(
        registry.get_id_by_url("http://worker:8080"),
        Some(recreated_id)
    );
    assert_eq!(registry.get_by_model("recreated-model").len(), 1);
    assert!(registry.get_by_model("replacement-model").is_empty());
}

fn worker_overriding_retries(
    url: &str,
    model_id: &str,
    gateway: &smg_worker::settings::RetryConfig,
    max_retries: u32,
) -> Arc<dyn Worker> {
    use openai_protocol::worker::{ResilienceUpdate, WorkerSpec};
    use smg_worker::health::{
        circuit_breaker::CircuitBreakerConfig, resilience::resolve_resilience,
    };

    let overrides = ResilienceUpdate {
        max_retries: Some(max_retries),
        ..Default::default()
    };
    let (resolved, _breaker) = resolve_resilience(
        gateway,
        &CircuitBreakerConfig::default(),
        true,
        true,
        &overrides,
    );
    let mut spec = WorkerSpec::new(url);
    spec.resilience = overrides;
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .model(ModelCard::new(model_id))
            .resilience(resolved)
            .build(),
    )
}

#[tokio::test]
async fn a_model_reads_the_gateways_retries_once_no_worker_overrides_them() {
    use crate::{app_context::testing::app_context_for_tests, config::RouterConfig};

    let url = "http://worker:8080";
    let registry = Arc::new(WorkerRegistry::new());
    let mut router_config = RouterConfig::default();
    // Off the default, so a model left with the default's retries fails the last check.
    router_config.retry.max_retries += 2;
    let app_context = app_context_for_tests(router_config, Arc::clone(&registry));
    let gateway = app_context.router_config.effective_retry_config();
    let overridden = gateway.max_retries + 3;
    let first = worker_overriding_retries(url, "model", &gateway, overridden);
    write_batch(
        &registry,
        &[Arc::clone(&first)],
        &WorkerRegistrationMode::CreateOnly,
        None,
        None,
    )
    .expect("the worker with the override registers");
    assert_eq!(
        registry
            .get_retry_config("model")
            .map(|retry| retry.max_retries),
        Some(overridden),
        "the model reads its worker's override"
    );

    let id = registry.get_id_by_url(url).expect("the worker has an id");
    write_batch(
        &registry,
        &[worker_at(url, "model")],
        &replace_by_id(&id, first.revision()),
        None,
        None,
    )
    .expect("a spec without an override replaces it");
    assert_eq!(
        registry
            .get_retry_config("model")
            .unwrap_or_else(|| gateway.clone()),
        gateway,
        "the override went with the spec that carried it"
    );
}

#[tokio::test]
async fn a_model_keeps_the_retries_another_of_its_workers_still_overrides() {
    use crate::{app_context::testing::app_context_for_tests, config::RouterConfig};

    let url = "http://worker-a:8080";
    let registry = Arc::new(WorkerRegistry::new());
    let app_context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let gateway = app_context.router_config.effective_retry_config();
    let overridden = gateway.max_retries + 1;
    let first = worker_overriding_retries(url, "model", &gateway, gateway.max_retries + 3);
    let second = worker_overriding_retries("http://worker-b:8080", "model", &gateway, overridden);
    for worker in [Arc::clone(&first), second] {
        write_batch(
            &registry,
            &[worker],
            &WorkerRegistrationMode::CreateOnly,
            None,
            None,
        )
        .expect("a worker with the override registers");
    }

    let id = registry.get_id_by_url(url).expect("the worker has an id");
    write_batch(
        &registry,
        &[worker_at(url, "model")],
        &replace_by_id(&id, first.revision()),
        None,
        None,
    )
    .expect("a spec without an override replaces the first worker");
    assert_eq!(
        registry
            .get_retry_config("model")
            .map(|retry| retry.max_retries),
        Some(overridden),
        "the second worker's override still stands"
    );
}

#[tokio::test]
async fn a_model_reads_the_gateways_retries_once_its_overriding_worker_left() {
    use crate::{app_context::testing::app_context_for_tests, config::RouterConfig};

    let registry = Arc::new(WorkerRegistry::new());
    let app_context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let gateway = app_context.router_config.effective_retry_config();
    let overriding = worker_overriding_retries(
        "http://worker-a:8080",
        "model",
        &gateway,
        gateway.max_retries + 3,
    );
    for worker in [overriding, worker_at("http://worker-b:8080", "model")] {
        write_batch(
            &registry,
            &[worker],
            &WorkerRegistrationMode::CreateOnly,
            None,
            None,
        )
        .expect("a worker of the model registers");
    }
    let id = registry
        .get_id_by_url("http://worker-a:8080")
        .expect("the overriding worker has an id");
    assert!(registry.remove(&id).is_some());
    assert_eq!(
        registry
            .get_retry_config("model")
            .unwrap_or_else(|| gateway.clone()),
        gateway,
        "no worker of the model carries the override any more"
    );
}

#[tokio::test]
async fn check_batch_rejects_stale_or_mismatched_pool_tls_policy_guard() {
    use openai_protocol::worker::WorkerSpec;
    use smg_worker::{
        connection::backend_tls::{
            BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard,
        },
        inference_pool::InferencePoolKey,
    };
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig, server::http_client,
        workflow::create_worker_workflow_data,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "llama").unwrap();
    let policy_v1 = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v1".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    let policy_v2 = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-v2".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    tls_registry.replace(HashMap::from([(pool.clone(), Arc::clone(&policy_v1))]));
    let guard_v1 =
        PoolTlsPolicyGuard::new(Arc::clone(&tls_registry), pool.clone(), policy_v1.digest());

    let guarded: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://10.0.0.1:8443")
            .model(ModelCard::new("llama"))
            .http_client(Arc::new(http_client()))
            .http_client_policy_guard(guard_v1)
            .build(),
    );

    check_batch(
        &registry,
        std::slice::from_ref(&guarded),
        &WorkerRegistrationMode::Upsert,
        Some(policy_v1.digest()),
    )
    .expect("live matching pool TLS guard must be accepted");

    let err = check_batch(
        &registry,
        std::slice::from_ref(&guarded),
        &WorkerRegistrationMode::Upsert,
        Some(policy_v2.digest()),
    )
    .expect_err("mismatched expected digest must fail closed");
    assert!(matches!(err, WorkflowError::StepFailed { .. }));

    let mut data = create_worker_workflow_data(
        WorkerSpec::new(guarded.url()),
        WorkerRegistrationMode::Upsert,
        app_context_for_tests(RouterConfig::default(), registry.clone()),
        WorkerJobAsker::Api,
    );
    let claim = registry.claim_url_cleanup(guarded.url()).unwrap();
    data.expected_pool_tls_digest = Some(policy_v1.digest());
    data.actual_workers = Some(vec![guarded.clone()]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let mut commit = RegisterWorkersStep.execute(&mut ctx);
    assert!(futures::poll!(&mut commit).is_pending());
    tls_registry.replace(HashMap::from([(pool, Arc::clone(&policy_v2))]));
    drop(claim);
    let err = commit
        .await
        .expect_err("rotation during cleanup must reject publication");
    assert!(err.to_string().contains(STALE_POOL_TLS_POLICY));
    assert!(registry.get_by_url(guarded.url()).is_none());
}
