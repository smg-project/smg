use llm_tokenizer::TokenizerRegistry;
use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg_worker::{
    dispatch::DrainState,
    identity::basic::{ConnectionMode, Worker},
    workflow::{DrainWorkersStep, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep},
};
use wfaas::{
    StepExecutor, StepId, StepResult, StepStatus, WorkflowContext, WorkflowEngine, WorkflowError,
    WorkflowId, WorkflowInstanceId, WorkflowResult, WorkflowState, WorkflowStatus,
};

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::tokenizer_registration::{
        create_tokenizer_workflow_data, test_support::tokenizer_dir, LoadTokenizerStep,
        TokenizerConfigRequest,
    },
};

#[tokio::test(start_paused = true)]
async fn removing_a_models_last_worker_releases_its_tokenizer() {
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    for url in ["http://w1:8000", "http://w2:8000"] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", "/tok/m")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        app_context.worker_registry.register(worker);
    }
    let dir = tokenizer_dir();
    let mut registration = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            TokenizerConfigRequest {
                id: TokenizerRegistry::generate_id(),
                name: "m".to_string(),
                source: dir.path().to_str().unwrap().to_string(),
                chat_template_path: None,
                cache_config: None,
                fail_on_duplicate: false,
                for_worker: true,
            },
            Arc::clone(&app_context),
        ),
    );
    LoadTokenizerStep.execute(&mut registration).await.unwrap();

    for (url, remaining) in [("http://w1:8000", true), ("http://w2:8000", false)] {
        let workflow = create_worker_removal_workflow();
        let mut context = WorkflowContext::new(
            WorkflowInstanceId::new(),
            create_worker_removal_workflow_data(
                url.to_string(),
                RemovalSelection::ByUrl(None),
                Arc::clone(&app_context),
                WorkerJobAsker::Api,
            ),
        );
        for step in &workflow.steps {
            step.executor.execute(&mut context).await.unwrap();
        }
        assert_eq!(
            app_context.worker_registry.contains_model("m"),
            remaining,
            "a worker of the model after removing {url}"
        );
        assert_eq!(
            app_context.tokenizer_registry.contains("m"),
            remaining,
            "the model's tokenizer after removing {url}"
        );
    }
}

#[test]
fn worker_removal_deregisters_before_policy_cleanup() {
    let workflow = create_worker_removal_workflow();
    let registry_step = workflow
        .steps
        .iter()
        .find(|step| step.id == StepId::new("remove_from_worker_registry"))
        .unwrap();
    let policy_step = workflow
        .steps
        .iter()
        .find(|step| step.id == StepId::new("remove_from_policy_registry"))
        .unwrap();

    assert_eq!(registry_step.depends_on, vec![StepId::new("drain_workers")]);
    assert_eq!(
        policy_step.depends_on,
        vec![StepId::new("remove_from_worker_registry")]
    );
    assert_eq!(policy_step.timeout, None);
    assert!(workflow
        .steps
        .iter()
        .all(|step| step.id != StepId::new("update_remaining_policies")));
}

#[test]
fn the_tokenizer_release_waits_on_the_registry_step_alone() {
    let workflow = create_worker_removal_workflow();
    let release_step = workflow
        .steps
        .iter()
        .find(|step| step.id == StepId::new("release_tokenizer"))
        .unwrap();

    assert_eq!(
        release_step.depends_on,
        vec![StepId::new("remove_from_worker_registry")]
    );
}

struct FailingRemovalStep(&'static str);

#[async_trait::async_trait]
impl StepExecutor<WorkerRemovalWorkflowData> for FailingRemovalStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<WorkerRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        Err(WorkflowError::StepFailed {
            step_id: StepId::new(self.0),
            message: "the step timed out".to_string(),
        })
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

async fn settled(
    engine: &WorkflowEngine<WorkerRemovalWorkflowData>,
    instance_id: WorkflowInstanceId,
) -> WorkflowState<WorkerRemovalWorkflowData> {
    let mut state = engine.get_status(instance_id).await.unwrap();
    for _ in 0..600 {
        if state.status != WorkflowStatus::Running && state.status != WorkflowStatus::Pending {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        state = engine.get_status(instance_id).await.unwrap();
    }
    state
}

const HTTP_URL: &str = "http://strict:8000";

fn strict_removal(status: WorkerStatus) -> WorkflowContext<WorkerRemovalWorkflowData> {
    let registry = Arc::new(WorkerRegistry::new());
    let app = app_context_for_tests(RouterConfig::default(), registry.clone());
    let worker = Arc::new(
        BasicWorkerBuilder::new(HTTP_URL)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                drain_settle_secs: 7,
                ..Default::default()
            })
            .build(),
    );
    let id = registry.register(worker).unwrap();
    registry.transition_status(&id, status);
    let data = create_worker_removal_workflow_data(
        "http://not-the-target:8000".into(),
        RemovalSelection::Exact(registry.observe_http_drain(&id).unwrap().into_parts().0),
        app,
        WorkerJobAsker::Api,
    );
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test(start_paused = true)]
async fn strict_removal_settles_only_previously_ready_or_draining_workers() {
    use WorkerStatus::*;
    for status in [Ready, Draining, Pending, NotReady, Failed] {
        let mut ctx = strict_removal(status);
        let registry = ctx.data.host.as_ref().unwrap().worker_registry.clone();
        let id = registry.get_id_by_url(HTTP_URL).unwrap();
        let gate = registry.observe_http_drain(&id).unwrap().into_parts().2;
        FindWorkersToRemoveStep.execute(&mut ctx).await.unwrap();
        assert_eq!(ctx.data.worker_urls, [HTTP_URL]);
        let start = tokio::time::Instant::now();
        DrainWorkersStep.execute(&mut ctx).await.unwrap();
        let waits = matches!(status, Ready | Draining);
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(if waits { 7 } else { 0 })
        );
        assert_eq!(ctx.data.drained_workers.len(), usize::from(waits));
        assert_eq!(registry.get(&id).unwrap().status(), Draining);
        assert_eq!(gate.state(), DrainState::Drained);
        RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();
        assert!(registry.get(&id).is_none());
        assert_eq!(ctx.data.removed_workers[0].url(), HTTP_URL);
    }
}

#[tokio::test(start_paused = true)]
async fn strict_removal_leaves_replacements_before_and_during_settle() {
    for before_fence in [true, false] {
        let mut ctx = strict_removal(WorkerStatus::Ready);
        let registry = ctx.data.host.as_ref().unwrap().worker_registry.clone();
        let id = registry.get_id_by_url(HTTP_URL).unwrap();
        let replace = || {
            let next = Arc::new(BasicWorkerBuilder::new(HTTP_URL).build());
            assert!(registry.replace(&id, next));
            if before_fence {
                registry
                    .transition_status(&id, WorkerStatus::Draining)
                    .unwrap();
            }
            assert_eq!(
                registry.get(&id).unwrap().status() == WorkerStatus::Draining,
                before_fence
            );
        };
        FindWorkersToRemoveStep.execute(&mut ctx).await.unwrap();
        if before_fence {
            replace();
        }
        {
            let drain = DrainWorkersStep.execute(&mut ctx);
            tokio::pin!(drain);
            if !before_fence {
                assert!(futures::poll!(&mut drain).is_pending());
                replace();
            }
            drain.await.unwrap();
        }
        RemoveFromWorkerRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();
        assert!(ctx
            .data
            .actual_workers_to_remove
            .as_ref()
            .unwrap()
            .is_empty());
        assert!(ctx.data.removed_workers.is_empty());
        assert!(ctx.data.worker_urls.is_empty());
        assert!(ctx.data.affected_models.is_empty());
        registry
            .transition_status(&id, WorkerStatus::Ready)
            .unwrap();
        assert!(registry
            .observe_http_drain(&id)
            .unwrap()
            .gate()
            .clone()
            .try_reserve()
            .is_some());
    }
}

#[tokio::test(start_paused = true)]
async fn restored_strict_removal_rejects_a_different_registry() {
    let mut ctx = strict_removal(WorkerStatus::Ready);
    FindWorkersToRemoveStep.execute(&mut ctx).await.unwrap();
    let fresh = strict_removal(WorkerStatus::Ready);
    // Isolate the instance check: even the ID and the registration revision collide.
    let RemovalSelection::Exact(target) = fresh.data.config.selection else {
        panic!("an exact removal");
    };
    let mut saved = serde_json::to_value(&ctx.data).unwrap();
    saved["config"]["exact_http_registration"]["worker_id"] = serde_json::json!(target.worker_id());
    ctx.data = serde_json::from_value(saved).unwrap();
    ctx.data.host = fresh.data.host;
    DrainWorkersStep.execute(&mut ctx).await.unwrap();
    RemoveFromWorkerRegistryStep
        .execute(&mut ctx)
        .await
        .unwrap();
    let registry = &ctx.data.host.as_ref().unwrap().worker_registry;
    assert!(ctx.data.removed_workers.is_empty());
    assert!(registry
        .observe_http_drain(target.worker_id())
        .unwrap()
        .gate()
        .clone()
        .try_reserve()
        .is_some());
}

#[tokio::test(start_paused = true)]
async fn strict_fence_survives_a_failed_detach() {
    let ctx = strict_removal(WorkerStatus::Draining);
    let registry = ctx.data.host.as_ref().unwrap().worker_registry.clone();
    let id = registry.get_id_by_url(HTTP_URL).unwrap();
    registry
        .transition_status(&id, WorkerStatus::Ready)
        .unwrap();
    let mut workflow = create_worker_removal_workflow();
    workflow
        .steps
        .iter_mut()
        .find(|s| s.id == StepId::new(REMOVE_FROM_WORKER_REGISTRY_STEP))
        .unwrap()
        .executor = Arc::new(FailingRemovalStep(REMOVE_FROM_WORKER_REGISTRY_STEP));
    let engine = WorkflowEngine::new();
    engine.register_workflow(workflow).unwrap();
    let run = engine
        .start_workflow(WorkflowId::new("worker_removal"), ctx.data)
        .await
        .unwrap();
    assert_eq!(settled(&engine, run).await.status, WorkflowStatus::Failed);
    assert_eq!(registry.get(&id).unwrap().status(), WorkerStatus::Draining);
    assert_eq!(registry.transition_status(&id, WorkerStatus::Ready), None);
    assert_eq!(
        registry.observe_http_drain(&id).unwrap().gate().state(),
        DrainState::Drained
    );
}

/// A failed step's dependents are never scheduled, so the release depends on the registry step and
/// not on the cleanup.
#[tokio::test(start_paused = true)]
async fn a_failed_policy_cleanup_does_not_keep_the_departed_models_tokenizer() {
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    for url in ["http://w1:8000", "http://w2:8000"] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", "/tok/m")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        );
        app_context.worker_registry.register(worker);
    }
    let dir = tokenizer_dir();
    let mut registration = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            TokenizerConfigRequest {
                id: TokenizerRegistry::generate_id(),
                name: "m".to_string(),
                source: dir.path().to_str().unwrap().to_string(),
                chat_template_path: None,
                cache_config: None,
                fail_on_duplicate: false,
                for_worker: true,
            },
            Arc::clone(&app_context),
        ),
    );
    LoadTokenizerStep.execute(&mut registration).await.unwrap();

    let mut workflow = create_worker_removal_workflow();
    workflow
        .steps
        .iter_mut()
        .find(|step| step.id == StepId::new("remove_from_policy_registry"))
        .unwrap()
        .executor = Arc::new(FailingRemovalStep("remove_from_policy_registry"));
    let engine: WorkflowEngine<WorkerRemovalWorkflowData> = WorkflowEngine::new();
    engine.register_workflow(workflow).unwrap();

    for (url, remaining) in [("http://w1:8000", true), ("http://w2:8000", false)] {
        let instance_id = engine
            .start_workflow(
                WorkflowId::new("worker_removal"),
                create_worker_removal_workflow_data(
                    url.to_string(),
                    RemovalSelection::ByUrl(None),
                    Arc::clone(&app_context),
                    WorkerJobAsker::Api,
                ),
            )
            .await
            .unwrap();
        let state = settled(&engine, instance_id).await;
        assert_eq!(
            state.status,
            WorkflowStatus::Failed,
            "the workflow after removing {url}"
        );
        assert_eq!(
            state.step_states[&StepId::new("remove_from_policy_registry")].status,
            StepStatus::Failed,
            "the policy cleanup after removing {url}"
        );
        assert_eq!(
            state.step_states[&StepId::new("release_tokenizer")].status,
            StepStatus::Succeeded,
            "the release after removing {url}"
        );
        assert_eq!(
            app_context.worker_registry.contains_model("m"),
            remaining,
            "a worker of the model after removing {url}"
        );
        assert_eq!(
            app_context.tokenizer_registry.contains("m"),
            remaining,
            "the model's tokenizer after removing {url}"
        );
    }
}
