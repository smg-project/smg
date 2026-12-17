use super::tokenizer_source;
use crate::workflow::steps::local::test_support::labels_of;

/// A worker that names its model by id only, with neither a path label
/// nor a router flag: the id is the source (a local load that fails on
/// it falls back to the worker's bundle); an empty id is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, None, None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some(""), Some("")),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(&labels_of(&[("model_id", "")]), None, None),
        None
    );
    assert_eq!(tokenizer_source(&labels_of(&[]), None, None), None);
}

/// The operator's flags and the worker's path labels keep their
/// precedence over the id: `--tokenizer-path`, then `--model-path`, win
/// over an id-only worker, and a `tokenizer_path` or `model_path` label
/// wins over the flags as before.
#[test]
fn tokenizer_source_reads_the_model_id_only_after_the_flags_and_path_labels() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), None),
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(&id_only, None, Some("/opt/model")),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), Some("/opt/model")),
        Some("/opt/tok")
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(&with_paths, Some("/opt/tok"), None),
        Some("/engines/tok")
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(&with_model_path, Some("/opt/tok"), None),
        Some("/engines/weights")
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_multi_model_grpc_worker_loads_gates_readiness_and_releases_every_advertised_model() {
    use std::{sync::Arc, time::Duration};

    use axum::http::StatusCode;
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec as GatewayWorkerSpec};
    use smg_grand_central::service::{
        controller::{Controller, Scope, State, PRINCIPAL_ENTRY},
        proto::{
            grand_central_client::GrandCentralClient, worker_event::Event, DeregisterWorkerRequest,
            HealthPolicy, RegisterWorkerRequest, Role, WireMode, WorkerSpec,
        },
    };
    use smg_worker::{
        identity::basic::{ConnectionMode, Worker},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        registry::WorkerRegistry,
        test_support::RefusedAddress,
        worker::WorkerStatus,
        workflow::{RemoveFromWorkerRegistryStep, WorkerKind},
    };
    use tokio::sync::oneshot;
    use tonic::Request;
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use super::SubmitTokenizerJobStep;
    use crate::{
        app_context::{
            testing::app_context_for_tests, worker_follower_tests::controller_config, AppContext,
        },
        config::RouterConfig,
        routers::grpc::backend_client::BasicWorkerBuilder,
        server::health::ProbeState,
        workflow::{
            create_worker_workflow_data,
            steps::local::{
                create_worker_removal_workflow_data, ReleaseTokenizerStep,
                RemoveFromPolicyRegistryStep,
            },
            tokenizer_registration::test_support::tokenizer_dir,
            worker_events::spawn_worker_event_reactions,
            JobQueue, JobQueueConfig, WorkflowEngines,
        },
    };

    const WAIT: Duration = Duration::from_secs(10);

    let tok_dir = tokenizer_dir();
    let tok_path = tok_dir.path().to_str().expect("utf-8").to_owned();
    let tpl_1 = tok_dir.path().join("tpl_1.jinja");
    let tpl_2 = tok_dir.path().join("tpl_2.jinja");
    std::fs::write(&tpl_1, "template-1").expect("tpl_1");
    std::fs::write(&tpl_2, "template-2").expect("tpl_2");
    let tpl_1_str = tpl_1.to_str().expect("utf-8").to_owned();
    let tpl_2_str = tpl_2.to_str().expect("utf-8").to_owned();

    // Part 1: Local registration via SubmitTokenizerJobStep + local removal via ReleaseTokenizerStep.
    let local_app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    local_app
        .worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&local_app),
        ))
        .ok();
    local_app
        .workflow_engines
        .set(WorkflowEngines::new(&local_app.router_config))
        .ok();
    let local_state = ProbeState::new(local_app.inflight_tracker.clone());

    let local_refused = RefusedAddress::reserve();
    let card_1 = ModelCard::new("local-m1").with_chat_template(&tpl_1_str);
    let card_2 = ModelCard::new("local-m2").with_chat_template(&tpl_2_str);
    let local_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{}", local_refused.addr()))
            .models(vec![card_1.clone(), card_2.clone()])
            .label("model_path", &tok_path)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    local_app
        .worker_registry
        .register(Arc::clone(&local_worker))
        .expect("register local worker");

    let mut config = GatewayWorkerSpec::new(local_worker.url());
    config.models = vec![card_1, card_2].into();
    let mut data = create_worker_workflow_data(
        config,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&local_app),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.final_labels
        .insert("model_path".to_string(), tok_path.clone());
    data.actual_workers = Some(vec![Arc::clone(&local_worker)]);
    let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    SubmitTokenizerJobStep
        .execute(&mut step_ctx)
        .await
        .expect("submit step runs");

    let local_loaded = tokio::time::timeout(Duration::from_secs(3), async {
        while !local_app.tokenizer_registry.contains("local-m1")
            || !local_app.tokenizer_registry.contains("local-m2")
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        local_loaded.is_ok(),
        "local multi-model worker must load both tokenizers (m1={}, m2={})",
        local_app.tokenizer_registry.contains("local-m1"),
        local_app.tokenizer_registry.contains("local-m2"),
    );

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    assert_eq!(
        local_app
            .tokenizer_registry
            .get("local-m1")
            .expect("local-m1 tokenizer")
            .apply_chat_template(&messages, Default::default())
            .expect("m1 template"),
        "template-1"
    );
    assert_eq!(
        local_app
            .tokenizer_registry
            .get("local-m2")
            .expect("local-m2 tokenizer")
            .apply_chat_template(&messages, Default::default())
            .expect("m2 template"),
        "template-2"
    );

    local_state.recompute(
        &local_app.worker_registry,
        &local_app.tokenizer_registry,
        &local_app.router_config,
    );
    assert_eq!(local_state.readiness_response().status(), StatusCode::OK);

    let url = local_worker.url().to_string();
    let mut rem_data = create_worker_removal_workflow_data(
        url.clone(),
        None,
        Arc::clone(&local_app),
        WorkerJobAsker::Api,
    );
    rem_data.worker_urls = vec![url];
    rem_data.actual_workers_to_remove = Some(vec![local_worker]);
    let mut rem_ctx = WorkflowContext::new(WorkflowInstanceId::new(), rem_data);
    RemoveFromWorkerRegistryStep
        .execute(&mut rem_ctx)
        .await
        .expect("remove from worker registry");
    RemoveFromPolicyRegistryStep
        .execute(&mut rem_ctx)
        .await
        .expect("remove from policy registry");
    ReleaseTokenizerStep
        .execute(&mut rem_ctx)
        .await
        .expect("release tokenizers");
    assert!(
        !local_app.tokenizer_registry.contains("local-m1")
            && !local_app.tokenizer_registry.contains("local-m2"),
        "removing local multi-model worker must release both tokenizers (m1={}, m2={})",
        local_app.tokenizer_registry.contains("local-m1"),
        local_app.tokenizer_registry.contains("local-m2"),
    );

    // Part 2: Controller-imported multi-model worker via worker_events.
    let ctrl_refused = RefusedAddress::reserve();
    let ctrl_url = format!("grpc://{}", ctrl_refused.addr());

    let mut controller = Controller::bind(controller_config()).await.expect("bind");
    controller.identity_as_told("gateway").expect("gateway");
    controller.identity_as_told("control").expect("control");
    let gateway_addr = controller.addresses().of(Scope::Gateway).expect("gateway");
    let control_addr = controller.addresses().of(Scope::Control).expect("control");
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });

    let followed = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(gateway_addr.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("gateway starts"),
        );
        app.worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&app),
            ))
            .ok();
        app.workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .ok();
        spawn_worker_event_reactions(&app);
        let state = ProbeState::new(app.inflight_tracker.clone());

        let mut client = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");
        let mut health = HealthPolicy::default();
        health.disabled = true;
        let mut spec = WorkerSpec::default();
        spec.url = ctrl_url.clone();
        spec.wire = WireMode::Grpc.into();
        spec.role = Role::Single.into();
        spec.runtime = "sglang".to_owned();
        spec.models = vec!["ctrl-m1".to_owned(), "ctrl-m2".to_owned()];
        spec.labels.insert("model_path".to_owned(), tok_path);
        spec.health_policy = Some(health);
        let mut body = RegisterWorkerRequest::default();
        body.spec = Some(spec);
        let mut req = Request::new(body);
        req.metadata_mut()
            .insert(PRINCIPAL_ENTRY, "test-operator".parse().expect("principal"));
        let event = client
            .register_worker(req)
            .await
            .expect("register worker")
            .into_inner();
        let Some(Event::Registered(reg)) = event.event else {
            panic!("unexpected register response: {event:?}");
        };
        let worker_id = reg.id;
        let revision = reg.revision;

        let loaded = tokio::time::timeout(Duration::from_secs(3), async {
            while !app.tokenizer_registry.contains("ctrl-m1")
                || !app.tokenizer_registry.contains("ctrl-m2")
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(
            loaded.is_ok(),
            "controller-imported multi-model worker must load both tokenizers (m1={}, m2={})",
            app.tokenizer_registry.contains("ctrl-m1"),
            app.tokenizer_registry.contains("ctrl-m2"),
        );

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        assert_eq!(state.readiness_response().status(), StatusCode::OK);

        let mut dereg = DeregisterWorkerRequest::default();
        dereg.worker_id = worker_id;
        dereg.revision = revision;
        let mut req = Request::new(dereg);
        req.metadata_mut()
            .insert(PRINCIPAL_ENTRY, "test-operator".parse().expect("principal"));
        client
            .deregister_worker(req)
            .await
            .expect("deregister worker");

        tokio::time::timeout(WAIT, async {
            while app.tokenizer_registry.contains("ctrl-m1")
                || app.tokenizer_registry.contains("ctrl-m2")
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both tokenizers released after deregistration");

        stop.send(()).expect("stop controller");
    };

    let (served, ()) = tokio::join!(serve, followed);
    served.expect("controller stops");
}
