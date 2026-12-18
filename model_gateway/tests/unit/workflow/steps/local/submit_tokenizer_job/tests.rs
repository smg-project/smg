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

        let loaded = tokio::time::timeout(WAIT, async {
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

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn imported_not_ready_worker_retries_missing_secondary_tokenizer_on_ready() {
    use std::{sync::Arc, time::Duration};

    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
    use smg_worker::{
        identity::basic::ConnectionMode,
        registry::{RemoteWorkerState, WorkerRegistry},
        test_support::RefusedAddress,
        worker::WorkerStatus,
    };

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        workflow::{
            note_tokenizer_removed, tokenizer_registration::test_support::tokenizer_dir,
            worker_events::spawn_worker_event_reactions, JobQueue, JobQueueConfig,
            TokenizerLoadFailure, WorkflowEngines,
        },
    };

    let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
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
    tokio::task::yield_now().await;

    // Primary model "a" is already loaded.
    app.tokenizer_registry
        .load("tok-a", "a", "mock", || async {
            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
        })
        .await
        .expect("preload primary a");

    // Source directory is absent while the imported worker is NotReady, so the initial
    // autoload falls back to GetTokenizer and exhausts retries with no eligible worker.
    let parent = tempfile::tempdir().expect("tempdir");
    let late_dir = parent.path().join("tok");
    let late_path = late_dir.to_str().expect("utf-8").to_owned();

    let refused = RefusedAddress::reserve();
    let url = format!("grpc://{}", refused.addr());
    let mut spec = WorkerSpec::new(&url);
    spec.connection_mode = ConnectionMode::Grpc;
    spec.models = vec![
        ModelCard::new("a"),
        ModelCard::new("b"),
        ModelCard::new("c"),
        ModelCard::new("d"),
    ]
    .into();
    spec.labels.insert("model_path".to_owned(), late_path);
    let spec_bytes = serde_json::to_vec(&spec).expect("encode spec");

    let not_ready = RemoteWorkerState {
        worker_id: "mesh-multi-1".to_owned(),
        model_id: "a".to_owned(),
        url: url.clone(),
        health: false,
        version: 1,
        spec: spec_bytes.clone(),
    };
    app.worker_registry.on_remote_worker_state(&not_ready);
    let id = app.worker_registry.get_id_by_url(&url).expect("imported");
    assert_eq!(
        app.worker_registry.get(&id).expect("worker").status(),
        WorkerStatus::NotReady
    );

    // Wait for all three secondary models to exhaust retries while NotReady.
    let failed = tokio::time::timeout(Duration::from_secs(15), async {
        while app.tokenizer_load_failures.get("b").is_none()
            || app.tokenizer_load_failures.get("c").is_none()
            || app.tokenizer_load_failures.get("d").is_none()
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await;
    assert!(
        failed.is_ok(),
        "secondary models must exhaust retries while imported worker is NotReady"
    );

    // Mark c as operator-removed and d as a non-eligible-worker failure; neither may retry.
    note_tokenizer_removed(&app.tokenizer_load_failures, &app.worker_registry, "c");
    app.tokenizer_load_failures.record(
        "d",
        TokenizerLoadFailure::Failed("bundle extraction/load failed: corrupt".to_owned()),
    );

    // Make the tokenizer source available and promote the imported worker NotReady -> Ready.
    let valid = tokenizer_dir();
    std::fs::create_dir_all(&late_dir).expect("create late_dir");
    std::fs::copy(
        valid.path().join("tokenizer.json"),
        late_dir.join("tokenizer.json"),
    )
    .expect("copy tokenizer.json");

    let ready = RemoteWorkerState {
        health: true,
        ..not_ready
    };
    app.worker_registry.on_remote_worker_state(&ready);
    assert_eq!(
        app.worker_registry.get(&id).expect("worker").status(),
        WorkerStatus::Ready
    );

    let loaded = tokio::time::timeout(Duration::from_secs(5), async {
        while !app.tokenizer_registry.contains("b") {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        loaded.is_ok(),
        "secondary model b must retry and load when its imported worker promotes to Ready"
    );

    // Give the event loop a moment to ensure c and d were not retried.
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        !app.tokenizer_registry.contains("c"),
        "operator-removed tokenizer c must not be reloaded on worker promotion"
    );
    assert_eq!(
        app.tokenizer_load_failures.get("c"),
        Some(TokenizerLoadFailure::Removed)
    );
    assert!(
        !app.tokenizer_registry.contains("d"),
        "unrelated tokenizer load failure d must not be retried on worker promotion"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn sourceless_worker_promotion_preserves_and_reuses_peer_tokenizer_retry() {
    use std::{sync::Arc, time::Duration};

    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
    use smg_worker::{
        identity::basic::ConnectionMode,
        registry::{RemoteWorkerState, WorkerRegistry},
        test_support::RefusedAddress,
    };

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        workflow::{
            tokenizer_registration::test_support::tokenizer_dir,
            worker_events::spawn_worker_event_reactions, JobQueue, JobQueueConfig, WorkflowEngines,
        },
    };

    let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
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
    tokio::task::yield_now().await;

    app.tokenizer_registry
        .load("tok-a", "a", "mock", || async {
            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
        })
        .await
        .expect("preload primary a");

    let parent = tempfile::tempdir().expect("tempdir");
    let late_dir_b = parent.path().join("tok-b");
    let late_dir_c = parent.path().join("tok-c");
    let valid = tokenizer_dir();

    let refused_b_no_src = RefusedAddress::reserve();
    let url_b_no_src = format!("grpc://{}", refused_b_no_src.addr());
    let mut spec_b_no_src = WorkerSpec::new(&url_b_no_src);
    spec_b_no_src.connection_mode = ConnectionMode::Grpc;
    spec_b_no_src.models = vec![ModelCard::new("a"), ModelCard::new("b")].into();

    let refused_b_src = RefusedAddress::reserve();
    let url_b_src = format!("grpc://{}", refused_b_src.addr());
    let mut spec_b_src = WorkerSpec::new(&url_b_src);
    spec_b_src.connection_mode = ConnectionMode::Grpc;
    spec_b_src.models = vec![ModelCard::new("a"), ModelCard::new("b")].into();
    spec_b_src.labels.insert(
        "model_path".to_owned(),
        late_dir_b.to_str().expect("utf-8").to_owned(),
    );

    let refused_c_src = RefusedAddress::reserve();
    let url_c_src = format!("grpc://{}", refused_c_src.addr());
    let mut spec_c_src = WorkerSpec::new(&url_c_src);
    spec_c_src.connection_mode = ConnectionMode::Grpc;
    spec_c_src.models = vec![ModelCard::new("a"), ModelCard::new("c")].into();
    spec_c_src.labels.insert(
        "model_path".to_owned(),
        late_dir_c.to_str().expect("utf-8").to_owned(),
    );

    let refused_c_no_src = RefusedAddress::reserve();
    let url_c_no_src = format!("grpc://{}", refused_c_no_src.addr());
    let mut spec_c_no_src = WorkerSpec::new(&url_c_no_src);
    spec_c_no_src.connection_mode = ConnectionMode::Grpc;
    spec_c_no_src.models = vec![ModelCard::new("a"), ModelCard::new("c")].into();

    let state_b_no_src = RemoteWorkerState {
        worker_id: "mesh-b-nosrc".to_owned(),
        model_id: "a".to_owned(),
        url: url_b_no_src,
        health: false,
        version: 1,
        spec: serde_json::to_vec(&spec_b_no_src).expect("encode spec"),
    };
    let state_b_src = RemoteWorkerState {
        worker_id: "mesh-b-src".to_owned(),
        model_id: "a".to_owned(),
        url: url_b_src,
        health: false,
        version: 1,
        spec: serde_json::to_vec(&spec_b_src).expect("encode spec"),
    };
    let state_c_src = RemoteWorkerState {
        worker_id: "mesh-c-src".to_owned(),
        model_id: "a".to_owned(),
        url: url_c_src,
        health: false,
        version: 1,
        spec: serde_json::to_vec(&spec_c_src).expect("encode spec"),
    };
    let state_c_no_src = RemoteWorkerState {
        worker_id: "mesh-c-nosrc".to_owned(),
        model_id: "a".to_owned(),
        url: url_c_no_src,
        health: false,
        version: 1,
        spec: serde_json::to_vec(&spec_c_no_src).expect("encode spec"),
    };

    // Import source-less B first, then sourced A for b, and sourced A2 for c.
    app.worker_registry.on_remote_worker_state(&state_b_no_src);
    tokio::time::sleep(Duration::from_millis(50)).await;
    app.worker_registry.on_remote_worker_state(&state_b_src);
    app.worker_registry.on_remote_worker_state(&state_c_src);

    let failed = tokio::time::timeout(Duration::from_secs(15), async {
        while !app
            .tokenizer_load_failures
            .get("b")
            .is_some_and(|f| f.lacked_eligible_worker())
            || !app
                .tokenizer_load_failures
                .get("c")
                .is_some_and(|f| f.lacked_eligible_worker())
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await;
    assert!(
        failed.is_ok(),
        "both b and c must record no-eligible-worker failures while NotReady"
    );

    // Registering a NotReady source-less peer for c must not clobber c's retry marker.
    app.worker_registry.on_remote_worker_state(&state_c_no_src);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        app.tokenizer_load_failures
            .get("c")
            .is_some_and(|f| f.lacked_eligible_worker()),
        "source-less NotReady peer must not overwrite c's no-eligible-worker failure with NoSource"
    );

    // Make both sources available on disk.
    for dir in [&late_dir_b, &late_dir_c] {
        std::fs::create_dir_all(dir).expect("create late_dir");
        std::fs::copy(
            valid.path().join("tokenizer.json"),
            dir.join("tokenizer.json"),
        )
        .expect("copy tokenizer.json");
    }

    // Promoting source-less B must not cancel b's retry with NoSource; it reuses peer A's source.
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            health: true,
            ..state_b_no_src
        });
    let loaded_b = tokio::time::timeout(Duration::from_secs(5), async {
        while !app.tokenizer_registry.contains("b") {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        loaded_b.is_ok(),
        "promoting source-less peer B must reuse peer A's source to load b instead of recording NoSource"
    );

    // Promoting sourced A2 after source-less B2 registered must still retry and load c.
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            health: true,
            ..state_c_src
        });
    let loaded_c = tokio::time::timeout(Duration::from_secs(5), async {
        while !app.tokenizer_registry.contains("c") {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        loaded_c.is_ok(),
        "sourced worker A2 promotion must still retry and load c after source-less B2 registered"
    );
}
