use smg_worker::workflow::{
    DETECT_CONNECTION_MODE_STEP, DETECT_RUNTIME_STEP, DISCOVER_METADATA_STEP,
};
use wfaas::StepId;

use super::*;

#[test]
fn every_registration_uses_the_workers_count_before_the_role_or_fleet_count() {
    let router = RouterConfig {
        engine_count: Some(2),
        prefill_engine_count: Some(4),
        decode_engine_count: Some(16),
        encode_engine_count: Some(1),
        ..RouterConfig::default()
    };
    for asker in [
        WorkerJobAsker::Startup,
        WorkerJobAsker::Discovery,
        WorkerJobAsker::Api,
    ] {
        for url in [
            "ipc:///tmp/smg/engine",
            "grpc://localhost:9000",
            "http://localhost:8000",
        ] {
            for (role, width) in [
                (WorkerType::Regular, 2),
                (WorkerType::Prefill, 4),
                (WorkerType::Decode, 16),
                (WorkerType::Encode, 1),
            ] {
                let mut spec = WorkerSpec::new(url);
                spec.worker_type = role;
                apply_engine_count(&mut spec, &router, &asker);
                assert_eq!(spec.dp_size, Some(width), "{asker:?} {role} {url}");
                spec.dp_size = Some(3);
                apply_engine_count(&mut spec, &router, &asker);
                assert_eq!(spec.dp_size, Some(3));
            }
        }
    }
    for (url, runtime) in [
        (
            "https://api.openai.com",
            openai_protocol::worker::RuntimeType::Unspecified,
        ),
        (
            "https://proxy.example",
            openai_protocol::worker::RuntimeType::External,
        ),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.runtime_type = runtime;
        apply_engine_count(&mut spec, &router, &WorkerJobAsker::Api);
        assert_eq!(spec.dp_size, None);
    }
}

#[test]
fn legacy_counts_keep_their_startup_zmq_scope_and_default_handshake_at_one() {
    let mut router = RouterConfig {
        zmq_engine_count: Some(4),
        decode_zmq_engine_count: Some(16),
        ..RouterConfig::default()
    };
    for asker in [
        WorkerJobAsker::Startup,
        WorkerJobAsker::Discovery,
        WorkerJobAsker::Api,
    ] {
        for (url, role_width, fleet_width) in [
            ("tcp://localhost:31000", Some(16), Some(4)),
            ("grpc://localhost:9000", None, None),
            ("http://localhost:8000", None, None),
        ] {
            for (role, width) in [
                (WorkerType::Decode, role_width),
                (WorkerType::Prefill, fleet_width),
            ] {
                let mut spec = WorkerSpec::new(url);
                spec.worker_type = role;
                apply_engine_count(&mut spec, &router, &asker);
                let expected = if asker == WorkerJobAsker::Startup {
                    width
                } else {
                    None
                };
                assert_eq!(spec.dp_size, expected, "{asker:?} {role} {url}");
            }
        }
    }
    let mut decode = WorkerSpec::new("tcp://localhost:31000");
    decode.worker_type = WorkerType::Decode;
    router.decode_zmq_engine_count = Some(1);
    apply_engine_count(&mut decode, &router, &WorkerJobAsker::Startup);
    assert_eq!(decode.dp_size, None);
    router.decode_engine_count = Some(1);
    router.decode_zmq_engine_count = None;
    apply_engine_count(&mut decode, &router, &WorkerJobAsker::Startup);
    assert_eq!(decode.dp_size, Some(1));
}

fn config_with(timeout_secs: u64, check_interval_secs: u64) -> RouterConfig {
    RouterConfig::builder()
        .regular_mode(vec!["http://worker:8000".to_string()])
        .random_policy()
        .worker_startup_timeout_secs(timeout_secs)
        .worker_startup_check_interval_secs(check_interval_secs)
        .build_unchecked()
}

fn detect_step(config: &RouterConfig) -> RetryPolicy {
    create_worker_registration_workflow(config)
        .steps
        .iter()
        .find(|s| s.id.to_string() == "detect_connection_mode")
        .expect("detect_connection_mode step present")
        .retry_policy
        .clone()
        .expect("detect_connection_mode has a retry policy")
}

fn startup_delay(config: &RouterConfig) -> Option<Duration> {
    create_worker_registration_workflow(config)
        .steps
        .iter()
        .find(|s| s.id.to_string() == "classify_worker_type")
        .expect("classify_worker_type step present")
        .delay
}

#[test]
fn startup_check_interval_drives_detect_poll_cadence() {
    let retry = detect_step(&config_with(1800, 30));
    match retry.backoff {
        BackoffStrategy::Fixed(d) => assert_eq!(d, Duration::from_secs(30)),
        other => panic!("expected Fixed(check_interval), got {other:?}"),
    }
    // Attempts span the timeout budget at that cadence: ceil(1800 * 0.9 / 30) = 54.
    assert_eq!(retry.max_attempts, 54);
}

#[test]
fn startup_attempts_scale_with_check_interval() {
    let coarse = detect_step(&config_with(1800, 60));
    let fine = detect_step(&config_with(1800, 30));
    assert_eq!(coarse.max_attempts, 27);
    assert_eq!(fine.max_attempts, 54);
}

#[test]
fn startup_attempts_have_a_floor_for_tiny_timeouts() {
    // A 1s timeout at a 30s cadence still retries MIN_ATTEMPTS (3) times
    // instead of giving up after a single probe.
    let retry = detect_step(&config_with(1, 30));
    assert_eq!(retry.max_attempts, 3);
}

#[test]
fn startup_delay_defers_first_probe() {
    let mut config = config_with(1800, 30);
    config.worker_startup_delay_secs = 120;
    assert_eq!(startup_delay(&config), Some(Duration::from_secs(120)));
    let workflow = create_worker_registration_workflow(&config);
    let detection = workflow
        .steps
        .iter()
        .find(|s| s.id.to_string() == DETECT_CONNECTION_MODE_STEP)
        .expect("detect_connection_mode step present");
    assert_eq!(detection.delay, None);
    let waits_on: Vec<String> = detection
        .depends_on
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(waits_on, ["classify_worker_type"]);
}

#[test]
fn zero_startup_delay_leaves_probe_immediate() {
    let config = config_with(1800, 30);
    assert_eq!(config.worker_startup_delay_secs, 0);
    assert_eq!(startup_delay(&config), None);
}

fn step<'a>(
    workflow: &'a WorkflowDefinition<WorkerWorkflowData>,
    id: &str,
) -> &'a StepDefinition<WorkerWorkflowData> {
    let id = StepId::new(id);
    workflow.steps.iter().find(|step| step.id == id).unwrap()
}

#[test]
fn only_reporting_gateways_budget_for_url_cleanup() {
    let timeout = |config: &RouterConfig| {
        let workflow = create_worker_registration_workflow(config);
        step(&workflow, REGISTER_WORKERS_STEP).timeout.unwrap()
    };
    let mut config = RouterConfig {
        grand_central: false,
        ..RouterConfig::default()
    };
    assert_eq!(timeout(&config), Duration::from_secs(305));
    config.grand_central = true;
    assert_eq!(timeout(&config), Duration::from_secs(5));
    config.grand_central_address = Some("controller:8080".into());
    assert_eq!(timeout(&config), REGISTRATION_COMMIT_TIMEOUT);
    config.grand_central = false;
    assert_eq!(timeout(&config), REGISTRATION_COMMIT_TIMEOUT);
    config.grand_central_address = None;
    config.connection_mode = ConnectionMode::Grpc;
    assert_eq!(timeout(&config), REGISTRATION_COMMIT_TIMEOUT);
}

#[tokio::test]
async fn only_reporting_gateways_budget_for_url_cleanup_with_injected_policy_owners() {
    use crate::{
        app_context::testing::app_context_placed_by, policies::PolicyRegistry,
        routers::common::snapshot::WorkerRegistry,
    };

    for grand_central in [false, true] {
        let config = RouterConfig {
            grand_central,
            ..RouterConfig::default()
        };
        let policies = PolicyRegistry::of_config(&config);
        let workers = Arc::new(WorkerRegistry::new());
        // Inject a registry with the opposite policy mode to the configured one.
        let app = app_context_placed_by(
            policies,
            RouterConfig {
                grand_central: !grand_central,
                ..config
            },
            workers,
        );
        assert_eq!(
            app.worker_registry.url_cleanup_wait(),
            (!grand_central).then_some(Duration::from_secs(300))
        );
    }
}

#[test]
fn a_local_workers_steps_write_the_data_one_after_another() {
    let workflow = create_worker_registration_workflow(&config_with(1800, 30));
    let line = [
        "classify_worker_type",
        DETECT_CONNECTION_MODE_STEP,
        DETECT_RUNTIME_STEP,
        DISCOVER_METADATA_STEP,
        DISCOVER_DP_STEP,
        ZMQ_LABELS_STEP,
        CREATE_LOCAL_WORKER_STEP,
        CHECK_LOCAL_WORKER_STEP,
    ];
    for pair in line.windows(2) {
        let next = step(&workflow, pair[1]);
        assert_eq!(
            next.depends_on,
            [StepId::new(pair[0])],
            "{} waits on {} alone",
            pair[1],
            pair[0]
        );
        assert!(next.depends_on_any.is_empty(), "{}", pair[1]);
    }
    let dependents = |id: &str| {
        let id = StepId::new(id);
        let mut dependents: Vec<_> = workflow
            .steps
            .iter()
            .filter(|step| {
                step.depends_on
                    .iter()
                    .chain(&step.depends_on_any)
                    .any(|dep| dep == &id)
            })
            .map(|step| step.id.to_string())
            .collect();
        dependents.sort_unstable();
        dependents
    };
    for pair in line[1..].windows(2) {
        assert_eq!(dependents(pair[0]), [pair[1]], "{}", pair[0]);
    }
    assert_eq!(dependents(CHECK_LOCAL_WORKER_STEP), [REGISTER_WORKERS_STEP]);
    let check = step(&workflow, CHECK_LOCAL_WORKER_STEP);
    assert_eq!(check.id, StepId::new("check_local_worker"));
    assert_eq!(check.name, "Check Local Worker");
    assert_eq!(check.timeout, Some(Duration::from_secs(5)));
    assert!(check.retry_policy.is_none());
    assert!(matches!(check.on_failure, FailureAction::FailWorkflow));
    let register = step(&workflow, REGISTER_WORKERS_STEP);
    assert_eq!(
        register.depends_on,
        [CHECK_LOCAL_WORKER_STEP, "create_external_workers"].map(StepId::new)
    );
    assert!(register.depends_on_any.is_empty());
}

#[tokio::test]
async fn an_unknown_parser_override_fails_the_registration_and_writes_no_worker() {
    use openai_protocol::worker::{ConnectionMode, RuntimeType};
    use smg_worker::workflow::WORKER_REGISTRATION_WORKFLOW;
    use wfaas::{StepStatus, WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::{
        app_context::testing::app_context_for_tests, routers::common::snapshot::WorkerRegistry,
    };

    let config = RouterConfig {
        ..config_with(1, 1)
    };
    let registry = Arc::new(WorkerRegistry::new());
    let host = app_context_for_tests(config.clone(), Arc::clone(&registry));
    let engine = WorkflowEngine::new();
    engine
        .register_workflow(create_worker_registration_workflow(&config))
        .unwrap();

    let url = "ipc:///tmp/worker-unknown-parser.ipc";
    let mut spec = WorkerSpec::new(url);
    spec.connection_mode = ConnectionMode::Zmq;
    spec.runtime_type = RuntimeType::Vllm;
    spec.labels.insert("model_id".into(), "m".into());
    spec.labels
        .insert("tool_parser".into(), "no-such-parser".into());
    let id = engine
        .start_workflow(
            WorkflowId::new(WORKER_REGISTRATION_WORKFLOW),
            create_worker_workflow_data(
                spec,
                WorkerRegistrationMode::Upsert,
                host,
                WorkerJobAsker::Api,
            ),
        )
        .await
        .unwrap();
    // The registration can take seconds beside the crate's other tests; the wait ends with the
    // workflow.
    let state = engine
        .wait_for_terminal_state(id, url, Duration::from_secs(60))
        .await
        .unwrap();

    assert!(registry.is_empty());
    assert_eq!(state.status, WorkflowStatus::Failed);
    let check = &state.step_states[&StepId::new(CHECK_LOCAL_WORKER_STEP)];
    assert_eq!(check.status, StepStatus::Failed);
    assert_eq!(check.attempt, 1);
    assert_eq!(
        check.last_error.as_deref(),
        Some(
            "Step failed: create_worker - worker ipc:///tmp/worker-unknown-parser.ipc \
                 declares a parser override for model 'm' the gateway cannot read with: \
                 unknown tool-call parser 'no-such-parser'"
        )
    );
}
