use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    health::{circuit_breaker::CircuitBreakerConfig, overload::OverloadThresholds},
    identity::basic::BasicWorker,
    jobs::WorkerJobAsker,
    settings::{RegistrationSettings, RetryConfig},
    test_support::{labels_of, BasicWorkerBuilder, ScriptedConnector, WorkerRegistry},
    worker::{OverloadUpdate, ProviderType, ResilienceUpdate, WorkerModels},
    workflow::{
        dp_info_from_labels,
        host::testing::{registration_settings, ProbingHost},
        DpInfo,
    },
};

type Data = WorkerRegistrationWorkflowData<ProbingHost>;

fn local_data(spec: WorkerSpec, mode: ConnectionMode, host: Arc<ProbingHost>) -> Data {
    let mut data = WorkerRegistrationWorkflowData::new(
        spec,
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(mode);
    data
}

fn ordinary_host() -> Arc<ProbingHost> {
    ProbingHost::new(false, ScriptedConnector::default())
}

#[tokio::test]
async fn a_host_with_no_gateway_type_creates_a_worker() {
    let host = ordinary_host();
    let mut spec = WorkerSpec::new("worker-a:9000");
    spec.labels = labels_of(&[("tier", "configured")]);
    let mut data = local_data(spec, ConnectionMode::Grpc, Arc::clone(&host));
    data.discovered_labels = labels_of(&[
        ("served_model_name", "m"),
        ("tier", "reported"),
        ("dp_size", "2"),
    ]);
    data.dp_info = dp_info_from_labels(&data.discovered_labels).unwrap();
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    let workers = ctx.data.actual_workers.as_ref().unwrap();
    assert_eq!(workers.len(), 2);
    assert_eq!(
        ctx.data.final_labels,
        labels_of(&[
            ("served_model_name", "m"),
            ("tier", "configured"),
            ("dp_size", "2"),
        ])
    );
    let connector = host.engine_connector();
    for (rank, worker) in workers.iter().enumerate() {
        assert_eq!(worker.url(), format!("grpc://worker-a:9000@{rank}"));
        assert_eq!(worker.metadata().base_url(), "grpc://worker-a:9000");
        assert_eq!(worker.dp_rank(), Some(rank));
        assert_eq!(worker.dp_size(), Some(2));
        assert_eq!(worker.model_id(), "m");
        assert_eq!(worker.metadata().spec.labels, ctx.data.final_labels);
        assert!(Arc::ptr_eq(&worker.engine_connector().unwrap(), &connector));
    }
    assert_eq!(host.connects(), 0);
    assert!(host.worker_registry().is_empty());
}

#[tokio::test]
async fn the_creation_reads_its_bounds_from_the_settings() {
    let settings = RegistrationSettings {
        model_path: Some("/models/local".to_string()),
        model_aliases: labels_of(&[("m", "/models/local")]),
        retry: RetryConfig {
            max_retries: 19,
            ..RetryConfig::default()
        },
        retries_enabled: false,
        circuit_breaker: CircuitBreakerConfig {
            failure_threshold: 17,
            ..CircuitBreakerConfig::default()
        },
        circuit_breaker_enabled: false,
        overload_defaults: Some(OverloadThresholds {
            waiting_requests: Some(7),
            token_usage: Some(0.5),
        }),
        health: HealthCheckConfig {
            timeout_secs: 13,
            ..HealthCheckConfig::default()
        },
        health_endpoint: "/working".to_string(),
        zmq_startup_timeout_secs: 29,
        request_timeout_secs: 37,
        ..registration_settings()
    };
    let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        local_data(
            WorkerSpec::new("/tmp/worker-a.ipc"),
            ConnectionMode::Zmq,
            Arc::clone(&host),
        ),
    );

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    let metadata = worker.metadata();
    let settings = host.registration_settings();
    assert_eq!(worker.model_id(), "/models/local");
    assert_eq!(worker.models()[0].aliases, ["m"]);
    assert_eq!(worker.url(), "ipc:///tmp/worker-a.ipc");
    assert_eq!(metadata.spec.runtime_type, RuntimeType::Sglang);
    assert_eq!(metadata.health_endpoint, "/working");
    assert_eq!(metadata.health_config, settings.health);
    assert_eq!(metadata.zmq_startup_timeout, Duration::from_secs(29));
    assert_eq!(metadata.zmq_request_timeout, Some(Duration::from_secs(37)));
    assert_eq!(Some(metadata.overload), settings.overload_defaults);
    assert_eq!(worker.resilience().retry, settings.retry);
    assert!(!worker.resilience().retry_enabled);
    assert!(!worker.resilience().circuit_breaker_enabled);
    let worker = worker.as_any().downcast_ref::<BasicWorker>().unwrap();
    assert_eq!(worker.circuit_breaker_config(), settings.circuit_breaker);
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_registration_warns_once_per_dropped_overload_block_across_ranks() {
    for (name, defaults, waiting_requests, token_usage) in [
        ("queue", None, Some(4), None),
        ("usage", None, None, Some(0.5)),
        ("both", None, Some(4), Some(0.5)),
        ("empty", None, None, None),
        (
            "classic",
            Some(OverloadThresholds::default()),
            Some(4),
            Some(0.5),
        ),
    ] {
        let settings = RegistrationSettings {
            overload_defaults: defaults,
            ..registration_settings()
        };
        let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
        let mut spec = WorkerSpec::new(format!("http://user:secret@{name}:8000"));
        let overrides = OverloadUpdate {
            waiting_requests,
            token_usage,
        };
        spec.overload = overrides;
        let mut data = local_data(spec, ConnectionMode::Http, host);
        data.discovered_labels = labels_of(&[("served_model_name", "m"), ("dp_size", "2")]);
        data.dp_info = dp_info_from_labels(&data.discovered_labels).expect("two ranks");
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let step = CreateLocalWorkerStep
            .execute(&mut ctx)
            .await
            .expect("create");
        assert_eq!(step, StepResult::Success);
        let workers = ctx.data.actual_workers.as_ref().expect("built workers");
        assert_eq!(workers.len(), 2);
        let expected = if defaults.is_some() {
            overrides
        } else {
            OverloadUpdate::default()
        };
        for worker in workers {
            let metadata = worker.metadata();
            assert_eq!(metadata.spec.overload, expected, "{name}");
            assert_eq!(
                metadata.overload,
                OverloadThresholds::resolve(&expected, defaults.unwrap_or_default()),
                "{name}"
            );
        }
    }
    logs_assert(|lines: &[&str]| {
        let warnings: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("ignoring worker overload"))
            .collect();
        let names = ["queue", "usage", "both"];
        let correct = names.iter().zip(&warnings).all(|(name, line)| {
            line.contains("WARN")
                && line.contains(&format!("http://***@{name}:8000"))
                && line.contains("load_limits")
                && !line.contains("secret")
        });
        if warnings.len() == names.len() && correct {
            Ok(())
        } else {
            Err(format!(
                "expected one masked warning per dropped block, got {warnings:?}"
            ))
        }
    });
}

#[tokio::test]
async fn a_local_creation_without_a_host_fails_naming_the_host() {
    let mut data = local_data(
        WorkerSpec::new("http://worker-a:8000"),
        ConnectionMode::Http,
        ordinary_host(),
    );
    data.host = None;
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    let error = CreateLocalWorkerStep.execute(&mut ctx).await.unwrap_err();
    assert!(matches!(&error, WorkflowError::ContextValueNotFound(name) if name == "host"));
    assert!(
        !<CreateLocalWorkerStep as StepExecutor<Data>>::is_retryable(
            &CreateLocalWorkerStep,
            &error
        )
    );

    ctx.data.worker_kind = Some(WorkerKind::External);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
}

#[tokio::test]
async fn creation_refuses_a_runtime_without_a_zmq_wire() {
    let mut spec = WorkerSpec::new("ipc:///tmp/worker-a.ipc");
    spec.runtime_type = RuntimeType::Generic;
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        local_data(spec, ConnectionMode::Zmq, ordinary_host()),
    );

    let error = CreateLocalWorkerStep.execute(&mut ctx).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "Step failed: create_worker - ZMQ worker ipc:///tmp/worker-a.ipc has unsupported runtime \
         generic: only vllm, tokenspeed and sglang are supported over the ZMQ direct backend"
    );
    assert!(ctx.data.actual_workers.is_none());
}

#[tokio::test]
async fn create_only_checks_the_hosts_registry() {
    let url = "http://worker-a:8000";
    let host = ordinary_host();
    let worker = crate::test_support::ready_worker(url, "m");
    host.worker_registry().register(worker).unwrap();
    let mut data = local_data(WorkerSpec::new(url), ConnectionMode::Http, host);
    data.registration_mode = WorkerRegistrationMode::CreateOnly;
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    let error = CreateLocalWorkerStep.execute(&mut ctx).await.unwrap_err();

    assert_eq!(
        error.to_string(),
        "Step failed: create_worker - Worker http://worker-a:8000 already exists"
    );
    assert!(ctx.data.actual_workers.is_none());
}

/// A worker registered through the API keeps every spec field the
/// request carried, not only the ones this step copies by hand: the
/// provider, the KV block size, the resilience overrides (the per-model
/// retry config is derived from them at registration), the pairing
/// protocol and the load-monitor interval all have consumers.
#[tokio::test]
async fn api_registered_worker_keeps_the_fields_the_spec_accepted() {
    let mut spec = WorkerSpec::new("http://worker:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.provider = Some(ProviderType::OpenAI);
    spec.kv_block_size = Some(64);
    spec.pairing_protocol = Some("cluster-blue".to_string());
    spec.load_monitor_interval_secs = Some(3);
    spec.resilience = ResilienceUpdate {
        max_retries: Some(7),
        ..Default::default()
    };
    spec.labels = HashMap::from([
        ("kv_role".to_string(), "kv_consumer".to_string()),
        ("tier".to_string(), "gold".to_string()),
    ]);

    let data = local_data(spec, ConnectionMode::Http, ordinary_host());
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    let spec = &worker.metadata().spec;
    assert_eq!(spec.url, "http://worker:8000");
    assert_eq!(spec.provider, Some(ProviderType::OpenAI));
    assert_eq!(spec.kv_block_size, Some(64));
    assert_eq!(spec.pairing_protocol.as_deref(), Some("cluster-blue"));
    assert_eq!(spec.load_monitor_interval_secs, Some(3));
    assert_eq!(spec.resilience.max_retries, Some(7));
    assert_eq!(worker.resilience().retry.max_retries, 7);
    assert_eq!(spec.kv_role.as_deref(), Some("kv_consumer"));
    assert!(!spec.labels.contains_key("kv_role"));
    assert_eq!(spec.labels["tier"], "gold");
    assert_eq!(spec.dp_rank, None);
    assert_eq!(spec.dp_size, None);
}

#[tokio::test]
async fn a_config_label_equal_to_the_engines_value_is_not_recorded_as_discovered() {
    let mut spec = WorkerSpec::new("http://worker:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.labels = HashMap::from([
        ("page_size".to_string(), "256".to_string()),
        ("tier".to_string(), "gold".to_string()),
    ]);

    let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
    data.discovered_labels = HashMap::from([
        ("page_size".to_string(), "256".to_string()),
        ("max_num_seqs".to_string(), "8".to_string()),
    ]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    let labels = &worker.metadata().spec.labels;
    assert_eq!(labels["page_size"], "256");
    assert_eq!(labels["tier"], "gold");
    assert_eq!(labels["max_num_seqs"], "8");
    assert_eq!(
        *worker.metadata().discovered_labels,
        HashMap::from([("max_num_seqs".to_string(), "8".to_string())])
    );
}

fn ranked_local_http_data() -> Data {
    let mut spec = WorkerSpec::new("http://worker:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.labels = HashMap::from([("enable_dp_attention".to_string(), "true".to_string())]);
    local_data(spec, ConnectionMode::Http, ordinary_host())
}

#[tokio::test]
async fn a_dp_label_the_config_also_sets_still_sizes_the_recorded_window_share() {
    let mut data = ranked_local_http_data();
    data.discovered_labels = HashMap::from([
        ("enable_dp_attention".to_string(), "true".to_string()),
        ("max_running_requests".to_string(), "256".to_string()),
    ]);
    data.dp_info = Some(DpInfo {
        dp_size: 8,
        model_id: "m".to_string(),
    });
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let workers = ctx.data.actual_workers.as_ref().unwrap();
    assert_eq!(workers.len(), 8);
    for worker in workers {
        let labels = &worker.metadata().spec.labels;
        assert_eq!(labels["enable_dp_attention"], "true");
        assert_eq!(labels["max_running_requests"], "32");
        assert_eq!(
            *worker.metadata().discovered_labels,
            HashMap::from([("max_running_requests".to_string(), "32".to_string())])
        );
    }
}

#[tokio::test]
async fn a_dp_flag_only_the_config_sets_sizes_the_recorded_window_share_too() {
    let mut data = ranked_local_http_data();
    data.discovered_labels =
        HashMap::from([("max_running_requests".to_string(), "256".to_string())]);
    data.dp_info = Some(DpInfo {
        dp_size: 8,
        model_id: "m".to_string(),
    });
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let workers = ctx.data.actual_workers.as_ref().unwrap();
    assert_eq!(workers.len(), 8);
    for worker in workers {
        assert_eq!(worker.metadata().spec.labels["max_running_requests"], "32");
        assert_eq!(
            *worker.metadata().discovered_labels,
            HashMap::from([("max_running_requests".to_string(), "32".to_string())])
        );
    }
}

#[test]
fn dedicated_kv_role_wins_over_the_label() {
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.kv_role = Some("kv_producer".to_string());
    let mut labels = HashMap::new();
    let (_, role, _) = take_kv_transfer_metadata(&spec, &mut labels);
    assert_eq!(role.as_deref(), Some("kv_producer"));

    labels.insert("kv_role".to_string(), "kv_consumer".to_string());
    let (_, role, _) = take_kv_transfer_metadata(&spec, &mut labels);
    assert_eq!(role.as_deref(), Some("kv_producer"));
    assert!(!labels.contains_key("kv_role"));

    spec.kv_role = Some(String::new());
    labels.insert("kv_role".to_string(), "kv_consumer".to_string());
    let (_, role, _) = take_kv_transfer_metadata(&spec, &mut labels);
    assert_eq!(role.as_deref(), Some("kv_consumer"));
}

#[tokio::test]
async fn a_refusal_names_the_workers_address_through_the_mask() {
    let mut spec = WorkerSpec::new("http://user:secret@worker:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.overload = OverloadUpdate {
        waiting_requests: Some(0),
        ..Default::default()
    };
    let data = local_data(spec, ConnectionMode::Http, ordinary_host());
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    let text = CreateLocalWorkerStep
        .execute(&mut ctx)
        .await
        .expect_err("the overload override is refused")
        .to_string();
    assert!(text.contains("http://***@worker:8000"), "{text}");
    assert!(
        !text.contains("secret") && !text.contains("user:"),
        "{text}"
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_registration_warns_once_of_a_worker_that_names_no_grammar_start() {
    let mut data = local_data(
        WorkerSpec::new("worker-a:9000"),
        ConnectionMode::Grpc,
        ordinary_host(),
    );
    data.detected_runtime_type = Some(RuntimeType::Vllm.to_string());
    data.discovered_labels = labels_of(&[("served_model_name", "m"), ("dp_size", "2")]);
    data.dp_info = dp_info_from_labels(&data.discovered_labels).unwrap();
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(ctx.data.actual_workers.as_ref().unwrap().len(), 2);

    let mut labelled = WorkerSpec::new("worker-b:9000");
    labelled.labels = labels_of(&[(GrammarStart::LABEL, GrammarStart::FIRST_TOKEN)]);
    let mut data = local_data(labelled, ConnectionMode::Grpc, ordinary_host());
    data.detected_runtime_type = Some(RuntimeType::Vllm.to_string());
    data.discovered_labels = labels_of(&[("served_model_name", "m")]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    logs_assert(|lines: &[&str]| {
        let warned: Vec<&&str> = lines
            .iter()
            .filter(|line| line.contains("names no constrained_decoding_start label"))
            .collect();
        match warned.as_slice() {
            [line] if line.contains("WARN") && line.contains("Worker grpc://worker-a:9000 ") => {
                Ok(())
            }
            _ => Err(format!("one warning, for worker-a alone, not {warned:?}")),
        }
    });
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_registration_whose_read_failed_owes_no_grammar_start_warning() {
    use crate::workflow::discover_metadata::DiscoverMetadataStep;

    let mut spec = WorkerSpec::new("worker-c:9000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    let mut data = local_data(spec, ConnectionMode::Grpc, ordinary_host());
    data.detected_runtime_type = Some(RuntimeType::Vllm.to_string());
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        DiscoverMetadataStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert!(ctx.data.discovered_labels.is_empty());
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    assert!(logs_contain("Failed to fetch metadata for"));
    assert!(!logs_contain("names no constrained_decoding_start label"));
}

#[test]
fn only_a_worker_a_grammar_reaches_owes_the_grammar_start_warning() {
    let answered = labels_of(&[("served_model_name", "m")]);
    let warned =
        |mode: ConnectionMode, runtime: RuntimeType, role: WorkerType, labels: &[(&str, &str)]| {
            unnamed_grammar_start_warning(
                "grpc://worker:9000",
                mode,
                runtime,
                role,
                &answered,
                &labels_of(labels),
            )
            .is_some()
        };
    let (grpc, vllm, regular) = (ConnectionMode::Grpc, RuntimeType::Vllm, WorkerType::Regular);
    let start = GrammarStart::LABEL;

    assert!(warned(grpc, vllm, regular, &[]));
    assert!(warned(grpc, vllm, WorkerType::Decode, &[]));
    assert!(warned(ConnectionMode::Zmq, vllm, regular, &[]));
    for runtime in [
        RuntimeType::Sglang,
        RuntimeType::Trtllm,
        RuntimeType::TokenSpeed,
    ] {
        assert!(warned(grpc, runtime, regular, &[]), "{runtime}");
    }
    assert!(warned(grpc, vllm, regular, &[(start, "later")]));

    assert!(!warned(grpc, vllm, regular, &[(start, "first_token")]));
    assert!(!warned(grpc, vllm, regular, &[(start, "after_reasoning")]));
    assert!(!warned(ConnectionMode::Http, vllm, regular, &[]));
    assert!(!warned(grpc, vllm, WorkerType::Prefill, &[]));
    assert!(!warned(grpc, vllm, WorkerType::Encode, &[]));
    assert!(!warned(grpc, RuntimeType::Mlx, regular, &[]));

    // A gRPC read that failed left no report: the engine named nothing yet. A ZMQ worker is never
    // read at a registration, so an empty report says nothing of its engine.
    let unread = HashMap::new();
    let warned_unread = |mode: ConnectionMode| {
        unnamed_grammar_start_warning("grpc://worker:9000", mode, vllm, regular, &unread, &unread)
            .is_some()
    };
    assert!(!warned_unread(grpc));
    assert!(warned_unread(ConnectionMode::Zmq));
}

async fn failure_of_a_worker_reporting(labels: &[(&str, &str)]) -> String {
    let mut data = local_data(
        WorkerSpec::new("http://worker:8000"),
        ConnectionMode::Http,
        ordinary_host(),
    );
    data.discovered_labels = labels_of(labels);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    CreateLocalWorkerStep
        .execute(&mut ctx)
        .await
        .unwrap_err()
        .to_string()
}

#[tokio::test]
async fn a_reported_decoding_policy_with_a_control_character_fails_the_registration() {
    assert_eq!(
        failure_of_a_worker_reporting(&[
            ("served_model_name", "m"),
            ("constrained_decoding", "sometimes\nINJECTED"),
        ])
        .await,
        "Step failed: create_worker - Worker http://worker:8000: \
         constrained_decoding must not contain control characters"
    );
    assert_eq!(
        failure_of_a_worker_reporting(&[
            ("served_model_name", "m"),
            ("constrained_decoding", "sometimes"),
        ])
        .await,
        "Step failed: create_worker - Worker http://worker:8000: constrained_decoding must be \
         'requested' or 'always', not 'sometimes'"
    );
}

#[test]
fn an_empty_kv_label_value_is_no_field() {
    let spec = WorkerSpec::new("http://worker:8080");
    let mut labels = HashMap::from([
        ("kv_connector".to_string(), String::new()),
        ("kv_role".to_string(), String::new()),
        ("kv_engine_id".to_string(), String::new()),
    ]);
    assert_eq!(
        take_kv_transfer_metadata(&spec, &mut labels),
        (None, None, None)
    );
    assert!(labels.is_empty(), "the keys leave the labels all the same");
}

#[test]
fn dedicated_kv_metadata_wins_and_legacy_labels_are_removed() {
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.kv_connector = Some("NixlConnector".to_string());
    spec.kv_engine_id = Some("engine-direct".to_string());
    let mut labels = HashMap::from([
        ("kv_connector".to_string(), "legacy".to_string()),
        ("kv_role".to_string(), "kv_consumer".to_string()),
        ("kv_engine_id".to_string(), "engine-legacy".to_string()),
    ]);

    let metadata = take_kv_transfer_metadata(&spec, &mut labels);
    assert_eq!(
        metadata,
        (
            Some("NixlConnector".to_string()),
            Some("kv_consumer".to_string()),
            Some("engine-direct".to_string()),
        )
    );
    assert!(labels.is_empty());

    spec.kv_connector = Some(String::new());
    spec.kv_engine_id = Some(String::new());
    labels.insert("kv_connector".to_string(), "legacy".to_string());
    labels.insert("kv_engine_id".to_string(), "engine-legacy".to_string());
    let metadata = take_kv_transfer_metadata(&spec, &mut labels);
    assert_eq!(
        (metadata.0.as_deref(), metadata.2.as_deref()),
        (Some("legacy"), Some("engine-legacy"))
    );
}

#[test]
fn dp_expansion_pins_only_multi_rank_widths() {
    assert_eq!(
        dp_rank_expansion(Some(3)),
        vec![Some((0, 3)), Some((1, 3)), Some((2, 3))]
    );

    assert_eq!(dp_rank_expansion(Some(1)), vec![None]);
    assert_eq!(dp_rank_expansion(None), vec![None]);
}

#[test]
fn normalize_url_preserves_existing_schemes() {
    assert_eq!(
        normalize_url("http://localhost:30000", ConnectionMode::Http),
        "http://localhost:30000"
    );
    assert_eq!(
        normalize_url("https://localhost:30000", ConnectionMode::Http),
        "https://localhost:30000"
    );
    assert_eq!(
        normalize_url("grpc://localhost:30001", ConnectionMode::Grpc),
        "grpc://localhost:30001"
    );
    assert_eq!(
        normalize_url("grpcs://localhost:30001", ConnectionMode::Grpc),
        "grpcs://localhost:30001"
    );
}

#[test]
fn normalize_url_adds_scheme_for_bare_urls() {
    assert_eq!(
        normalize_url("localhost:30000", ConnectionMode::Http),
        "http://localhost:30000"
    );
    assert_eq!(
        normalize_url("localhost:30001", ConnectionMode::Grpc),
        "grpc://localhost:30001"
    );
}

#[test]
fn degenerate_overload_overrides_are_rejected_at_registration() {
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.overload.waiting_requests = Some(0);
    let err =
        validate_overload_overrides(&spec).expect_err("waiting_requests = 0 must be rejected");
    assert!(err.contains("overload.waiting_requests"), "{err}");
    assert!(err.contains("http://worker:8080"), "{err}");

    for bad in [0.0, -0.5, 1.5, f64::NAN] {
        let mut spec = WorkerSpec::new("http://worker:8080");
        spec.overload.token_usage = Some(bad);
        let err = validate_overload_overrides(&spec)
            .expect_err("degenerate token_usage must be rejected");
        assert!(err.contains("(0.0, 1.0]"), "{err}");
    }

    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.overload.waiting_requests = Some(1);
    spec.overload.token_usage = Some(1.0);
    assert!(validate_overload_overrides(&spec).is_ok());
    assert!(validate_overload_overrides(&WorkerSpec::new("x")).is_ok());
}

#[test]
fn zmq_handshake_override_is_rejected_off_the_zmq_path() {
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.zmq_handshake_address = Some("tcp://127.0.0.1:30500".to_string());

    for mode in [ConnectionMode::Http, ConnectionMode::Grpc] {
        let err = validate_zmq_handshake_override(&spec, mode)
            .expect_err("non-ZMQ workers must reject the handshake override");
        assert!(err.contains("zmq_handshake_address"), "{err}");
    }
    assert!(validate_zmq_handshake_override(&spec, ConnectionMode::Zmq).is_ok());
    assert!(validate_zmq_handshake_override(&WorkerSpec::new("x"), ConnectionMode::Http).is_ok());
}

fn alias_map(entries: &[(&str, &str)]) -> HashMap<String, String> {
    entries
        .iter()
        .map(|(alias, canonical)| (alias.to_string(), canonical.to_string()))
        .collect()
}

#[test]
fn model_alias_map_attaches_matching_aliases_to_discovered_card() {
    let spec = WorkerSpec::new("http://worker:8080");
    let aliases = alias_map(&[
        ("GLM-5.2-Coding", "GLM-5.2"),
        ("other-alias", "other-model"),
    ]);

    let card = build_model_card("GLM-5.2", &spec, &HashMap::new(), &aliases);

    assert_eq!(card.id, "GLM-5.2");
    assert_eq!(card.aliases, vec!["GLM-5.2-Coding".to_string()]);
}

#[test]
fn service_discovery_keeps_served_model_name_canonical() {
    let spec = WorkerSpec::new("http://worker:8080");
    let labels = HashMap::from([
        ("served_model_name".to_string(), "GLM-5.2".to_string()),
        ("model_id".to_string(), "GLM-5.2-Coding".to_string()),
        ("model_path".to_string(), "unrelated-alias".to_string()),
    ]);
    let aliases = alias_map(&[
        ("GLM-5.2-Coding", "GLM-5.2"),
        ("unrelated-alias", "other-model"),
    ]);

    let model_id = resolve_model_id(&spec, &labels);
    let card = build_model_card(model_id, &spec, &labels, &aliases);
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&spec.url).model(card).build());
    let registry = WorkerRegistry::new();
    registry.register(worker.clone()).unwrap();

    assert_eq!(worker.model_id(), "GLM-5.2");
    assert_eq!(registry.get_by_model("GLM-5.2").len(), 1);
    assert_eq!(registry.get_by_model("GLM-5.2-Coding").len(), 1);
    assert_eq!(
        registry.resolve_model_alias("GLM-5.2-Coding").as_deref(),
        Some("GLM-5.2")
    );
    assert!(registry.get_by_model("unrelated-alias").is_empty());
}

#[test]
fn model_alias_map_is_case_sensitive_and_skips_self_reference() {
    let spec = WorkerSpec::new("http://worker:8080");
    // Wrong-case canonical must not match; an alias equal to the model ID
    // must not be attached (it would shadow the canonical entry).
    let aliases = alias_map(&[("glm-5.2-coding", "glm-5.2"), ("GLM-5.2", "GLM-5.2")]);

    let card = build_model_card("GLM-5.2", &spec, &HashMap::new(), &aliases);

    assert!(card.aliases.is_empty());
}

#[tokio::test]
async fn create_local_worker_preserves_and_enriches_secondary_model_cards() {
    let settings = RegistrationSettings {
        model_aliases: alias_map(&[("alias-a", "model-a"), ("alias-b", "model-b")]),
        ..registration_settings()
    };
    let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
    let mut spec = WorkerSpec::new("http://worker-multi:8000");
    spec.models = WorkerModels::from(vec![
        ModelCard::new("model-a").with_context_length(4096),
        ModelCard::new("model-b")
            .with_tool_parser("qwen3")
            .with_chat_template("/tpl/b.jinja"),
    ]);
    let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
    data.discovered_labels = labels_of(&[
        ("context_length", "8192"),
        ("tool_parser", "json"),
        ("model_type", "llama"),
        ("supports_vision", "true"),
    ]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    let cards = worker.models();
    assert_eq!(cards.len(), 2);
    assert_eq!(cards[0].id, "model-a");
    assert_eq!(cards[0].context_length, Some(4096));
    assert_eq!(cards[0].tool_parser.as_deref(), Some("json"));
    assert_eq!(cards[0].aliases, ["alias-a"]);
    assert_eq!(cards[1].id, "model-b");
    assert_eq!(cards[1].context_length, Some(8192));
    assert_eq!(cards[1].tool_parser.as_deref(), Some("qwen3"));
    assert_eq!(cards[1].chat_template.as_deref(), Some("/tpl/b.jinja"));
    assert_eq!(cards[1].hf_model_type.as_deref(), Some("llama"));
    assert!(cards[1].model_type.supports_vision());
    assert_eq!(cards[1].aliases, ["alias-b"]);
    assert_eq!(
        crate::registry::worker_model_ids(worker),
        ["model-a", "model-b"]
    );
    let registry = WorkerRegistry::new();
    registry.register(Arc::clone(worker)).unwrap();
    assert_eq!(registry.get_by_model("model-a").len(), 1);
    assert_eq!(registry.get_by_model("model-b").len(), 1);
    assert_eq!(registry.get_by_model("alias-b").len(), 1);
}

#[tokio::test]
async fn zmq_model_path_fallback_promotes_matching_configured_card_without_shadowing() {
    let settings = RegistrationSettings {
        model_path: Some("model-b".to_owned()),
        ..registration_settings()
    };
    let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
    let mut spec = WorkerSpec::new("ipc:///tmp/smg-zmq/fallback-multi.ipc");
    spec.runtime_type = RuntimeType::Vllm;
    spec.models = WorkerModels::from(vec![
        ModelCard::new(UNKNOWN_MODEL_ID),
        ModelCard::new("model-b").with_context_length(4096),
        ModelCard::new("model-c"),
    ]);
    let mut data = local_data(spec, ConnectionMode::Zmq, Arc::clone(&host));
    data.discovered_labels = labels_of(&[("context_length", "8192")]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    let cards = worker.models();
    assert_eq!(
        cards.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        ["model-b", "model-c"]
    );
    assert_eq!(
        worker
            .metadata()
            .find_model("model-b")
            .unwrap()
            .context_length,
        Some(4096)
    );
    assert_eq!(
        worker
            .metadata()
            .find_model("model-c")
            .unwrap()
            .context_length,
        Some(8192)
    );
    let (next, changed) = card_for_worker_labels(
        worker.as_ref(),
        0,
        &cards[0],
        &labels_of(&[("context_length", "4096")]),
        &labels_of(&[("context_length", "16384")]),
    );
    assert_eq!((next.context_length, changed), (Some(4096), Vec::new()));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn multi_model_worker_caps_synthetic_class_labels_across_all_cards() {
    let host = ordinary_host();
    let create = |url: &str, count: &str| {
        let host = Arc::clone(&host);
        let url = url.to_owned();
        let count = count.to_owned();
        async move {
            let mut spec = WorkerSpec::new(url);
            spec.models =
                WorkerModels::from(vec![ModelCard::new("model-a"), ModelCard::new("model-b")]);
            let mut data = local_data(spec, ConnectionMode::Http, host);
            data.discovered_labels = labels_of(&[("num_labels", count.as_str())]);
            let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
            assert_eq!(
                CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
                StepResult::Success
            );
            Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0])
        }
    };

    let within = create("http://cap-within:8000", "2048").await;
    for card in within.models() {
        assert_eq!((card.id2label.len(), card.num_labels), (2048, 2048));
    }

    let over = create("http://cap-over:8000", "2049").await;
    for card in over.models() {
        assert_eq!((card.id2label.len(), card.num_labels), (0, 0));
    }

    let over_single = create("http://cap-unusable:8000", "4097").await;
    for card in over_single.models() {
        assert_eq!((card.id2label.len(), card.num_labels), (0, 0));
    }

    logs_assert(|lines: &[&str]| {
        let shared = lines
            .iter()
            .filter(|line| {
                line.contains("worker=http://cap-over:8000")
                    && line.contains("num_labels=2049")
                    && line.contains("cards=2")
                    && line.contains("leaving classes unnamed")
            })
            .count();
        if shared != 1 {
            return Err(format!("expected 1 shared-budget warning, got {shared}"));
        }
        if lines.iter().any(|line| {
            line.contains("worker=http://cap-over:8000")
                && line.contains("skipped an unusable class label")
        }) {
            return Err("over-budget num_labels must not log unusable-label warning".into());
        }
        let unusable = lines
            .iter()
            .filter(|line| {
                line.contains("worker=http://cap-unusable:8000")
                    && line.contains("skipped an unusable class label")
                    && line.contains("label=num_labels")
            })
            .count();
        if unusable != 1 {
            return Err(format!("expected 1 unusable warning, got {unusable}"));
        }
        Ok(())
    });

    let card = within.models().remove(1);
    let (refreshed, changed) = card_for_worker_labels(
        within.as_ref(),
        1,
        &card,
        &labels_of(&[("num_labels", "2048")]),
        &labels_of(&[("num_labels", "2049")]),
    );
    assert_eq!(
        (refreshed.id2label.len(), refreshed.num_labels, changed),
        (0, 0, vec!["id2label", "num_labels"])
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn multi_model_worker_logs_malformed_shared_label_once() {
    let host = ordinary_host();
    let run = |url: &str, models: Vec<ModelCard>, labels: &[(&str, &str)]| {
        let host = Arc::clone(&host);
        let url = url.to_owned();
        let labels = labels_of(labels);
        async move {
            let mut spec = WorkerSpec::new(url);
            spec.models = WorkerModels::from(models);
            let mut data = local_data(spec, ConnectionMode::Http, host);
            data.discovered_labels = labels;
            let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
            assert_eq!(
                CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
                StepResult::Success
            );
        }
    };

    run(
        "http://warn-once:8000",
        vec![
            ModelCard::new("model-a"),
            ModelCard::new("model-b"),
            ModelCard::new("model-c"),
        ],
        &[("context_length", "abc"), ("num_labels", "abc")],
    )
    .await;
    run(
        "http://warn-secondary:8000",
        vec![
            ModelCard::new("model-a")
                .with_context_length(4096)
                .with_id2label(HashMap::from([(0, "a".to_owned())])),
            ModelCard::new("model-b").with_num_labels(3),
            ModelCard::new("model-c").with_num_labels(3),
        ],
        &[
            ("context_length", "abc"),
            ("id2label_json", r#"{"0":"a","1":"b"}"#),
        ],
    )
    .await;
    run(
        "http://warn-secondary-num:8000",
        vec![
            ModelCard::new("model-a").with_id2label(HashMap::from([(0, "a".to_owned())])),
            ModelCard::new("model-b"),
            ModelCard::new("model-c"),
        ],
        &[("num_labels", "abc")],
    )
    .await;
    run(
        "http://warn-malformed-after-count:8000",
        vec![
            ModelCard::new("model-a").with_num_labels(2),
            ModelCard::new("model-b"),
        ],
        &[("id2label_json", "not json")],
    )
    .await;

    logs_assert(|lines: &[&str]| {
        for (worker, needle) in [
            ("worker=http://warn-once:8000", "label=context_length"),
            ("worker=http://warn-once:8000", "label=num_labels"),
            ("worker=http://warn-secondary:8000", "label=context_length"),
            (
                "worker=http://warn-secondary:8000",
                "num_labels=3 model=model-b",
            ),
            (
                "worker=http://warn-secondary:8000",
                "num_labels=3 model=model-c",
            ),
            ("worker=http://warn-secondary-num:8000", "label=num_labels"),
            (
                "worker=http://warn-malformed-after-count:8000",
                "num_labels=2 model=model-a",
            ),
            (
                "worker=http://warn-malformed-after-count:8000",
                "skipped an unusable class label",
            ),
        ] {
            let count = lines
                .iter()
                .filter(|line| line.contains(worker) && line.contains(needle))
                .count();
            if count != 1 {
                return Err(format!(
                    "expected 1 warning for {worker} {needle}, got {count}"
                ));
            }
        }
        Ok(())
    });
}

#[test]
fn zmq_request_timeout_takes_the_workers_pool_timeout_over_the_routers() {
    let mut spec = WorkerSpec::new("ipc:///tmp/smg-zmq/bound.ipc");
    spec.connection_mode = ConnectionMode::Zmq;
    assert_eq!(zmq_request_timeout(&spec, 1800), Duration::from_secs(1800));
    spec.http_pool.timeout_secs = Some(7200);
    assert_eq!(zmq_request_timeout(&spec, 1800), Duration::from_secs(7200));
}

#[test]
fn zmq_workers_keep_health_checks_enabled() {
    // The ZMQ probe drives the handshake and evicts dead clients, so
    // disabling it would brick the worker on engine restart.
    let disabled = HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    };

    let resolved = resolve_zmq_health_config(
        disabled.clone(),
        ConnectionMode::Zmq,
        "ipc:///tmp/smg-zmq/a.ipc",
    );
    assert!(!resolved.disable_health_check);
    assert_eq!(
        resolved.check_interval_secs, disabled.check_interval_secs,
        "only the disable flag is overridden"
    );

    assert!(
        resolve_zmq_health_config(disabled, ConnectionMode::Http, "http://w:1")
            .disable_health_check,
        "other transports keep the operator's choice"
    );
}

#[test]
fn zmq_disaggregated_workers_are_rejected_as_a_create_worker_failure() {
    let refused = [
        (RuntimeType::Vllm, WorkerType::Prefill),
        (RuntimeType::Vllm, WorkerType::Decode),
        (RuntimeType::Vllm, WorkerType::Encode),
        (RuntimeType::Sglang, WorkerType::Prefill),
        (RuntimeType::Sglang, WorkerType::Decode),
        (RuntimeType::Sglang, WorkerType::Encode),
    ];
    for (runtime, worker_type) in refused {
        let err = validate_zmq_worker_type(
            ConnectionMode::Zmq,
            runtime,
            worker_type,
            "ipc:///tmp/smg-zmq/ts0.ipc",
        )
        .expect_err("a role the ZMQ link cannot serve must be rejected");
        match err {
            WorkflowError::StepFailed { step_id, message } => {
                assert_eq!(step_id, StepId::new("create_worker"));
                assert!(
                    message.contains(&worker_type.to_string()),
                    "message was: {message}"
                );
            }
            other => panic!("expected StepFailed, got {other:?}"),
        }
    }

    for runtime in [RuntimeType::Vllm, RuntimeType::TokenSpeed] {
        validate_zmq_worker_type(
            ConnectionMode::Zmq,
            runtime,
            WorkerType::Regular,
            "ipc:///tmp/smg-zmq/ts0.ipc",
        )
        .expect("ZMQ regular workers are the supported case");
    }
    for worker_type in [WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode] {
        validate_zmq_worker_type(
            ConnectionMode::Zmq,
            RuntimeType::TokenSpeed,
            worker_type,
            "ipc:///tmp/smg-zmq/ts0.ipc",
        )
        .expect("a runtime that supports disaggregation serves every role");
    }
    for mode in [ConnectionMode::Http, ConnectionMode::Grpc] {
        for worker_type in [WorkerType::Prefill, WorkerType::Decode, WorkerType::Encode] {
            validate_zmq_worker_type(mode, RuntimeType::Sglang, worker_type, "grpc://worker:8080")
                .expect("non-ZMQ transports serve every worker type");
        }
    }
}

#[tokio::test]
async fn a_zmq_group_given_a_count_becomes_rank_workers_sharing_one_connection() {
    let mut spec = WorkerSpec::new("ipc:///tmp/smg-zmq/ts0.ipc");
    spec.runtime_type = RuntimeType::TokenSpeed;
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.dp_size = Some(3);
    let mut data = local_data(spec, ConnectionMode::Zmq, ordinary_host());
    data.dp_info = Some(DpInfo {
        dp_size: 3,
        model_id: "m".to_string(),
    });
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    let workers = ctx.data.actual_workers.as_ref().unwrap();
    let ranks: Vec<&BasicWorker> = workers
        .iter()
        .map(|worker| worker.as_any().downcast_ref::<BasicWorker>().unwrap())
        .collect();
    assert_eq!(
        ranks.iter().map(|rank| rank.url()).collect::<Vec<_>>(),
        [
            "ipc:///tmp/smg-zmq/ts0.ipc@0",
            "ipc:///tmp/smg-zmq/ts0.ipc@1",
            "ipc:///tmp/smg-zmq/ts0.ipc@2",
        ]
    );
    for (index, rank) in ranks.iter().enumerate() {
        assert_eq!(rank.dp_rank(), Some(index));
        assert_eq!(rank.base_url(), "ipc:///tmp/smg-zmq/ts0.ipc");
        assert_eq!(rank.metadata.zmq_engine_count(), Some(3));
        assert!(Arc::ptr_eq(
            &rank.engine_connection,
            &ranks[0].engine_connection
        ));
    }
}

#[tokio::test]
async fn a_grouped_zmq_role_preserves_its_handshake_count() {
    for count in [None, Some(1), Some(4)] {
        let mut spec = WorkerSpec::new("ipc:///tmp/smg-zmq/ts-prefill.ipc");
        spec.runtime_type = RuntimeType::TokenSpeed;
        spec.worker_type = WorkerType::Prefill;
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        spec.dp_size = count;
        let mut settings = registration_settings();
        settings.dp_awareness.prefill = false;
        let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
        let mut data = local_data(spec, ConnectionMode::Zmq, host);
        data.dp_info = count.map(|dp_size| DpInfo {
            dp_size,
            model_id: "m".to_string(),
        });
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();
        let workers = ctx.data.actual_workers.as_ref().unwrap();
        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].dp_rank(), None);
        assert_eq!(workers[0].url(), "ipc:///tmp/smg-zmq/ts-prefill.ipc");
        assert_eq!(workers[0].metadata().zmq_engine_count(), count);
    }
}

#[tokio::test]
async fn create_only_refuses_a_group_whose_rank_workers_are_registered() {
    let base = "ipc:///tmp/smg-zmq/ts0.ipc";
    let host = ordinary_host();
    let group = |host: Arc<ProbingHost>| {
        let mut spec = WorkerSpec::new(base);
        spec.runtime_type = RuntimeType::TokenSpeed;
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        spec.dp_size = Some(2);
        let mut data = local_data(spec, ConnectionMode::Zmq, host);
        data.dp_info = Some(DpInfo {
            dp_size: 2,
            model_id: "m".to_string(),
        });
        data.registration_mode = WorkerRegistrationMode::CreateOnly;
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    let mut first = group(Arc::clone(&host));
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut first).await.unwrap(),
        StepResult::Success
    );
    for worker in first.data.actual_workers.take().unwrap() {
        host.worker_registry().register(worker).unwrap();
    }

    let mut second = group(host);
    let error = CreateLocalWorkerStep
        .execute(&mut second)
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Step failed: create_worker - Worker ipc:///tmp/smg-zmq/ts0.ipc already exists"
    );
    assert!(second.data.actual_workers.is_none());
}

#[tokio::test]
async fn a_registration_with_no_shape_builds_no_plain_worker_beside_standing_ranks() {
    let base = "http://worker:8000";
    let host = ordinary_host();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(base)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .dp_config(rank, 2)
            .build();
        host.worker_registry().register(Arc::new(worker)).unwrap();
    }
    let shapeless = |mode: WorkerRegistrationMode| {
        let mut spec = WorkerSpec::new(base);
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
        data.registration_mode = mode;
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    let mut create = shapeless(WorkerRegistrationMode::CreateOnly);
    let error = CreateLocalWorkerStep
        .execute(&mut create)
        .await
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "Step failed: create_worker - Worker http://worker:8000 already exists"
    );
    assert!(create.data.actual_workers.is_none());

    let mut upsert = shapeless(WorkerRegistrationMode::Upsert);
    let error = CreateLocalWorkerStep
        .execute(&mut upsert)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("stands as 2 rank workers and this registration read no data-parallel ranks"),
        "{error}"
    );
    assert!(upsert.data.actual_workers.is_none());
}

#[tokio::test]
async fn a_registration_over_what_stands_leaves_no_worker_beside_its_own() {
    let base = "http://worker:8000";
    let standing_ranks = |size: usize| {
        let host = ordinary_host();
        for rank in 0..size {
            let worker = BasicWorkerBuilder::new(base)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .dp_config(rank, size)
                .build();
            host.worker_registry().register(Arc::new(worker)).unwrap();
        }
        host
    };
    let plain = ordinary_host();
    let worker = BasicWorkerBuilder::new(base)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("m"))
        .build();
    plain.worker_registry().register(Arc::new(worker)).unwrap();

    for (host, read, said) in [
        (
            plain,
            2,
            Some("stands as one worker and this registration read 2 data-parallel ranks"),
        ),
        (
            standing_ranks(4),
            2,
            Some("stands as 4 rank workers and this registration read 2 data-parallel ranks"),
        ),
        (standing_ranks(2), 4, None),
    ] {
        let mut spec = WorkerSpec::new(base);
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        let mut data = local_data(spec, ConnectionMode::Http, host);
        data.dp_info = Some(DpInfo {
            dp_size: read,
            model_id: "m".to_string(),
        });
        data.registration_mode = WorkerRegistrationMode::Upsert;
        let mut upsert = WorkflowContext::new(WorkflowInstanceId::new(), data);

        let result = CreateLocalWorkerStep.execute(&mut upsert).await;

        let built = upsert.data.actual_workers.as_ref().map(Vec::len);
        match said {
            Some(said) => {
                let error = result.unwrap_err().to_string();
                assert!(error.contains(said), "{error}");
                assert!(error.contains("nothing is changed"), "{error}");
                assert_eq!(built, None, "{said}");
            }
            None => {
                assert_eq!(result.unwrap(), StepResult::Success);
                assert_eq!(built, Some(read), "a wider engine replaces what stands");
            }
        }
    }
}

#[tokio::test]
async fn standing_workers_are_held_by_their_addresses_not_their_stated_ranks() {
    let base = "http://worker:8000";
    let host = ordinary_host();
    for rank in 0..2 {
        let imported = BasicWorkerBuilder::new(format!("{base}@{rank}"))
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .build();
        assert_eq!(imported.dp_rank(), None, "built from the address alone");
        host.worker_registry().register(Arc::new(imported)).unwrap();
    }
    let upsert = |read: Option<usize>| {
        let mut spec = WorkerSpec::new(base);
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
        data.dp_info = read.map(|dp_size| DpInfo {
            dp_size,
            model_id: "m".to_string(),
        });
        data.registration_mode = WorkerRegistrationMode::Upsert;
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    let mut same_shape = upsert(Some(2));
    assert_eq!(
        CreateLocalWorkerStep
            .execute(&mut same_shape)
            .await
            .unwrap(),
        StepResult::Success
    );
    let built: Vec<String> = same_shape
        .data
        .actual_workers
        .unwrap()
        .iter()
        .map(|worker| worker.url().to_string())
        .collect();
    assert_eq!(built, ["http://worker:8000@0", "http://worker:8000@1"]);

    let mut no_size = upsert(None);
    let error = CreateLocalWorkerStep
        .execute(&mut no_size)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "stands as 2 rank workers and this registration read no data-parallel ranks: it \
             would leave http://worker:8000@0 and 1 more beside its own, so nothing is changed"
        ),
        "{error}"
    );
    assert!(no_size.data.actual_workers.is_none());
}

#[tokio::test]
async fn an_upsert_under_another_spelling_of_a_standing_address_is_refused() {
    for (stands, asked) in [
        ("http://[::1]:8000", "http://[0:0:0:0:0:0:0:1]:8000"),
        ("http://Worker:8000", "http://worker:8000"),
    ] {
        let host = ordinary_host();
        let standing = BasicWorkerBuilder::new(stands)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .build();
        host.worker_registry().register(Arc::new(standing)).unwrap();
        let mut spec = WorkerSpec::new(asked);
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        let mut data = local_data(spec, ConnectionMode::Http, host);
        data.registration_mode = WorkerRegistrationMode::Upsert;
        let mut upsert = WorkflowContext::new(WorkflowInstanceId::new(), data);

        let error = CreateLocalWorkerStep
            .execute(&mut upsert)
            .await
            .unwrap_err()
            .to_string();

        assert!(
            error.contains(&format!(
                "stands as one worker and this registration read no data-parallel ranks: it \
                 would leave {stands} beside its own, so nothing is changed"
            )),
            "{error}"
        );
        assert!(upsert.data.actual_workers.is_none());
    }
}

/// A peer's worker, imported from its published state, holds no registration
/// of this node back: the node takes the addresses it is configured with.
/// Imports with no spec stand at `{base}@{rank}` and state no rank, and a
/// same-shape upsert builds over both. A peer's rank workers do not stop a
/// registration that read no ranks, and a peer's plain worker does not stop
/// the upsert of this node's own ranks. In those two the engine stands twice
/// until the peer's state changes, as it did before the rule.
#[tokio::test]
async fn a_peers_imported_workers_hold_no_registration_back() {
    use crate::registry::RemoteWorkerState;

    let base = "http://worker:8000";
    let import = |host: &Arc<ProbingHost>, url: &str| {
        let registry = host.worker_registry();
        registry.on_remote_worker_state(&RemoteWorkerState {
            worker_id: format!("peer-{url}"),
            model_id: "m".to_string(),
            url: url.to_string(),
            health: true,
            version: 1,
            spec: Vec::new(),
        });
        let id = registry.get_id_by_url(url).expect("the import");
        assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Mesh));
    };
    let built_by_upsert = |host: &Arc<ProbingHost>, read: Option<usize>| {
        let mut spec = WorkerSpec::new(base);
        spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
        let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(host));
        data.dp_info = read.map(|dp_size| DpInfo {
            dp_size,
            model_id: "m".to_string(),
        });
        data.registration_mode = WorkerRegistrationMode::Upsert;
        let mut upsert = WorkflowContext::new(WorkflowInstanceId::new(), data);
        async move {
            let result = CreateLocalWorkerStep.execute(&mut upsert).await;
            assert_eq!(result.unwrap(), StepResult::Success);
            let built = upsert.data.actual_workers.expect("the built workers");
            built
                .iter()
                .map(|worker| worker.url().to_string())
                .collect::<Vec<String>>()
        }
    };
    let ranks = ["http://worker:8000@0", "http://worker:8000@1"];

    let peers_ranks = ordinary_host();
    for url in ranks {
        import(&peers_ranks, url);
        let imported = peers_ranks.worker_registry().get_by_url(url).unwrap();
        assert_eq!(imported.dp_rank(), None, "built from the address alone");
    }
    assert_eq!(built_by_upsert(&peers_ranks, Some(2)).await, ranks);
    assert_eq!(built_by_upsert(&peers_ranks, None).await, [base]);

    let own_ranks = ordinary_host();
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(base)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .dp_config(rank, 2)
            .build();
        own_ranks
            .worker_registry()
            .register(Arc::new(worker))
            .unwrap();
    }
    import(&own_ranks, base);
    assert_eq!(built_by_upsert(&own_ranks, Some(2)).await, ranks);
}

#[test]
fn model_alias_map_does_not_duplicate_user_provided_alias() {
    let mut spec = WorkerSpec::new("http://worker:8080");
    let card_with_alias = ModelCard::new("GLM-5.2").with_alias("GLM-5.2-Coding");
    spec.models = vec![card_with_alias].into();
    let aliases = alias_map(&[("GLM-5.2-Coding", "GLM-5.2"), ("glm-5.2", "GLM-5.2")]);

    let card = build_model_card("GLM-5.2", &spec, &HashMap::new(), &aliases);

    assert_eq!(
        card.aliases
            .iter()
            .filter(|a| *a == "GLM-5.2-Coding")
            .count(),
        1
    );
    assert!(card.aliases.contains(&"glm-5.2".to_string()));
    assert_eq!(card.aliases.len(), 2);
}

fn discovered(
    engine: &HashMap<String, String>,
    dp: Option<(usize, usize)>,
) -> HashMap<String, String> {
    labels_for_rank(engine, dp, &HashMap::new())
}

#[test]
fn a_window_the_operator_set_by_hand_is_the_workers_only_window() {
    let by_hand = labels_of(&[("max_running_requests", "512"), ("served_model_name", "m")]);
    let replicas = labels_of(&[
        ("max_num_seqs", "256"),
        ("dp_size", "4"),
        ("served_model_name", "engine"),
    ]);
    let merged = merge_labels(&replicas, &by_hand);
    assert_eq!(
        merged,
        labels_of(&[
            ("max_running_requests", "512"),
            ("dp_size", "4"),
            ("served_model_name", "m"),
        ])
    );
    assert_eq!(labels_for_rank(&merged, Some((1, 4)), &by_hand), merged);
    assert_eq!(labels_for_rank(&merged, None, &by_hand), merged);

    let by_hand = labels_of(&[("max_num_seqs", "512")]);
    let attention = labels_of(&[("max_running_requests", "16384"), ("attn_dp_size", "8")]);
    let merged = merge_labels(&attention, &by_hand);
    assert_eq!(merged.get("max_running_requests"), None);
    let rank = labels_for_rank(&merged, Some((0, 8)), &by_hand);
    assert_eq!(rank.get("max_num_seqs").map(String::as_str), Some("512"));

    let nothing_by_hand = labels_of(&[("served_model_name", "m")]);
    let both = labels_of(&[("max_running_requests", "2048"), ("max_num_seqs", "256")]);
    let merged = merge_labels(&both, &nothing_by_hand);
    assert_eq!(
        merged.get("max_running_requests").map(String::as_str),
        Some("2048")
    );
    assert_eq!(merged.get("max_num_seqs").map(String::as_str), Some("256"));

    let by_hand = labels_of(&[("max_model_len", "2048")]);
    let engine = labels_of(&[
        ("max_context_length", "131072"),
        ("context_length", "131072"),
        ("max_num_seqs", "256"),
    ]);
    assert_eq!(
        merge_labels(&engine, &by_hand),
        labels_of(&[("max_model_len", "2048"), ("max_num_seqs", "256")])
    );
}

#[test]
fn an_attention_dp_engines_window_is_each_ranks_share() {
    let engine = labels_of(&[
        ("max_running_requests", "16384"),
        ("enable_dp_attention", "true"),
        ("dp_size", "8"),
    ]);
    let rank = discovered(&engine, Some((3, 8)));
    assert_eq!(
        rank.get("max_running_requests").map(String::as_str),
        Some("2048")
    );
    assert_eq!(rank.get("dp_size").map(String::as_str), Some("8"));
    let newer = labels_of(&[("max_running_requests", "16384"), ("attn_dp_size", "8")]);
    assert_eq!(
        discovered(&newer, Some((0, 8)))
            .get("max_running_requests")
            .map(String::as_str),
        Some("2048")
    );
    let replicas_of_groups = labels_of(&[
        ("max_running_requests", "4096"),
        ("dp_size", "2"),
        ("attn_dp_size", "4"),
    ]);
    assert_eq!(
        discovered(&replicas_of_groups, Some((5, 8)))
            .get("max_running_requests")
            .map(String::as_str),
        Some("1024")
    );
}

#[test]
fn a_per_rank_window_and_an_unexpanded_worker_keep_their_labels() {
    let replicas = labels_of(&[("max_running_requests", "2048"), ("dp_size", "8")]);
    assert_eq!(discovered(&replicas, Some((1, 8))), replicas);
    let per_rank = labels_of(&[("max_num_seqs", "256"), ("dp_size", "4")]);
    assert_eq!(discovered(&per_rank, Some((0, 4))), per_rank);
    let attention = labels_of(&[
        ("max_running_requests", "16384"),
        ("enable_dp_attention", "true"),
    ]);
    assert_eq!(discovered(&attention, None), attention);
    assert_eq!(discovered(&attention, Some((0, 1))), attention);
}

#[test]
fn a_constrained_decoding_label_must_name_a_policy() {
    let mut labels = HashMap::new();
    let check = |labels: &HashMap<String, String>, step: &str| {
        validate_constrained_decoding_label(labels, "http://w:8000", step)
    };
    assert!(check(&labels, "create_worker").is_ok());
    labels.insert("constrained_decoding".to_string(), "always".to_string());
    assert!(check(&labels, "create_worker").is_ok());
    labels.insert("constrained_decoding".to_string(), "sometimes".to_string());
    let message = check(&labels, "create_worker").unwrap_err().to_string();
    assert!(message.contains("http://w:8000"), "{message}");
    assert!(message.contains("'requested' or 'always'"), "{message}");
    let update = check(&labels, "update_worker_properties").unwrap_err();
    assert!(
        format!("{update:?}").contains("update_worker_properties"),
        "{update}"
    );
}

#[test]
fn a_card_keeps_its_own_aliases_and_takes_each_alias_of_the_map_once() {
    let mut own = ModelCard::new("m");
    own.aliases = vec!["second".to_string(), "first".to_string()];
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.models = WorkerModels::Single(Box::new(own));
    let aliases = alias_map(&[
        ("first", "m"),
        ("third", "m"),
        ("m", "m"),
        ("elsewhere", "other-model"),
    ]);

    let card = build_model_card("m", &spec, &HashMap::new(), &aliases);

    assert_eq!(card.aliases, ["second", "first", "third"]);
}

/// The context window of a card built from `labels` alone.
fn context_window_from(labels: &[(&str, &str)]) -> Option<u32> {
    let spec = WorkerSpec::new("http://worker:8080");
    build_model_card("m", &spec, &labels_of(labels), &HashMap::new()).context_length
}

#[test]
fn a_context_window_label_with_no_number_gives_way_to_the_next_label() {
    assert_eq!(
        context_window_from(&[("context_length", "abc"), ("max_model_len", "4096")]),
        Some(4096)
    );
}

#[test]
fn a_context_window_label_of_zero_gives_way_to_the_next_label() {
    assert_eq!(
        context_window_from(&[("context_length", "0"), ("max_model_len", "4096")]),
        Some(4096)
    );
}

#[test]
fn the_first_context_window_label_that_holds_a_number_decides() {
    for (first, second, window) in [
        ("8192", "4096", Some(8192)),
        ("4294967296", "4096", Some(4096)),
        ("abc", "0", None),
    ] {
        let labels = [("context_length", first), ("max_model_len", second)];
        assert_eq!(context_window_from(&labels), window, "{labels:?}");
    }
}

/// A registration warns once of a context-window label it skips, naming the
/// worker through the mask as the running-window warning does. The cards a
/// label update derives to compare read by the same rule and warn of nothing.
#[tracing_test::traced_test]
#[test]
fn a_registration_warns_of_a_skipped_context_window_label_and_a_label_update_does_not() {
    let labels = labels_of(&[("context_length", "abc"), ("max_model_len", "4096")]);
    let spec = WorkerSpec::new("http://user:secret@worker:8080");
    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert!(logs_contain(
        "worker=http://***@worker:8080 label=context_length value=abc bytes=3"
    ));
    let now = labels_of(&[("context_length", "abc"), ("max_model_len", "8192")]);
    let (followed, changed) = model_card_for_labels(&card, &labels, &now);
    assert_eq!(
        (followed.context_length, changed),
        (Some(8192), vec!["context_length"])
    );
    logs_assert(|lines: &[&str]| {
        let logged = lines
            .iter()
            .filter(|line| line.contains("label=context_length"))
            .count();
        if logged == 1 {
            Ok(())
        } else {
            Err(format!("logged {logged} times"))
        }
    });
    assert!(!logs_contain("secret"));
}

/// No URL door holds a controller's row, so the warning names its worker by
/// the spec's own mask. With no rank base stated, the userinfo runs to the
/// last `@`: a token before a host of digits is masked, and a rank's host too.
#[tracing_test::traced_test]
#[test]
fn a_skipped_context_window_label_names_its_worker_by_the_specs_own_mask() {
    let labels = labels_of(&[("context_length", "abc"), ("max_model_len", "4096")]);
    for url in ["http://token@2130706433", "grpc://engine:9000@1"] {
        build_model_card("m", &WorkerSpec::new(url), &labels, &HashMap::new());
    }
    assert!(!logs_contain("token"));
    assert!(logs_contain(
        "worker=http://***@2130706433 label=context_length"
    ));
    assert!(logs_contain("worker=grpc://***@1 label=context_length"));
}

async fn registered_local(
    own: Option<ModelCard>,
    discovered: &[(&str, &str)],
    host: &Arc<ProbingHost>,
) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new("http://worker:8080");
    if let Some(card) = own {
        spec.models = WorkerModels::Single(Box::new(card));
    }
    let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(host));
    data.discovered_labels = labels_of(discovered);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0])
}

async fn updated_registered(
    own: ModelCard,
    before: &[(&str, &str)],
    now: &[(&str, &str)],
    host: &Arc<ProbingHost>,
) -> (ModelCard, Vec<&'static str>) {
    let worker = registered_local(Some(own), before, host).await;
    let card = worker.models().remove(0);
    card_for_worker_labels(
        worker.as_ref(),
        0,
        &card,
        &labels_of(before),
        &labels_of(now),
    )
}

#[tokio::test]
async fn a_context_window_set_by_hand_stands_over_a_label_update() {
    let host = ordinary_host();
    let (first, first_changed) = updated_registered(
        ModelCard::new("m").with_context_length(4096),
        &[("context_length", "4096")],
        &[("context_length", "8192")],
        &host,
    )
    .await;
    let (fallback, fallback_changed) = updated_registered(
        ModelCard::new("m").with_context_length(4096),
        &[("context_length", "abc"), ("max_model_len", "4096")],
        &[("context_length", "abc"), ("max_model_len", "8192")],
        &host,
    )
    .await;
    assert_eq!(
        (
            first.context_length,
            first_changed,
            fallback.context_length,
            fallback_changed
        ),
        (Some(4096), Vec::new(), Some(4096), Vec::new())
    );
    let (other, other_changed) = updated_registered(
        ModelCard::new("m")
            .with_tokenizer_path("/tok/a")
            .with_reasoning_parser("qwen3"),
        &[("tokenizer_path", "/tok/a"), ("reasoning_parser", "qwen3")],
        &[
            ("tokenizer_path", "/tok/b"),
            ("reasoning_parser", "deepseek-r1"),
        ],
        &host,
    )
    .await;
    assert_eq!(other.tokenizer_path.as_deref(), Some("/tok/a"));
    assert_eq!(other.reasoning_parser.as_deref(), Some("qwen3"));
    assert!(other_changed.is_empty());
}

#[tokio::test]
async fn a_context_window_from_a_label_follows_a_label_update() {
    let host = ordinary_host();
    let before = labels_of(&[
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "4096"),
        ("tool_parser", "json"),
    ]);
    let now = labels_of(&[
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "8192"),
        ("tool_parser", "steptml"),
    ]);
    let raw = [
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "4096"),
        ("tool_parser", "json"),
    ];
    let wildcard = registered_local(None, &raw, &host).await;
    let card = wildcard.models().remove(0);
    let (next, changed) = card_for_worker_labels(wildcard.as_ref(), 0, &card, &before, &now);
    assert_eq!(next.context_length, Some(8192));
    assert_eq!(changed, vec!["context_length", "tool_parser"]);

    let pinned_parser = registered_local(
        Some(ModelCard::new("m").with_tool_parser("json")),
        &raw,
        &host,
    )
    .await;
    let card = pinned_parser.models().remove(0);
    let (next, changed) = card_for_worker_labels(pinned_parser.as_ref(), 0, &card, &before, &now);
    assert_eq!(next.context_length, Some(8192));
    assert_eq!(next.tool_parser.as_deref(), Some("json"));
    assert_eq!(changed, vec!["context_length"]);
}

#[tokio::test]
async fn carrying_a_worker_keeps_its_card_record_and_reregistering_replaces_it() {
    let host = ordinary_host();
    let before = labels_of(&[
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "4096"),
    ]);
    let now = labels_of(&[
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "8192"),
    ]);
    let raw = [
        ("served_model_name", "m"),
        ("context_length", "abc"),
        ("max_model_len", "4096"),
    ];
    let pinned = registered_local(
        Some(ModelCard::new("m").with_context_length(4096)),
        &raw,
        &host,
    )
    .await;
    let id = host
        .worker_registry()
        .register(Arc::clone(&pinned))
        .unwrap();

    // Carrying a live worker on a property rebuild keeps its operator-card record.
    let carried: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&pinned).build());
    assert!(host.worker_registry().replace_claiming_local(
        &id,
        Arc::clone(&carried),
        pinned.revision()
    ));
    let card = carried.models().remove(0);
    let (next, changed) = card_for_worker_labels(carried.as_ref(), 0, &card, &before, &now);
    assert_eq!((next.context_length, changed), (Some(4096), Vec::new()));

    // A full replacement without a hand-set window drops the old record with the old card.
    let replacement = registered_local(None, &raw, &host).await;
    assert!(
        host.worker_registry()
            .replace_claiming_local_unless_draining(
                &id,
                Arc::clone(&replacement),
                carried.revision(),
            )
    );
    let card = replacement.models().remove(0);
    let (next, changed) = card_for_worker_labels(replacement.as_ref(), 0, &card, &before, &now);
    assert_eq!(
        (next.context_length, changed),
        (Some(8192), vec!["context_length"])
    );

    // Re-registering with a hand-set window records the new card.
    let reregistered = registered_local(
        Some(ModelCard::new("m").with_context_length(4096)),
        &raw,
        &host,
    )
    .await;
    let upsert_id = host
        .worker_registry()
        .register_or_replace_clearing_drain(Arc::clone(&reregistered));
    let installed = host.worker_registry().get(&upsert_id).unwrap();
    let card = installed.models().remove(0);
    let (next, changed) = card_for_worker_labels(installed.as_ref(), 0, &card, &before, &now);
    assert_eq!((next.context_length, changed), (Some(4096), Vec::new()));
}

#[tokio::test]
async fn hand_set_card_fields_stand_at_registration_and_over_label_changes_or_removals() {
    let host = ordinary_host();
    let labels_map = HashMap::from([(0, "neg".to_string()), (1, "pos".to_string())]);
    let matching = [
        ("model_type", "llama"),
        ("architectures", r#"["LlamaForCausalLM"]"#),
        ("id2label_json", r#"{"0":"neg","1":"pos"}"#),
        ("context_length", "4096"),
        ("tokenizer_path", "/tok/a"),
        ("tool_parser", "json"),
        ("reasoning_parser", "qwen3"),
    ];
    let moved = [
        ("model_type", "qwen3"),
        ("architectures", r#"["Qwen3ForCausalLM"]"#),
        ("num_labels", "3"),
        ("context_length", "8192"),
        ("tokenizer_path", "/tok/b"),
        ("tool_parser", "steptml"),
        ("reasoning_parser", "deepseek-r1"),
    ];
    let own = ModelCard::new("m")
        .with_hf_model_type("llama")
        .with_architectures(vec!["LlamaForCausalLM".to_string()])
        .with_id2label(labels_map.clone())
        .with_context_length(4096)
        .with_tokenizer_path("/tok/a")
        .with_tool_parser("json")
        .with_reasoning_parser("qwen3");

    let worker = registered_local(Some(own.clone()), &matching, &host).await;
    let card = worker.models().remove(0);
    for target in [&moved[..], &[][..]] {
        let (next, changed) = card_for_worker_labels(
            worker.as_ref(),
            0,
            &card,
            &labels_of(&matching),
            &labels_of(target),
        );
        assert_eq!(next.hf_model_type.as_deref(), Some("llama"));
        assert_eq!(next.architectures, ["LlamaForCausalLM"]);
        assert_eq!(next.id2label, labels_map);
        assert_eq!(next.num_labels, 2);
        assert_eq!(next.context_length, Some(4096));
        assert_eq!(next.tokenizer_path.as_deref(), Some("/tok/a"));
        assert_eq!(next.tool_parser.as_deref(), Some("json"));
        assert_eq!(next.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(changed.is_empty(), "target={target:?} changed={changed:?}");
    }

    let conflicting = registered_local(Some(own), &moved, &host).await;
    let conflicting_card = conflicting.models().remove(0);
    assert_eq!(conflicting_card.hf_model_type.as_deref(), Some("llama"));
    assert_eq!(conflicting_card.architectures, ["LlamaForCausalLM"]);
    assert_eq!(conflicting_card.id2label, labels_map);
    assert_eq!(conflicting_card.num_labels, 2);

    let count_only = registered_local(
        Some(ModelCard::new("m").with_num_labels(3)),
        &[("num_labels", "3")],
        &host,
    )
    .await;
    let count_card = count_only.models().remove(0);
    assert!(count_card.id2label.is_empty());
    assert_eq!(count_card.num_labels, 3);
    for (before, target) in [
        (&[("num_labels", "3")][..], &[("num_labels", "5")][..]),
        (&[("num_labels", "3")][..], &[][..]),
        (&[][..], &[("id2label_json", r#"{"0":"a","1":"b"}"#)][..]),
    ] {
        let (next, changed) = card_for_worker_labels(
            count_only.as_ref(),
            0,
            &count_card,
            &labels_of(before),
            &labels_of(target),
        );
        assert!(
            next.id2label.is_empty(),
            "before={before:?} target={target:?}"
        );
        assert_eq!(next.num_labels, 3);
        assert!(changed.is_empty(), "before={before:?} target={target:?}");
    }
}

#[tokio::test]
async fn num_labels_only_card_adopts_compatible_id2label_and_keeps_count_pinned() {
    let host = ordinary_host();
    let initial = [("id2label_json", r#"{"0":"negative","1":"positive"}"#)];
    let renamed = [("id2label_json", r#"{"0":"no","1":"yes"}"#)];
    let three_class = [("id2label_json", r#"{"0":"neg","1":"neu","2":"pos"}"#)];
    let out_of_range = [("id2label_json", r#"{"0":"a","5":"b"}"#)];

    let worker = registered_local(
        Some(ModelCard::new("clf").with_num_labels(2)),
        &initial,
        &host,
    )
    .await;
    let card = worker.models().remove(0);
    assert_eq!(card.num_labels, 2);
    assert!(card.is_classifier());
    assert_eq!(card.get_label(1), "positive");
    assert_eq!(
        card.id2label,
        HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())])
    );

    let (followed, changed) = card_for_worker_labels(
        worker.as_ref(),
        0,
        &card,
        &labels_of(&initial),
        &labels_of(&renamed),
    );
    assert_eq!(followed.num_labels, 2);
    assert_eq!(
        followed.id2label,
        HashMap::from([(0, "no".to_string()), (1, "yes".to_string())])
    );
    assert_eq!(changed, vec!["id2label"]);

    for target in [&[][..], &three_class[..], &out_of_range[..]] {
        let (cleared, cleared_changed) = card_for_worker_labels(
            worker.as_ref(),
            0,
            &card,
            &labels_of(&initial),
            &labels_of(target),
        );
        assert!(cleared.id2label.is_empty(), "target={target:?}");
        assert_eq!(cleared.num_labels, 2, "target={target:?}");
        assert_eq!(cleared_changed, vec!["id2label"], "target={target:?}");
    }

    let mismatched = registered_local(
        Some(ModelCard::new("clf").with_num_labels(2)),
        &three_class,
        &host,
    )
    .await;
    let mismatched_card = mismatched.models().remove(0);
    assert!(mismatched_card.id2label.is_empty());
    assert_eq!(mismatched_card.num_labels, 2);
    let (adopted, adopted_changed) = card_for_worker_labels(
        mismatched.as_ref(),
        0,
        &mismatched_card,
        &labels_of(&three_class),
        &labels_of(&initial),
    );
    assert_eq!(adopted.num_labels, 2);
    assert_eq!(adopted.get_label(1), "positive");
    assert_eq!(adopted_changed, vec!["id2label"]);

    let three = registered_local(
        Some(ModelCard::new("clf3").with_num_labels(3)),
        &three_class,
        &host,
    )
    .await;
    let three_card = three.models().remove(0);
    assert_eq!(three_card.num_labels, 3);
    assert_eq!(three_card.get_label(2), "pos");
}

#[tokio::test]
async fn explicit_id2label_without_num_labels_derives_count_and_stays_pinned() {
    let host = ordinary_host();
    let own: ModelCard =
        serde_json::from_str(r#"{"id":"clf","id2label":{"0":"negative","1":"positive"}}"#).unwrap();
    assert_eq!(own.num_labels, 0);
    assert!(!own.is_classifier());

    let expected_map = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    let matching = [("id2label_json", r#"{"0":"negative","1":"positive"}"#)];
    let conflicting = [("id2label_json", r#"{"0":"a","1":"b","2":"c"}"#)];

    let worker = registered_local(Some(own.clone()), &matching, &host).await;
    let card = worker.models().remove(0);
    assert_eq!(card.id2label, expected_map);
    assert_eq!(card.num_labels, 2);
    assert!(card.is_classifier());

    for target in [&[("num_labels", "5")][..], &conflicting[..], &[][..]] {
        let (next, changed) = card_for_worker_labels(
            worker.as_ref(),
            0,
            &card,
            &labels_of(&matching),
            &labels_of(target),
        );
        assert_eq!(next.id2label, expected_map, "target={target:?}");
        assert_eq!(next.num_labels, 2, "target={target:?}");
        assert!(next.is_classifier(), "target={target:?}");
        assert!(changed.is_empty(), "target={target:?} changed={changed:?}");
    }

    let conflict_worker = registered_local(Some(own), &conflicting, &host).await;
    let conflict_card = conflict_worker.models().remove(0);
    assert_eq!(conflict_card.id2label, expected_map);
    assert_eq!(conflict_card.num_labels, 2);
    assert!(conflict_card.is_classifier());
}

#[tokio::test]
async fn explicit_id2label_and_num_labels_both_stand_without_overwriting_count() {
    let host = ordinary_host();
    let three_map = HashMap::from([
        (0, "neg".to_string()),
        (1, "neu".to_string()),
        (2, "pos".to_string()),
    ]);
    let fewer_count = ModelCard::new("clf")
        .with_id2label(three_map.clone())
        .with_num_labels(2);
    assert_eq!(fewer_count.num_labels, 2);
    assert_eq!(fewer_count.id2label.len(), 3);

    let worker = registered_local(Some(fewer_count.clone()), &[], &host).await;
    let card = worker.models().remove(0);
    assert_eq!(card.num_labels, 2);
    assert_eq!(card.id2label, three_map);

    for target in [
        &[("num_labels", "5")][..],
        &[("id2label_json", r#"{"0":"a","1":"b"}"#)][..],
        &[][..],
    ] {
        let (next, changed) = card_for_worker_labels(
            worker.as_ref(),
            0,
            &card,
            &HashMap::new(),
            &labels_of(target),
        );
        assert_eq!(next.num_labels, 2, "target={target:?}");
        assert_eq!(next.id2label, three_map, "target={target:?}");
        assert!(changed.is_empty(), "target={target:?} changed={changed:?}");
    }

    let conflict_worker = registered_local(
        Some(fewer_count),
        &[("id2label_json", r#"{"0":"a","1":"b"}"#)],
        &host,
    )
    .await;
    let conflict_card = conflict_worker.models().remove(0);
    assert_eq!(conflict_card.num_labels, 2);
    assert_eq!(conflict_card.id2label, three_map);

    let two_map = HashMap::from([(0, "neg".to_string()), (1, "pos".to_string())]);
    let larger_count = ModelCard::new("clf5")
        .with_id2label(two_map.clone())
        .with_num_labels(5);
    let larger_worker = registered_local(Some(larger_count), &[], &host).await;
    let larger_card = larger_worker.models().remove(0);
    assert_eq!(larger_card.num_labels, 5);
    assert_eq!(larger_card.id2label, two_map);
}

#[tracing_test::traced_test]
#[test]
fn num_labels_only_card_warns_at_registration_when_id2label_json_is_incompatible() {
    let mut spec = WorkerSpec::new("http://user:secret@worker-clf:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("clf").with_num_labels(2)));
    let aliases = HashMap::new();

    let mismatched = build_model_card(
        "clf",
        &spec,
        &labels_of(&[("id2label_json", r#"{"0":"neg","1":"neu","2":"pos"}"#)]),
        &aliases,
    );
    assert!(mismatched.id2label.is_empty());
    assert_eq!(mismatched.num_labels, 2);
    assert!(logs_contain(
        "skipped an id2label_json label that does not name classes 0..num_labels worker=http://***@worker-clf:8000 num_labels=2"
    ));
    assert!(!logs_contain("secret"));

    let (updated, changed) = card_for_labels(
        &mismatched,
        &labels_of(&[("id2label_json", r#"{"0":"neg","1":"neu","2":"pos"}"#)]),
        &labels_of(&[("id2label_json", r#"{"0":"a","5":"b"}"#)]),
        ExplicitCardFields::NUM_LABELS,
        1,
    );
    assert!(updated.id2label.is_empty());
    assert!(changed.is_empty());

    let compatible = build_model_card(
        "clf",
        &spec,
        &labels_of(&[("id2label_json", r#"{"0":"neg","1":"pos"}"#)]),
        &aliases,
    );
    assert_eq!(compatible.id2label.len(), 2);

    for empty_case in [&[][..], &[("id2label_json", "")][..]] {
        let card = build_model_card("clf", &spec, &labels_of(empty_case), &aliases);
        assert!(card.id2label.is_empty());
        assert_eq!(card.num_labels, 2);
    }

    logs_assert(|lines: &[&str]| {
        let logged = lines
            .iter()
            .filter(|line| line.contains("skipped an id2label_json label"))
            .count();
        if logged == 1 {
            Ok(())
        } else {
            Err(format!("logged {logged} times"))
        }
    });
}

#[tokio::test]
async fn hand_set_model_type_stands_while_label_derived_vision_follows() {
    let host = ordinary_host();
    let (emb, emb_changed) = updated_registered(
        ModelCard::new("m").with_model_type(ModelType::EMBEDDINGS),
        &[("is_embedding", "true")],
        &[],
        &host,
    )
    .await;
    assert_eq!(
        (emb.model_type, emb_changed),
        (ModelType::EMBEDDINGS, Vec::new())
    );

    let (rerank, rerank_changed) = updated_registered(
        ModelCard::new("m").with_model_type(ModelType::RERANK),
        &[("is_generation", "false"), ("model_type", "reranker")],
        &[],
        &host,
    )
    .await;
    assert_eq!(
        (rerank.model_type, rerank.hf_model_type, rerank_changed),
        (ModelType::RERANK, None, vec!["hf_model_type"])
    );

    for target in [&[("supports_vision", "false")][..], &[][..]] {
        let (vision, vision_changed) = updated_registered(
            ModelCard::new("m").with_model_type(ModelType::VISION_LLM),
            &[("supports_vision", "true")],
            target,
            &host,
        )
        .await;
        assert_eq!(
            (vision.model_type, vision_changed),
            (ModelType::VISION_LLM, Vec::new())
        );
    }

    let (llm, llm_changed) =
        updated_registered(ModelCard::new("m"), &[], &[("is_embedding", "true")], &host).await;
    assert_eq!((llm.model_type, llm_changed), (ModelType::LLM, Vec::new()));

    let vlm = registered_local(
        Some(ModelCard::new("m").with_context_length(4096)),
        &[],
        &host,
    )
    .await;
    let card = vlm.models().remove(0);
    let (with_vision, gained) = card_for_worker_labels(
        vlm.as_ref(),
        0,
        &card,
        &HashMap::new(),
        &labels_of(&[("supports_vision", "true")]),
    );
    assert_eq!(
        (with_vision.model_type, with_vision.context_length, gained),
        (ModelType::VISION_LLM, Some(4096), vec!["model_type"])
    );
    let carried: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&vlm)
            .model(with_vision.clone())
            .build(),
    );
    let (without_vision, dropped) = card_for_worker_labels(
        carried.as_ref(),
        0,
        &with_vision,
        &labels_of(&[("supports_vision", "true")]),
        &HashMap::new(),
    );
    assert_eq!(
        (
            without_vision.model_type,
            without_vision.context_length,
            dropped
        ),
        (ModelType::LLM, Some(4096), vec!["model_type"])
    );

    let (mm_emb, mm_changed) = updated_registered(
        ModelCard::new("m").with_model_type(ModelType::EMBEDDINGS),
        &[("is_embedding", "true"), ("supports_vision", "true")],
        &[("is_embedding", "true")],
        &host,
    )
    .await;
    assert_eq!(
        (mm_emb.model_type, mm_changed),
        (ModelType::EMBEDDINGS, vec!["model_type"])
    );
}

#[tokio::test]
async fn unset_card_fields_follow_label_changes_and_removals() {
    let host = ordinary_host();
    let initial = [
        ("served_model_name", "m"),
        ("model_type", "llama"),
        ("architectures", r#"["LlamaForCausalLM"]"#),
        ("id2label_json", r#"{"0":"neg","1":"pos"}"#),
        ("context_length", "4096"),
        ("tokenizer_path", "/tok/a"),
        ("tool_parser", "json"),
        ("reasoning_parser", "qwen3"),
        ("supports_vision", "true"),
    ];
    let updated = [
        ("served_model_name", "m"),
        ("model_type", "qwen3"),
        ("architectures", r#"["Qwen3ForCausalLM"]"#),
        ("num_labels", "3"),
        ("context_length", "8192"),
        ("tokenizer_path", "/tok/b"),
        ("tool_parser", "steptml"),
        ("reasoning_parser", "deepseek-r1"),
        ("is_embedding", "true"),
    ];
    let wildcard = registered_local(None, &initial, &host).await;
    let card = wildcard.models().remove(0);
    let (moved, changed) = card_for_worker_labels(
        wildcard.as_ref(),
        0,
        &card,
        &labels_of(&initial),
        &labels_of(&updated),
    );
    assert_eq!(moved.model_type, ModelType::EMBEDDINGS);
    assert_eq!(moved.hf_model_type.as_deref(), Some("qwen3"));
    assert_eq!(moved.architectures, ["Qwen3ForCausalLM"]);
    assert_eq!(moved.num_labels, 3);
    assert_eq!(moved.id2label.len(), 3);
    assert_eq!(moved.context_length, Some(8192));
    assert_eq!(moved.tokenizer_path.as_deref(), Some("/tok/b"));
    assert_eq!(moved.tool_parser.as_deref(), Some("steptml"));
    assert_eq!(moved.reasoning_parser.as_deref(), Some("deepseek-r1"));
    assert_eq!(
        changed,
        vec![
            "model_type",
            "hf_model_type",
            "architectures",
            "id2label",
            "num_labels",
            "context_length",
            "tokenizer_path",
            "tool_parser",
            "reasoning_parser",
        ]
    );

    let (cleared, cleared_fields) = card_for_worker_labels(
        wildcard.as_ref(),
        0,
        &moved,
        &labels_of(&updated),
        &labels_of(&[("served_model_name", "m")]),
    );
    assert_eq!(cleared.model_type, ModelType::LLM);
    assert_eq!(cleared.hf_model_type, None);
    assert!(cleared.architectures.is_empty());
    assert!(cleared.id2label.is_empty());
    assert_eq!(cleared.num_labels, 0);
    assert_eq!(cleared.context_length, None);
    assert_eq!(cleared.tokenizer_path, None);
    assert_eq!(cleared.tool_parser, None);
    assert_eq!(cleared.reasoning_parser, None);
    assert_eq!(cleared_fields, changed);

    let partial = registered_local(
        Some(ModelCard::new("m").with_context_length(4096)),
        &initial,
        &host,
    )
    .await;
    let partial_card = partial.models().remove(0);
    let (partial_next, partial_changed) = card_for_worker_labels(
        partial.as_ref(),
        0,
        &partial_card,
        &labels_of(&initial),
        &labels_of(&updated),
    );
    assert_eq!(partial_next.context_length, Some(4096));
    assert_eq!(partial_next.model_type, ModelType::LLM);
    assert_eq!(partial_next.hf_model_type.as_deref(), Some("qwen3"));
    assert_eq!(partial_next.architectures, ["Qwen3ForCausalLM"]);
    assert_eq!(partial_next.num_labels, 3);
    assert_eq!(partial_next.tokenizer_path.as_deref(), Some("/tok/b"));
    assert_eq!(partial_next.tool_parser.as_deref(), Some("steptml"));
    assert_eq!(
        partial_next.reasoning_parser.as_deref(),
        Some("deepseek-r1")
    );
    assert!(!partial_changed.contains(&"context_length"));
    assert!(partial_changed.contains(&"hf_model_type"));
    assert!(partial_changed.contains(&"architectures"));
    assert!(partial_changed.contains(&"id2label"));
    assert!(partial_changed.contains(&"num_labels"));
}

#[tokio::test]
async fn carrying_cloning_and_retargeting_card_provenance() {
    let host = ordinary_host();
    let before = labels_of(&[
        ("model_type", "llama"),
        ("architectures", r#"["LlamaForCausalLM"]"#),
        ("context_length", "4096"),
    ]);
    let now = labels_of(&[
        ("model_type", "qwen3"),
        ("architectures", r#"["Qwen3ForCausalLM"]"#),
        ("context_length", "8192"),
    ]);
    let pinned = registered_local(
        Some(
            ModelCard::new("m")
                .with_hf_model_type("llama")
                .with_architectures(vec!["LlamaForCausalLM".to_string()])
                .with_context_length(4096),
        ),
        &[
            ("model_type", "llama"),
            ("architectures", r#"["LlamaForCausalLM"]"#),
            ("context_length", "4096"),
        ],
        &host,
    )
    .await;

    let cloned: Arc<dyn Worker> = Arc::new(
        pinned
            .as_any()
            .downcast_ref::<BasicWorker>()
            .unwrap()
            .clone(),
    );
    let carried: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&pinned)
            .models(WorkerModels::Single(Box::new(pinned.models().remove(0))))
            .build(),
    );
    for worker in [&cloned, &carried] {
        let card = worker.models().remove(0);
        let (next, changed) = card_for_worker_labels(worker.as_ref(), 0, &card, &before, &now);
        assert_eq!(next.hf_model_type.as_deref(), Some("llama"));
        assert_eq!(next.architectures, ["LlamaForCausalLM"]);
        assert_eq!(next.context_length, Some(4096));
        assert!(changed.is_empty());
    }

    let other_card = ModelCard::new("other").with_context_length(4096);
    let (other_next, other_changed) =
        card_for_worker_labels(pinned.as_ref(), 0, &other_card, &before, &now);
    assert_eq!(other_next.context_length, Some(8192));
    assert!(other_changed.contains(&"context_length"));

    let retargeted: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::carrying(&pinned)
            .model(ModelCard::new("other").with_context_length(4096))
            .build(),
    );
    let retargeted_card = retargeted.models().remove(0);
    let (retargeted_next, retargeted_changed) =
        card_for_worker_labels(retargeted.as_ref(), 0, &retargeted_card, &before, &now);
    assert_eq!(retargeted_next.context_length, Some(8192));
    assert!(retargeted_changed.contains(&"context_length"));
}

#[tokio::test]
async fn prefill_and_encode_adopt_discovered_bootstrap_port_unless_configured() {
    for (worker_type, configured, discovered, expected) in [
        (WorkerType::Prefill, None, Some("8999"), Some(8999)),
        (WorkerType::Encode, None, Some("9001"), Some(9001)),
        (WorkerType::Prefill, Some(9100), Some("8999"), Some(9100)),
        (WorkerType::Prefill, None, Some("0"), None),
        (WorkerType::Decode, None, Some("8999"), None),
        (WorkerType::Regular, None, Some("8999"), None),
    ] {
        let host = ordinary_host();
        let mut spec = WorkerSpec::new("http://worker-p:8000");
        spec.worker_type = worker_type;
        spec.bootstrap_port = configured;
        let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
        let mut labels = vec![("served_model_name", "m")];
        if let Some(port) = discovered {
            labels.push(("disaggregation_bootstrap_port", port));
        }
        data.discovered_labels = labels_of(&labels);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        let workers = ctx.data.actual_workers.as_ref().unwrap();
        assert_eq!(
            workers[0].bootstrap_port(),
            expected,
            "worker_type={worker_type:?} configured={configured:?} discovered={discovered:?}"
        );
        assert_eq!(
            workers[0].metadata().spec.bootstrap_port,
            configured,
            "discovered port must not overwrite configured spec.bootstrap_port"
        );
    }
}

#[tokio::test]
async fn malformed_configured_bootstrap_port_label_is_rejected_before_merge() {
    for bad in ["0", "70000", "abc", "8999\n"] {
        let host = ordinary_host();
        let mut spec = WorkerSpec::new("http://worker-p:8000");
        spec.worker_type = WorkerType::Prefill;
        spec.labels = labels_of(&[("disaggregation_bootstrap_port", bad)]);
        let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
        data.discovered_labels = labels_of(&[
            ("served_model_name", "m"),
            ("disaggregation_bootstrap_port", "8999"),
        ]);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let err = CreateLocalWorkerStep
            .execute(&mut ctx)
            .await
            .expect_err("malformed operator bootstrap_port label must fail");
        assert!(
            err.to_string().contains("disaggregation_bootstrap_port"),
            "unexpected error for {bad:?}: {err}"
        );
    }
}

fn class_labels_from(labels: &[(&str, &str)]) -> (HashMap<u32, String>, u32) {
    let spec = WorkerSpec::new("http://worker:8080");
    let card = build_model_card("m", &spec, &labels_of(labels), &HashMap::new());
    (card.id2label, card.num_labels)
}

fn synthetic_labels(n: u32) -> HashMap<u32, String> {
    (0..n).map(|i| (i, format!("LABEL_{i}"))).collect()
}

#[test]
fn an_unreadable_id2label_json_gives_way_to_num_labels() {
    let expected = (synthetic_labels(3), 3);
    for bad in [
        "not json",
        "[]",
        "123",
        "{}",
        r#"{"0": 1}"#,
        r#"{"a": "neg", "b": "pos"}"#,
        r#"{"-1": "neg", "4294967296": "overflow"}"#,
        "   ",
        "",
    ] {
        assert_eq!(
            class_labels_from(&[("id2label_json", bad), ("num_labels", "3")]),
            expected,
            "id2label_json={bad:?}"
        );
    }
}

#[tracing_test::traced_test]
#[test]
fn valid_id2label_json_takes_precedence_over_num_labels() {
    assert_eq!(
        class_labels_from(&[
            ("id2label_json", r#"{"0":"negative","1":"positive"}"#),
            ("num_labels", "3"),
        ]),
        (
            HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]),
            2,
        )
    );
    assert_eq!(
        class_labels_from(&[
            ("id2label_json", r#"{"0":"negative","bad":"ignored"}"#),
            ("num_labels", "3"),
        ]),
        (HashMap::from([(0, "negative".to_string())]), 1)
    );
    assert_eq!(
        class_labels_from(&[
            ("id2label_json", r#"{"0":"negative"}"#),
            ("num_labels", "abc"),
        ]),
        (HashMap::from([(0, "negative".to_string())]), 1)
    );
    assert!(!logs_contain("label=id2label_json"));
    assert!(!logs_contain("label=num_labels"));
}

#[test]
fn unusable_class_labels_leave_no_class_labels() {
    for labels in [
        &[("id2label_json", "not json"), ("num_labels", "0")][..],
        &[("id2label_json", "not json"), ("num_labels", "abc")][..],
        &[("id2label_json", "not json"), ("num_labels", "4294967296")][..],
        &[("num_labels", "0")][..],
        &[("num_labels", "")][..],
    ] {
        assert_eq!(class_labels_from(labels), (HashMap::new(), 0), "{labels:?}");
    }
    assert_eq!(
        class_labels_from(&[("num_labels", "3")]),
        (synthetic_labels(3), 3)
    );
}

#[tracing_test::traced_test]
#[test]
fn a_registration_warns_once_of_a_skipped_class_label_and_a_label_update_does_not() {
    let labels = labels_of(&[("id2label_json", "not json"), ("num_labels", "3")]);
    let spec = WorkerSpec::new("http://user:secret@worker:8080");
    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert_eq!(
        (card.id2label.clone(), card.num_labels),
        (synthetic_labels(3), 3)
    );
    assert!(logs_contain(
        "worker=http://***@worker:8080 label=id2label_json value=not json bytes=8"
    ));
    let now = labels_of(&[("id2label_json", "not json"), ("num_labels", "4")]);
    let (followed, changed) = model_card_for_labels(&card, &labels, &now);
    assert_eq!(
        (followed.id2label.clone(), followed.num_labels, changed),
        (synthetic_labels(4), 4, vec!["id2label", "num_labels"])
    );
    let fixed = labels_of(&[
        ("id2label_json", r#"{"0":"neg","1":"pos"}"#),
        ("num_labels", "4"),
    ]);
    let (updated, changed) = model_card_for_labels(&followed, &now, &fixed);
    assert_eq!(
        (updated.id2label, updated.num_labels, changed),
        (
            HashMap::from([(0, "neg".to_string()), (1, "pos".to_string())]),
            2,
            vec!["id2label", "num_labels"],
        )
    );
    logs_assert(|lines: &[&str]| {
        let logged = lines
            .iter()
            .filter(|line| line.contains("label=id2label_json"))
            .count();
        if logged == 1 {
            Ok(())
        } else {
            Err(format!("logged {logged} times"))
        }
    });
    assert!(!logs_contain("secret"));
}

#[tracing_test::traced_test]
#[test]
fn a_skipped_class_label_warning_bounds_its_preview_and_masks_the_worker() {
    let long = "x".repeat(4096);
    let card = build_model_card(
        "m",
        &WorkerSpec::new("http://token@2130706433"),
        &labels_of(&[("id2label_json", long.as_str()), ("num_labels", "3")]),
        &HashMap::new(),
    );
    assert_eq!((card.id2label, card.num_labels), (synthetic_labels(3), 3));
    assert!(!logs_contain("token"));
    let shown = format!(
        "worker=http://***@2130706433 label=id2label_json value={} bytes=4096",
        "x".repeat(32)
    );
    assert!(logs_contain(&shown), "{shown}");
    assert!(!logs_contain(&"x".repeat(33)));

    let card = build_model_card(
        "m",
        &WorkerSpec::new("http://worker:8080"),
        &labels_of(&[("num_labels", "abc")]),
        &HashMap::new(),
    );
    assert_eq!((card.id2label, card.num_labels), (HashMap::new(), 0));
    assert!(logs_contain(
        "worker=http://worker:8080 label=num_labels value=abc bytes=3"
    ));

    let card = build_model_card(
        "m",
        &WorkerSpec::new("http://empty-check:8080"),
        &labels_of(&[("id2label_json", ""), ("num_labels", "3")]),
        &HashMap::new(),
    );
    assert_eq!((card.id2label, card.num_labels), (synthetic_labels(3), 3));
    assert!(!logs_contain("worker=http://empty-check:8080"));
}

#[tokio::test]
async fn a_registered_worker_follows_fallback_class_labels_on_label_update() {
    let host = ordinary_host();
    let raw = [
        ("served_model_name", "m"),
        ("id2label_json", "not json"),
        ("num_labels", "2"),
    ];
    let worker = registered_local(None, &raw, &host).await;
    let card = worker.models().remove(0);
    assert_eq!(
        (card.id2label.clone(), card.num_labels),
        (synthetic_labels(2), 2)
    );
    let before = labels_of(&raw);
    let now = labels_of(&[
        ("served_model_name", "m"),
        ("id2label_json", "not json"),
        ("num_labels", "3"),
    ]);
    let (next, changed) = card_for_worker_labels(worker.as_ref(), 0, &card, &before, &now);
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (synthetic_labels(3), 3, vec!["id2label", "num_labels"])
    );
}

#[tracing_test::traced_test]
#[test]
fn oversized_num_labels_is_skipped_on_registration() {
    let spec = WorkerSpec::new("http://user:secret@worker:8080");
    let at_cap = build_model_card(
        "m",
        &spec,
        &labels_of(&[("id2label_json", "not json"), ("num_labels", "4096")]),
        &HashMap::new(),
    );
    assert_eq!((at_cap.id2label.len(), at_cap.num_labels), (4_096, 4_096));
    assert!(!logs_contain("label=num_labels"));

    // Ask 4097 before billion-scale counts so an unbounded regression fails cleanly without OOM.
    for count in ["4097", "2147483647", "3000000000", "4294967295"] {
        for labels in [
            &[("id2label_json", "not json"), ("num_labels", count)][..],
            &[("num_labels", count)][..],
        ] {
            let card = build_model_card("m", &spec, &labels_of(labels), &HashMap::new());
            assert_eq!(
                (card.id2label.len(), card.num_labels),
                (0, 0),
                "registration labels={labels:?}"
            );
        }
    }
    assert!(logs_contain(
        "worker=http://***@worker:8080 label=num_labels value=4097 bytes=4"
    ));
    assert!(!logs_contain("secret"));
    logs_assert(|lines: &[&str]| {
        let logged = lines
            .iter()
            .filter(|line| line.contains("label=num_labels"))
            .count();
        if logged == 8 {
            Ok(())
        } else {
            Err(format!("expected 8 registration warnings, got {logged}"))
        }
    });
}

#[tracing_test::traced_test]
#[tokio::test]
async fn oversized_num_labels_is_skipped_on_label_refresh() {
    let before_raw = [
        ("served_model_name", "m"),
        ("id2label_json", "not json"),
        ("num_labels", "3"),
    ];
    let before_labels = labels_of(&before_raw);
    let host = ordinary_host();
    let worker = registered_local(None, &before_raw, &host).await;
    let base = worker.models().remove(0);
    assert_eq!((base.id2label.len(), base.num_labels), (3, 3));

    for count in ["4097", "2147483647", "3000000000", "4294967295"] {
        for now_raw in [
            &[("id2label_json", "not json"), ("num_labels", count)][..],
            &[("num_labels", count)][..],
        ] {
            let now = labels_of(now_raw);
            let (next, changed) = model_card_for_labels(&base, &before_labels, &now);
            assert_eq!(
                (next.id2label.len(), next.num_labels, changed),
                (0, 0, vec!["id2label", "num_labels"]),
                "model_card_for_labels labels={now_raw:?}"
            );
            let (via_worker, changed) =
                card_for_worker_labels(worker.as_ref(), 0, &base, &before_labels, &now);
            assert_eq!(
                (via_worker.id2label.len(), via_worker.num_labels, changed),
                (0, 0, vec!["id2label", "num_labels"]),
                "card_for_worker_labels labels={now_raw:?}"
            );
            let recovered = labels_of(&[("id2label_json", "not json"), ("num_labels", "4")]);
            let (after, changed) = model_card_for_labels(&next, &now, &recovered);
            assert_eq!(
                (after.id2label, after.num_labels, changed),
                (synthetic_labels(4), 4, vec!["id2label", "num_labels"]),
                "recover from {now_raw:?}"
            );
        }
    }
    assert!(!logs_contain("label=num_labels"));
}

#[test]
fn operator_id2label_is_not_overwritten_by_synthetic_num_labels_on_registration() {
    let own_map = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.models =
        WorkerModels::Single(Box::new(ModelCard::new("m").with_id2label(own_map.clone())));

    for labels in [
        &[("id2label_json", "{}"), ("num_labels", "2")][..],
        &[("id2label_json", "{}"), ("num_labels", "3")][..],
        &[("id2label_json", ""), ("num_labels", "2")][..],
        &[("num_labels", "2")][..],
        &[("id2label_json", "not json"), ("num_labels", "3")][..],
    ] {
        let card = build_model_card("m", &spec, &labels_of(labels), &HashMap::new());
        assert_eq!(
            (card.id2label, card.num_labels),
            (own_map.clone(), 2),
            "registration labels={labels:?}"
        );
    }

    let card = build_model_card(
        "m",
        &spec,
        &labels_of(&[
            ("id2label_json", r#"{"0":"a","1":"b","2":"c"}"#),
            ("num_labels", "4"),
        ]),
        &HashMap::new(),
    );
    assert_eq!((card.id2label, card.num_labels), (own_map, 2));
}

#[tokio::test]
async fn operator_id2label_and_count_survive_synthetic_num_labels_refresh() {
    let own_map = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    let own = || ModelCard::new("m").with_id2label(own_map.clone());

    for (before_raw, now_raw) in [
        (
            &[("id2label_json", "{}"), ("num_labels", "2")][..],
            &[("id2label_json", "{}"), ("num_labels", "3")][..],
        ),
        (
            &[("id2label_json", ""), ("num_labels", "2")][..],
            &[("id2label_json", ""), ("num_labels", "3")][..],
        ),
        (&[("num_labels", "2")][..], &[("num_labels", "3")][..]),
    ] {
        let (next, changed) =
            model_card_for_labels(&own(), &labels_of(before_raw), &labels_of(now_raw));
        assert_eq!(
            (next.id2label, next.num_labels, changed),
            (own_map.clone(), 2, Vec::<&str>::new()),
            "model_card_for_labels {before_raw:?} -> {now_raw:?}"
        );
    }

    let host = ordinary_host();
    let (next, changed) = updated_registered(
        own(),
        &[("id2label_json", "{}"), ("num_labels", "2")],
        &[("id2label_json", "{}"), ("num_labels", "3")],
        &host,
    )
    .await;
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (own_map.clone(), 2, Vec::new())
    );

    let literal_synthetic = synthetic_labels(2);
    let (next, changed) = updated_registered(
        ModelCard::new("m").with_id2label(literal_synthetic.clone()),
        &[("num_labels", "2")],
        &[("num_labels", "3")],
        &host,
    )
    .await;
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (literal_synthetic, 2, Vec::new())
    );

    let (next, changed) = updated_registered(
        own(),
        &[
            ("id2label_json", r#"{"0":"negative","1":"positive"}"#),
            ("num_labels", "2"),
        ],
        &[("id2label_json", "{}"), ("num_labels", "3")],
        &host,
    )
    .await;
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (own_map, 2, Vec::new())
    );
}

#[tokio::test]
async fn count_only_operator_card_acquires_class_names_on_refresh() {
    let own = || ModelCard::new("m").with_num_labels(2);
    let two_map = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    let three_map = HashMap::from([
        (0, "a".to_string()),
        (1, "b".to_string()),
        (2, "c".to_string()),
    ]);
    let named_two = labels_of(&[("id2label_json", r#"{"0":"negative","1":"positive"}"#)]);
    let named_three = labels_of(&[("id2label_json", r#"{"0":"a","1":"b","2":"c"}"#)]);
    let empty_json = labels_of(&[("id2label_json", "{}")]);
    let invalid_with_count = labels_of(&[("id2label_json", "{}"), ("num_labels", "5")]);

    let (next, changed) = model_card_for_labels(&own(), &HashMap::new(), &named_two);
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (two_map.clone(), 2, vec!["id2label"])
    );

    let (next, changed) = model_card_for_labels(&own(), &HashMap::new(), &named_three);
    assert_eq!(
        (next.id2label, next.num_labels, changed),
        (three_map, 3, vec!["id2label", "num_labels"])
    );

    let (kept, changed) = model_card_for_labels(&own(), &HashMap::new(), &empty_json);
    assert_eq!(
        (kept.id2label, kept.num_labels, changed),
        (HashMap::new(), 2, Vec::new())
    );

    let host = ordinary_host();
    let worker = registered_local(Some(own()), &[], &host).await;
    let initial = worker.models().remove(0);
    assert_eq!(
        (initial.id2label.clone(), initial.num_labels),
        (HashMap::new(), 2)
    );

    let (named, changed) =
        card_for_worker_labels(worker.as_ref(), 0, &initial, &HashMap::new(), &named_two);
    assert_eq!(
        (named.id2label.clone(), named.num_labels, changed),
        (two_map, 2, vec!["id2label"])
    );

    let (fallback, changed) =
        card_for_worker_labels(worker.as_ref(), 0, &named, &named_two, &invalid_with_count);
    assert_eq!(
        (fallback.id2label.clone(), fallback.num_labels, changed),
        (HashMap::new(), 2, vec!["id2label"])
    );

    let (rejected, changed) = card_for_worker_labels(
        worker.as_ref(),
        0,
        &fallback,
        &invalid_with_count,
        &named_three,
    );
    assert_eq!(
        (rejected.id2label, rejected.num_labels, changed),
        (HashMap::new(), 2, Vec::new())
    );
}

#[tokio::test]
async fn deserialized_operator_id2label_derives_missing_num_labels() {
    let own: ModelCard =
        serde_json::from_str(r#"{"id":"m","id2label":{"0":"negative","1":"positive"}}"#).unwrap();
    let own_map = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    assert_eq!(own.num_labels, 0);
    assert!(!own.is_classifier());

    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.models = WorkerModels::Single(Box::new(own.clone()));
    for labels in [
        &[("num_labels", "2")][..],
        &[("id2label_json", "{}"), ("num_labels", "3")][..],
        &[("id2label_json", "not json"), ("num_labels", "4")][..],
        &[][..],
    ] {
        let card = build_model_card("m", &spec, &labels_of(labels), &HashMap::new());
        assert_eq!(
            (card.id2label.clone(), card.num_labels, card.is_classifier()),
            (own_map.clone(), 2, true),
            "registration labels={labels:?}"
        );
    }

    let host = ordinary_host();
    let worker = registered_local(Some(own), &[("num_labels", "2")], &host).await;
    let initial = worker.models().remove(0);
    assert_eq!(
        (
            initial.is_classifier(),
            initial.id2label.clone(),
            initial.num_labels
        ),
        (true, own_map.clone(), 2)
    );
    let (kept, changed) = card_for_worker_labels(
        worker.as_ref(),
        0,
        &initial,
        &labels_of(&[("num_labels", "2")]),
        &labels_of(&[("id2label_json", "not json"), ("num_labels", "3")]),
    );
    assert_eq!(
        (
            kept.is_classifier(),
            kept.id2label,
            kept.num_labels,
            changed
        ),
        (true, own_map, 2, Vec::new())
    );
}
