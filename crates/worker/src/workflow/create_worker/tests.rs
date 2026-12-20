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
    card_for_worker_labels(worker.as_ref(), &card, &labels_of(before), &labels_of(now))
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
    let (next, changed) = card_for_worker_labels(wildcard.as_ref(), &card, &before, &now);
    assert_eq!(next.context_length, Some(8192));
    assert_eq!(changed, vec!["context_length", "tool_parser"]);

    let pinned_parser = registered_local(
        Some(ModelCard::new("m").with_tool_parser("json")),
        &raw,
        &host,
    )
    .await;
    let card = pinned_parser.models().remove(0);
    let (next, changed) = card_for_worker_labels(pinned_parser.as_ref(), &card, &before, &now);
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
    let (next, changed) = card_for_worker_labels(carried.as_ref(), &card, &before, &now);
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
    let (next, changed) = card_for_worker_labels(replacement.as_ref(), &card, &before, &now);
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
    let (next, changed) = card_for_worker_labels(installed.as_ref(), &card, &before, &now);
    assert_eq!((next.context_length, changed), (Some(4096), Vec::new()));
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

#[tokio::test]
async fn create_local_worker_preserves_and_enriches_secondary_model_cards() {
    let settings = RegistrationSettings {
        model_aliases: alias_map(&[
            ("prim-alias", "primary-model"),
            ("sec-alias", "secondary-model"),
            ("sec-own", "secondary-model"),
            ("secondary-model", "secondary-model"),
            ("other-alias", "other-model"),
        ]),
        ..registration_settings()
    };
    let host = ProbingHost::with_settings(settings, ScriptedConnector::default());

    let primary = ModelCard::new("primary-model")
        .with_context_length(16384)
        .with_tool_parser("hermes");
    let secondary = ModelCard::new("secondary-model")
        .with_display_name("Secondary Model")
        .with_alias("sec-own")
        .with_model_type(ModelType::EMBEDDINGS)
        .with_tokenizer_path("/tok/secondary")
        .with_chat_template("sec-template")
        .with_reasoning_parser("qwen")
        .with_provider(ProviderType::OpenAI);

    let mut spec = WorkerSpec::new("http://worker-multi:8000");
    spec.models = WorkerModels::Multi(vec![primary, secondary]);

    let mut data = local_data(spec, ConnectionMode::Http, Arc::clone(&host));
    data.discovered_labels = labels_of(&[
        ("served_model_name", "engine-ignored"),
        ("model_type", "llama"),
        ("architectures", r#"["LlamaForCausalLM"]"#),
        ("max_model_len", "32768"),
        ("tokenizer_path", "/tok/shared"),
        ("tool_parser", "json"),
        ("reasoning_parser", "deepseek"),
        ("supports_vision", "true"),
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

    for worker in workers {
        assert!(matches!(
            worker.metadata().spec.models,
            WorkerModels::Multi(_)
        ));
        assert_eq!(worker.model_id(), "primary-model");

        let models = worker.models();
        assert_eq!(models.len(), 2);

        let first = &models[0];
        assert_eq!(first.id, "primary-model");
        assert_eq!(first.aliases, ["prim-alias"]);
        assert_eq!(first.context_length, Some(16384));
        assert_eq!(first.tokenizer_path.as_deref(), Some("/tok/shared"));
        assert_eq!(first.tool_parser.as_deref(), Some("hermes"));
        assert_eq!(first.reasoning_parser.as_deref(), Some("deepseek"));
        assert_eq!(first.hf_model_type.as_deref(), Some("llama"));
        assert_eq!(first.architectures, ["LlamaForCausalLM"]);
        assert_eq!(first.model_type, ModelType::LLM | ModelType::VISION);

        let second = &models[1];
        assert_eq!(second.id, "secondary-model");
        assert_eq!(second.display_name.as_deref(), Some("Secondary Model"));
        assert_eq!(second.aliases, ["sec-own", "sec-alias"]);
        assert_eq!(second.provider, Some(ProviderType::OpenAI));
        assert_eq!(second.chat_template.as_deref(), Some("sec-template"));
        assert_eq!(second.context_length, Some(32768));
        assert_eq!(second.tokenizer_path.as_deref(), Some("/tok/secondary"));
        assert_eq!(second.tool_parser.as_deref(), Some("json"));
        assert_eq!(second.reasoning_parser.as_deref(), Some("qwen"));
        assert_eq!(second.hf_model_type.as_deref(), Some("llama"));
        assert_eq!(second.architectures, ["LlamaForCausalLM"]);
        assert_eq!(second.model_type, ModelType::EMBEDDINGS | ModelType::VISION);

        assert!(worker.supports_model("primary-model"));
        assert!(worker.supports_model("prim-alias"));
        assert!(worker.supports_model("secondary-model"));
        assert!(worker.supports_model("sec-own"));
        assert!(worker.supports_model("sec-alias"));
        assert_eq!(worker.context_length("primary-model"), Some(16384));
        assert_eq!(worker.context_length("secondary-model"), Some(32768));
        assert_eq!(
            worker.known_card_provider("secondary-model"),
            Some(Some(ProviderType::OpenAI))
        );
    }

    let registry = WorkerRegistry::new();
    registry.register(Arc::clone(&workers[0])).unwrap();
    assert_eq!(registry.get_by_model("primary-model").len(), 1);
    assert_eq!(registry.get_by_model("secondary-model").len(), 1);
    assert_eq!(registry.get_by_model("sec-own").len(), 1);
    assert_eq!(registry.get_by_model("sec-alias").len(), 1);
    assert_eq!(
        registry.resolve_model_alias("sec-alias").as_deref(),
        Some("secondary-model")
    );
}

#[tokio::test]
async fn create_local_worker_deduplicates_cards_and_keeps_alias_overlapping_secondary() {
    async fn run(models: WorkerModels) -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new("http://worker-dedup:8000");
        spec.models = models;
        let mut ctx = WorkflowContext::new(
            WorkflowInstanceId::new(),
            local_data(spec, ConnectionMode::Http, ordinary_host()),
        );
        assert_eq!(
            CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        ctx.data.actual_workers.unwrap().remove(0)
    }

    let worker = run(WorkerModels::Multi(vec![
        ModelCard::new("a").with_context_length(1024),
        ModelCard::new("b").with_context_length(2048),
        ModelCard::new("a").with_context_length(9999),
        ModelCard::new("c"),
        ModelCard::new("b").with_context_length(8888),
    ]))
    .await;
    assert!(matches!(
        worker.metadata().spec.models,
        WorkerModels::Multi(_)
    ));
    let models = worker.models();
    assert_eq!(
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    assert_eq!(models[0].context_length, Some(1024));
    assert_eq!(models[1].context_length, Some(2048));

    let collapsed = run(WorkerModels::Multi(vec![
        ModelCard::new("a").with_context_length(1024),
        ModelCard::new("a").with_context_length(2048),
    ]))
    .await;
    assert!(matches!(
        collapsed.metadata().spec.models,
        WorkerModels::Single(_)
    ));
    assert_eq!(collapsed.models().len(), 1);
    assert_eq!(collapsed.models()[0].context_length, Some(1024));

    let alias_overlap = run(WorkerModels::Multi(vec![
        ModelCard::new("a").with_alias("b"),
        ModelCard::new("b").with_context_length(4096),
    ]))
    .await;
    let models = alias_overlap.models();
    assert_eq!(
        models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(models[0].aliases, ["b"]);
    assert_eq!(models[1].context_length, Some(4096));
    assert_eq!(alias_overlap.context_length("b"), Some(4096));
    assert_eq!(
        alias_overlap
            .metadata()
            .find_model("b")
            .map(|c| c.id.as_str()),
        Some("b")
    );
    assert_eq!(
        alias_overlap
            .metadata()
            .find_model("a")
            .map(|c| c.id.as_str()),
        Some("a")
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn create_local_worker_keeps_single_card_for_grpc_and_zmq() {
    for (mode, url, model_path, models, expected_id, expected_ctx) in [
        (
            ConnectionMode::Grpc,
            "grpc://worker-grpc:50051",
            None,
            vec![
                ModelCard::new("primary").with_context_length(1024),
                ModelCard::new("secondary").with_context_length(4096),
            ],
            "primary",
            Some(1024),
        ),
        (
            ConnectionMode::Zmq,
            "ipc:///tmp/worker-zmq.ipc",
            Some("/models/local"),
            vec![
                ModelCard::new(UNKNOWN_MODEL_ID),
                ModelCard::new("secondary").with_context_length(4096),
            ],
            "/models/local",
            None,
        ),
        (
            ConnectionMode::Zmq,
            "ipc:///tmp/worker-zmq-match.ipc",
            Some("/models/local"),
            vec![
                ModelCard::new(UNKNOWN_MODEL_ID),
                ModelCard::new("/models/local").with_context_length(4096),
            ],
            "/models/local",
            Some(4096),
        ),
    ] {
        let settings = RegistrationSettings {
            model_path: model_path.map(str::to_string),
            ..registration_settings()
        };
        let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
        let mut spec = WorkerSpec::new(url);
        spec.models = WorkerModels::Multi(models);
        let mut ctx = WorkflowContext::new(
            WorkflowInstanceId::new(),
            local_data(spec, mode, Arc::clone(&host)),
        );
        assert_eq!(
            CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        let worker = ctx.data.actual_workers.unwrap().remove(0);
        assert!(
            matches!(worker.metadata().spec.models, WorkerModels::Single(_)),
            "{mode:?} must stay Single until multi-model tokenizer autoload covers secondaries"
        );
        let built = worker.models();
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].id, expected_id);
        assert_eq!(built[0].context_length, expected_ctx);
    }
    assert!(logs_contain("Dropping secondary model cards"));
    assert!(logs_contain("secondary"));
}

#[tokio::test]
async fn create_local_worker_refresh_preserves_explicit_non_llm_secondary_model_type() {
    let mut spec = WorkerSpec::new("http://worker-embed-sec:8000");
    spec.models = WorkerModels::Multi(vec![
        ModelCard::new("primary"),
        ModelCard::new("embed").with_model_type(ModelType::EMBEDDINGS),
    ]);
    let initial = labels_of(&[("is_embedding", "true")]);
    let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
    data.discovered_labels = initial.clone();
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = ctx.data.actual_workers.unwrap().remove(0);
    let embed = worker.models().remove(1);
    assert_eq!(embed.id, "embed");
    assert_eq!(embed.model_type, ModelType::EMBEDDINGS);

    let refreshed = labels_of(&[("is_embedding", "false")]);
    let (next, changed) = card_for_worker_labels(worker.as_ref(), &embed, &initial, &refreshed);
    assert_eq!(next.model_type, ModelType::EMBEDDINGS);
    assert!(changed.is_empty());

    let with_vision = labels_of(&[("is_embedding", "false"), ("supports_vision", "true")]);
    let (next, changed) = card_for_worker_labels(worker.as_ref(), &embed, &initial, &with_vision);
    assert_eq!(next.model_type, ModelType::EMBEDDINGS | ModelType::VISION);
    assert_eq!(changed, ["model_type"]);
}

#[tokio::test]
async fn create_local_worker_applies_and_refreshes_per_model_max_model_len_independently() {
    let mut spec = WorkerSpec::new("http://worker-per-model-len:8000");
    spec.models = WorkerModels::Multi(vec![
        ModelCard::new("m1"),
        ModelCard::new("m2"),
        ModelCard::new("m3"),
    ]);
    let initial = labels_of(&[
        ("max_model_len", "4096"),
        (MODEL_MAX_MODEL_LENS_LABEL, r#"{"m1":4096,"m2":4096}"#),
    ]);
    let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
    data.discovered_labels = initial.clone();
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = ctx.data.actual_workers.unwrap().remove(0);
    assert_eq!(worker.context_length("m1"), Some(4096));
    assert_eq!(worker.context_length("m2"), Some(4096));
    assert_eq!(worker.models()[2].context_length, Some(4096));

    let fresh = labels_of(&[
        ("max_model_len", "8192"),
        (MODEL_MAX_MODEL_LENS_LABEL, r#"{"m1":8192,"m2":4096}"#),
    ]);
    let cards = worker.models();
    let (m1, m1_changed) = card_for_worker_labels(worker.as_ref(), &cards[0], &initial, &fresh);
    let (m2, m2_changed) = card_for_worker_labels(worker.as_ref(), &cards[1], &initial, &fresh);
    let (m3, m3_changed) = card_for_worker_labels(worker.as_ref(), &cards[2], &initial, &fresh);
    assert_eq!(m1.context_length, Some(8192));
    assert_eq!(m1_changed, ["context_length"]);
    assert_eq!(m2.context_length, Some(4096));
    assert!(m2_changed.is_empty());
    assert_eq!(m3.context_length, None);
    assert_eq!(m3_changed, ["context_length"]);
}

#[tokio::test]
async fn create_local_worker_omits_model_limits_label_from_spec_labels_for_large_catalog() {
    let entries: Vec<(String, u64)> = (0..100)
        .map(|i| (format!("model-{i:034}"), 4096 + (i as u64 % 2) * 4096))
        .collect();
    let map: std::collections::BTreeMap<&str, u64> = entries
        .iter()
        .map(|(id, len)| (id.as_str(), *len))
        .collect();
    let huge_json = serde_json::to_string(&map).unwrap();
    assert!(huge_json.len() > 4096);

    let mut spec = WorkerSpec::new("http://worker-large-cat:8000");
    spec.models = WorkerModels::Multi(vec![
        ModelCard::new(&entries[0].0),
        ModelCard::new(&entries[1].0),
    ]);
    let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
    data.discovered_labels = HashMap::from([
        ("max_model_len".to_string(), "4096".to_string()),
        (MODEL_MAX_MODEL_LENS_LABEL.to_string(), huge_json.clone()),
    ]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = ctx.data.actual_workers.unwrap().remove(0);
    assert!(
        !worker
            .metadata()
            .spec
            .labels
            .contains_key(MODEL_MAX_MODEL_LENS_LABEL),
        "spec.labels must not carry the discovery model-limits map"
    );
    assert!(worker
        .metadata()
        .spec
        .labels
        .values()
        .all(|v| v.len() <= 4096));
    assert_eq!(worker.context_length(&entries[0].0), Some(4096));
    assert_eq!(worker.context_length(&entries[1].0), Some(8192));
    let kept = worker
        .metadata()
        .discovered_labels
        .get(MODEL_MAX_MODEL_LENS_LABEL)
        .unwrap();
    assert!(kept.len() < 256, "kept only installed cards: {kept}");
}

#[tokio::test]
async fn create_local_worker_rejects_reserved_model_limits_label_from_operator() {
    let mut spec = WorkerSpec::new("http://worker-reserved:8000");
    spec.models = WorkerModels::Multi(vec![ModelCard::new("a"), ModelCard::new("b")]);
    spec.labels = labels_of(&[(MODEL_MAX_MODEL_LENS_LABEL, r#"{"a":8192,"b":"4096"}"#)]);
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        local_data(spec, ConnectionMode::Http, ordinary_host()),
    );
    let err = CreateLocalWorkerStep
        .execute(&mut ctx)
        .await
        .expect_err("operator-provided discovery limits label must fail");
    assert!(
        err.to_string().contains(MODEL_MAX_MODEL_LENS_LABEL),
        "{err}"
    );
}

#[tokio::test]
async fn create_local_worker_deduplicated_single_card_agrees_with_refresh_fallback() {
    let mut spec = WorkerSpec::new("http://worker-dedup-fallback:8000");
    spec.models = WorkerModels::Multi(vec![ModelCard::new("a"), ModelCard::new("a")]);
    let initial = labels_of(&[
        ("max_model_len", "4096"),
        (MODEL_MAX_MODEL_LENS_LABEL, r#"{"b":4096,"c":2048}"#),
    ]);
    let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
    data.discovered_labels = initial.clone();
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = ctx.data.actual_workers.unwrap().remove(0);
    assert!(matches!(
        worker.metadata().spec.models,
        WorkerModels::Single(_)
    ));
    assert_eq!(worker.context_length("a"), Some(4096));

    let fresh = labels_of(&[
        ("max_model_len", "4096"),
        (
            MODEL_MAX_MODEL_LENS_LABEL,
            r#"{"a":8192,"b":4096,"c":2048}"#,
        ),
    ]);
    let card = worker.models().remove(0);
    let (next, changed) = card_for_worker_labels(worker.as_ref(), &card, &initial, &fresh);
    assert_eq!(next.context_length, Some(8192));
    assert_eq!(changed, ["context_length"]);
}

#[tokio::test]
async fn create_local_worker_refresh_preserves_operator_id2label_on_num_labels_update() {
    let id2label = HashMap::from([(0, "negative".to_string()), (1, "positive".to_string())]);
    let mut spec = WorkerSpec::new("http://worker-cls:8000");
    spec.models = WorkerModels::Multi(vec![
        ModelCard::new("primary"),
        ModelCard::new("cls").with_id2label(id2label.clone()),
    ]);
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        local_data(spec, ConnectionMode::Http, ordinary_host()),
    );
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = ctx.data.actual_workers.unwrap().remove(0);
    let cls = worker.models().remove(1);
    assert_eq!(cls.id2label, id2label);

    let now = labels_of(&[("num_labels", "2")]);
    let (next, changed) = card_for_worker_labels(worker.as_ref(), &cls, &HashMap::new(), &now);
    assert_eq!(next.id2label, id2label);
    assert_eq!(next.num_labels, 2);
    assert!(changed.is_empty());

    let deser: ModelCard =
        serde_json::from_str(r#"{"id":"cls","id2label":{"0":"negative","1":"positive"}}"#).unwrap();
    assert_eq!(deser.num_labels, 0);
    assert!(!deser.is_classifier());
    let mut spec_deser = WorkerSpec::new("http://worker-cls-deser:8000");
    spec_deser.models = WorkerModels::Multi(vec![ModelCard::new("primary"), deser]);
    let mut ctx_deser = WorkflowContext::new(
        WorkflowInstanceId::new(),
        local_data(spec_deser, ConnectionMode::Http, ordinary_host()),
    );
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx_deser).await.unwrap(),
        StepResult::Success
    );
    let worker_deser = ctx_deser.data.actual_workers.unwrap().remove(0);
    let cls_deser = worker_deser.models().remove(1);
    let (next_deser, changed_deser) =
        card_for_worker_labels(worker_deser.as_ref(), &cls_deser, &HashMap::new(), &now);
    assert_eq!(next_deser.id2label, id2label);
    assert_eq!(next_deser.num_labels, 2);
    assert!(next_deser.is_classifier());
    assert_eq!(changed_deser, ["num_labels"]);
}

#[tokio::test]
async fn create_local_worker_incomplete_catalog_is_order_independent_and_keeps_sentinel() {
    for (name, discovered) in [
        (
            "a_first",
            labels_of(&[
                ("max_model_len", "8192"),
                (MODEL_MAX_MODEL_LENS_LABEL, r#"{"":0,"a":8192}"#),
            ]),
        ),
        (
            "b_first",
            labels_of(&[(MODEL_MAX_MODEL_LENS_LABEL, r#"{"":0,"a":8192}"#)]),
        ),
    ] {
        let mut spec = WorkerSpec::new(format!("http://worker-incomplete-{name}:8000"));
        spec.models = WorkerModels::Multi(vec![ModelCard::new("a"), ModelCard::new("b")]);
        let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
        data.discovered_labels = discovered.clone();
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        let worker = ctx.data.actual_workers.unwrap().remove(0);
        let models = worker.models();
        assert_eq!(models[0].context_length, Some(8192), "{name}");
        assert_eq!(models[1].context_length, None, "{name}");

        let kept = worker
            .metadata()
            .discovered_labels
            .get(MODEL_MAX_MODEL_LENS_LABEL)
            .expect("sentinel preserved");
        assert!(kept.contains(r#""":0"#), "{name}: {kept}");
        let mut before = worker.metadata().spec.labels.clone();
        before.insert(MODEL_MAX_MODEL_LENS_LABEL.to_string(), kept.clone());
        let mut gained = worker.metadata().spec.labels.clone();
        gained.insert(
            MODEL_MAX_MODEL_LENS_LABEL.to_string(),
            r#"{"a":8192,"b":4096}"#.to_string(),
        );
        let (a_gained, a_gained_changed) =
            card_for_worker_labels(worker.as_ref(), &models[0], &before, &gained);
        let (b_gained, b_gained_changed) =
            card_for_worker_labels(worker.as_ref(), &models[1], &before, &gained);
        assert_eq!(a_gained.context_length, Some(8192), "{name}");
        assert!(a_gained_changed.is_empty(), "{name}");
        assert_eq!(b_gained.context_length, Some(4096), "{name}");
        assert_eq!(b_gained_changed, ["context_length"], "{name}");

        let (a_lost, a_lost_changed) =
            card_for_worker_labels(worker.as_ref(), &a_gained, &gained, &before);
        let (b_lost, b_lost_changed) =
            card_for_worker_labels(worker.as_ref(), &b_gained, &gained, &before);
        assert_eq!(a_lost.context_length, Some(8192), "{name}");
        assert!(a_lost_changed.is_empty(), "{name}");
        assert_eq!(b_lost.context_length, None, "{name}");
        assert_eq!(b_lost_changed, ["context_length"], "{name}");
    }
}

#[tokio::test]
async fn create_local_worker_handles_single_and_empty_spec_models() {
    async fn run(models: WorkerModels, discovered: &[(&str, &str)]) -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new("http://worker-single:8000");
        spec.models = models;
        let mut data = local_data(spec, ConnectionMode::Http, ordinary_host());
        data.discovered_labels = labels_of(discovered);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        ctx.data.actual_workers.unwrap().remove(0)
    }

    let wildcard = run(
        WorkerModels::Wildcard,
        &[
            ("served_model_name", "discovered-m"),
            ("max_model_len", "4096"),
        ],
    )
    .await;
    assert!(matches!(
        wildcard.metadata().spec.models,
        WorkerModels::Single(_)
    ));
    let models = wildcard.models();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "discovered-m");
    assert_eq!(models[0].context_length, Some(4096));

    let single = run(
        WorkerModels::Single(Box::new(ModelCard::new("only-m").with_alias("o"))),
        &[("max_model_len", "8192")],
    )
    .await;
    assert!(matches!(
        single.metadata().spec.models,
        WorkerModels::Single(_)
    ));
    let models = single.models();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "only-m");
    assert_eq!(models[0].aliases, ["o"]);
    assert_eq!(models[0].context_length, Some(8192));

    let empty_multi = run(
        WorkerModels::Multi(vec![]),
        &[("served_model_name", "from-empty")],
    )
    .await;
    assert!(matches!(
        empty_multi.metadata().spec.models,
        WorkerModels::Single(_)
    ));
    let models = empty_multi.models();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "from-empty");
}
