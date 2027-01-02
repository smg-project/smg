use std::{collections::HashMap, sync::Arc, time::Duration};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response},
    protocol::handshake::EngineCoreReadyResponse,
    EngineId,
};
use openai_protocol::worker::{RuntimeType, WorkerStatus, WorkerUpdateRequest};
use smg_worker::{
    identity::basic::Worker,
    jobs::WorkerJobAsker,
    labels::{
        CACHE_PARTITION_FIELDS_LABEL, PEER_PREFIX_ENDPOINTS_LABEL, PEER_PREFIX_IDENTITY_LABEL,
    },
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::create_test_app_context,
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        zmq_client::{EosTokenIds, ZmqEngineClient},
    },
};

fn context(worker: Arc<dyn Worker>, refresh: bool) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let data = WorkerUpdateWorkflowData {
        asker: if refresh {
            WorkerJobAsker::Health
        } else {
            WorkerJobAsker::Api
        },
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: worker.url().to_string(),
        app_context: Some(create_test_app_context()),
        workers_to_update: Some(vec![worker]),
        updated_workers: None,
        refresh_discovered_labels: refresh,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn a_zmq_worker_without_its_link_is_skipped() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/engine.sock")
            .connection_mode(ConnectionMode::Zmq)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
    assert!(ctx.data.fresh_engine_labels.is_none());
}

/// The labels a refresh reads for a worker whose engine said `ready` at its handshake.
async fn read_from_the_link(
    runtime: RuntimeType,
    ready: EngineCoreReadyResponse,
    discovered: [(&str, &str); 2],
) -> HashMap<String, String> {
    let dir = tempfile::tempdir().unwrap();
    let ep = |socket: &str| format!("ipc://{}", dir.path().join(socket).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            EosTokenIds::default(),
            runtime,
            Duration::from_secs(10)
        ),
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
    );
    let _engine = engine.expect("mock engine");
    let labels = discovered.map(|(key, value)| (key.to_string(), value.to_string()));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ep("worker.ipc"))
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(runtime)
            .engine_connection(BackendClient::Zmq(client.expect("adapter connect")))
            .discovered_labels(HashMap::from(labels))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    ctx.data.fresh_engine_labels.expect("the link's labels")
}

#[tokio::test]
async fn a_zmq_worker_reads_its_handshake_window() {
    let ready = EngineCoreReadyResponse {
        max_model_len: 4096,
        ..default_ready_response()
    };
    let discovered = [
        ("constrained_decoding_start", "first_token"),
        (CACHE_PARTITION_FIELDS_LABEL, "cache_salt"),
    ];
    let fresh = read_from_the_link(RuntimeType::Vllm, ready, discovered).await;
    assert_eq!(
        fresh.get("max_context_length").map(String::as_str),
        Some("4096"),
        "the handshake's window"
    );
    assert_eq!(
        fresh.get("constrained_decoding_start").map(String::as_str),
        Some("first_token"),
        "what registration read stays"
    );
    assert_eq!(
        fresh.get(CACHE_PARTITION_FIELDS_LABEL).map(String::as_str),
        Some("cache_salt"),
        "the fields that registration wrote stay"
    );
    assert_eq!(fresh.get("dp_size").map(String::as_str), Some("1"));
    assert_eq!(fresh.get("page_size").map(String::as_str), Some("16"));
    assert_eq!(fresh.get("max_num_seqs").map(String::as_str), Some("256"));
    assert_eq!(
        fresh.get("model_dtype").map(String::as_str),
        Some("float32")
    );
    assert_eq!(
        fresh.get("multimodal_encoder_dtype").map(String::as_str),
        Some("float32")
    );
    assert_eq!(
        fresh.len(),
        8,
        "only the normalized handshake report and kept registration keys: {fresh:?}"
    );
}

#[tokio::test]
async fn a_tokenspeed_worker_reads_its_peer_endpoint_from_the_handshake() {
    let stated = [
        (PEER_PREFIX_ENDPOINTS_LABEL, r#"["10.0.0.5:7100"]"#),
        (PEER_PREFIX_IDENTITY_LABEL, "0a1b"),
    ];
    let before = [
        (PEER_PREFIX_ENDPOINTS_LABEL, r#"["10.0.0.4:7100"]"#),
        (PEER_PREFIX_IDENTITY_LABEL, "ffff"),
    ];
    let ready = EngineCoreReadyResponse {
        peer_prefix_endpoint: Some("10.0.0.5:7100".to_string()),
        peer_prefix_identity: Some("0a1b".to_string()),
        ..default_ready_response()
    };
    let fresh = read_from_the_link(RuntimeType::TokenSpeed, ready, before).await;
    for (key, value) in stated {
        assert_eq!(fresh.get(key).map(String::as_str), Some(value));
    }
    let silent =
        read_from_the_link(RuntimeType::TokenSpeed, default_ready_response(), before).await;
    for (key, _) in stated {
        assert_eq!(silent.get(key), None, "an engine that shares no prefix");
    }
}

#[tokio::test]
async fn without_a_refresh_request_the_step_is_skipped() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, false);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
    assert!(ctx.data.fresh_engine_labels.is_none());
}

#[tokio::test]
async fn a_failed_read_leaves_the_worker_unchanged() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .connection_mode(ConnectionMode::Grpc)
            .label("max_num_seqs", "256")
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(Arc::clone(&worker), true);
    let err = RediscoverLabelsStep
        .execute(&mut ctx)
        .await
        .expect_err("nothing listens on the port");
    assert!(RediscoverLabelsStep.is_retryable(&err));
    assert!(ctx.data.fresh_engine_labels.is_none());
    assert_eq!(
        worker
            .metadata()
            .spec
            .labels
            .get("max_num_seqs")
            .map(String::as_str),
        Some("256")
    );
}

#[tokio::test]
async fn a_direct_zmq_vllm_label_refresh_propagates_bf16_media_per_rank_window_and_keeps_operator_overrides(
) {
    use engine_zmq_client::codec::dtype::ModelDtype;
    use openai_protocol::{
        model_card::ModelCard,
        worker::{WorkerType, WorkerUpdateRequest},
    };
    use smg_worker::test_support::no_health_check;

    use crate::{
        middleware::{concurrency::AutoAdmissionBound, TokenBucket},
        routers::grpc::backend_client::BackendClient,
        workflow::steps::local::{FindWorkerToUpdateStep, UpdateWorkerPropertiesStep},
    };

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let ready = |rank: u32, max_num_seqs: u64| EngineCoreReadyResponse {
        data_parallel_size: 2,
        data_parallel_rank: rank,
        max_num_seqs,
        block_size: 32,
        dtype: ModelDtype::BFloat16,
        max_model_len: 8192,
        ..default_ready_response()
    };
    let (client, r0, r1) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            2,
            "test-model".to_string(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&hs, EngineId::from_engine_index(0), ready(0, 64)),
        connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(1, 128)),
    );
    let client = client.expect("vllm connect");
    let (_r0, _r1) = (r0.expect("r0"), r1.expect("r1"));

    let refresh_ctx = |app: &Arc<crate::app_context::AppContext>, url: &str| {
        WorkflowContext::new(
            WorkflowInstanceId::new(),
            WorkerUpdateWorkflowData {
                asker: WorkerJobAsker::Health,
                config: WorkerUpdateRequest {
                    priority: None,
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: None,
                },
                worker_url: url.to_string(),
                app_context: Some(Arc::clone(app)),
                workers_to_update: None,
                updated_workers: None,
                refresh_discovered_labels: true,
                fresh_engine_labels: None,
                expanded_zmq_source: None,
                snapshot: None,
            },
        )
    };

    let app = create_test_app_context();
    let grouped: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/vllm-bf16-grouped.sock")
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("test-model"))
            .health_config(no_health_check())
            .engine_connection(BackendClient::Zmq(client.clone()))
            .status(WorkerStatus::Ready)
            .build(),
    );
    app.worker_registry.register(Arc::clone(&grouped)).unwrap();
    let bucket = Arc::new(TokenBucket::new(4096, 0));
    let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
    bound.watch_workers(Arc::clone(&app.worker_registry));

    let mut ctx = refresh_ctx(&app, grouped.url());
    assert_eq!(
        FindWorkerToUpdateStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        UpdateWorkerPropertiesStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let updated = app.worker_registry.get_by_url(grouped.url()).unwrap();
    let labels = &updated.metadata().spec.labels;
    assert_eq!(labels.get("max_num_seqs").map(String::as_str), Some("192"));
    assert_eq!(labels.get("dp_size").map(String::as_str), Some("2"));
    assert_eq!(labels.get("page_size").map(String::as_str), Some("32"));
    assert_eq!(
        labels.get("model_dtype").map(String::as_str),
        Some("bfloat16")
    );
    assert_eq!(
        labels.get("multimodal_encoder_dtype").map(String::as_str),
        Some("bfloat16")
    );
    assert!(!labels.contains_key("block_size"));
    assert!(!labels.contains_key("data_parallel_size"));
    assert!(!labels.contains_key("server_type"));
    tokio::time::timeout(Duration::from_secs(5), async {
        while (bucket.available_tokens() - 172.0).abs() > f64::EPSILON {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("auto-bound tightened from READY labels before any load report");

    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/vllm-bf16-rank.sock")
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .dp_config(0, 2)
            .health_config(no_health_check())
            .engine_connection(BackendClient::Zmq(client.clone()))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/vllm-bf16-rank.sock")
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .dp_config(1, 2)
            .health_config(no_health_check())
            .engine_connection(BackendClient::Zmq(client.clone()))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut r1_ctx = context(Arc::clone(&rank1), true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut r1_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        r1_ctx
            .data
            .fresh_engine_labels
            .expect("rank 1 fresh")
            .get("max_num_seqs")
            .map(String::as_str),
        Some("128")
    );

    let app_dp = create_test_app_context();
    app_dp.worker_registry.register(Arc::clone(&rank0)).unwrap();
    app_dp.worker_registry.register(Arc::clone(&rank1)).unwrap();
    let mut dp_ctx = refresh_ctx(&app_dp, "ipc:///tmp/vllm-bf16-rank.sock");
    assert_eq!(
        FindWorkerToUpdateStep.execute(&mut dp_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        RediscoverLabelsStep.execute(&mut dp_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        UpdateWorkerPropertiesStep
            .execute(&mut dp_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    assert_eq!(
        app_dp
            .worker_registry
            .get_by_url(rank0.url())
            .unwrap()
            .max_running_requests(),
        Some(64)
    );
    assert_eq!(
        app_dp
            .worker_registry
            .get_by_url(rank1.url())
            .unwrap()
            .max_running_requests(),
        Some(128)
    );

    let solo_dir = tempfile::tempdir().unwrap();
    let solo_ep = |name: &str| format!("ipc://{}", solo_dir.path().join(name).display());
    let (solo_hs, solo_in, solo_out) =
        (solo_ep("hs.sock"), solo_ep("in.sock"), solo_ep("out.sock"));
    let (solo_client, solo_eng) = tokio::join!(
        ZmqEngineClient::connect(
            &solo_hs,
            &solo_in,
            &solo_out,
            1,
            "test-model".to_string(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&solo_hs, EngineId::from_engine_index(0), ready(0, 64)),
    );
    let _solo_eng = solo_eng.expect("solo eng");
    let solo_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/vllm-solo.sock")
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .engine_connection(BackendClient::Zmq(solo_client.expect("solo")))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut solo_ctx = context(solo_worker, true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut solo_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        solo_ctx
            .data
            .fresh_engine_labels
            .expect("solo fresh")
            .get("dp_size")
            .map(String::as_str),
        Some("1"),
        "single connected rank declaring cluster data_parallel_size=2 must keep dp_size=1"
    );

    let app2 = create_test_app_context();
    let overridden: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/vllm-bf16-override.sock")
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .label("max_running_requests", "32")
            .label("multimodal_encoder_dtype", "float32")
            .health_config(no_health_check())
            .engine_connection(BackendClient::Zmq(client))
            .status(WorkerStatus::Ready)
            .build(),
    );
    app2.worker_registry
        .register(Arc::clone(&overridden))
        .unwrap();
    let mut ov_ctx = refresh_ctx(&app2, overridden.url());
    assert_eq!(
        FindWorkerToUpdateStep.execute(&mut ov_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ov_ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        UpdateWorkerPropertiesStep
            .execute(&mut ov_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    let ov_updated = app2.worker_registry.get_by_url(overridden.url()).unwrap();
    let ov_labels = &ov_updated.metadata().spec.labels;
    assert_eq!(
        ov_labels.get("max_running_requests").map(String::as_str),
        Some("32")
    );
    assert!(!ov_labels.contains_key("max_num_seqs"));
    assert_eq!(
        ov_labels
            .get("multimodal_encoder_dtype")
            .map(String::as_str),
        Some("float32")
    );
    assert_eq!(ov_labels.get("page_size").map(String::as_str), Some("32"));
    assert_eq!(
        ov_labels.get("model_dtype").map(String::as_str),
        Some("bfloat16")
    );
}

#[tokio::test]
async fn a_direct_zmq_vllm_grouped_window_sums_ranks_in_either_order() {
    use openai_protocol::{
        model_card::ModelCard,
        worker::{WorkerStatus, WorkerType, WorkerUpdateRequest},
    };
    use smg_worker::{
        identity::basic::RuntimeType,
        jobs::WorkerJobAsker,
        test_support::{connected_zmq_group, no_health_check},
    };

    use crate::{
        middleware::{concurrency::AutoAdmissionBound, TokenBucket},
        routers::grpc::zmq_client::{EosTokenIds, ZmqEngineClient},
        workflow::steps::local::{FindWorkerToUpdateStep, UpdateWorkerPropertiesStep},
    };

    let make_ready = |rank: u32, seqs: u64| EngineCoreReadyResponse {
        data_parallel_size: 2,
        data_parallel_rank: rank,
        max_num_seqs: seqs,
        ..default_ready_response()
    };

    for (w0, w1) in [(64_u64, 128_u64), (128, 64)] {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (client, r0, r1) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "test-model".to_string(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&hs, EngineId::from_engine_index(0), make_ready(0, w0)),
            connect_to_frontend(&hs, EngineId::from_engine_index(1), make_ready(1, w1)),
        );
        let client = client.expect("vllm connect");
        let (_r0, _r1) = (r0.expect("r0"), r1.expect("r1"));

        let app = create_test_app_context();
        let url = format!("ipc:///tmp/vllm-group-{w0}-{w1}.sock");
        let grouped: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .engine_connection(BackendClient::Zmq(client.clone()))
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry.register(Arc::clone(&grouped)).unwrap();
        let bucket = Arc::new(TokenBucket::new(4096, 0));
        let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
        bound.watch_workers(Arc::clone(&app.worker_registry));

        let mut ctx = WorkflowContext::new(
            WorkflowInstanceId::new(),
            WorkerUpdateWorkflowData {
                asker: WorkerJobAsker::Health,
                config: WorkerUpdateRequest {
                    priority: None,
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: None,
                },
                worker_url: url.clone(),
                app_context: Some(Arc::clone(&app)),
                workers_to_update: None,
                updated_workers: None,
                refresh_discovered_labels: true,
                fresh_engine_labels: None,
                expanded_zmq_source: None,
                snapshot: None,
            },
        );
        assert_eq!(
            FindWorkerToUpdateStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(
            RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(
            UpdateWorkerPropertiesStep.execute(&mut ctx).await.unwrap(),
            StepResult::Success
        );
        let updated = app.worker_registry.get_by_url(&url).unwrap();
        assert_eq!(
            updated
                .metadata()
                .spec
                .labels
                .get("max_num_seqs")
                .map(String::as_str),
            Some("192"),
            "order=({w0}, {w1})"
        );
        assert_eq!(
            updated
                .metadata()
                .spec
                .labels
                .get("dp_size")
                .map(String::as_str),
            Some("2")
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            while (bucket.available_tokens() - 172.0).abs() > f64::EPSILON {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "order=({w0}, {w1}): expected 90% grouped bound 172, got {}",
                bucket.available_tokens()
            )
        });

        let app_exp = create_test_app_context();
        let exp_url = format!("ipc:///tmp/vllm-exp-{w0}-{w1}.sock");
        let seed = connected_zmq_group(&exp_url, 2);
        let awaiting: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::carrying(&seed)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .engine_connection(BackendClient::Zmq(client.clone()))
                .status(WorkerStatus::Pending)
                .build(),
        );
        app_exp
            .worker_registry
            .register(Arc::clone(&awaiting))
            .unwrap();
        let mut exp_ctx = WorkflowContext::new(
            WorkflowInstanceId::new(),
            WorkerUpdateWorkflowData {
                asker: WorkerJobAsker::Health,
                config: WorkerUpdateRequest {
                    priority: None,
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: None,
                },
                worker_url: exp_url.clone(),
                app_context: Some(Arc::clone(&app_exp)),
                workers_to_update: None,
                updated_workers: None,
                refresh_discovered_labels: true,
                fresh_engine_labels: None,
                expanded_zmq_source: None,
                snapshot: None,
            },
        );
        assert_eq!(
            FindWorkerToUpdateStep.execute(&mut exp_ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(
            RediscoverLabelsStep.execute(&mut exp_ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(
            UpdateWorkerPropertiesStep
                .execute(&mut exp_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        let expanded = exp_ctx.data.updated_workers.expect("expanded ranks");
        assert_eq!(expanded.len(), 2);
        let exp_win_of = |rank: usize| {
            expanded
                .iter()
                .find(|w| w.dp_rank() == Some(rank))
                .expect("expanded rank present")
                .max_running_requests()
        };
        assert_eq!(
            exp_win_of(0),
            Some(w0 as u16),
            "order=({w0}, {w1}): expanded rank 0 must have READY window before next refresh"
        );
        assert_eq!(
            exp_win_of(1),
            Some(w1 as u16),
            "order=({w0}, {w1}): expanded rank 1 must have READY window before next refresh"
        );
        let exp_bucket = Arc::new(TokenBucket::new(4096, 0));
        let exp_bound = AutoAdmissionBound::new(Arc::clone(&exp_bucket), 4096);
        exp_bound.watch_workers(Arc::clone(&app_exp.worker_registry));
        for w in &expanded {
            let id = app_exp.worker_registry.get_id_by_url(w.url()).unwrap();
            app_exp
                .worker_registry
                .transition_status(&id, WorkerStatus::Ready);
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while (exp_bucket.available_tokens() - 172.0).abs() > f64::EPSILON {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "order=({w0}, {w1}): promoted expanded ranks must bound to 172, got {}",
                exp_bucket.available_tokens()
            )
        });
        for (override_key, override_val, expected_win) in [
            ("max_running_requests", "32", 32_u16),
            ("max_num_seqs", "192", 192_u16),
        ] {
            let app_ov = create_test_app_context();
            let ov_url = format!("ipc:///tmp/vllm-exp-ov-{override_key}-{w0}-{w1}.sock");
            let ov_seed = connected_zmq_group(&ov_url, 2);
            let ov_worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::carrying(&ov_seed)
                    .runtime_type(RuntimeType::Vllm)
                    .worker_type(WorkerType::Regular)
                    .model(ModelCard::new("test-model"))
                    .label(override_key, override_val)
                    .health_config(no_health_check())
                    .engine_connection(BackendClient::Zmq(client.clone()))
                    .status(WorkerStatus::Pending)
                    .build(),
            );
            app_ov
                .worker_registry
                .register(Arc::clone(&ov_worker))
                .unwrap();
            let mut ov_ctx = WorkflowContext::new(
                WorkflowInstanceId::new(),
                WorkerUpdateWorkflowData {
                    asker: WorkerJobAsker::Health,
                    config: WorkerUpdateRequest {
                        priority: None,
                        cost: None,
                        labels: None,
                        api_key: None,
                        health: None,
                    },
                    worker_url: ov_url,
                    app_context: Some(Arc::clone(&app_ov)),
                    workers_to_update: None,
                    updated_workers: None,
                    refresh_discovered_labels: true,
                    fresh_engine_labels: None,
                    expanded_zmq_source: None,
                    snapshot: None,
                },
            );
            assert_eq!(
                FindWorkerToUpdateStep.execute(&mut ov_ctx).await.unwrap(),
                StepResult::Success
            );
            assert_eq!(
                RediscoverLabelsStep.execute(&mut ov_ctx).await.unwrap(),
                StepResult::Success
            );
            assert_eq!(
                UpdateWorkerPropertiesStep
                    .execute(&mut ov_ctx)
                    .await
                    .unwrap(),
                StepResult::Success
            );
            let ov_ranks = ov_ctx
                .data
                .updated_workers
                .expect("expanded override ranks");
            assert_eq!(ov_ranks.len(), 2);
            for rank in &ov_ranks {
                assert_eq!(
                    rank.max_running_requests(),
                    Some(expected_win),
                    "override {override_key}={override_val} must survive expansion"
                );
            }
        }
        let mut pinned_ctx = WorkflowContext::new(
            WorkflowInstanceId::new(),
            WorkerUpdateWorkflowData {
                asker: WorkerJobAsker::Health,
                config: WorkerUpdateRequest {
                    priority: None,
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: None,
                },
                worker_url: exp_url,
                app_context: Some(Arc::clone(&app_exp)),
                workers_to_update: None,
                updated_workers: None,
                refresh_discovered_labels: true,
                fresh_engine_labels: None,
                expanded_zmq_source: None,
                snapshot: None,
            },
        );
        assert_eq!(
            FindWorkerToUpdateStep
                .execute(&mut pinned_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        assert_eq!(
            RediscoverLabelsStep.execute(&mut pinned_ctx).await.unwrap(),
            StepResult::Success
        );
        assert_eq!(
            UpdateWorkerPropertiesStep
                .execute(&mut pinned_ctx)
                .await
                .unwrap(),
            StepResult::Success
        );
        let refreshed = pinned_ctx.data.updated_workers.expect("refreshed ranks");
        assert!(
            refreshed.is_empty(),
            "follow-up refresh is a no-op once expansion installed per-rank READY windows"
        );
        let registered = app_exp.worker_registry.get_all();
        assert_eq!(registered.len(), 2);
        let win_of = |rank: usize| {
            registered
                .iter()
                .find(|w| w.dp_rank() == Some(rank))
                .expect("rank present")
                .max_running_requests()
        };
        assert_eq!(win_of(0), Some(w0 as u16));
        assert_eq!(win_of(1), Some(w1 as u16));
    }

    let inc_dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", inc_dir.path().join(name).display());
    let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (inc_client, r0, r1) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            2,
            "test-model".to_string(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10),
        ),
        connect_to_frontend(&hs, EngineId::from_engine_index(0), make_ready(0, 128)),
        connect_to_frontend(&hs, EngineId::from_engine_index(1), make_ready(1, 0)),
    );
    let (_r0, _r1) = (r0.expect("r0"), r1.expect("r1"));
    let labels = zmq_client::link_labels(&inc_client.expect("inc"), None);
    assert!(!labels.contains_key("max_num_seqs"));
}
