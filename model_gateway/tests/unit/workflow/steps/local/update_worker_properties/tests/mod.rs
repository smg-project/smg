mod label_refresh;
mod overload;

use std::{collections::HashMap, time::Duration};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, MockEngine},
    EngineId,
};
use openai_protocol::{
    model_card::ModelCard,
    model_type::ModelType,
    worker::{
        HealthCheckConfig, HealthCheckUpdate, OverloadUpdate, WorkerSpec, WorkerType,
        WorkerUpdateRequest,
    },
};
use smg_worker::{
    connection::engine::EngineConnection,
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType},
    jobs::WorkerJobAsker,
    registry::WorkerId,
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::{
        testing::{app_context_for_tests, classic_app_context},
        AppContext,
    },
    config::RouterConfig,
    routers::{
        common::{
            kv_transfer::{connector_mode_for_worker, KvConnectorMode},
            snapshot::WorkerRegistry,
        },
        grpc::{
            backend_client::BackendClient,
            zmq_client::{EosTokenIds, ZmqEngineClient},
        },
    },
    server::http_client,
    workflow::steps::local::test_support::labels_of,
};

fn make_app_context(workers: &[Arc<dyn Worker>]) -> Arc<AppContext> {
    let router_config = RouterConfig::builder()
        .worker_startup_timeout_secs(1)
        .build_unchecked();
    let registry = Arc::new(WorkerRegistry::new());
    for w in workers {
        registry.register(Arc::clone(w)).unwrap();
    }
    app_context_for_tests(router_config, registry)
}

fn snapshot_of(app_context: &AppContext, workers: &[Arc<dyn Worker>]) -> Vec<(WorkerId, u64)> {
    workers
        .iter()
        .map(|worker| {
            let id = app_context
                .worker_registry
                .get_id_by_url(worker.url())
                .expect("the worker is registered");
            (id, worker.revision())
        })
        .collect()
}

fn make_context(
    app_context: Arc<AppContext>,
    worker: Arc<dyn Worker>,
    labels: HashMap<String, String>,
) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let snapshot = snapshot_of(&app_context, std::slice::from_ref(&worker));
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: Some(labels),
            api_key: None,
            health: None,
        },
        worker_url: worker.url().to_string(),
        app_context: Some(app_context),
        workers_to_update: Some(vec![worker]),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn a_constrained_decoding_label_update_must_name_a_policy() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8000")
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut typo = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("constrained_decoding".to_string(), "sometimes".to_string())]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut typo)
        .await
        .expect_err("a label that names no policy");
    assert!(err.to_string().contains("'requested' or 'always'"), "{err}");
    let mut always = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("constrained_decoding".to_string(), "always".to_string())]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut always).await);
}

fn make_refresh_context(
    app_context: Arc<AppContext>,
    worker: Arc<dyn Worker>,
    fresh: HashMap<String, String>,
) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let snapshot = vec![(
        app_context
            .worker_registry
            .get_id_by_url(worker.url())
            .expect("the worker is registered"),
        worker.revision(),
    )];
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: worker.url().to_string(),
        app_context: Some(app_context),
        workers_to_update: Some(vec![worker]),
        updated_workers: None,
        refresh_discovered_labels: true,
        fresh_engine_labels: Some(fresh),
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[track_caller]
fn step_succeeds(result: WorkflowResult<StepResult>) {
    assert_eq!(result.unwrap(), StepResult::Success);
}

#[tokio::test]
async fn classic_a_connected_group_with_unchanged_labels_installs_its_ranks_in_the_policy() {
    use smg_worker::test_support::connected_zmq_group;

    use crate::workflow::steps::local::UpdatePoliciesForWorkerStep;
    let worker = connected_zmq_group("ipc:///tmp/smg-unchanged-labels", 2);
    let host = classic_app_context(RouterConfig::default());
    host.worker_registry.register(Arc::clone(&worker)).unwrap();
    let mut context = make_refresh_context(Arc::clone(&host), Arc::clone(&worker), HashMap::new());
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut context).await);
    let ranks = context.data.updated_workers.clone().unwrap();
    assert_eq!(ranks.len(), 2);
    assert!(context.data.expanded_zmq_source.is_some());
    step_succeeds(UpdatePoliciesForWorkerStep.execute(&mut context).await);
    for rank in ranks {
        assert!(rank.completion_sink().is_some());
    }
}

fn grpc_decode_worker(
    dp: Option<(usize, usize)>,
    labels: HashMap<String, String>,
    discovered: HashMap<String, String>,
) -> Arc<dyn Worker> {
    let builder = BasicWorkerBuilder::new("grpc://decode:8000")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc);
    let builder = match dp {
        Some((rank, size)) => builder.dp_config(rank, size),
        None => builder,
    };
    Arc::new(
        builder
            .labels(labels)
            .discovered_labels(discovered)
            .status(WorkerStatus::Ready)
            .build(),
    )
}

#[tokio::test]
async fn a_rank_whose_dp_flag_only_the_operator_set_follows_the_engines_window() {
    let worker = grpc_decode_worker(
        Some((2, 8)),
        labels_of(&[
            ("max_running_requests", "32"),
            ("enable_dp_attention", "true"),
        ]),
        labels_of(&[("max_running_requests", "32")]),
    );
    assert_eq!(worker.max_running_requests(), Some(32));
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let fresh = labels_of(&[("max_running_requests", "512")]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url(worker.url())
        .expect("the rank stays registered");
    assert_eq!(
        rebuilt.max_running_requests(),
        Some(64),
        "the rank's share follows the engine's new window"
    );
    assert_eq!(
        *rebuilt.metadata().discovered_labels,
        labels_of(&[("max_running_requests", "64")]),
        "the record keeps the share in rank space"
    );
    assert_eq!(
        rebuilt
            .metadata()
            .spec
            .labels
            .get("enable_dp_attention")
            .map(String::as_str),
        Some("true"),
        "the operator's flag stands"
    );
}

#[tokio::test]
async fn a_label_refresh_follows_the_engine_and_keeps_the_operators_labels() {
    let discovered = labels_of(&[("max_num_seqs", "256"), ("page_size", "128")]);
    let mut labels = discovered.clone();
    labels.insert("tier".to_string(), "gold".to_string());
    let worker = grpc_decode_worker(None, labels, discovered);
    assert_eq!(worker.max_running_requests(), Some(256));
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let fresh = labels_of(&[
        ("max_num_seqs", "8"),
        ("page_size", "1152"),
        ("supports_vision", "true"),
    ]);
    let mut refresh =
        make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh.clone());
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .expect("the worker stays registered");
    assert_eq!(
        rebuilt.metadata().spec.labels,
        labels_of(&[
            ("max_num_seqs", "8"),
            ("page_size", "1152"),
            ("supports_vision", "true"),
            ("tier", "gold"),
        ]),
        "engine labels follow the engine, the operator's label stays"
    );
    assert_eq!(*rebuilt.metadata().discovered_labels, fresh);
    assert_eq!(
        rebuilt.max_running_requests(),
        Some(8),
        "the decode admission window follows the engine"
    );
    assert_eq!(
        rebuilt.status(),
        WorkerStatus::Ready,
        "a refresh keeps the worker routable"
    );

    let revision = rebuilt.revision();
    let mut again = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&rebuilt), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut again).await);
    assert_eq!(
        app_ctx
            .worker_registry
            .get_by_url("grpc://decode:8000")
            .unwrap()
            .revision(),
        revision,
        "an unchanged engine report rebuilds nothing"
    );
    assert!(again.data.updated_workers.as_ref().unwrap().is_empty());
}

#[tokio::test]
async fn a_label_refresh_keeps_the_engines_kv_metadata_out_of_the_labels_and_in_its_fields() {
    let discovered = labels_of(&[("max_num_seqs", "256")]);
    let mut spec = WorkerSpec::new("grpc://decode:8000");
    spec.worker_type = WorkerType::Decode;
    spec.connection_mode = ConnectionMode::Grpc;
    spec.kv_connector = Some("NixlConnector".to_string());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .labels(discovered.clone())
            .discovered_labels(discovered)
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert_eq!(worker.kv_engine_id(), None);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let fresh = labels_of(&[
        ("max_num_seqs", "8"),
        ("kv_connector", "MooncakeConnector"),
        ("kv_role", "kv_consumer"),
        ("kv_engine_id", "engine-late"),
    ]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .expect("the worker stays registered");
    assert_eq!(
        rebuilt.metadata().spec.labels,
        labels_of(&[("max_num_seqs", "8")]),
        "the KV metadata is not a label"
    );
    assert_eq!(
        *rebuilt.metadata().discovered_labels,
        labels_of(&[("max_num_seqs", "8")])
    );
    assert_eq!(
        rebuilt.metadata().spec.kv_connector.as_deref(),
        Some("NixlConnector"),
        "a configured connector stands"
    );
    assert_eq!(
        rebuilt.metadata().spec.kv_role.as_deref(),
        Some("kv_consumer"),
        "a role the operator left unset follows the engine"
    );
    assert_eq!(
        rebuilt.kv_engine_id().as_deref(),
        Some("engine-late"),
        "the engine's id is the live id"
    );
    assert!(rebuilt.kv_engine_id_confirmed());

    let revision = rebuilt.revision();
    let fresh = labels_of(&[("max_num_seqs", "8"), ("kv_engine_id", "engine-restarted")]);
    let mut again = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&rebuilt), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut again).await);
    let current = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .unwrap();
    assert_eq!(
        current.revision(),
        revision,
        "an unchanged engine report rebuilds nothing"
    );
    assert_eq!(current.kv_engine_id().as_deref(), Some("engine-restarted"));
}

#[tokio::test]
async fn a_label_refresh_refuses_a_constrained_decoding_that_names_no_policy() {
    let discovered = labels_of(&[("max_num_seqs", "256"), ("constrained_decoding", "always")]);
    let worker = grpc_decode_worker(None, discovered.clone(), discovered);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let revision = worker.revision();
    let mut refresh = make_refresh_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[("max_num_seqs", "8"), ("constrained_decoding", "sometimes")]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut refresh)
        .await
        .expect_err("a report that names no policy");
    assert!(err.to_string().contains("'requested' or 'always'"), "{err}");
    let kept = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .expect("the worker stays registered");
    assert_eq!(kept.revision(), revision, "the worker keeps its labels");
    assert_eq!(
        kept.metadata()
            .spec
            .labels
            .get("constrained_decoding")
            .map(String::as_str),
        Some("always")
    );
}

#[tokio::test]
async fn a_label_set_by_an_update_stays_the_operators_through_a_refresh() {
    let discovered = labels_of(&[("max_num_seqs", "256"), ("page_size", "128")]);
    let worker = grpc_decode_worker(None, discovered.clone(), discovered);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut update = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("max_num_seqs".to_string(), "256".to_string())]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut update).await);
    let updated = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .expect("the worker stays registered");
    assert!(
        !updated
            .metadata()
            .discovered_labels
            .contains_key("max_num_seqs"),
        "the key the update set left the discovered set"
    );
    let mut rebuild = make_refresh_context(
        Arc::clone(&app_ctx),
        Arc::clone(&updated),
        labels_of(&[("max_num_seqs", "256"), ("page_size", "1152")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut rebuild).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .unwrap();
    assert_eq!(
        rebuilt
            .metadata()
            .spec
            .labels
            .get("page_size")
            .map(String::as_str),
        Some("1152"),
        "the page size rebuilt the worker"
    );
    assert!(
        !rebuilt
            .metadata()
            .discovered_labels
            .contains_key("max_num_seqs"),
        "the operator's key stays out of the recorded report through a rebuild"
    );
    let mut refresh = make_refresh_context(
        Arc::clone(&app_ctx),
        Arc::clone(&rebuilt),
        labels_of(&[("max_num_seqs", "8"), ("page_size", "1152")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let refreshed = app_ctx
        .worker_registry
        .get_by_url("grpc://decode:8000")
        .unwrap();
    assert_eq!(
        refreshed.max_running_requests(),
        Some(256),
        "the operator's window stays through the refresh"
    );
    assert_eq!(
        refreshed
            .metadata()
            .spec
            .labels
            .get("page_size")
            .map(String::as_str),
        Some("1152"),
        "the engine's own keys still follow it"
    );
}

#[tokio::test]
async fn a_rank_workers_window_follows_the_engine_in_rank_space() {
    let discovered = smg_worker::workflow::labels_for_rank(
        &labels_of(&[("max_running_requests", "256"), ("attn_dp_size", "8")]),
        Some((0, 8)),
        &HashMap::new(),
    );
    assert_eq!(
        discovered.get("max_running_requests").map(String::as_str),
        Some("32")
    );
    let worker = grpc_decode_worker(Some((0, 8)), discovered.clone(), discovered.clone());
    assert_eq!(worker.max_running_requests(), Some(32));
    let pinned = grpc_decode_worker(
        Some((1, 8)),
        labels_of(&[("max_num_seqs", "16"), ("attn_dp_size", "8")]),
        discovered,
    );
    assert_eq!(pinned.max_running_requests(), Some(16));
    let app_ctx = make_app_context(&[Arc::clone(&worker), Arc::clone(&pinned)]);

    let fresh = labels_of(&[("max_running_requests", "512"), ("attn_dp_size", "8")]);
    for rank in [&worker, &pinned] {
        let mut refresh =
            make_refresh_context(Arc::clone(&app_ctx), Arc::clone(rank), fresh.clone());
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    }
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url(worker.url())
        .expect("the rank stays registered");
    assert_eq!(
        rebuilt.max_running_requests(),
        Some(64),
        "the rank's share follows the engine's new window"
    );
    assert_eq!(
        rebuilt
            .metadata()
            .discovered_labels
            .get("max_running_requests")
            .map(String::as_str),
        Some("64"),
        "the discovered record stays in rank space"
    );
    let pinned_now = app_ctx
        .worker_registry
        .get_by_url(pinned.url())
        .expect("the pinned rank stays registered");
    assert_eq!(
        pinned_now.max_running_requests(),
        Some(16),
        "the operator's hand-set window wins over the engine's share"
    );
    assert_eq!(
        pinned_now.revision(),
        pinned.revision(),
        "nothing to follow on the pinned rank: it is not rebuilt"
    );
}

#[tokio::test]
async fn a_rank_registered_from_a_provisional_read_takes_its_share_on_refresh() {
    let discovered = labels_of(&[("max_running_requests", "256")]);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:8001")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(3, 8)
            .labels(discovered.clone())
            .discovered_labels(discovered)
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert_eq!(worker.max_running_requests(), Some(256));
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let fresh = labels_of(&[("max_running_requests", "256"), ("attn_dp_size", "8")]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url(worker.url())
        .expect("the rank stays registered");
    assert_eq!(
        rebuilt.max_running_requests(),
        Some(32),
        "the rank takes its share once the engine names its width"
    );
    assert_eq!(
        rebuilt
            .metadata()
            .spec
            .labels
            .get("attn_dp_size")
            .map(String::as_str),
        Some("8")
    );
}

#[tokio::test]
async fn a_rank_worker_refresh_with_non_finite_dp_size_preserves_attention_dp_window() {
    use std::collections::BTreeMap;

    use prost_types::{value::Kind, Struct, Value};
    use smg_grpc_client::{engine_labels::ServerInfo, sglang_proto, tokenspeed_proto};
    use smg_worker::connection::engine::{
        AdminAnswer, EngineConnectError, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    };

    use crate::{
        routers::grpc::backend_client::{server_info_to_labels, track_rejected_dp_width},
        workflow::steps::local::rediscover_labels::RediscoverLabelsStep,
    };

    let sglang_info = |nums: &[(&str, f64)], enable_dp_attention: bool| {
        let mut fields: BTreeMap<String, Value> = nums
            .iter()
            .map(|&(k, v)| {
                (
                    k.to_string(),
                    Value {
                        kind: Some(Kind::NumberValue(v)),
                    },
                )
            })
            .collect();
        fields.insert(
            "enable_dp_attention".to_string(),
            Value {
                kind: Some(Kind::BoolValue(enable_dp_attention)),
            },
        );
        ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(Struct { fields }),
            ..Default::default()
        }))
    };

    let run_grpc_refresh = |app_ctx: Arc<AppContext>, worker: Arc<dyn Worker>, info: ServerInfo| async move {
        struct InfoConn(Arc<ServerInfo>);
        impl std::fmt::Debug for InfoConn {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("InfoConn")
            }
        }
        #[async_trait]
        impl EngineConnection for InfoConn {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn get_loads(
                &self,
            ) -> Result<openai_protocol::worker::WorkerLoadResponse, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn start_profile(
                &self,
                _: &openai_protocol::worker::ProfileOptions,
            ) -> Result<AdminAnswer, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
                Ok(HashMap::from([(
                    "model_path".to_string(),
                    "org/model".to_string(),
                )]))
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
                let mut labels = server_info_to_labels(self.0.as_ref());
                // Also verify a spoofed marker from outside is stripped unless really rejected.
                labels.insert(REJECTED_DP_WIDTH_MARKER.to_string(), "spoofed".to_string());
                Ok(labels)
            }
            async fn subscribe_kv_events(
                &self,
                _: u64,
            ) -> Result<tonic::Streaming<smg_worker::common_proto::KvEventBatch>, tonic::Status>
            {
                Err(tonic::Status::unimplemented("unused"))
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
                Err(tonic::Status::unimplemented("unused"))
            }
        }
        struct InfoConnector(Arc<ServerInfo>);
        impl std::fmt::Debug for InfoConnector {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("InfoConnector")
            }
        }
        #[async_trait]
        impl EngineConnector for InfoConnector {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
                Ok(Arc::new(InfoConn(Arc::clone(&self.0))))
            }
            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                Err("unused".to_string())
            }
            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let probe_ctx = Arc::new(
            AppContext::from_config_with_extensions(
                RouterConfig::default(),
                2,
                None,
                None,
                Some(Arc::new(InfoConnector(Arc::new(info)))),
                None,
            )
            .await
            .expect("probe app context"),
        );
        probe_ctx
            .worker_registry
            .register(Arc::clone(&worker))
            .expect("register worker in probe context");
        let mut rediscover =
            make_refresh_context(Arc::clone(&probe_ctx), Arc::clone(&worker), HashMap::new());
        rediscover.data.fresh_engine_labels = None;
        step_succeeds(RediscoverLabelsStep.execute(&mut rediscover).await);
        let fresh = rediscover
            .data
            .fresh_engine_labels
            .expect("rediscover populates fresh labels");
        let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
        let updated = app_ctx
            .worker_registry
            .get_by_url(worker.url())
            .expect("worker stays registered");
        assert!(!updated
            .metadata()
            .spec
            .labels
            .contains_key(REJECTED_DP_WIDTH_MARKER));
        assert!(!updated
            .metadata()
            .discovered_labels
            .contains_key(REJECTED_DP_WIDTH_MARKER));
        updated
    };

    let initial = labels_of(&[
        ("dp_size", "1"),
        ("attn_dp_size", "4"),
        ("enable_dp_attention", "false"),
        ("max_running_requests", "128"),
    ]);
    let discovered = smg_worker::workflow::labels_for_rank(&initial, Some((0, 4)), &HashMap::new());
    assert_eq!(
        discovered.get("max_running_requests").map(String::as_str),
        Some("32")
    );
    let worker = grpc_decode_worker(Some((0, 4)), discovered.clone(), discovered);
    assert_eq!(worker.max_running_requests(), Some(32));

    let single_labels = labels_of(&[
        ("dp_size", "1"),
        ("attn_dp_size", "4"),
        ("max_running_requests", "128"),
    ]);
    let single: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-single:8001")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(0, 1)
            .labels(single_labels.clone())
            .discovered_labels(single_labels)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(&[Arc::clone(&worker), Arc::clone(&single)]);

    // Refresh 1: dp_size=NaN alongside valid attn_dp_size=4 must keep 32 slots/rank (not 128).
    let w1 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        sglang_info(
            &[
                ("dp_size", f64::NAN),
                ("attn_dp_size", 4.0),
                ("max_running_requests", 128.0),
            ],
            false,
        ),
    )
    .await;
    assert_eq!(w1.max_running_requests(), Some(32));
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get("attn_dp_size")
            .map(String::as_str),
        Some("4")
    );

    // Refresh 2: repeated dp_size=NaN with a new 256 window still divides by preserved attn_dp_size=4.
    let w2 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&w1),
        sglang_info(
            &[
                ("dp_size", f64::NAN),
                ("attn_dp_size", 4.0),
                ("max_running_requests", 256.0),
            ],
            false,
        ),
    )
    .await;
    assert_eq!(w2.max_running_requests(), Some(64));
    assert_eq!(
        w2.metadata()
            .spec
            .labels
            .get("attn_dp_size")
            .map(String::as_str),
        Some("4")
    );

    // Refresh 3: attn_dp_size=NaN alongside dp_size=1 also preserves divisor 4.
    let w3 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&w2),
        sglang_info(
            &[
                ("dp_size", 1.0),
                ("attn_dp_size", f64::NAN),
                ("max_running_requests", 128.0),
            ],
            false,
        ),
    )
    .await;
    assert_eq!(w3.max_running_requests(), Some(32));
    assert_eq!(
        w3.metadata()
            .spec
            .labels
            .get("attn_dp_size")
            .map(String::as_str),
        Some("4")
    );

    // Refresh 4: a valid explicit attn_dp_size=8 alongside an ignored SGLang field
    // (`data_parallel_size=NaN`) still updates divisor to 8 (32 slots/rank, not 64).
    let w4 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&w3),
        sglang_info(
            &[
                ("data_parallel_size", f64::NAN),
                ("attn_dp_size", 8.0),
                ("max_running_requests", 256.0),
            ],
            false,
        ),
    )
    .await;
    assert_eq!(w4.max_running_requests(), Some(32));
    assert_eq!(
        w4.metadata()
            .spec
            .labels
            .get("attn_dp_size")
            .map(String::as_str),
        Some("8")
    );

    // Refresh 5: a clean gRPC refresh omitting both dp_size and attn_dp_size drops the old divisor
    // (even with a spoofed marker key stripped by RediscoverLabelsStep).
    let w5 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&w4),
        sglang_info(&[("max_running_requests", 128.0)], false),
    )
    .await;
    assert_eq!(w5.max_running_requests(), Some(128));
    assert_eq!(w5.metadata().spec.labels.get("attn_dp_size"), None);
    assert_eq!(w5.metadata().spec.labels.get("dp_size"), None);

    // Non-expanded worker (dp_size=1) drops omitted DP width labels normally even on dp_size=NaN.
    let s1 = run_grpc_refresh(
        Arc::clone(&app_ctx),
        Arc::clone(&single),
        sglang_info(
            &[("dp_size", f64::NAN), ("max_running_requests", 128.0)],
            false,
        ),
    )
    .await;
    assert_eq!(s1.metadata().spec.labels.get("attn_dp_size"), None);
    assert_eq!(s1.max_running_requests(), Some(128));

    // TokenSpeed non-finite data_parallel_size also flags rejected DP width; vLLM never does.
    let mut ts_fields = BTreeMap::new();
    ts_fields.insert(
        "data_parallel_size".to_string(),
        Value {
            kind: Some(Kind::NumberValue(f64::INFINITY)),
        },
    );
    let ts_info = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
        server_args: Some(Struct { fields: ts_fields }),
        ..Default::default()
    }));
    let (_, ts_rejected) = track_rejected_dp_width(async { server_info_to_labels(&ts_info) }).await;
    assert!(ts_rejected);
    // TokenSpeed ignores `attn_dp_size`, so `attn_dp_size=NaN` with valid `data_parallel_size=8`
    // must not flag rejection.
    let mut ts_ignored_fields = BTreeMap::new();
    ts_ignored_fields.insert(
        "attn_dp_size".to_string(),
        Value {
            kind: Some(Kind::NumberValue(f64::NAN)),
        },
    );
    ts_ignored_fields.insert(
        "data_parallel_size".to_string(),
        Value {
            kind: Some(Kind::NumberValue(8.0)),
        },
    );
    let ts_ignored = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
        server_args: Some(Struct {
            fields: ts_ignored_fields,
        }),
        ..Default::default()
    }));
    let (ts_labels, ts_ignored_rejected) =
        track_rejected_dp_width(async { server_info_to_labels(&ts_ignored) }).await;
    assert!(!ts_ignored_rejected);
    assert_eq!(
        ts_labels.get("data_parallel_size").map(String::as_str),
        Some("8")
    );
    let vllm_info = ServerInfo::Vllm(Box::default());
    let (_, vllm_rejected) =
        track_rejected_dp_width(async { server_info_to_labels(&vllm_info) }).await;
    assert!(!vllm_rejected);
}

#[tokio::test]
async fn injected_grpc_connector_propagates_rejected_dp_width_for_sglang_and_tokenspeed() {
    use std::collections::BTreeMap;

    use prost_types::{value::Kind, Struct, Value};
    use smg_grpc_client::{
        common_proto as common, engine_port::GrpcConnector, sglang_proto, tokenspeed_proto,
    };
    use smg_worker::workflow::WorkflowHost;
    use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
    use tonic::{transport::Server, Request, Response, Status};

    use crate::{
        routers::grpc::backend_client::track_rejected_dp_width,
        workflow::steps::local::RediscoverLabelsStep,
    };

    #[derive(Clone)]
    struct MalformedEngine;

    #[tonic::async_trait]
    impl sglang_proto::sglang_scheduler_server::SglangScheduler for MalformedEngine {
        type GenerateStream = ReceiverStream<Result<sglang_proto::GenerateResponse, Status>>;
        type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
        type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

        async fn generate(
            &self,
            _: Request<sglang_proto::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn embed(
            &self,
            _: Request<sglang_proto::EmbedRequest>,
        ) -> Result<Response<sglang_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn health_check(
            &self,
            _: Request<sglang_proto::HealthCheckRequest>,
        ) -> Result<Response<sglang_proto::HealthCheckResponse>, Status> {
            Ok(Response::new(sglang_proto::HealthCheckResponse {
                healthy: true,
                message: "OK".to_string(),
            }))
        }
        async fn abort(
            &self,
            _: Request<sglang_proto::AbortRequest>,
        ) -> Result<Response<sglang_proto::AbortResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_model_info(
            &self,
            _: Request<sglang_proto::GetModelInfoRequest>,
        ) -> Result<Response<sglang_proto::GetModelInfoResponse>, Status> {
            Ok(Response::new(sglang_proto::GetModelInfoResponse {
                served_model_name: "m".to_string(),
                ..Default::default()
            }))
        }
        async fn get_server_info(
            &self,
            _: Request<sglang_proto::GetServerInfoRequest>,
        ) -> Result<Response<sglang_proto::GetServerInfoResponse>, Status> {
            let mut fields = BTreeMap::new();
            fields.insert(
                "dp_size".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(f64::NAN)),
                },
            );
            fields.insert(
                "attn_dp_size".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(4.0)),
                },
            );
            fields.insert(
                "enable_dp_attention".to_string(),
                Value {
                    kind: Some(Kind::BoolValue(false)),
                },
            );
            fields.insert(
                "max_running_requests".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(128.0)),
                },
            );
            Ok(Response::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(Struct { fields }),
                ..Default::default()
            }))
        }
        async fn get_loads(
            &self,
            _: Request<sglang_proto::GetLoadsRequest>,
        ) -> Result<Response<sglang_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn flush_cache(
            &self,
            _: Request<common::FlushCacheRequest>,
        ) -> Result<Response<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn start_profile(
            &self,
            _: Request<common::StartProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn stop_profile(
            &self,
            _: Request<common::StopProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_tokenizer(
            &self,
            _: Request<common::GetTokenizerRequest>,
        ) -> Result<Response<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn subscribe_kv_events(
            &self,
            _: Request<common::SubscribeKvEventsRequest>,
        ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn load_lo_ra_adapter(
            &self,
            _: Request<sglang_proto::LoadLoRaAdapterRequest>,
        ) -> Result<Response<sglang_proto::LoadLoRaAdapterResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn unload_lo_ra_adapter(
            &self,
            _: Request<sglang_proto::UnloadLoRaAdapterRequest>,
        ) -> Result<Response<sglang_proto::UnloadLoRaAdapterResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn list_loaded_lo_ra_adapters(
            &self,
            _: Request<sglang_proto::ListLoadedLoRaAdaptersRequest>,
        ) -> Result<Response<sglang_proto::ListLoadedLoRaAdaptersResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    #[tonic::async_trait]
    impl tokenspeed_proto::token_speed_scheduler_server::TokenSpeedScheduler for MalformedEngine {
        type GenerateStream = ReceiverStream<Result<tokenspeed_proto::GenerateResponse, Status>>;
        type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
        type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

        async fn generate(
            &self,
            _: Request<tokenspeed_proto::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn health_check(
            &self,
            _: Request<tokenspeed_proto::HealthCheckRequest>,
        ) -> Result<Response<tokenspeed_proto::HealthCheckResponse>, Status> {
            Ok(Response::new(tokenspeed_proto::HealthCheckResponse {
                healthy: true,
                message: "OK".to_string(),
            }))
        }
        async fn abort(
            &self,
            _: Request<tokenspeed_proto::AbortRequest>,
        ) -> Result<Response<tokenspeed_proto::AbortResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_model_info(
            &self,
            _: Request<tokenspeed_proto::GetModelInfoRequest>,
        ) -> Result<Response<tokenspeed_proto::GetModelInfoResponse>, Status> {
            Ok(Response::new(tokenspeed_proto::GetModelInfoResponse {
                served_model_name: "m".to_string(),
                ..Default::default()
            }))
        }
        async fn get_server_info(
            &self,
            _: Request<tokenspeed_proto::GetServerInfoRequest>,
        ) -> Result<Response<tokenspeed_proto::GetServerInfoResponse>, Status> {
            let mut fields = BTreeMap::new();
            fields.insert(
                "dp_size".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(f64::NAN)),
                },
            );
            fields.insert(
                "data_parallel_size".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(4.0)),
                },
            );
            fields.insert(
                "max_running_requests".to_string(),
                Value {
                    kind: Some(Kind::NumberValue(128.0)),
                },
            );
            Ok(Response::new(tokenspeed_proto::GetServerInfoResponse {
                server_args: Some(Struct { fields }),
                ..Default::default()
            }))
        }
        async fn get_loads(
            &self,
            _: Request<tokenspeed_proto::GetLoadsRequest>,
        ) -> Result<Response<tokenspeed_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn flush_cache(
            &self,
            _: Request<common::FlushCacheRequest>,
        ) -> Result<Response<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn start_profile(
            &self,
            _: Request<common::StartProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn stop_profile(
            &self,
            _: Request<common::StopProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_tokenizer(
            &self,
            _: Request<common::GetTokenizerRequest>,
        ) -> Result<Response<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn subscribe_kv_events(
            &self,
            _: Request<common::SubscribeKvEventsRequest>,
        ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "loopback test server aborted at the end of the test"
    )]
    let server = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(
                sglang_proto::sglang_scheduler_server::SglangSchedulerServer::new(MalformedEngine),
            )
            .add_service(
                tokenspeed_proto::token_speed_scheduler_server::TokenSpeedSchedulerServer::new(
                    MalformedEngine,
                ),
            )
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await;
    });

    let app_ctx = Arc::new(
        AppContext::from_config_with_extensions(
            RouterConfig::default(),
            2,
            None,
            None,
            Some(Arc::new(GrpcConnector)),
            None,
        )
        .await
        .expect("app context with injected GrpcConnector"),
    );

    let initial = labels_of(&[
        ("dp_size", "4"),
        ("enable_dp_attention", "true"),
        ("max_running_requests", "128"),
    ]);
    let base_url = format!("grpc://{addr}");
    for rank in 0..4 {
        let discovered =
            smg_worker::workflow::labels_for_rank(&initial, Some((rank, 4)), &HashMap::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&base_url)
                .worker_type(WorkerType::Decode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(rank, 4)
                .labels(discovered.clone())
                .discovered_labels(discovered)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app_ctx
            .worker_registry
            .register(Arc::clone(&worker))
            .expect("register rank");
        let mut rediscover =
            make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
        rediscover.data.fresh_engine_labels = None;
        step_succeeds(RediscoverLabelsStep.execute(&mut rediscover).await);
        let fresh = rediscover
            .data
            .fresh_engine_labels
            .expect("rediscover populates fresh labels");
        let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
        let updated = app_ctx
            .worker_registry
            .get_by_url(worker.url())
            .expect("rank stays registered");
        assert_eq!(
            updated.max_running_requests(),
            Some(32),
            "rank {rank} must keep 32 slots on injected GrpcConnector refresh"
        );
        assert_eq!(
            updated
                .metadata()
                .spec
                .labels
                .get("dp_size")
                .map(String::as_str),
            Some("4")
        );
        assert_eq!(
            updated
                .metadata()
                .spec
                .labels
                .get("enable_dp_attention")
                .map(String::as_str),
            Some("true")
        );
    }

    // TokenSpeed through the same injected GrpcConnector also signals rejected DP width.
    let ts_conn = app_ctx
        .engine_connector()
        .connect_grpc(&base_url, RuntimeType::TokenSpeed)
        .await
        .expect("connect TokenSpeed through Fronting(GrpcConnector)");
    let (ts_labels, ts_rejected) = track_rejected_dp_width(ts_conn.server_labels()).await;
    let ts_labels = ts_labels.expect("TokenSpeed server_labels succeeds");
    assert!(
        ts_rejected,
        "Fronted(TokenSpeedSchedulerClient) must propagate rejected DP width"
    );
    assert!(!ts_labels.contains_key("dp_size"));
    assert!(!ts_labels.contains_key("data_parallel_size"));

    server.abort();
}

#[tokio::test]
async fn a_flag_based_attention_dp_rank_refresh_with_non_finite_dp_size_preserves_window() {
    use std::collections::BTreeMap;

    use prost_types::{value::Kind, Struct, Value};
    use smg_grpc_client::{engine_labels::ServerInfo, sglang_proto};

    use crate::routers::grpc::backend_client::{server_info_to_labels, track_rejected_dp_width};

    let initial = labels_of(&[
        ("dp_size", "4"),
        ("enable_dp_attention", "true"),
        ("max_running_requests", "128"),
    ]);
    let discovered = smg_worker::workflow::labels_for_rank(&initial, Some((0, 4)), &HashMap::new());
    assert_eq!(
        discovered.get("max_running_requests").map(String::as_str),
        Some("32")
    );
    let worker = grpc_decode_worker(Some((0, 4)), discovered.clone(), discovered);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let make_malformed = |window: f64| {
        let mut fields = BTreeMap::new();
        fields.insert(
            "dp_size".to_string(),
            Value {
                kind: Some(Kind::NumberValue(f64::NAN)),
            },
        );
        fields.insert(
            "attn_dp_size".to_string(),
            Value {
                kind: Some(Kind::NumberValue(4.0)),
            },
        );
        fields.insert(
            "max_running_requests".to_string(),
            Value {
                kind: Some(Kind::NumberValue(window)),
            },
        );
        fields.insert(
            "enable_dp_attention".to_string(),
            Value {
                kind: Some(Kind::BoolValue(false)),
            },
        );
        ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(Struct { fields }),
            ..Default::default()
        }))
    };

    let (mut fresh, rejected) =
        track_rejected_dp_width(async { server_info_to_labels(&make_malformed(128.0)) }).await;
    assert!(rejected);
    fresh.insert(REJECTED_DP_WIDTH_MARKER.to_string(), "true".to_string());
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let w1 = app_ctx
        .worker_registry
        .get_by_url(worker.url())
        .expect("rank stays registered");
    assert_eq!(
        w1.max_running_requests(),
        Some(32),
        "flag-based attention DP divisor must survive malformed DP refresh even with enable_dp_attention=false"
    );
    assert_eq!(
        w1.metadata()
            .spec
            .labels
            .get("enable_dp_attention")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        w1.metadata().spec.labels.get("dp_size").map(String::as_str),
        Some("4")
    );

    // Repeated malformed refresh with window 256 still preserves divisor 4 -> 64 slots/rank.
    let (mut fresh2, rejected2) =
        track_rejected_dp_width(async { server_info_to_labels(&make_malformed(256.0)) }).await;
    assert!(rejected2);
    fresh2.insert(REJECTED_DP_WIDTH_MARKER.to_string(), "true".to_string());
    let mut refresh2 = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&w1), fresh2);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh2).await);
    let w2 = app_ctx
        .worker_registry
        .get_by_url(worker.url())
        .expect("rank stays registered");
    assert_eq!(w2.max_running_requests(), Some(64));
    assert!(!w2
        .metadata()
        .spec
        .labels
        .contains_key(REJECTED_DP_WIDTH_MARKER));
}

#[tokio::test]
async fn a_clean_refresh_withdrawing_dp_width_labels_drops_stale_divisor() {
    // Clean gRPC refresh withdrawing both dp_size and attn_dp_size drops stale attn_dp_size=4.
    let initial = labels_of(&[
        ("dp_size", "1"),
        ("attn_dp_size", "4"),
        ("enable_dp_attention", "false"),
        ("max_running_requests", "128"),
    ]);
    let discovered = smg_worker::workflow::labels_for_rank(&initial, Some((0, 4)), &HashMap::new());
    let grpc_rank = grpc_decode_worker(Some((0, 4)), discovered.clone(), discovered);
    assert_eq!(grpc_rank.max_running_requests(), Some(32));

    // Clean ZMQ refresh withdrawing attn_dp_size via zmq_client::refreshed_labels.
    let zmq_initial = labels_of(&[("attn_dp_size", "4"), ("max_num_seqs", "128")]);
    let zmq_discovered =
        smg_worker::workflow::labels_for_rank(&zmq_initial, Some((0, 4)), &HashMap::new());
    let zmq_rank: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/ts-rank")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Zmq)
            .dp_config(0, 4)
            .labels(zmq_discovered.clone())
            .discovered_labels(zmq_discovered.clone())
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert_eq!(zmq_rank.max_running_requests(), Some(32));

    let app_ctx = make_app_context(&[Arc::clone(&grpc_rank), Arc::clone(&zmq_rank)]);

    let clean_grpc = labels_of(&[
        ("enable_dp_attention", "false"),
        ("max_running_requests", "128"),
    ]);
    let mut refresh =
        make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&grpc_rank), clean_grpc);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let g1 = app_ctx
        .worker_registry
        .get_by_url(grpc_rank.url())
        .expect("grpc rank stays registered");
    assert_eq!(g1.max_running_requests(), Some(128));
    assert_eq!(g1.metadata().spec.labels.get("attn_dp_size"), None);

    use crate::routers::grpc::zmq_client;

    let clean_zmq =
        zmq_client::refreshed_labels(&zmq_discovered, labels_of(&[("max_num_seqs", "128")]));
    let mut zrefresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&zmq_rank), clean_zmq);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut zrefresh).await);
    let z1 = app_ctx
        .worker_registry
        .get_by_url(zmq_rank.url())
        .expect("zmq rank stays registered");
    assert_eq!(z1.max_running_requests(), Some(128));
    assert_eq!(z1.metadata().spec.labels.get("attn_dp_size"), None);
}

#[tokio::test]
async fn a_label_refresh_is_dropped_when_the_worker_changed_or_left_during_the_read() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-b:8000")
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels_of(&[("max_num_seqs", "256")]))
            .discovered_labels(labels_of(&[("max_num_seqs", "256")]))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let fresh = labels_of(&[("max_num_seqs", "8")]);

    let mut refresh =
        make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh.clone());
    let id = app_ctx
        .worker_registry
        .get_id_by_url("grpc://decode-b:8000")
        .unwrap();
    let patched: Arc<dyn Worker> = Arc::new(
        worker
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("a BasicWorker")
            .clone(),
    );
    assert!(app_ctx.worker_registry.replace(&id, patched));
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    assert_eq!(
        app_ctx
            .worker_registry
            .get_by_url("grpc://decode-b:8000")
            .unwrap()
            .max_running_requests(),
        Some(256),
        "a stale snapshot is not written back"
    );
    assert!(refresh.data.updated_workers.as_ref().unwrap().is_empty());

    // Removed during the read, and registered again at the same address: the refresh must neither
    // bring the old worker back nor touch the new one.
    let current = app_ctx
        .worker_registry
        .get_by_url("grpc://decode-b:8000")
        .unwrap();
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&current), fresh);
    let id = app_ctx
        .worker_registry
        .get_id_by_url("grpc://decode-b:8000")
        .unwrap();
    app_ctx.worker_registry.remove(&id);
    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode-b:8000")
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels_of(&[("max_num_seqs", "999")]))
            .status(WorkerStatus::Ready)
            .build(),
    );
    app_ctx.worker_registry.register(replacement).unwrap();
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    assert_eq!(
        app_ctx
            .worker_registry
            .get_by_url("grpc://decode-b:8000")
            .unwrap()
            .max_running_requests(),
        Some(999),
        "a worker registered again at the address keeps its own labels"
    );
    assert!(refresh.data.updated_workers.as_ref().unwrap().is_empty());
}

#[tokio::test]
async fn the_label_cap_holds_over_the_labels_the_step_merges() {
    let mut builder = BasicWorkerBuilder::new("http://full:8000").status(WorkerStatus::Ready);
    for i in 0..MAX_WORKER_LABELS {
        builder = builder.label(format!("k{i}"), "v");
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut over = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("k_new".to_string(), "v".to_string())]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut over)
        .await
        .expect_err("a 129th label at merge time");
    assert!(err.to_string().contains("129 labels on worker"), "{err}");
    let mut rewrite = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("k0".to_string(), "w".to_string())]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut rewrite).await);
}

#[tokio::test]
async fn an_update_of_labels_is_refused_for_a_worker_discovered_since_it_was_accepted() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8000")
            .status(WorkerStatus::Ready)
            .label(DISCOVERY_PROVIDER_LABEL, "kubernetes")
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut labels = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("env".to_string(), "prod".to_string())]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut labels)
        .await
        .expect_err("labels for a discovered worker");
    assert!(
        err.to_string()
            .contains("owned by the 'kubernetes' discovery provider"),
        "{err}"
    );
    let mut priority = make_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
    priority.data.config.labels = None;
    priority.data.config.priority = Some(3);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut priority).await);
    let updated = priority.data.updated_workers.expect("the updated worker");
    assert_eq!(updated[0].priority(), 3);
}

#[tokio::test]
async fn an_update_is_dropped_for_a_worker_replaced_or_removed_since_it_was_found() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8000")
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let registry = &app_ctx.worker_registry;
    let id = registry.get_id_by_url("http://w:8000").unwrap();
    let mut update = make_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
    update.data.config.labels = None;
    update.data.config.priority = Some(7);
    let discovered: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8000")
            .status(WorkerStatus::Ready)
            .label(DISCOVERY_PROVIDER_LABEL, "file")
            .build(),
    );
    assert!(registry.replace(&id, discovered));
    let err = UpdateWorkerPropertiesStep
        .execute(&mut update)
        .await
        .expect_err("the worker was replaced since it was found");
    assert!(err.to_string().contains("replaced or removed"), "{err}");
    let current = registry.get_by_url("http://w:8000").unwrap();
    assert_eq!(
        current.metadata().spec.labels.get(DISCOVERY_PROVIDER_LABEL),
        Some(&"file".to_string()),
        "the provider's registration stands"
    );
    assert_ne!(current.priority(), 7);

    let mut update = make_context(Arc::clone(&app_ctx), Arc::clone(&current), HashMap::new());
    update.data.config.labels = None;
    update.data.config.priority = Some(7);
    registry.remove(&id);
    UpdateWorkerPropertiesStep
        .execute(&mut update)
        .await
        .expect_err("the worker was removed since it was found");
    assert!(
        registry.get_by_url("http://w:8000").is_none(),
        "a removed worker is not brought back"
    );
}

#[tokio::test]
async fn a_draining_worker_is_put_back_into_service_by_no_other_writer() {
    use smg_worker::health::port::HealthSink;

    use crate::workflow::{
        data::WorkerRegistrationMode,
        steps::{create_worker_workflow_data, ActivateWorkersStep},
    };

    let url = "http://w:8000";
    let found: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&found));
    let registry = &app_ctx.worker_registry;
    let id = registry.get_id_by_url(url).unwrap();
    let queued = found.revision();
    registry.transition_status(&id, WorkerStatus::Draining);
    let status = || registry.get(&id).unwrap().status();

    // A status change moves no revision: a signal queued before the mark still matches.
    assert_eq!(registry.connected(&id, queued), None);
    assert_eq!(status(), WorkerStatus::Draining, "after the connect signal");

    let mut update = make_context(Arc::clone(&app_ctx), Arc::clone(&found), HashMap::new());
    UpdateWorkerPropertiesStep
        .execute(&mut update)
        .await
        .unwrap();
    assert_eq!(status(), WorkerStatus::Draining, "after the update");

    // The registration still holds the worker the update rebuilt under it.
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::CreateOnly,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![Arc::clone(&found)]);
    let mut registration = WorkflowContext::new(WorkflowInstanceId::new(), data);
    ActivateWorkersStep
        .execute(&mut registration)
        .await
        .unwrap();
    assert_eq!(status(), WorkerStatus::Draining, "after the activation");

    registry.register_or_replace_clearing_drain(Arc::new(BasicWorkerBuilder::new(url).build()));
    assert_eq!(status(), WorkerStatus::Pending, "after a registration");
}

#[tokio::test]
async fn an_activation_reaches_the_worker_an_update_rebuilt_since() {
    use smg_worker::registry::event::WorkerEvent;

    use crate::workflow::{
        data::WorkerRegistrationMode,
        steps::{create_worker_workflow_data, ActivateWorkersStep},
    };

    let url = "http://w:8000";
    let found: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Pending)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&found));
    let registry = &app_ctx.worker_registry;
    let id = registry.get_id_by_url(url).unwrap();

    let mut update = make_context(Arc::clone(&app_ctx), Arc::clone(&found), HashMap::new());
    UpdateWorkerPropertiesStep
        .execute(&mut update)
        .await
        .unwrap();
    let rebuilt = registry.get(&id).unwrap();
    assert!(
        !Arc::ptr_eq(&rebuilt, &found),
        "the update rebuilt the worker"
    );
    assert_eq!(rebuilt.status(), WorkerStatus::Pending, "after the update");

    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::CreateOnly,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    data.actual_workers = Some(vec![Arc::clone(&found)]);
    let mut registration = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let mut events = registry.subscribe_events();
    ActivateWorkersStep
        .execute(&mut registration)
        .await
        .unwrap();
    assert_eq!(
        rebuilt.status(),
        WorkerStatus::Ready,
        "after the activation"
    );
    let published = std::iter::from_fn(|| events.try_recv().ok()).find_map(|event| match event {
        WorkerEvent::StatusChanged {
            worker_id,
            old_status,
            new_status,
            ..
        } => Some((worker_id, old_status, new_status)),
        _ => None,
    });
    assert_eq!(
        published,
        Some((id, WorkerStatus::Pending, WorkerStatus::Ready)),
        "the activation is published"
    );
}

#[tokio::test]
async fn a_registration_over_a_draining_worker_serves_again_and_outlives_the_removal() {
    use smg_worker::workflow::RemoveFromWorkerRegistryStep;

    use crate::workflow::{
        data::WorkerRegistrationMode,
        steps::{
            create_worker_removal_workflow_data, create_worker_workflow_data, ActivateWorkersStep,
            RegisterWorkersStep,
        },
    };

    let url = "http://w:8000";
    let found: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&found));
    let registry = &app_ctx.worker_registry;
    let id = registry.get_id_by_url(url).unwrap();
    let pinned = found.revision();
    registry.transition_status(&id, WorkerStatus::Draining);
    let status = || registry.get(&id).unwrap().status();

    let listed: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Discovery,
    );
    data.actual_workers = Some(vec![Arc::clone(&listed)]);
    let mut registration = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RegisterWorkersStep
        .execute(&mut registration)
        .await
        .unwrap();
    assert_eq!(status(), WorkerStatus::Pending, "after the registration");
    ActivateWorkersStep
        .execute(&mut registration)
        .await
        .unwrap();
    assert_eq!(status(), WorkerStatus::Ready, "after its activation");

    let mut data = create_worker_removal_workflow_data(
        url.to_string(),
        Some(HashMap::from([(id.as_str().to_string(), Some(pinned))])),
        Arc::clone(&app_ctx),
        WorkerJobAsker::Discovery,
    );
    data.worker_urls = vec![url.to_string()];
    data.actual_workers_to_remove = Some(vec![Arc::clone(&found)]);
    let mut removal = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RemoveFromWorkerRegistryStep
        .execute(&mut removal)
        .await
        .unwrap();
    let standing = registry.get(&id).expect("the removal leaves the worker");
    assert!(
        Arc::ptr_eq(&standing, &listed),
        "the worker under the id is the registration's"
    );
    assert_eq!(standing.status(), WorkerStatus::Ready, "after the removal");
}

#[tokio::test]
async fn pd_update_preserves_connector_and_pair_descriptor() {
    for (connector, mode, protocol, transport, pair_key, expected_mode) in [
        (
            "MooncakeConnector",
            ConnectionMode::Http,
            None,
            "mooncake",
            "vllm/mooncake/page=16",
            KvConnectorMode::Mooncake {
                host: "prefill".to_string(),
                port: 9123,
                engine_id: Some("engine-1_dp1".to_string()),
            },
        ),
        (
            "NixlConnector",
            ConnectionMode::Grpc,
            Some("cluster-blue"),
            "nixl",
            "cluster-blue",
            KvConnectorMode::Nixl,
        ),
    ] {
        let mut spec = WorkerSpec::new("http://prefill:8000");
        spec.worker_type = WorkerType::Prefill;
        spec.runtime_type = RuntimeType::Vllm;
        spec.connection_mode = mode;
        spec.kv_connector = Some(connector.to_string());
        spec.kv_role = Some("kv_producer".to_string());
        spec.kv_engine_id = Some("engine-1".to_string());
        spec.bootstrap_port = Some(9123);
        spec.pairing_protocol = protocol.map(str::to_string);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .dp_config(1, 2)
                .label("block_size", "16")
                .label("tier", "silver")
                .label("max_num_seqs", "256")
                .priority(2)
                .cost(1.5)
                .health_config(HealthCheckConfig {
                    timeout_secs: 3,
                    check_interval_secs: 11,
                    ..Default::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = make_context(
            Arc::clone(&app_ctx),
            Arc::clone(&worker),
            HashMap::from([
                ("tier".to_string(), "gold".to_string()),
                ("max_running_requests".to_string(), "512".to_string()),
            ]),
        );
        ctx.data.config.priority = Some(9);
        ctx.data.config.health = Some(HealthCheckUpdate {
            timeout_secs: Some(7),
            ..Default::default()
        });

        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url("http://prefill:8000@1")
            .expect("worker stays registered");
        assert!(Arc::ptr_eq(
            &updated,
            &ctx.data.updated_workers.as_ref().unwrap()[0]
        ));
        assert_eq!(updated.base_url(), "http://prefill:8000");
        assert_eq!(updated.url(), "http://prefill:8000@1");
        assert_eq!(updated.dp_rank(), Some(1));
        assert_eq!(updated.dp_size(), Some(2));
        assert_eq!(
            updated.metadata().spec.kv_role.as_deref(),
            Some("kv_producer")
        );
        assert_eq!(connector_mode_for_worker(updated.as_ref()), expected_mode);
        assert_eq!(updated.pd_pairing().transport(), Some(transport));
        assert_eq!(updated.pd_pairing().explicit(), protocol);
        assert_eq!(updated.pd_pairing().key(), pair_key);
        assert_eq!(updated.metadata().spec.labels["tier"], "gold");
        assert_eq!(updated.metadata().spec.labels["block_size"], "16");
        assert_eq!(
            updated.metadata().spec.labels["max_running_requests"],
            "512"
        );
        assert_eq!(updated.metadata().spec.labels.get("max_num_seqs"), None);
        assert_eq!(updated.max_running_requests(), Some(512));
        assert_eq!(updated.priority(), 9);
        assert_eq!(updated.cost(), 1.5);
        assert_eq!(updated.metadata().health_config.timeout_secs, 7);
        assert_eq!(updated.metadata().health_config.check_interval_secs, 11);
        assert_eq!(updated.status(), WorkerStatus::Ready);
    }
}

/// A PATCH rebuilds the worker; the breaker's config and live state must come through, or a worker
/// the breaker took out of rotation is silently re-armed.
#[tokio::test]
async fn update_keeps_the_circuit_breaker_config_and_state() {
    let config = CircuitBreakerConfig {
        failure_threshold: 2,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(7),
        window_duration: Duration::from_secs(9),
    };
    assert_ne!(config, CircuitBreakerConfig::default());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://worker:8000")
            .worker_type(WorkerType::Regular)
            .circuit_breaker_config(config.clone())
            .status(WorkerStatus::Ready)
            .build(),
    );
    worker.record_circuit_breaker_outcome(false);
    worker.record_circuit_breaker_outcome(false);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(app_ctx, Arc::clone(&worker), HashMap::new());
    UpdateWorkerPropertiesStep.execute(&mut ctx).await.unwrap();

    let updated = &ctx.data.updated_workers.as_ref().unwrap()[0];
    let basic = updated.as_any().downcast_ref::<BasicWorker>().unwrap();
    assert_eq!(basic.circuit_breaker_config(), config);
    assert_eq!(updated.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn pd_update_retains_live_kv_engine_state() {
    for current_id in [Some("engine-current"), None] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:8000")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector("MooncakeConnector")
                .kv_engine_id("engine-initial")
                .bootstrap_port(Some(9123))
                .status(WorkerStatus::Ready)
                .build(),
        );
        worker.refresh_kv_engine_id(current_id.map(str::to_string));
        worker.set_kv_engine_id_confirmed(false);
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = make_context(app_ctx, Arc::clone(&worker), HashMap::new());

        UpdateWorkerPropertiesStep.execute(&mut ctx).await.unwrap();

        let updated = &ctx.data.updated_workers.as_ref().unwrap()[0];
        assert_eq!(updated.kv_engine_id().as_deref(), current_id);
        assert!(!updated.kv_engine_id_confirmed());

        worker.refresh_kv_engine_id(Some("engine-late".to_string()));
        worker.set_kv_engine_id_confirmed(true);
        assert_eq!(updated.kv_engine_id().as_deref(), Some("engine-late"));
        assert!(updated.kv_engine_id_confirmed());
        assert_eq!(
            connector_mode_for_worker(updated.as_ref()),
            KvConnectorMode::Mooncake {
                host: "prefill".to_string(),
                port: 9123,
                engine_id: Some("engine-late".to_string()),
            }
        );
    }
}

/// A label-only PATCH must not disturb a ZMQ worker's transport: the engine handshakes once at its
/// own startup, so losing the connected client would black-hole every request.
#[tokio::test]
async fn zmq_update_preserves_transport_state_and_the_live_client() {
    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));

    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10)
        ),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let _engine = engine.expect("mock engine");
    let client: Arc<dyn EngineConnection> =
        Arc::new(BackendClient::Zmq(client.expect("adapter connect")));

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ep("ts0.ipc"))
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .zmq_handshake_address(handshake.clone())
            .zmq_engine_group(2)
            .zmq_startup_timeout(Duration::from_secs(7200))
            .health_config(HealthCheckConfig::default())
            .overload(OverloadUpdate {
                waiting_requests: Some(8),
                token_usage: None,
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    let old = worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("BasicWorker");
    old.engine_connection
        .load_full()
        .set(Arc::clone(&client))
        .ok()
        .expect("cell empty");

    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("tier".to_string(), "gold".to_string())]),
    );

    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = ctx.data.updated_workers.as_ref().expect("updated workers");
    assert_eq!(updated.len(), 1);
    let new = updated[0]
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("BasicWorker");

    assert_eq!(
        new.metadata().spec.labels.get("tier"),
        Some(&"gold".to_string())
    );
    assert_eq!(
        new.metadata().zmq_startup_timeout,
        Duration::from_secs(7200),
        "the ZMQ startup bound survives the update"
    );
    assert_eq!(
        new.metadata().spec.zmq_handshake_address.as_deref(),
        Some(handshake.as_str())
    );
    assert_eq!(new.metadata().zmq_engine_count(), Some(2));
    assert_eq!(new.metadata().spec.overload.waiting_requests, Some(8));
    assert_eq!(new.metadata().overload.waiting_requests, Some(8));
    assert!(
        new.connect_signal_tx.is_some(),
        "ZMQ promotion stays event-driven after an update"
    );

    let adopted = new
        .engine_connection
        .load_full()
        .get()
        .cloned()
        .expect("replacement must inherit the connected client");
    assert!(Arc::ptr_eq(&adopted, &client));
    assert_eq!(new.status(), WorkerStatus::Ready);

    assert!(old.http_client.cell_is_empty());
    assert!(new.http_client.cell_is_empty());
}

async fn zmq_worker_with_its_link(
    max_model_len: u64,
    recorded: HashMap<String, String>,
    by_hand: HashMap<String, String>,
) -> (
    Arc<dyn Worker>,
    Arc<dyn EngineConnection>,
    MockEngine,
    tempfile::TempDir,
) {
    use engine_zmq_client::protocol::handshake::EngineCoreReadyResponse;

    let dir = tempfile::tempdir().unwrap();
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let ready = EngineCoreReadyResponse {
        max_model_len,
        ..default_ready_response()
    };
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            EosTokenIds::default(),
            RuntimeType::Vllm,
            Duration::from_secs(10)
        ),
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
    );
    let engine = engine.expect("mock engine");
    let client: Arc<dyn EngineConnection> =
        Arc::new(BackendClient::Zmq(client.expect("adapter connect")));
    let mut labels = recorded.clone();
    labels.extend(by_hand);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ep("ts0.ipc"))
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Vllm)
            .zmq_handshake_address(handshake)
            .model(ModelCard::new("m"))
            .labels(labels)
            .discovered_labels(recorded)
            .status(WorkerStatus::Ready)
            .build(),
    );
    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("BasicWorker")
        .engine_connection
        .load_full()
        .set(Arc::clone(&client))
        .ok()
        .expect("cell empty");
    (worker, client, engine, dir)
}

#[tokio::test]
async fn a_zmq_refresh_gives_the_card_the_handshake_window() {
    use crate::workflow::steps::local::RediscoverLabelsStep;

    let recorded = HashMap::from([(
        "constrained_decoding_start".to_string(),
        "first_token".to_string(),
    )]);
    let (worker, client, _engine, _dir) =
        zmq_worker_with_its_link(4096, recorded, HashMap::new()).await;
    assert_eq!(
        worker.context_length("m"),
        None,
        "registration read no window"
    );

    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
    ctx.data.config.labels = None;
    ctx.data.refresh_discovered_labels = true;
    step_succeeds(RediscoverLabelsStep.execute(&mut ctx).await);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = ctx.data.updated_workers.as_ref().expect("updated workers");
    assert_eq!(updated.len(), 1);
    assert_eq!(
        updated[0].context_length("m"),
        Some(4096),
        "the card carries the handshake window"
    );
    let labels = &updated[0].metadata().spec.labels;
    assert_eq!(
        labels.get("max_context_length").map(String::as_str),
        Some("4096")
    );
    assert_eq!(
        labels.get("constrained_decoding_start").map(String::as_str),
        Some("first_token"),
        "what registration recorded stays"
    );
    let new = updated[0]
        .as_any()
        .downcast_ref::<BasicWorker>()
        .expect("BasicWorker");
    let adopted = new
        .engine_connection
        .load_full()
        .get()
        .cloned()
        .expect("replacement must inherit the connected client");
    assert!(Arc::ptr_eq(&adopted, &client), "the live link is kept");
}

#[tokio::test]
async fn a_zmq_refresh_keeps_the_window_the_operator_set() {
    use crate::workflow::steps::local::RediscoverLabelsStep;

    let recorded = HashMap::from([(
        "constrained_decoding_start".to_string(),
        "first_token".to_string(),
    )]);
    let by_hand = HashMap::from([("max_model_len".to_string(), "2048".to_string())]);
    let (worker, _client, _engine, _dir) = zmq_worker_with_its_link(4096, recorded, by_hand).await;

    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
    ctx.data.config.labels = None;
    ctx.data.refresh_discovered_labels = true;
    step_succeeds(RediscoverLabelsStep.execute(&mut ctx).await);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = ctx.data.updated_workers.clone().unwrap_or_default();
    let after = updated
        .first()
        .cloned()
        .unwrap_or_else(|| Arc::clone(&worker));
    let labels = &after.metadata().spec.labels;
    assert_eq!(
        labels.get("max_context_length"),
        None,
        "the handshake's figure is not added beside the operator's limit"
    );
    assert_eq!(
        labels.get("max_model_len").map(String::as_str),
        Some("2048")
    );
    assert!(
        updated.is_empty(),
        "nothing changed: the worker is kept as it is"
    );
}

/// An HTTP worker's replacement must adopt the same shared client, or it detaches from the
/// worker-client cache entry the old worker keeps alive.
#[tokio::test]
async fn http_update_adopts_the_materialized_shared_client() {
    let client = Arc::new(http_client());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .http_client(Arc::clone(&client))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(app_ctx, Arc::clone(&worker), HashMap::new());

    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = &ctx.data.updated_workers.as_ref().expect("updated workers")[0];
    let adopted = updated
        .http_client_handle_if_initialized()
        .expect("materialized client is adopted");
    assert!(Arc::ptr_eq(&adopted, &client));
}

#[tokio::test]
async fn http_update_preserves_http2() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w:8080")
            .http_client(Arc::new(http_client()))
            .http2(true)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(app_ctx, Arc::clone(&worker), HashMap::new());

    UpdateWorkerPropertiesStep.execute(&mut ctx).await.unwrap();

    let updated = &ctx.data.updated_workers.as_ref().expect("updated workers")[0];
    assert!(updated.http2());
}

#[tokio::test]
async fn a_worker_over_the_cap_takes_updates_that_add_no_key() {
    let mut builder = BasicWorkerBuilder::new("http://over:8000").status(WorkerStatus::Ready);
    for i in 0..MAX_WORKER_LABELS + 20 {
        builder = builder.label(format!("k{i}"), "v");
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut priority = make_context(Arc::clone(&app_ctx), Arc::clone(&worker), HashMap::new());
    priority.data.config.labels = None;
    priority.data.config.priority = Some(7);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut priority).await);
    let mut rewrite = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("k3".to_string(), "w".to_string())]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut rewrite).await);
    let mut adds = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        HashMap::from([("k_new".to_string(), "v".to_string())]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut adds)
        .await
        .expect_err("a new key on a worker over the cap");
    assert!(
        err.to_string().contains("149 labels on worker") && err.to_string().contains("1 new"),
        "{err}"
    );
}

#[tokio::test]
async fn a_refused_rank_leaves_no_partial_update_behind() {
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://rank:8000")
            .dp_config(0, 2)
            .status(WorkerStatus::Ready)
            .label("k0", "v")
            .build(),
    );
    let mut builder = BasicWorkerBuilder::new("http://rank:8000")
        .dp_config(1, 2)
        .status(WorkerStatus::Ready);
    for i in 0..MAX_WORKER_LABELS {
        builder = builder.label(format!("k{i}"), "v");
    }
    let second: Arc<dyn Worker> = Arc::new(builder.build());
    let app_ctx = make_app_context(&[Arc::clone(&first), Arc::clone(&second)]);
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: Some(HashMap::from([("k_new".to_string(), "v".to_string())])),
            api_key: None,
            health: None,
        },
        worker_url: "http://rank:8000".to_string(),
        app_context: Some(Arc::clone(&app_ctx)),
        workers_to_update: Some(vec![Arc::clone(&first), Arc::clone(&second)]),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot_of(
            &app_ctx,
            &[Arc::clone(&first), Arc::clone(&second)],
        )),
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let err = UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .expect_err("the second rank refuses the merge");
    assert!(err.to_string().contains("http://rank:8000@1"), "{err}");
    let kept = app_ctx
        .worker_registry
        .get_by_url("http://rank:8000@0")
        .expect("the first rank is still registered");
    assert!(
        !kept.metadata().spec.labels.contains_key("k_new"),
        "the first rank was not updated before the second was checked"
    );
}

/// A worker as registration builds it: its card derived from the spec and
/// the labels, the labels on the worker.
fn registered(spec: WorkerSpec, labels: HashMap<String, String>) -> Arc<dyn Worker> {
    registered_worker(spec, labels, HashMap::new())
}

fn discovered(spec: WorkerSpec, labels: HashMap<String, String>) -> Arc<dyn Worker> {
    registered_worker(spec, labels.clone(), labels)
}

/// A worker as registration builds it: the model card derived from the
/// labels, with `discovered_labels` as the record of what discovery read.
fn registered_worker(
    spec: WorkerSpec,
    labels: HashMap<String, String>,
    discovered_labels: HashMap<String, String>,
) -> Arc<dyn Worker> {
    use smg_worker::workflow::{build_model_card, resolve_model_id};
    let model_id = resolve_model_id(&spec, &labels).to_string();
    let card = build_model_card(&model_id, &spec, &labels, &HashMap::new());
    Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .model(card)
            .labels(labels)
            .discovered_labels(discovered_labels)
            .status(WorkerStatus::Ready)
            .build(),
    )
}

/// The card registration derived from the engine's provisional read
/// follows a refresh as it follows a label update: a worker registered
/// while its engine was still loading reads with the engine's final
/// context window and vision flag once the refresh lands.
#[tokio::test]
async fn a_label_refresh_re_derives_the_model_card_from_the_engines_labels() {
    let worker = discovered(
        WorkerSpec::new("http://w:8000"),
        labels_of(&[("served_model_name", "m"), ("max_model_len", "4096")]),
    );
    assert_eq!(
        worker.context_length("m"),
        Some(4096),
        "as registered from the provisional read"
    );
    assert!(!worker.models().remove(0).model_type.supports_vision());
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let fresh = labels_of(&[
        ("served_model_name", "m"),
        ("max_model_len", "32768"),
        ("supports_vision", "true"),
    ]);
    let mut refresh =
        make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh.clone());
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);

    let rebuilt = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("the worker stays registered");
    assert_eq!(
        rebuilt.context_length("m"),
        Some(32768),
        "the context window follows the engine's final read"
    );
    let card = rebuilt.models().remove(0);
    assert_eq!(card.id, "m", "the id stays");
    assert!(
        card.model_type.supports_vision(),
        "the vision flag follows the engine's final read"
    );
    assert_eq!(*rebuilt.metadata().discovered_labels, fresh);
    assert_eq!(rebuilt.status(), WorkerStatus::Ready);
}

/// The card registration derived from the labels follows a label update:
/// the context window, the model type and architectures, the tokenizer
/// path and the vision flag, so request validation and routing see what
/// the worker's labels show. The card's id is the worker's identity in
/// the registry and stays.
#[tokio::test]
async fn the_model_card_follows_a_label_update() {
    let worker = registered(
        WorkerSpec::new("http://w:8000"),
        labels_of(&[
            ("served_model_name", "m"),
            ("max_model_len", "4096"),
            ("model_type", "llama"),
            ("architectures", r#"["LlamaForCausalLM"]"#),
        ]),
    );
    assert_eq!(worker.context_length("m"), Some(4096), "as registered");
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[
            ("served_model_name", "other"),
            ("max_model_len", "8192"),
            ("model_type", "qwen3"),
            ("architectures", r#"["Qwen3ForCausalLM"]"#),
            ("supports_vision", "true"),
            ("tokenizer_path", "/models/m"),
        ]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("worker stays registered");
    assert_eq!(
        updated.context_length("m"),
        Some(8192),
        "the context window follows the label"
    );
    let card = updated.models().remove(0);
    assert_eq!(card.id, "m", "the id stays");
    assert_eq!(card.hf_model_type.as_deref(), Some("qwen3"));
    assert_eq!(card.architectures, ["Qwen3ForCausalLM"]);
    assert_eq!(card.tokenizer_path.as_deref(), Some("/models/m"));
    assert!(card.model_type.supports_vision());
    assert_eq!(updated.metadata().spec.labels["max_model_len"], "8192");
    assert_eq!(app_ctx.worker_registry.get_by_model("m").len(), 1);
}

#[tokio::test]
async fn a_card_value_set_by_hand_stands_over_a_label_update() {
    let mut spec = WorkerSpec::new("http://w:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m").with_context_length(2048)));
    let worker = registered(spec, labels_of(&[("max_model_len", "4096")]));
    assert_eq!(worker.context_length("m"), Some(2048), "as registered");
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut ctx = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[("max_model_len", "8192")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("worker stays registered");
    assert_eq!(updated.context_length("m"), Some(2048), "set by hand");
    assert_eq!(updated.metadata().spec.labels["max_model_len"], "8192");
}

#[tokio::test]
async fn a_parser_override_from_a_label_update_must_be_known() {
    let worker = registered(
        WorkerSpec::new("http://w:8000"),
        labels_of(&[("served_model_name", "m")]),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let mut unknown = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[("tool_parser", "definitely-not-a-parser")]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut unknown)
        .await
        .expect_err("an unknown parser override");
    assert!(err.to_string().contains("definitely-not-a-parser"), "{err}");
    let kept = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("worker stays registered");
    assert!(Arc::ptr_eq(&kept, &worker), "the worker was left as it was");

    let mut known = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[("tool_parser", "json")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut known).await);
    let updated = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("worker stays registered");
    assert_eq!(
        updated.models().remove(0).tool_parser.as_deref(),
        Some("json")
    );
}

#[tokio::test]
async fn a_refreshed_parser_name_with_a_control_character_is_refused() {
    for label in ["tool_parser", "reasoning_parser"] {
        let worker = discovered(
            WorkerSpec::new("http://w:8000"),
            labels_of(&[("served_model_name", "m")]),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let fresh = labels_of(&[("served_model_name", "m"), (label, "p\nINJECTED")]);
        let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);

        let err = UpdateWorkerPropertiesStep
            .execute(&mut refresh)
            .await
            .expect_err("the reported name is refused");
        assert_eq!(
            err.to_string(),
            format!(
                "Step failed: update_worker_properties - models[].{label} must not contain \
                 control characters"
            )
        );
        let kept = app_ctx
            .worker_registry
            .get_by_url("http://w:8000")
            .expect("the worker stays registered");
        assert!(Arc::ptr_eq(&kept, &worker), "the worker was left as it was");
    }
}

#[tokio::test]
async fn a_refreshed_decoding_policy_with_a_control_character_is_refused() {
    let worker = discovered(
        WorkerSpec::new("http://w:8000"),
        labels_of(&[("served_model_name", "m")]),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let fresh = labels_of(&[
        ("served_model_name", "m"),
        ("constrained_decoding", "sometimes\nINJECTED"),
    ]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);

    let err = UpdateWorkerPropertiesStep
        .execute(&mut refresh)
        .await
        .expect_err("the reported value is refused");
    assert_eq!(
        err.to_string(),
        "Step failed: update_worker_properties - Worker http://w:8000: \
         constrained_decoding must not contain control characters"
    );
    let kept = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("the worker stays registered");
    assert!(Arc::ptr_eq(&kept, &worker), "the worker was left as it was");
}

#[tokio::test]
async fn an_external_workers_cards_are_left_as_they_are() {
    for cards in [
        vec![ModelCard::new("a")],
        vec![ModelCard::new("a"), ModelCard::new("b")],
    ] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://api.example.com/v1")
                .runtime_type(RuntimeType::External)
                .models(cards.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = make_context(
            Arc::clone(&app_ctx),
            Arc::clone(&worker),
            labels_of(&[
                ("is_embedding", "true"),
                ("model_type", "chat"),
                ("max_model_len", "8192"),
            ]),
        );
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url("https://api.example.com/v1")
            .expect("worker stays registered");
        assert_eq!(updated.models().len(), cards.len());
        for card in updated.models() {
            assert_eq!(card.model_type, ModelType::LLM, "{}", card.id);
            assert_eq!(card.hf_model_type, None, "{}", card.id);
            assert_eq!(card.context_length, None, "{}", card.id);
        }
        assert_eq!(updated.metadata().spec.labels["max_model_len"], "8192");
    }
}

#[tokio::test]
async fn a_conflicting_parser_override_from_a_label_update_is_warned_about() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let peer = registered(
        WorkerSpec::new("http://peer:8000"),
        labels_of(&[("served_model_name", "m"), ("tool_parser", "json")]),
    );
    let worker = registered(
        WorkerSpec::new("http://w:8000"),
        labels_of(&[("served_model_name", "m"), ("tool_parser", "json")]),
    );
    let app_ctx = make_app_context(&[Arc::clone(&peer), Arc::clone(&worker)]);
    let mut ctx = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        labels_of(&[("tool_parser", "steptml")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);
    assert!(logs.contain("conflicting parser overrides"));
    assert!(logs.contain("existing_worker=\"http://peer:8000\""));
    assert!(!logs.contain("existing_worker=\"http://w:8000\""));
    let updated = app_ctx
        .worker_registry
        .get_by_url("http://w:8000")
        .expect("worker stays registered");
    assert_eq!(
        updated.models().remove(0).tool_parser.as_deref(),
        Some("steptml")
    );
}

#[tokio::test]
async fn a_refresh_fills_the_fields_an_empty_registration_label_left_unset() {
    use openai_protocol::worker::WorkerModels;
    use smg_worker::workflow::{CreateLocalWorkerStep, WorkerKind};

    use crate::workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data};

    let app_ctx = make_app_context(&[]);
    let mut spec = WorkerSpec::new("http://worker:8000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.labels = labels_of(&[("kv_role", "")]);
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    let mut registration = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep
            .execute(&mut registration)
            .await
            .unwrap(),
        StepResult::Success
    );
    let worker = Arc::clone(&registration.data.actual_workers.as_ref().unwrap()[0]);
    assert_eq!(
        worker.metadata().spec.kv_role,
        None,
        "an empty label value registers no role"
    );
    assert!(!worker.metadata().spec.labels.contains_key("kv_role"));
    app_ctx
        .worker_registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");

    let fresh = labels_of(&[
        ("kv_connector", "MooncakeConnector"),
        ("kv_role", "kv_consumer"),
    ]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx
        .worker_registry
        .get_by_url("http://worker:8000")
        .expect("the worker stays registered");
    assert_eq!(
        rebuilt.metadata().spec.kv_role.as_deref(),
        Some("kv_consumer"),
        "the refresh fills the role the empty label left unset"
    );
    assert_eq!(
        rebuilt.metadata().spec.kv_connector.as_deref(),
        Some("MooncakeConnector")
    );
    assert!(!rebuilt.metadata().spec.labels.contains_key("kv_role"));
}

fn grpc_worker_a_grammar_reaches(
    url: &str,
    labels: HashMap<String, String>,
    discovered: HashMap<String, String>,
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(labels)
            .discovered_labels(discovered)
            .status(WorkerStatus::Ready)
            .build(),
    )
}

async fn refreshed_with(
    app_ctx: &Arc<AppContext>,
    url: &str,
    fresh: &HashMap<String, String>,
) -> Arc<dyn Worker> {
    let worker = app_ctx
        .worker_registry
        .get_by_url(url)
        .expect("the worker is registered");
    let mut refresh = make_refresh_context(Arc::clone(app_ctx), worker, fresh.clone());
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    app_ctx
        .worker_registry
        .get_by_url(url)
        .expect("the worker stays registered")
}

fn grammar_start_warnings(lines: &[&str]) -> usize {
    lines
        .iter()
        .filter(|line| line.contains("names no constrained_decoding_start label"))
        .count()
}

#[tokio::test]
async fn a_label_refresh_warns_once_of_a_grammar_start_the_engine_stops_naming() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const URL: &str = "grpc://start-lost:9000";
    const START: &str = "constrained_decoding_start";
    let named = labels_of(&[("page_size", "128"), (START, "after_reasoning")]);
    let worker = grpc_worker_a_grammar_reaches(URL, named.clone(), named);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let silent = labels_of(&[("page_size", "128")]);

    let rebuilt = refreshed_with(&app_ctx, URL, &silent).await;
    assert!(!rebuilt.metadata().spec.labels.contains_key(START));
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        1 => Ok(()),
        n => Err(format!(
            "one warning at the refresh that takes the start, not {n}"
        )),
    });

    refreshed_with(&app_ctx, URL, &silent).await;
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        1 => Ok(()),
        n => Err(format!(
            "the same report again adds no warning, yet {n} stand"
        )),
    });

    let names_one = labels_of(&[("page_size", "128"), (START, "first_token")]);
    let rebuilt = refreshed_with(&app_ctx, URL, &names_one).await;
    assert_eq!(
        rebuilt
            .metadata()
            .spec
            .labels
            .get(START)
            .map(String::as_str),
        Some("first_token")
    );
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        1 => Ok(()),
        n => Err(format!(
            "a report that names a start adds no warning, yet {n} stand"
        )),
    });
}

#[tokio::test]
async fn a_worker_registered_unread_is_warned_at_its_first_refresh_without_a_grammar_start() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const URL: &str = "grpc://unread:9000";
    let worker = grpc_worker_a_grammar_reaches(URL, HashMap::new(), HashMap::new());
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let silent = labels_of(&[("page_size", "128")]);

    let rebuilt = refreshed_with(&app_ctx, URL, &silent).await;
    assert_eq!(*rebuilt.metadata().discovered_labels, silent);
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        1 => Ok(()),
        n => Err(format!(
            "one warning at the first refresh that names no start, not {n}"
        )),
    });

    refreshed_with(&app_ctx, URL, &silent).await;
    refreshed_with(&app_ctx, URL, &labels_of(&[("page_size", "256")])).await;
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        1 => Ok(()),
        n => Err(format!(
            "a later refresh of the same state adds no warning, yet {n} stand"
        )),
    });
}

#[tokio::test]
async fn a_dropped_label_refresh_does_not_warn_of_a_grammar_start() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const URL: &str = "grpc://start-kept:9000";
    const START: &str = "constrained_decoding_start";
    let named = labels_of(&[("page_size", "128"), (START, "after_reasoning")]);
    let worker = grpc_worker_a_grammar_reaches(URL, named.clone(), named);
    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let silent = labels_of(&[("page_size", "128")]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), silent);
    let id = app_ctx.worker_registry.get_id_by_url(URL).unwrap();
    let patched: Arc<dyn Worker> = Arc::new(
        worker
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("a BasicWorker")
            .clone(),
    );
    assert!(app_ctx.worker_registry.replace(&id, patched));
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let kept = app_ctx
        .worker_registry
        .get_by_url(URL)
        .expect("the worker stays registered");
    assert_eq!(
        kept.metadata().spec.labels.get(START).map(String::as_str),
        Some("after_reasoning"),
        "a stale snapshot is not written back"
    );
    logs.assert(|lines: &[&str]| match grammar_start_warnings(lines) {
        0 => Ok(()),
        n => Err(format!("a dropped refresh wrote {n} warnings")),
    });
}

#[tokio::test]
async fn discovered_bootstrap_port_follows_refresh_and_respects_configured_port() {
    const URL: &str = "http://prefill-port-refresh:8000";
    let initial = labels_of(&[
        ("served_model_name", "m"),
        ("disaggregation_bootstrap_port", "8999"),
    ]);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Prefill)
            .labels(initial.clone())
            .discovered_labels(initial)
            .build(),
    );
    assert_eq!(worker.bootstrap_port(), Some(8999));
    assert_eq!(worker.metadata().spec.bootstrap_port, None);

    let app_ctx = make_app_context(std::slice::from_ref(&worker));
    let restarted = labels_of(&[
        ("served_model_name", "m"),
        ("disaggregation_bootstrap_port", "9001"),
    ]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), Arc::clone(&worker), restarted);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let updated = app_ctx.worker_registry.get_by_url(URL).unwrap();
    assert_eq!(updated.bootstrap_port(), Some(9001));
    assert_eq!(updated.metadata().spec.bootstrap_port, None);

    let mut bad = make_context(
        Arc::clone(&app_ctx),
        Arc::clone(&updated),
        labels_of(&[("disaggregation_bootstrap_port", "70000")]),
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut bad)
        .await
        .expect_err("invalid operator bootstrap port label must fail");
    assert!(err.to_string().contains("disaggregation_bootstrap_port"));
    assert_eq!(
        app_ctx
            .worker_registry
            .get_by_url(URL)
            .unwrap()
            .bootstrap_port(),
        Some(9001)
    );

    const MISSING_URL: &str = "http://prefill-port-missing:8000";
    let missing: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(MISSING_URL)
            .worker_type(WorkerType::Prefill)
            .labels(labels_of(&[("served_model_name", "m")]))
            .build(),
    );
    assert_eq!(missing.bootstrap_port(), None);
    let app_ctx_missing = make_app_context(std::slice::from_ref(&missing));
    let discovered = labels_of(&[
        ("served_model_name", "m"),
        ("disaggregation_bootstrap_port", "8999"),
    ]);
    let mut first_refresh = make_refresh_context(
        Arc::clone(&app_ctx_missing),
        Arc::clone(&missing),
        discovered,
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut first_refresh).await);
    assert_eq!(
        app_ctx_missing
            .worker_registry
            .get_by_url(MISSING_URL)
            .unwrap()
            .bootstrap_port(),
        Some(8999)
    );

    const PINNED_URL: &str = "http://prefill-port-pinned:8000";
    let pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(PINNED_URL)
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(9100))
            .labels(labels_of(&[
                ("served_model_name", "m"),
                ("disaggregation_bootstrap_port", "8999"),
            ]))
            .discovered_labels(labels_of(&[
                ("served_model_name", "m"),
                ("disaggregation_bootstrap_port", "8999"),
            ]))
            .build(),
    );
    let app_ctx_pinned = make_app_context(std::slice::from_ref(&pinned));
    let mut pinned_refresh = make_refresh_context(
        Arc::clone(&app_ctx_pinned),
        Arc::clone(&pinned),
        labels_of(&[
            ("served_model_name", "m"),
            ("disaggregation_bootstrap_port", "9001"),
        ]),
    );
    step_succeeds(
        UpdateWorkerPropertiesStep
            .execute(&mut pinned_refresh)
            .await,
    );
    assert_eq!(
        app_ctx_pinned
            .worker_registry
            .get_by_url(PINNED_URL)
            .unwrap()
            .bootstrap_port(),
        Some(9100)
    );
}

async fn created_local_worker(
    app_ctx: &Arc<AppContext>,
    url: &str,
    own: Option<ModelCard>,
    discovered: &[(&str, &str)],
) -> Arc<dyn Worker> {
    use openai_protocol::worker::WorkerModels;
    use smg_worker::workflow::{CreateLocalWorkerStep, WorkerKind};

    use crate::workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data};

    let mut spec = WorkerSpec::new(url);
    if let Some(card) = own {
        spec.models = WorkerModels::Single(Box::new(card));
    }
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(app_ctx),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    data.discovered_labels = labels_of(discovered);
    let mut registration = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep
            .execute(&mut registration)
            .await
            .unwrap(),
        StepResult::Success
    );
    Arc::clone(&registration.data.actual_workers.as_ref().unwrap()[0])
}

#[tokio::test]
async fn a_context_window_set_by_hand_stands_over_a_label_refresh() {
    let mut windows = Vec::new();
    for (url, before, now) in [
        (
            "http://hand-first:8000",
            &[("context_length", "4096")][..],
            &[("context_length", "8192")][..],
        ),
        (
            "http://hand-fallback:8000",
            &[("context_length", "abc"), ("max_model_len", "4096")][..],
            &[("context_length", "abc"), ("max_model_len", "8192")][..],
        ),
    ] {
        let app_ctx = make_app_context(&[]);
        let worker = created_local_worker(
            &app_ctx,
            url,
            Some(ModelCard::new("m").with_context_length(4096)),
            before,
        )
        .await;
        app_ctx
            .worker_registry
            .register(Arc::clone(&worker))
            .unwrap();
        let mut refresh = make_refresh_context(Arc::clone(&app_ctx), worker, labels_of(now));
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
        let rebuilt = app_ctx.worker_registry.get_by_url(url).unwrap();
        windows.push((url, rebuilt.context_length("m")));
    }
    assert_eq!(
        windows,
        vec![
            ("http://hand-first:8000", Some(4096)),
            ("http://hand-fallback:8000", Some(4096)),
        ]
    );
}

#[tokio::test]
async fn a_label_derived_context_window_follows_a_label_refresh_while_an_operator_parser_stands() {
    let url = "http://derived-window:8000";
    let app_ctx = make_app_context(&[]);
    let worker = created_local_worker(
        &app_ctx,
        url,
        Some(ModelCard::new("m").with_tool_parser("json")),
        &[
            ("context_length", "abc"),
            ("max_model_len", "4096"),
            ("tool_parser", "json"),
        ],
    )
    .await;
    assert_eq!(worker.context_length("m"), Some(4096));
    app_ctx
        .worker_registry
        .register(Arc::clone(&worker))
        .unwrap();
    let fresh = labels_of(&[
        ("context_length", "abc"),
        ("max_model_len", "8192"),
        ("tool_parser", "steptml"),
    ]);
    let mut refresh = make_refresh_context(Arc::clone(&app_ctx), worker, fresh);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut refresh).await);
    let rebuilt = app_ctx.worker_registry.get_by_url(url).unwrap();
    assert_eq!(rebuilt.context_length("m"), Some(8192));
    assert_eq!(
        rebuilt.models().remove(0).tool_parser.as_deref(),
        Some("json")
    );
}

#[tokio::test]
async fn a_rebuild_carries_the_card_record_and_a_replacement_drops_it() {
    let url = "http://carry-replace:8000";
    let app_ctx = make_app_context(&[]);
    let worker = created_local_worker(
        &app_ctx,
        url,
        Some(ModelCard::new("m").with_context_length(4096)),
        &[],
    )
    .await;
    let id = app_ctx
        .worker_registry
        .register(Arc::clone(&worker))
        .unwrap();

    // First refresh adds a matching label and rebuilds via carrying; second moves it.
    let mut first = make_refresh_context(
        Arc::clone(&app_ctx),
        worker,
        labels_of(&[("context_length", "abc"), ("max_model_len", "4096")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut first).await);
    let rebuilt = app_ctx.worker_registry.get_by_url(url).unwrap();
    assert_eq!(
        rebuilt
            .metadata()
            .spec
            .labels
            .get("max_model_len")
            .map(String::as_str),
        Some("4096")
    );
    let mut second = make_refresh_context(
        Arc::clone(&app_ctx),
        rebuilt,
        labels_of(&[("context_length", "abc"), ("max_model_len", "8192")]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut second).await);
    let carried = app_ctx.worker_registry.get_by_url(url).unwrap();
    assert_eq!(
        carried
            .metadata()
            .spec
            .labels
            .get("max_model_len")
            .map(String::as_str),
        Some("8192")
    );
    assert_eq!(carried.context_length("m"), Some(4096));

    // Full replacement without a hand-set window drops the old record with the old card.
    let replacement = created_local_worker(
        &app_ctx,
        url,
        None,
        &[
            ("served_model_name", "m"),
            ("context_length", "abc"),
            ("max_model_len", "4096"),
        ],
    )
    .await;
    assert!(app_ctx
        .worker_registry
        .replace_claiming_local_unless_draining(&id, replacement, carried.revision()));
    let replaced = app_ctx.worker_registry.get_by_url(url).unwrap();
    let mut after_replace = make_refresh_context(
        Arc::clone(&app_ctx),
        replaced,
        labels_of(&[
            ("served_model_name", "m"),
            ("context_length", "abc"),
            ("max_model_len", "8192"),
        ]),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut after_replace).await);
    assert_eq!(
        app_ctx
            .worker_registry
            .get_by_url(url)
            .unwrap()
            .context_length("m"),
        Some(8192)
    );
}

/// On one thread the started stream's task cannot hold the slot lock while the step fails; the step
/// would then leave the retirement to a later task.
#[tokio::test]
async fn partial_update_failure_retires_already_replaced_rank_stalls() {
    use smg_worker::{identity::basic::StallReason, kv_events::SubscriptionKind};

    use crate::kv_events::event_monitor::KvEventMonitor;

    let make = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:1")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m"))
                .dp_config(rank, 2)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    let rank0 = make(0);
    let rank1 = make(1);
    let base = make_app_context(&[Arc::clone(&rank0), Arc::clone(&rank1)]);
    let mut ctx = AppContext::clone(&base);
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_worker_registry(&ctx.worker_registry);
    ctx.kv_event_monitor = Some(Arc::clone(&monitor));
    let app_context = Arc::new(ctx);

    monitor
        .on_worker_added(&rank0, SubscriptionKind::Events)
        .await;
    assert!(rank0.set_stall(Some(StallReason::Wedged)));
    rank0.runtime_state().unwrap().note_engine_stall(true);

    let mut snapshot = snapshot_of(&app_context, &[Arc::clone(&rank0), Arc::clone(&rank1)]);
    snapshot[1].1 += 1;
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: Some(labels_of(&[("k", "v")])),
            api_key: None,
            health: None,
        },
        worker_url: rank0.base_url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: Some(vec![Arc::clone(&rank0), Arc::clone(&rank1)]),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert!(UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .is_err());

    let replaced0 = app_context
        .worker_registry
        .get_by_url(rank0.url())
        .expect("rank0 was replaced before rank1 failed");
    assert_eq!(
        replaced0.stall_reason(),
        None,
        "partial failure in UpdateWorkerPropertiesStep must retire already-replaced rank's engine wedge"
    );
    assert!(!replaced0.runtime_state().unwrap().engine_stalled());
    monitor.stop().await;
}

#[tokio::test]
async fn priority_only_update_preserves_discovered_models_flag_on_external_worker() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://ext-discovered-update:8000")
            .runtime_type(RuntimeType::External)
            .status(WorkerStatus::Ready)
            .priority(10)
            .models(vec![
                ModelCard::new("gpt-4o").with_alias("gpt-4o-2024-08-06"),
                ModelCard::new("gpt-4o-mini"),
            ])
            .discovered_models(true)
            .build(),
    );
    assert!(worker.metadata().has_discovered_models());

    let app_context = make_app_context(&[Arc::clone(&worker)]);
    let snapshot = snapshot_of(&app_context, std::slice::from_ref(&worker));
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: Some(25),
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: worker.url().to_owned(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: Some(vec![Arc::clone(&worker)]),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = app_context
        .worker_registry
        .get_by_url(worker.url())
        .expect("updated worker remains registered");
    assert_eq!(updated.priority(), 25);
    assert!(
        updated.metadata().has_discovered_models(),
        "priority-only PATCH /workers/{{id}} must preserve discovered_models on external workers"
    );
}
