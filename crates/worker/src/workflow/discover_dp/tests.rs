use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use http::StatusCode;
use serde_json::json;
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    health::overload::OverloadThresholds,
    identity::basic::{RuntimeType, Worker, WorkerType},
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    labels::flat_labels,
    load::monitor::poll_group_once_for_test,
    model_card::ModelCard,
    settings::RegistrationSettings,
    test_support::{labels_of, LoadReaders, RefusedAddress, ScriptedAnswers, ScriptedConnector},
    worker::{WorkerGroupKey, WorkerModels, WorkerStatus},
    workflow::{
        create_worker::CreateLocalWorkerStep,
        host::testing::{registration_settings, serve_router, ProbingHost},
        metadata::ServerInfo,
        runtimes::HTTP_RUNTIMES,
    },
};

fn shape(labels: &HashMap<String, String>) -> DpInfo {
    dp_info_from_labels(labels)
        .expect("a usable DP size")
        .expect("a DP size")
}

#[test]
fn dp_info_from_labels_reads_dp_size_and_model() {
    for widths in [
        vec![("dp_size", "4")],
        vec![("dp_size", "1"), ("attn_dp_size", "4")],
        vec![("attn_dp_size", "4")],
        vec![("dp_size", "2"), ("attn_dp_size", "2")],
    ] {
        let mut metadata = labels_of(&widths);
        metadata.insert("served_model_name".to_string(), "m".to_string());
        let info = shape(&metadata);
        assert_eq!(info.dp_size, 4);
        assert_eq!(info.model_id, "m");
    }
}

#[test]
fn dp_info_from_labels_model_path_fallback() {
    let info = shape(&labels_of(&[("dp_size", "2"), ("model_path", "org/repo")]));
    assert_eq!(info.model_id, "repo");
    let info = shape(&labels_of(&[("dp_size", "2"), ("model_path", "org/repo/")]));
    assert_eq!(info.model_id, "repo");
}

#[test]
fn dp_info_from_labels_unknown_model_when_absent() {
    let info = shape(&labels_of(&[("dp_size", "2")]));
    assert_eq!(info.model_id, UNKNOWN_MODEL_ID);
}

#[test]
fn zmq_dp_info_uses_the_spec_dp_size() {
    let mut spec = WorkerSpec::new("ipc:///tmp/smg-zmq/engine.ipc");
    let info = zmq_dp_info(&spec, &labels_of(&[("model_id", "m")]));
    assert_eq!(info.dp_size, 1);
    assert_eq!(info.model_id, "m");

    spec.dp_size = Some(4);
    assert_eq!(zmq_dp_info(&spec, &HashMap::new()).dp_size, 4);

    spec.dp_size = Some(0);
    assert_eq!(zmq_dp_info(&spec, &HashMap::new()).dp_size, 1);
}

#[test]
fn dp_info_from_labels_holds_none_where_no_dp_size_is_named() {
    for labels in [labels_of(&[]), labels_of(&[("served_model_name", "m")])] {
        assert!(
            matches!(dp_info_from_labels(&labels), Ok(None)),
            "{labels:?}"
        );
    }
}

#[test]
fn dp_info_from_labels_rejects_a_dp_size_it_cannot_use() {
    assert!(dp_info_from_labels(&labels_of(&[("dp_size", "0")])).is_err());
    assert!(dp_info_from_labels(&labels_of(&[("dp_size", "abc")])).is_err());
    assert!(dp_info_from_labels(&labels_of(&[("dp_size", "1"), ("attn_dp_size", "0")])).is_err());
    assert!(dp_info_from_labels(&labels_of(&[("dp_size", "1"), ("attn_dp_size", "abc")])).is_err());
    let overflow = labels_of(&[("dp_size", &usize::MAX.to_string()), ("attn_dp_size", "2")]);
    assert!(dp_info_from_labels(&overflow).is_err());
}

#[test]
fn dp_info_from_labels_reads_a_flattened_server_info() {
    for (dp_size, attn_dp_size) in [(4, None), (1, Some(4))] {
        assert_eq!(shape(&server_info_labels(dp_size, attn_dp_size)).dp_size, 4);
    }
}

fn server_info_labels(dp_size: usize, attn_dp_size: Option<usize>) -> HashMap<String, String> {
    let body = serde_json::json!({
        "model_path": "org/model-a",
        "dp_size": dp_size,
        "attn_dp_size": attn_dp_size,
    });
    let info: ServerInfo = serde_json::from_value(body).unwrap();
    flat_labels(&info)
}

fn local_context(
    spec: WorkerSpec,
    connection_mode: ConnectionMode,
    runtime: Option<&str>,
) -> (
    Arc<ProbingHost>,
    WorkflowContext<WorkerRegistrationWorkflowData<ProbingHost>>,
) {
    let host = ProbingHost::new(false, ScriptedConnector::default());
    let mut data = WorkerRegistrationWorkflowData::new(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(connection_mode);
    data.detected_runtime_type = runtime.map(str::to_string);
    (host, WorkflowContext::new(WorkflowInstanceId::new(), data))
}

fn a_runtime(reports_dp: bool) -> RuntimeType {
    HTTP_RUNTIMES
        .iter()
        .find(|row| row.reports_dp == reports_dp)
        .map(|row| row.runtime)
        .unwrap()
}

fn refused_http_context(
    runtime: Option<&str>,
) -> (
    RefusedAddress,
    WorkflowContext<WorkerRegistrationWorkflowData<ProbingHost>>,
) {
    let refused = RefusedAddress::reserve();
    let spec = WorkerSpec::new(format!("http://{}", refused.addr()));
    let ctx = local_context(spec, ConnectionMode::Http, runtime).1;
    (refused, ctx)
}

fn loads_of(ranks: &[usize]) -> serde_json::Value {
    let rows: Vec<_> = ranks
        .iter()
        .map(|rank| json!({"dp_rank": rank, "num_running_reqs": 1}))
        .collect();
    json!({ "loads": rows })
}

async fn engine_with_loads(
    status: StatusCode,
    body: serde_json::Value,
) -> (String, Arc<AtomicUsize>) {
    let reads = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&reads);
    let route = axum::routing::get(move || {
        counter.fetch_add(1, Ordering::SeqCst);
        let body = body.clone();
        async move { (status, axum::Json(body)) }
    });
    let router = axum::Router::new().route(ENGINE_LOADS_ROUTE, route);
    (serve_router(router).await, reads)
}

fn http_context(
    base: &str,
    ranks: usize,
) -> WorkflowContext<WorkerRegistrationWorkflowData<ProbingHost>> {
    let runtime = a_runtime(true);
    let spec = WorkerSpec::new(base);
    let mut ctx = local_context(spec, ConnectionMode::Http, Some(runtime.as_str())).1;
    ctx.data.discovered_labels = server_info_labels(ranks, None);
    ctx
}

#[tokio::test]
async fn a_grpc_workers_shape_is_read_from_its_labels() {
    let (host, mut ctx) = local_context(
        WorkerSpec::new("grpc://worker-a:9000"),
        ConnectionMode::Grpc,
        None,
    );
    ctx.data.discovered_labels = labels_of(&[
        ("dp_size", "2"),
        ("attn_dp_size", "2"),
        ("served_model_name", "m"),
    ]);

    let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    let dp_info = ctx.data.dp_info.as_ref().unwrap();
    assert_eq!((dp_info.dp_size, dp_info.model_id.as_str()), (4, "m"));
    assert_eq!(host.connects(), 0);
}

#[tokio::test]
async fn a_grpc_worker_with_no_dp_size_passes_with_no_shape() {
    let (_, mut ctx) = local_context(
        WorkerSpec::new("grpc://worker-a:9000"),
        ConnectionMode::Grpc,
        None,
    );
    ctx.data.discovered_labels = labels_of(&[("served_model_name", "m")]);

    let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert!(ctx.data.dp_info.is_none());
}

#[tokio::test]
async fn a_grpc_width_hint_needs_pinnable_ranks_and_never_overrides_metadata() {
    for (runtime, reported, ranks, expected) in [
        ("vllm", None, &[0, 1][..], Some(2)),
        ("vllm", None, &[2, 3], None),
        ("vllm", None, &[], None),
        ("vllm", Some("4"), &[], Some(4)),
        ("vllm", Some("1"), &[], Some(1)),
        ("vllm", Some("invalid"), &[0, 1], None),
        ("tokenspeed", None, &[0, 1], None),
        ("sglang", None, &[0, 1], None),
        ("trtllm", None, &[0, 1], None),
        ("mlx", None, &[0, 1], None),
    ] {
        let mut spec = WorkerSpec::new("grpc://worker:9000");
        spec.dp_size = Some(2);
        let mut ctx = local_context(spec, ConnectionMode::Grpc, Some(runtime)).1;
        let loads = serde_json::from_value(loads_of(ranks)).unwrap();
        let endpoint = Arc::new(ScriptedAnswers::answering_loads(loads));
        let connector = ScriptedConnector::default().with_engine(RuntimeType::Vllm, endpoint);
        let host = ProbingHost::new(false, connector);
        ctx.data.host = Some(Arc::clone(&host));
        if let Some(width) = reported {
            ctx.data.discovered_labels = labels_of(&[("dp_size", width)]);
        }
        DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.data.dp_info.map(|info| info.dp_size),
            expected,
            "{runtime} {reported:?}"
        );
        assert_eq!(
            host.connects(),
            usize::from(runtime == "vllm" && reported.is_none())
        );
    }
}

#[tokio::test]
async fn an_http_width_hint_still_requires_loads_for_every_rank() {
    for ranks in [&[0, 1][..], &[0][..]] {
        let (base, reads) = engine_with_loads(StatusCode::OK, loads_of(ranks)).await;
        let mut ctx = http_context(&base, 1);
        ctx.data.config.dp_size = Some(2);
        ctx.data.discovered_labels.clear();
        DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();
        let width = ctx.data.dp_info.map(|info| info.dp_size);
        assert_eq!(width, (ranks.len() == 2).then_some(2));
        assert_eq!(reads.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn a_grouped_prefill_skips_the_rank_load_probe() {
    let (base, reads) = engine_with_loads(StatusCode::OK, loads_of(&[0, 1])).await;
    let mut ctx = http_context(&base, 2);
    ctx.data.config.worker_type = WorkerType::Prefill;
    let mut settings = registration_settings();
    settings.dp_awareness.prefill = false;
    ctx.data.host = Some(ProbingHost::with_settings(
        settings,
        ScriptedConnector::default(),
    ));

    // Newer SGLang versions can report attention DP separately; the product
    // is the modulus the scheduler uses. A launch hint cannot replace it.
    ctx.data.discovered_labels = labels_of(&[("dp_size", "1"), ("attn_dp_size", "4")]);
    ctx.data.config.dp_size = Some(8);
    DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();
    CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();
    let workers = ctx.data.actual_workers.as_ref().unwrap();
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].dp_rank(), None);
    assert_eq!(workers[0].dp_size(), Some(4));
    assert_eq!(reads.load(Ordering::SeqCst), 0);

    ctx.data.discovered_labels.clear();
    DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();
    assert!(ctx.data.dp_info.is_none());
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_zmq_workers_shape_is_its_specs() {
    let mut spec = WorkerSpec::new("ipc:///tmp/engine-a.sock");
    spec.dp_size = Some(4);
    let (_, mut ctx) = local_context(spec, ConnectionMode::Zmq, None);
    ctx.data.discovered_labels = labels_of(&[("model_id", "m")]);

    let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    let dp_info = ctx.data.dp_info.as_ref().unwrap();
    assert_eq!((dp_info.dp_size, dp_info.model_id.as_str()), (4, "m"));
}

#[tokio::test]
async fn an_http_workers_shape_is_read_from_its_labels() {
    let (base, reads) = engine_with_loads(StatusCode::OK, loads_of(&[3, 0, 2, 1])).await;
    let bare = base.strip_prefix("http://").unwrap();
    for (asked, registered) in [base.clone(), format!("{base}/"), bare.to_string()]
        .iter()
        .enumerate()
    {
        let mut ctx = http_context(registered, 1);
        ctx.data.discovered_labels = server_info_labels(2, Some(2));

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{registered}");
        let dp_info = ctx.data.dp_info.as_ref().unwrap();
        assert_eq!((dp_info.dp_size, dp_info.model_id.as_str()), (4, "model-a"));
        assert_eq!(reads.load(Ordering::SeqCst), asked + 1, "{registered}");
    }
}

#[tokio::test]
async fn an_http_worker_keeps_no_shape_where_its_load_route_misses_a_rank() {
    let rollup = json!({"loads": [
        {"worker": "http://engine-a", "dp_rank": 0},
        {"worker": "http://engine-b", "dp_rank": 1},
    ]});
    for (status, body) in [
        (StatusCode::NOT_FOUND, json!({})),
        (StatusCode::METHOD_NOT_ALLOWED, json!({})),
        (StatusCode::NOT_IMPLEMENTED, json!({})),
        (StatusCode::OK, json!({"version": "1"})),
        (StatusCode::OK, loads_of(&[])),
        (StatusCode::OK, loads_of(&[0])),
        (StatusCode::OK, loads_of(&[1])),
        (StatusCode::OK, rollup),
        (StatusCode::INTERNAL_SERVER_ERROR, json!({})),
        (StatusCode::UNAUTHORIZED, json!({})),
    ] {
        let case = format!("{status} {body}");
        let (base, reads) = engine_with_loads(status, body).await;
        let mut ctx = http_context(&base, 2);

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{case}");
        assert!(ctx.data.dp_info.is_none(), "{case}");
        assert_eq!(reads.load(Ordering::SeqCst), 1, "{case}");
    }

    let (_refused, mut ctx) = refused_http_context(Some(a_runtime(true).as_str()));
    ctx.data.discovered_labels = server_info_labels(2, None);

    let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert!(ctx.data.dp_info.is_none());
}

#[tokio::test]
async fn only_an_http_worker_of_several_ranks_is_asked_its_load_route() {
    let (base, reads) = engine_with_loads(StatusCode::NOT_FOUND, json!({})).await;
    let address = base.strip_prefix("http://").unwrap();
    let four = labels_of(&[("dp_size", "4"), ("served_model_name", "m")]);

    let grpc_spec = WorkerSpec::new(format!("grpc://{address}"));
    let mut grpc = local_context(grpc_spec, ConnectionMode::Grpc, None).1;
    grpc.data.discovered_labels = four.clone();
    let mut zmq_spec = WorkerSpec::new(format!("tcp://{address}"));
    zmq_spec.dp_size = Some(4);
    let zmq = local_context(zmq_spec, ConnectionMode::Zmq, None).1;
    let one_rank = http_context(&base, 1);
    let silent = a_runtime(false);
    let silent_spec = WorkerSpec::new(base.as_str());
    let mut silent = local_context(silent_spec, ConnectionMode::Http, Some(silent.as_str())).1;
    silent.data.discovered_labels = four;

    for (mut ctx, ranks) in [
        (grpc, Some(4)),
        (zmq, Some(4)),
        (one_rank, Some(1)),
        (silent, None),
    ] {
        let case = format!("{:?}, {ranks:?}", ctx.data.connection_mode);

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{case}");
        let shape = ctx.data.dp_info.as_ref().map(|info| info.dp_size);
        assert_eq!(shape, ranks, "{case}");
    }
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_http_worker_whose_host_keeps_a_load_source_keeps_its_ranks_unasked() {
    let (base, reads) = engine_with_loads(StatusCode::NOT_FOUND, json!({})).await;
    let host = ProbingHost::new(false, ScriptedConnector::default().keeping_a_load_source());
    let mut ctx = http_context(&base, 2);
    ctx.data.host = Some(host);

    let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.dp_info.as_ref().map(|info| info.dp_size), Some(2));
    assert_eq!(reads.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn an_http_worker_registered_with_a_key_reads_its_load_route_with_it() {
    use http::{header::AUTHORIZATION, HeaderMap};

    let reads = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&reads);
    let route = axum::routing::get(move |headers: HeaderMap| {
        counter.fetch_add(1, Ordering::SeqCst);
        let keyed = headers
            .get(AUTHORIZATION)
            .is_some_and(|value| value == "Bearer secret");
        async move {
            if keyed {
                (StatusCode::OK, axum::Json(loads_of(&[0, 1])))
            } else {
                (StatusCode::UNAUTHORIZED, axum::Json(json!({})))
            }
        }
    });
    let router = axum::Router::new().route(ENGINE_LOADS_ROUTE, route);
    let base = serve_router(router).await;

    let registrations = [
        (Some("secret"), Some(2)),
        (None, None),
        (Some("other"), None),
    ];
    for (asked, (key, ranks)) in registrations.into_iter().enumerate() {
        let mut ctx = http_context(&base, 2);
        ctx.data.config.api_key = key.map(str::to_string);

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{key:?}");
        let shape = ctx.data.dp_info.as_ref().map(|info| info.dp_size);
        assert_eq!(shape, ranks, "{key:?}");
        assert_eq!(reads.load(Ordering::SeqCst), asked + 1, "{key:?}");
    }
}

#[test]
fn the_plain_worker_warning_names_the_engine_the_route_and_what_was_read() {
    let answer =
        |ranks: &[usize]| NativeLoads::Available(serde_json::from_value(loads_of(ranks)).unwrap());
    assert_eq!(missing_rank_loads(&answer(&[1, 0]), 2), None);
    for (loads, read) in [
        (answer(&[0]), "does not name every rank"),
        (NativeLoads::Absent, "is not served"),
        (
            NativeLoads::Unreadable(FetchFailure::Answer),
            "answered what is no load report",
        ),
        (
            NativeLoads::Inconclusive(FetchFailure::Deadline),
            "gave no answer",
        ),
        (
            NativeLoads::Inconclusive(FetchFailure::Transport),
            "gave no answer",
        ),
        (
            NativeLoads::Inconclusive(FetchFailure::Answer),
            "answered with an error status or a body too large to read",
        ),
    ] {
        assert_eq!(missing_rank_loads(&loads, 2), Some(read));
    }

    assert_eq!(
        plain_worker_warning("http://user:key@engine-a:8000", 4, "is not served"),
        "http://***@engine-a:8000 reports 4 DP ranks, but its load route /v1/loads is not \
         served; registering as a single non-DP worker with no rank pinning (remove the worker \
         and register it again once the route answers by rank)"
    );
}

const GAUGES: &str = "sglang:num_running_reqs{model=\"m\"} 2.0\n\
     sglang:num_queue_reqs{model=\"m\"} 9.0\n\
     sglang:token_usage{model=\"m\"} 0.5\n";

#[tokio::test]
async fn an_engine_with_no_load_route_registers_plain_and_is_held_back_at_the_threshold() {
    let gauges = axum::routing::get(|| async { GAUGES });
    let base = serve_router(axum::Router::new().route("/metrics", gauges)).await;
    let settings = RegistrationSettings {
        overload_defaults: Some(OverloadThresholds {
            waiting_requests: Some(9),
            token_usage: None,
        }),
        ..registration_settings()
    };
    let host = ProbingHost::with_settings(settings, ScriptedConnector::default());
    let mut spec = WorkerSpec::new(base.as_str());
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    let mut data = WorkerRegistrationWorkflowData::new(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.detected_runtime_type = Some(a_runtime(true).as_str().to_string());
    data.discovered_labels = server_info_labels(2, None);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    let read = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();
    let created = CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();

    assert_eq!((read, created), (StepResult::Success, StepResult::Success));
    let workers = ctx.data.actual_workers.take().unwrap();
    let registry = Arc::clone(host.worker_registry());
    let readers = Arc::new(LoadReaders::Blind);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        readers,
        1,
        false,
        false,
    ));
    for worker in &workers {
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(worker)).unwrap();
    }
    let group = WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    poll_group_once_for_test(&monitor, &group, Duration::from_secs(10), Instant::now()).await;

    let snapshot = monitor.load_snapshot();
    let count = |holds: &dyn Fn(&Arc<dyn Worker>) -> bool| {
        workers.iter().filter(|worker| holds(worker)).count()
    };
    let rank_workers = count(&|worker| worker.dp_rank().is_some());
    let reports = count(&|worker| snapshot.get(worker.url()).is_some());
    let held_back = count(&|worker| worker.is_overloaded());
    assert_eq!(
        (workers.len(), rank_workers, reports, held_back),
        (1, 0, 1, 1),
        "workers, rank workers among them, reports after one tick, held back at the threshold"
    );
    let waiting = snapshot
        .get(&base)
        .map(|report| report.total_waiting_reqs());
    assert_eq!(waiting, Some(9), "the report is the engine's gauges");
}

#[tokio::test]
async fn an_http_worker_whose_runtime_reports_no_dp_size_has_no_shape_whatever_its_labels() {
    let silent = a_runtime(false);
    for runtime in [Some(silent.as_str()), Some("a-runtime-with-no-row"), None] {
        let (_refused, mut ctx) = refused_http_context(runtime);
        ctx.data.discovered_labels = server_info_labels(4, None);

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{runtime:?}");
        assert!(ctx.data.dp_info.is_none(), "{runtime:?}");
    }
}

#[tokio::test]
async fn an_http_worker_with_no_usable_dp_size_passes_with_no_shape() {
    for labels in [
        labels_of(&[]),
        labels_of(&[("model_path", "org/model-a")]),
        labels_of(&[("dp_size", "0")]),
        labels_of(&[("dp_size", "2"), ("attn_dp_size", "abc")]),
    ] {
        let (_refused, mut ctx) = refused_http_context(Some(a_runtime(true).as_str()));
        ctx.data.discovered_labels = labels.clone();

        let result = DiscoverDpInfoStep.execute(&mut ctx).await.unwrap();

        assert_eq!(result, StepResult::Success, "{labels:?}");
        assert!(ctx.data.dp_info.is_none(), "{labels:?}");
    }
}

#[tokio::test]
async fn a_worker_that_is_not_local_is_skipped() {
    let (_, mut ctx) = local_context(
        WorkerSpec::new("https://api.example.com"),
        ConnectionMode::Http,
        None,
    );
    ctx.data.worker_kind = Some(WorkerKind::External);

    assert_eq!(
        DiscoverDpInfoStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
    assert!(ctx.data.dp_info.is_none());
}

#[tokio::test]
async fn the_vllm_rank_check_stops_on_revocation_during_connect_or_get_loads() {
    use std::collections::HashSet;

    use crate::{
        common_proto::KvEventBatch,
        connection::{
            backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            engine::{
                AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream,
                ZmqLink,
            },
            http_client::WorkerHttpClientCache,
        },
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        test_support::WorkerRegistry,
        worker::{ProfileOptions, WorkerLoadResponse},
    };

    #[derive(Clone, Debug)]
    struct Probe {
        registry: Arc<PoolBackendTlsRegistry>,
        load_calls: Arc<AtomicUsize>,
        revoke_on_connect: bool,
    }

    #[async_trait]
    impl EngineConnection for Probe {
        fn carries_admin_calls(&self) -> bool {
            false
        }

        fn is_alive(&self) -> bool {
            true
        }

        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.load_calls.fetch_add(1, Ordering::SeqCst);
            self.registry.replace(HashMap::new());
            Err(tonic::Status::unavailable("rank check failed"))
        }

        async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }
    }

    #[async_trait]
    impl EngineConnector for Probe {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            if self.revoke_on_connect {
                self.registry.replace(HashMap::new());
            }
            Ok(Arc::new(self.clone()))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC connector".to_string())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    struct RevokingHost {
        inner: Arc<ProbingHost>,
        connector: Arc<dyn EngineConnector>,
    }

    impl WorkflowHost for RevokingHost {
        type Generation = <ProbingHost as WorkflowHost>::Generation;
        type RegistrationNotes = ();

        fn worker_registry(&self) -> &Arc<WorkerRegistry> {
            self.inner.worker_registry()
        }

        fn worker_client_cache(&self) -> &WorkerHttpClientCache {
            self.inner.worker_client_cache()
        }

        fn registration_settings(&self) -> &RegistrationSettings {
            self.inner.registration_settings()
        }

        fn engine_connector(&self) -> Arc<dyn EngineConnector> {
            Arc::clone(&self.connector)
        }

        fn pool_backend_tls(&self, key: &InferencePoolKey) -> Option<Arc<BackendTlsPolicyConfig>> {
            self.inner.pool_backend_tls().get(key)
        }

        fn pool_backend_tls_registry(&self) -> Option<Arc<PoolBackendTlsRegistry>> {
            Some(Arc::clone(self.inner.pool_backend_tls()))
        }
    }

    type Registration = WorkerRegistrationWorkflowData<RevokingHost>;

    for (revoke_on_connect, calls) in [(true, 0), (false, 1)] {
        let inner = ProbingHost::new(false, ScriptedConnector::default());
        let pool_key = InferencePoolKey::new("ml", "grpc-pool").expect("a pool");
        inner
            .pool_backend_tls()
            .replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(inner.pool_backend_tls()), pool_key);

        let load_calls = Arc::new(AtomicUsize::new(0));
        let connector = Arc::new(Probe {
            registry: Arc::clone(inner.pool_backend_tls()),
            load_calls: Arc::clone(&load_calls),
            revoke_on_connect,
        });
        let host = Arc::new(RevokingHost { inner, connector });

        let mut spec = WorkerSpec::new("grpc://10.0.0.9:50051");
        spec.dp_size = Some(2);
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), "ml/grpc-pool".to_string());

        let mut data = WorkerRegistrationWorkflowData::new(
            spec,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&host),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        data.detected_runtime_type = Some("vllm".to_string());
        data.pool_tls_policy_guard = Some(guard);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

        let err = DiscoverDpInfoStep
            .execute(&mut ctx)
            .await
            .expect_err("a revoked policy forbids the single-worker fallback");
        assert!(err.to_string().contains(POOL_TLS_SUPERSEDED), "{err}");
        assert!(
            !<DiscoverDpInfoStep as StepExecutor<Registration>>::is_retryable(
                &DiscoverDpInfoStep,
                &err
            ),
            "superseded error in DiscoverDpInfoStep must be non-retryable"
        );
        assert_eq!(load_calls.load(Ordering::SeqCst), calls);
    }
}

#[tokio::test]
async fn keyed_grpcs_vllm_fallback_width_honors_connector_tls() {
    use crate::identity::metadata::{KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL, KEYED_GRPC_NEEDS_TLS};

    let loads = serde_json::from_value(loads_of(&[0, 1])).unwrap();
    let endpoint = Arc::new(ScriptedAnswers::answering_loads(loads));
    let dial = EngineDial::for_key(Some("secret"));

    let tls_connector = ScriptedConnector::default()
        .with_tls()
        .with_engine(RuntimeType::Vllm, Arc::clone(&endpoint));
    let tls_host = ProbingHost::new(false, tls_connector);
    assert_eq!(
        grpc_fallback_width(
            tls_host.as_ref(),
            "grpcs://worker-a:9000",
            RuntimeType::Vllm,
            2,
            &dial
        )
        .await,
        Ok(Some(2))
    );
    assert_eq!(
        tls_host.grpc_dials(),
        [(
            "grpcs://worker-a:9000".to_owned(),
            Some("secret".to_owned())
        )]
    );

    let plain_connector =
        ScriptedConnector::default().with_engine(RuntimeType::Vllm, Arc::clone(&endpoint));
    let plain_host = ProbingHost::new(false, plain_connector);
    let plain_err = grpc_fallback_width(
        plain_host.as_ref(),
        "grpcs://worker-a:9000",
        RuntimeType::Vllm,
        2,
        &dial,
    )
    .await
    .expect_err("plaintext connector refuses keyed grpcs://");
    assert_eq!(plain_err, KEYED_GRPC_NEEDS_TLS);
    assert_eq!(plain_host.connects(), 0);

    let upper_host = ProbingHost::new(
        false,
        ScriptedConnector::default()
            .with_tls()
            .with_engine(RuntimeType::Vllm, endpoint),
    );
    let upper_err = grpc_fallback_width(
        upper_host.as_ref(),
        "GRPCS://worker-a:9000",
        RuntimeType::Vllm,
        2,
        &dial,
    )
    .await
    .expect_err("uppercase GRPCS:// is refused even with TLS");
    assert_eq!(upper_err, KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL);
    assert_eq!(upper_host.connects(), 0);
}

#[tokio::test]
async fn unpinned_vllm_dp_discovery_preserves_cold_rank_width_and_handles_multi_frontend_or_slow_loads(
) {
    use async_trait::async_trait;
    use wfaas::WorkflowContext;

    use crate::{
        connection::{
            engine::{
                AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream,
                ZmqLink,
            },
            http_client::WorkerHttpClientCache,
        },
        load::capacity::effective_running_window,
        test_support::{Members, WorkerRegistry},
        worker::{EngineConnectError, ProfileOptions, SchedulerLoadSnapshot, WorkerLoadResponse},
        workflow::{discover_metadata::DiscoverMetadataStep, host::testing::RegistryHost},
    };

    #[derive(Clone)]
    enum LoadOutcome {
        Answer(Result<WorkerLoadResponse, tonic::Code>),
        Delayed(Duration, WorkerLoadResponse),
        Stall,
    }

    struct ProbeConn {
        inner: ScriptedAnswers,
        outcome: LoadOutcome,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl EngineConnection for ProbeConn {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.inner.health_answer().await
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.outcome {
                LoadOutcome::Answer(res) => res
                    .clone()
                    .map_err(|code| tonic::Status::new(code, "scripted")),
                LoadOutcome::Delayed(delay, resp) => {
                    tokio::time::sleep(*delay).await;
                    Ok(resp.clone())
                }
                LoadOutcome::Stall => std::future::pending().await,
            }
        }
        async fn flush_cache(&self, t: f32) -> Result<AdminAnswer, tonic::Status> {
            self.inner.flush_cache(t).await
        }
        async fn start_profile(&self, o: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            self.inner.start_profile(o).await
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            self.inner.stop_profile().await
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.model_labels().await
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.server_labels().await
        }
        async fn subscribe_kv_events(
            &self,
            s: u64,
        ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
            self.inner.subscribe_kv_events(s).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            self.inner.subscribe_load_records().await
        }
    }

    struct ProbeConnector(Arc<dyn EngineConnection>);

    impl std::fmt::Debug for ProbeConnector {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("ProbeConnector")
        }
    }

    #[async_trait]
    impl EngineConnector for ProbeConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::clone(&self.0))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    struct ProbeHost {
        base: RegistryHost,
        settings: RegistrationSettings,
        connector: Arc<dyn EngineConnector>,
    }

    impl WorkflowHost for ProbeHost {
        type Generation = Members;
        type RegistrationNotes = ();

        fn worker_registry(&self) -> &Arc<WorkerRegistry> {
            self.base.worker_registry()
        }
        fn worker_client_cache(&self) -> &WorkerHttpClientCache {
            self.base.worker_client_cache()
        }
        fn registration_settings(&self) -> &RegistrationSettings {
            &self.settings
        }
        fn engine_connector(&self) -> Arc<dyn EngineConnector> {
            Arc::clone(&self.connector)
        }
    }

    let register = |dp_size: &'static str, dp_aware: bool, outcome: LoadOutcome| async move {
        let calls = Arc::new(AtomicUsize::new(0));
        let conn = Arc::new(ProbeConn {
            inner: ScriptedAnswers::describing(
                Ok(&[("model_path", "org/model-a")]),
                Ok(&[("data_parallel_size", dp_size), ("max_num_seqs", "64")]),
            ),
            outcome,
            calls: Arc::clone(&calls),
        });
        let mut settings = registration_settings();
        settings.dp_awareness.decode = dp_aware;
        let host = Arc::new(ProbeHost {
            base: RegistryHost {
                worker_registry: Arc::new(WorkerRegistry::new()),
            },
            settings,
            connector: Arc::new(ProbeConnector(conn)),
        });
        let mut spec = WorkerSpec::new("grpc://127.0.0.1:50051");
        spec.worker_type = WorkerType::Decode;
        spec.runtime_type = RuntimeType::Vllm;
        let mut data = WorkerRegistrationWorkflowData::new(
            spec,
            WorkerRegistrationMode::Upsert,
            host,
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        data.detected_runtime_type = Some("vllm".to_string());
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let meta = tokio::time::timeout(
            Duration::from_secs(1),
            DiscoverMetadataStep.execute(&mut ctx),
        )
        .await
        .expect("DiscoverMetadataStep must not block on GetLoads")
        .expect("DiscoverMetadataStep succeeds");
        assert_eq!(meta, StepResult::Success);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(!ctx.data.discovered_labels.contains_key("dp_size_local"));
        let dp = tokio::time::timeout(
            Duration::from_secs(10),
            DiscoverDpInfoStep.execute(&mut ctx),
        )
        .await
        .expect("DiscoverDpInfoStep must finish inside its 10 s step budget")
        .expect("DiscoverDpInfoStep succeeds");
        assert_eq!(dp, StepResult::Success);
        let created = CreateLocalWorkerStep
            .execute(&mut ctx)
            .await
            .expect("CreateLocalWorkerStep succeeds");
        assert_eq!(created, StepResult::Success);
        let workers = ctx.data.actual_workers.expect("workers built");
        (
            workers,
            ctx.data.discovered_labels,
            calls.load(Ordering::SeqCst),
        )
    };

    tokio::time::pause();

    let (cold_dp2, _, calls) = register(
        "2",
        false,
        LoadOutcome::Answer(Ok(WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    is_placeholder: true,
                    max_running_requests: 64,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    max_running_requests: 64,
                    ..Default::default()
                },
            ],
            ..Default::default()
        })),
    )
    .await;
    assert_eq!(calls, 1);
    assert_eq!(effective_running_window(cold_dp2[0].as_ref()), Some(128));
    assert!(!cold_dp2[0]
        .metadata()
        .spec
        .labels
        .contains_key("dp_size_local"));

    let (multi_fe, discovered, _) = register(
        "4",
        false,
        LoadOutcome::Delayed(
            Duration::from_secs(3),
            WorkerLoadResponse {
                dp_rank_count: 2,
                ..Default::default()
            },
        ),
    )
    .await;
    assert!(!discovered.contains_key("dp_size_local"));
    assert_eq!(
        multi_fe[0]
            .metadata()
            .spec
            .labels
            .get("dp_size_local")
            .map(String::as_str),
        Some("2")
    );
    assert_eq!(effective_running_window(multi_fe[0].as_ref()), Some(128));

    for outcome in [
        LoadOutcome::Stall,
        LoadOutcome::Answer(Err(tonic::Code::Unavailable)),
        LoadOutcome::Answer(Err(tonic::Code::Unimplemented)),
        LoadOutcome::Answer(Ok(WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                max_running_requests: 64,
                ..Default::default()
            }],
            ..Default::default()
        })),
    ] {
        let (workers, _, _) = register("4", false, outcome).await;
        let w = &workers[0];
        assert_eq!(
            w.metadata()
                .spec
                .labels
                .get("model_path")
                .map(String::as_str),
            Some("org/model-a")
        );
        assert_eq!(effective_running_window(w.as_ref()), Some(64));
        w.record_running_window(&WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    max_running_requests: 64,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 3,
                    max_running_requests: 64,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        assert_eq!(effective_running_window(w.as_ref()), Some(128));
    }

    let (pinned, _, pinned_calls) = register("4", true, LoadOutcome::Stall).await;
    assert_eq!(pinned.len(), 4);
    assert_eq!(pinned_calls, 0);
}
