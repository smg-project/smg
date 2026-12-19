use axum::{
    http::{header::LOCATION, StatusCode, Uri},
    routing::get,
    Json, Router,
};
use serde_json::json;
use tokio::net::TcpListener;

use super::probe_models_owned_by;
use crate::server::{http_client, worker_client_builder};

#[tokio::test]
async fn probe_models_owned_by_accepts_nvidia_as_local() {
    async fn models(uri: Uri) -> Json<serde_json::Value> {
        assert_eq!(uri.query(), Some("token=v"));
        Json(json!({
            "data": [{
                "id": "test-model",
                "object": "model",
                "owned_by": "nvidia"
            }],
            "object": "list"
        }))
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only mock /v1/models server; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, Router::new().route("/v1/models", get(models)))
            .await
            .unwrap();
    });

    let url = format!("http://{addr}?token=v#local");
    let owned_by = probe_models_owned_by(&url, 5, &http_client(), None).await;
    server.abort();

    assert_eq!(owned_by.as_deref(), Some("nvidia"));
}

/// A `/v1/models` route that answers every request with `status`, a
/// `Location` and a list a local backend would serve.
async fn models_route_answering(status: StatusCode) -> String {
    let app = Router::new().fallback(move || async move {
        (
            status,
            [(LOCATION, "/elsewhere")],
            Json(json!({ "data": [{ "id": "test-model", "owned_by": "vllm" }] })),
        )
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server lives for the duration of the case"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// A worker client follows no redirect, so a redirect answer of the models
/// route lists no model: the probe reads no owner from its body, and reads
/// the owner from the same body under a 2xx.
#[tokio::test]
async fn a_redirect_answer_of_the_models_route_names_no_owner() {
    let client = worker_client_builder().build().unwrap();
    let redirecting = models_route_answering(StatusCode::TEMPORARY_REDIRECT).await;
    let listing = models_route_answering(StatusCode::OK).await;

    assert_eq!(
        probe_models_owned_by(&redirecting, 5, &client, None).await,
        None
    );
    assert_eq!(
        probe_models_owned_by(&listing, 5, &client, None)
            .await
            .as_deref(),
        Some("vllm")
    );
}

#[test]
fn a_keyed_grpc_worker_skips_the_plain_http_classification_probes() {
    use openai_protocol::worker::{ConnectionMode, WorkerSpec};
    use smg_worker::workflow::WorkerKind;

    use super::stated_kind;

    for (url, mode) in [
        ("grpc://engine:9000", ConnectionMode::Http),
        ("grpcs://engine:9000", ConnectionMode::Http),
        ("engine:9000", ConnectionMode::Http),
        ("http://engine:9000", ConnectionMode::Grpc),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = mode;
        spec.api_key = Some("worker-key".to_owned());
        assert_eq!(stated_kind(&spec), Some(WorkerKind::Local), "{url}");
    }
}

#[tokio::test]
async fn inference_pool_worker_classifies_as_local_without_probing_backend() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use openai_protocol::worker::WorkerSpec;
    use smg_worker::{
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        labels::DISCOVERY_PROVIDER_LABEL,
        workflow::WorkerKind,
    };
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use super::{stated_kind, ClassifyWorkerTypeStep};
    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::create_worker_workflow_data,
    };

    let accepted_conns = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&accepted_conns);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only TCP acceptor verifying ClassifyWorkerTypeStep opens zero connections"
    )]
    let server = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });

    let mut spec = WorkerSpec::new(format!("https://{addr}"));
    spec.api_key = Some("should-not-be-sent-on-raw-ip-probe".to_string());
    spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    spec.labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());

    assert_eq!(stated_kind(&spec), Some(WorkerKind::Local));
    assert_eq!(
        stated_kind(&WorkerSpec::new(format!("https://{addr}"))),
        None
    );

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Discovery,
    );
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let result = ClassifyWorkerTypeStep.execute(&mut context).await.unwrap();
    server.abort();

    assert!(matches!(result, StepResult::Success));
    assert_eq!(context.data.worker_kind, Some(WorkerKind::Local));
    assert_eq!(
        accepted_conns.load(Ordering::SeqCst),
        0,
        "ClassifyWorkerTypeStep must never open a TCP connection to a discovery-owned InferencePool worker"
    );
}

/// A `grpcs://` worker that names no runtime is local with no probe: the
/// probes ask over plain HTTP, the last with the worker's API key. A host
/// that requires TLS to its workers probes no other worker either: it
/// refuses the worker ahead of the probes. A keyed `grpc://` worker is one
/// no host probes: its key states it local, and the detection step refuses
/// it for such a host. A listener at the address counts no connection in
/// any of these cases, and one where the host does probe.
#[tokio::test]
async fn a_grpcs_worker_and_a_host_under_tls_alone_send_no_plaintext_probe() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use openai_protocol::worker::WorkerSpec;
    use smg_worker::{
        identity::{basic::RuntimeType, url_door::ONLY_GRPCS_WORKERS},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        workflow::WorkerKind,
    };
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowInstanceId};

    use super::{stated_kind, ClassifyWorkerTypeStep, NO_EXTERNAL_GRPCS_WORKER};
    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::create_worker_workflow_data,
    };

    let accepted = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&accepted);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the listener's task; the test aborts it at its end"
    )]
    let server = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            counter.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });
    let classify_spec = |spec: WorkerSpec, config: RouterConfig| async move {
        let data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            app_context_for_tests(config, Arc::new(WorkerRegistry::new())),
            WorkerJobAsker::Discovery,
        );
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let result = ClassifyWorkerTypeStep.execute(&mut context).await;
        (result, context.data.worker_kind)
    };
    let keyed = |url: String| {
        let mut spec = WorkerSpec::new(url);
        spec.api_key = Some("never-sent-in-plaintext".to_string());
        spec
    };
    let classify = |url: String, config: RouterConfig| classify_spec(keyed(url), config);
    let tls_only = || RouterConfig {
        require_peer_tls: true,
        ..RouterConfig::default()
    };

    assert_eq!(
        stated_kind(&WorkerSpec::new(format!("grpcs://{addr}"))),
        Some(WorkerKind::Local)
    );
    for config in [RouterConfig::default(), tls_only()] {
        let (result, kind) = classify(format!("grpcs://{addr}"), config).await;
        assert!(matches!(result, Ok(StepResult::Success)), "{result:?}");
        assert_eq!(kind, Some(WorkerKind::Local));
    }
    assert_eq!(accepted.load(Ordering::SeqCst), 0, "a grpcs:// worker");

    // A worker the host would probe is refused ahead of the probes, with
    // a key or without.
    for spec in [
        keyed(format!("http://{addr}")),
        WorkerSpec::new(format!("http://{addr}")),
        WorkerSpec::new(format!("grpc://{addr}")),
    ] {
        let url = spec.url.clone();
        let (result, kind) = classify_spec(spec, tls_only()).await;
        let Err(WorkflowError::StepFailed { message, .. }) = result else {
            panic!("{url} was classified by a host that requires TLS: {result:?}");
        };
        assert!(message.contains(ONLY_GRPCS_WORKERS), "{message}");
        assert_eq!(kind, None);
    }
    // A keyed `grpc://` worker is probed by no host: its key states it
    // local. This step sends it nothing, and the detection step, the next
    // of a local worker, refuses it for a host that requires TLS.
    let (result, kind) = classify(format!("grpc://{addr}"), tls_only()).await;
    assert!(matches!(result, Ok(StepResult::Success)), "{result:?}");
    assert_eq!(kind, Some(WorkerKind::Local));
    assert_eq!(
        accepted.load(Ordering::SeqCst),
        0,
        "a host that requires TLS to its workers"
    );

    // An external worker is reached over HTTP, so its steps would dial
    // the address in plaintext. At a grpcs:// URL it is refused by any
    // host, and a host that requires TLS refuses it at every URL: the
    // step that refuses for such a host is no step of an external worker.
    let external = |url: String| {
        let mut spec = keyed(url);
        spec.runtime_type = RuntimeType::External;
        spec
    };
    for (url, config, reason) in [
        (
            format!("grpcs://{addr}"),
            RouterConfig::default(),
            NO_EXTERNAL_GRPCS_WORKER,
        ),
        (format!("grpcs://{addr}"), tls_only(), ONLY_GRPCS_WORKERS),
        (format!("https://{addr}"), tls_only(), ONLY_GRPCS_WORKERS),
    ] {
        let (result, kind) = classify_spec(external(url.clone()), config).await;
        let Err(WorkflowError::StepFailed { message, .. }) = result else {
            panic!("{url} was classified as an external worker: {result:?}");
        };
        assert!(message.contains(reason), "{url}: {message}");
        assert_eq!(kind, None, "{url}");
    }
    assert_eq!(accepted.load(Ordering::SeqCst), 0, "an external worker");
    // Without the requirement an external worker at an HTTP URL is one.
    let (result, kind) =
        classify_spec(external(format!("http://{addr}")), RouterConfig::default()).await;
    assert!(matches!(result, Ok(StepResult::Success)), "{result:?}");
    assert_eq!(kind, Some(WorkerKind::External));

    // The count is a true one: a host without the requirement does probe.
    let (result, kind) = classify(format!("http://{addr}"), RouterConfig::default()).await;
    assert!(matches!(result, Ok(StepResult::Success)), "{result:?}");
    assert_eq!(kind, Some(WorkerKind::Local));
    assert!(accepted.load(Ordering::SeqCst) > 0);
    server.abort();
}
