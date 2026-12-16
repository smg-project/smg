use std::{
    collections::HashMap,
    net::{SocketAddr, TcpStream},
    pin::pin,
    sync::Arc,
    task::Poll,
    time::Duration,
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{RuntimeType, WorkerSpec, WorkerType},
};
use smg_service_discovery::{DiscoveryHost, DISCOVERY_PROVIDER_LABEL};
use smg_worker::{
    identity::basic::{ConnectionMode, DEFAULT_BOOTSTRAP_PORT},
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    registry::{RemoteWorkerState, WorkerId, WorkerOrigin},
    workflow::{CreateLocalWorkerStep, WorkerKind, WorkflowHost},
};
use tokio::time;
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

use crate::{
    app_context::testing::{app_context_for_tests, create_test_app_context},
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    server::http_client,
    workflow::{
        steps::{create_worker_workflow_data, RegisterWorkersStep},
        Job, JobQueue, JobQueueConfig,
    },
};

/// Discovery budgets 20 attempts per success. The default health threshold is two successes.
#[test]
fn the_context_stamps_its_credential_and_the_discovered_budget() {
    let router_config = RouterConfig::builder()
        .api_key("router-key")
        .build_unchecked();
    let context = app_context_for_tests(router_config, Arc::new(WorkerRegistry::new()));
    let mut spec = WorkerSpec::new("http://10.0.0.1:8080");
    context.stamp(&mut spec);

    assert_eq!(spec.api_key.as_deref(), Some("router-key"));
    assert_eq!(
        spec.max_connection_attempts,
        context
            .router_config
            .connection_attempt_budget(RouterConfig::DISCOVERED_WORKER_ATTEMPTS_PER_SUCCESS)
    );
    assert_eq!(spec.max_connection_attempts, 40);
}

/// `stamp` checks each URL separately. A probe decides whether a bare address keeps the key.
#[test]
fn the_context_withholds_its_key_from_a_grpc_address_only() {
    let grpc = RouterConfig::builder()
        .api_key("router-key")
        .grpc_connection()
        .build_unchecked();
    let http = RouterConfig::builder()
        .api_key("router-key")
        .build_unchecked();
    for (router_config, url, key) in [
        (http.clone(), "grpc://10.0.0.1:50051", None),
        (http, "10.0.0.1:50051", Some("router-key")),
        (grpc.clone(), "10.0.0.1:50051", Some("router-key")),
        (grpc, "http://10.0.0.1:50051", Some("router-key")),
    ] {
        let context = app_context_for_tests(router_config, Arc::new(WorkerRegistry::new()));
        let mut spec = WorkerSpec::new(url);
        context.stamp(&mut spec);
        assert_eq!(spec.api_key.as_deref(), key, "{url}");
        assert!(context.withholds_its_key_from_grpc());
    }
}

/// A peer's worker can carry the same provider label as a local worker. Its `Mesh` origin
/// keeps local discovery from removing it while the peer still publishes it.
#[test]
fn the_context_answers_a_workers_origin_as_the_registry_holds_it() {
    let context = create_test_app_context();

    let own_url = "http://10.0.0.1:8080";
    let own = BasicWorkerBuilder::new(own_url)
        .model(ModelCard::new("m"))
        .labels(HashMap::from([(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            "kubernetes".to_string(),
        )]))
        .build();
    context
        .worker_registry
        .register(Arc::new(own))
        .expect("the registration");

    let peer_url = "http://10.0.0.3:8080";
    let mut spec = WorkerSpec::new(peer_url);
    spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        "kubernetes".to_string(),
    );
    context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-w1".to_string(),
            model_id: "m".to_string(),
            url: peer_url.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&spec).expect("a spec encodes"),
        });

    let host: &dyn DiscoveryHost = &*context;
    let listed = host.workers();
    let origin_and_provider = |url: &str| {
        let (id, worker) = listed
            .iter()
            .find(|(_, worker)| worker.url() == url)
            .expect("the context lists the worker");
        let provider = worker
            .metadata()
            .spec
            .labels
            .get(DISCOVERY_PROVIDER_LABEL)
            .cloned();
        (host.origin_of(id), provider)
    };
    let kubernetes = Some("kubernetes".to_string());
    assert_eq!(
        origin_and_provider(own_url),
        (Some(WorkerOrigin::Local), kubernetes.clone())
    );
    assert_eq!(
        origin_and_provider(peer_url),
        (Some(WorkerOrigin::Mesh), kubernetes),
        "a peer's worker under the provider's label is not this node's to own"
    );
    assert_eq!(
        host.origin_of(&WorkerId::from_string("held-by-nobody".to_string())),
        None
    );
}

/// While discovery waits for a slot, a POST for the same URL must see a registration in flight.
#[tokio::test]
async fn an_addition_waiting_for_a_queue_slot_holds_its_urls_claim() {
    let context = create_test_app_context();
    assert!(context.jobs().is_none(), "no queue stands yet");
    // The dispatcher waits forever for a permit, leaving the next job to fill the slot.
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).ok();
    let registration = |url: &str, registration_mode| Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    for other in 1.. {
        tokio::task::yield_now().await;
        if queue.get_load_info().0 == 1 {
            break;
        }
        let url = format!("http://10.0.0.{other}:8080");
        queue
            .submit(registration(&url, WorkerRegistrationMode::Upsert))
            .await
            .expect("a slot");
    }

    let jobs = context.jobs().expect("the queue stands");
    let url = "http://10.0.9.1:8080";
    assert!(!jobs.job_in_flight(url), "no job of the address yet");
    let mut addition = pin!(jobs.add_worker(
        WorkerSpec::new(url),
        WorkerRegistrationMode::Upsert,
        WorkerJobAsker::Discovery
    ));
    assert!(
        matches!(futures::poll!(addition.as_mut()), Poll::Pending),
        "the addition waits for a queue slot"
    );

    assert!(jobs.job_in_flight(url), "the waiting addition is in flight");
    assert!(
        !queue.claim_if_idle(&registration(url, WorkerRegistrationMode::CreateOnly)),
        "the waiting addition holds its URL: a POST of it is told to poll"
    );
}

/// Without a bootstrap annotation the prefill spec leaves the port unset. Requests and the
/// registration probe use the default port. Probe failures count as for an explicit port.
#[tokio::test]
async fn a_discovered_prefill_worker_without_a_bootstrap_annotation_is_probed_on_the_default_port()
{
    // The failure counter cannot distinguish a successful probe from a skipped one.
    let default_port = SocketAddr::from(([127, 0, 0, 1], DEFAULT_BOOTSTRAP_PORT));
    if TcpStream::connect_timeout(&default_port, Duration::from_millis(500)).is_ok() {
        return;
    }

    let context = create_test_app_context();
    // Discovery gets the KV settings from the provider. Registration detects the runtime.
    let mut spec = WorkerSpec::new("127.0.0.1:18081");
    spec.worker_type = WorkerType::Prefill;
    spec.kv_connector = Some("MooncakeConnector".to_string());
    spec.kv_role = Some("kv_producer".to_string());
    spec.kv_engine_id = Some("engine-1".to_string());
    context.stamp(&mut spec);
    assert_eq!(spec.bootstrap_port, None, "no annotation, no port");
    spec.runtime_type = RuntimeType::Vllm;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&context),
        WorkerJobAsker::Discovery,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let registered = &ctx.data.actual_workers.as_ref().unwrap()[0];
    assert_eq!(
        registered.bootstrap_port(),
        None,
        "the spec keeps what was discovered"
    );

    // The probe runs off the path, within its own timeout.
    let deadline = time::Instant::now() + Duration::from_secs(5);
    let counted = loop {
        let rendered = handle.render();
        if let Some(line) = rendered
            .lines()
            .find(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
        {
            break line.to_string();
        }
        assert!(
            time::Instant::now() < deadline,
            "the failed probe of the default port is counted within its timeout:\n{rendered}"
        );
        time::sleep(Duration::from_millis(20)).await;
    };
    assert!(
        counted.contains(r#"leg="prefill""#)
            && counted.contains(r#"phase="probe""#)
            && counted.ends_with(" 1"),
        "{counted}"
    );
}
