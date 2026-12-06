//! A worker its host built no client for: the one build of its slot failed
//! (the slot's seam at the build, `LazyHttpClient::unbuildable`). The health
//! probe and the admin posts answer the cause as their failure, at each
//! ask, and none is a panic. An implementation of the trait that is no
//! `BasicWorker` is asked by the trait, as before.

use std::{any::Any, sync::Arc};

use async_trait::async_trait;

use crate::{
    connection::{
        client_factory::http_client_builder,
        engine::EngineConnection,
        http_client::{build_client, LazyHttpClient, NO_CLIENT},
    },
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{
            try_http_client, BasicWorker, ConnectionMode, ProfileOptions, Worker, WorkerMetadata,
            WorkerType,
        },
        error::{WorkerError, WorkerResult},
    },
    test_support::{BasicWorkerBuilder, RefusedAddress},
    worker::WorkerStatus,
};

/// A worker over HTTP at `url` that its host built no client for.
fn clientless(url: &str) -> BasicWorker {
    let mut worker = BasicWorkerBuilder::new(url).build();
    worker.http_client = Arc::new(LazyHttpClient::unbuildable());
    worker
}

/// The health probe fails with the cause, and the message writes the
/// worker's address redacted.
#[tokio::test]
async fn the_probe_fails_with_the_cause() {
    let worker = clientless("http://user:s3cret@worker:8000");
    for _ in 0..2 {
        let error = worker
            .check_health_async()
            .await
            .expect_err("no client asks the worker");
        assert!(
            matches!(&error, WorkerError::ConnectionFailed { reason, .. } if reason == NO_CLIENT),
            "{error}"
        );
        assert_eq!(
            error.to_string(),
            format!("Connection failed for worker http://***@worker:8000: {NO_CLIENT}")
        );
    }
}

/// Each admin post answers its own call's failure with the cause.
#[tokio::test]
async fn each_admin_post_fails_with_the_cause() {
    let worker = clientless("http://worker:8000");
    let answers = [
        ("flush_cache", worker.flush_cache().await),
        (
            "start_profile",
            worker.start_profile(&ProfileOptions::default()).await,
        ),
        ("stop_profile", worker.stop_profile().await),
    ];
    for (call, answer) in answers {
        let error = answer.expect_err("no client posts the call");
        assert!(
            matches!(
                &error,
                WorkerError::OperationFailed { operation, reason, .. }
                    if operation == call && reason == NO_CLIENT
            ),
            "{error}"
        );
    }
}

/// An implementation of the trait that is no `BasicWorker`: a wrapper that
/// hands a client of its own and keeps every default. It answers `as_any`
/// with itself or, where `as_inner` says so, with the worker it wraps. It
/// answers the two calls for its client with its own, and every other
/// required call with that worker.
#[derive(Debug)]
struct Behind {
    worker: BasicWorker,
    client: Arc<reqwest::Client>,
    as_inner: bool,
}

#[async_trait]
impl Worker for Behind {
    fn as_any(&self) -> &dyn Any {
        if self.as_inner {
            self.worker.as_any()
        } else {
            self
        }
    }
    fn url(&self) -> &str {
        self.worker.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.worker.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.worker.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.worker.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.worker.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.worker.set_status(status);
    }
    fn load(&self) -> usize {
        self.worker.load()
    }
    fn increment_load(&self) {
        self.worker.increment_load();
    }
    fn decrement_load(&self) {
        self.worker.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.worker.routing_key_load()
    }
    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.worker.routing_key_inflight(routing_key)
    }
    fn increment_routing_key_load(&self, routing_key: &str) {
        self.worker.increment_routing_key_load(routing_key);
    }
    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.worker.decrement_routing_key_load(routing_key);
    }
    fn processed_requests(&self) -> usize {
        self.worker.processed_requests()
    }
    fn increment_processed(&self) {
        self.worker.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.worker.metadata()
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.worker.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.worker.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.worker.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.worker.resilience()
    }
    fn http_client(&self) -> &reqwest::Client {
        &self.client
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        Some(Arc::clone(&self.client))
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.worker.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.worker.engine_connection().await
    }
}

/// The crate's ask finds the slot of a `BasicWorker` behind the trait: the
/// object itself says its type. Any other implementation is asked by the
/// trait, whatever its `as_any` answers: a wrapper of a worker with no
/// client hands its own client, and an admin post of its goes out by that
/// client, to an address where nothing listens. The wrapper's client is
/// built as the cache's are, with the platform's roots or with none.
#[tokio::test]
async fn another_implementation_is_asked_by_the_trait() {
    let behind_the_trait: Arc<dyn Worker> = Arc::new(clientless("http://worker:8000"));
    assert_eq!(try_http_client(&*behind_the_trait).err(), Some(NO_CLIENT));

    for as_inner in [false, true] {
        let refused = RefusedAddress::reserve();
        let client = build_client(http_client_builder, false, "the wrapper's client")
            .expect("a client, with the platform's roots or with none");
        let other = Behind {
            worker: clientless(&refused.http_url()),
            client: Arc::new(client),
            as_inner,
        };
        let asked = try_http_client(&other).expect("the wrapper's own client");
        assert!(
            std::ptr::eq(asked, Arc::as_ptr(&other.client)),
            "as_inner: {as_inner}"
        );
        let error = other
            .flush_cache()
            .await
            .expect_err("nothing listens at the address");
        assert!(
            matches!(
                &error,
                WorkerError::OperationFailed { operation, reason, .. }
                    if operation == "flush_cache" && reason != NO_CLIENT
            ),
            "as_inner: {as_inner}: {error}"
        );
    }
}
