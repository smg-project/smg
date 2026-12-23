#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes
)]

use std::{
    net::TcpListener,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use opentelemetry_proto::tonic::collector::trace::v1::{
    trace_service_server::{TraceService, TraceServiceServer},
    ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use smg::{
    config::RouterConfig,
    observability::otel_trace,
    server::{self, ServerConfig},
};
use tonic::{
    transport::{server::TcpIncoming, Server},
    Request, Response, Status,
};
use tracing::info_span;
use tracing_subscriber::prelude::*;

#[derive(Clone, Default)]
struct Collector {
    spans: Arc<AtomicUsize>,
}

#[tonic::async_trait]
impl TraceService for Collector {
    async fn export(
        &self,
        request: Request<ExportTraceServiceRequest>,
    ) -> Result<Response<ExportTraceServiceResponse>, Status> {
        let spans = request
            .into_inner()
            .resource_spans
            .iter()
            .flat_map(|resource| &resource.scope_spans)
            .map(|scope| scope.spans.len())
            .sum();
        self.spans.fetch_add(spans, Ordering::SeqCst);
        Ok(Response::new(ExportTraceServiceResponse {
            partial_success: None,
        }))
    }
}

#[test]
fn a_refused_startup_flushes_the_spans_the_exporter_holds() {
    let collector = Collector::default();
    let collector_runtime = tokio::runtime::Runtime::new().unwrap();
    let endpoint = collector_runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let service = TraceServiceServer::new(collector.clone());
        #[expect(
            clippy::disallowed_methods,
            reason = "the collector serves for the rest of the test"
        )]
        let _serving = tokio::spawn(
            Server::builder()
                .add_service(service)
                .serve_with_incoming(TcpIncoming::from(listener)),
        );
        endpoint
    });

    let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = held.local_addr().unwrap().port();

    // The gateway's runtime, with the tracer initialised on it as `startup`
    // does: the exporter's connection lives on the runtime that dialled it.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime
        .block_on(async { otel_trace::otel_tracing_init(true, Some(&endpoint)) })
        .expect("the tracer initialises against a bound collector");

    // The span sits in the batch, half a second short of the timer's export.
    let layer = otel_trace::get_otel_layer().expect("the layer follows the tracer");
    tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
        info_span!(target: "smg::otel-trace", "before_the_refusal").in_scope(|| {});
    });

    let config = ServerConfig {
        shutdown_grace_period_secs: 1,
        ..ServerConfig::minimal(
            RouterConfig::builder()
                .regular_mode(vec![])
                .host("127.0.0.1")
                .port(port)
                .build()
                .expect("a valid configuration"),
        )
    };
    let started = Instant::now();
    let refused = server::run(&runtime, config);
    let elapsed = started.elapsed();
    let received = collector.spans.load(Ordering::SeqCst);

    let error = refused.expect_err("the port is held").to_string();
    assert!(
        error.contains(&format!(
            "Failed to bind the HTTP listener on 127.0.0.1:{port}"
        )),
        "the refusal is the bind's own: {error}"
    );
    assert_eq!(
        received, 1,
        "the span the exporter held reached the collector before the refusal returned \
         (the start-up was refused after {elapsed:?})"
    );
    assert!(
        !otel_trace::is_otel_enabled(),
        "the tracer is shut down after a refused start-up"
    );
    drop(held);
}
