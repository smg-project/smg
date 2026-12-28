use std::{net::SocketAddr, sync::Arc, time::Duration};

use axum::{extract::State, response::IntoResponse, routing::get, Router};
use metrics_exporter_prometheus::PrometheusHandle;
use smg_grand_central::engine::InProcess;
use smg_worker::metrics::series as worker_series;
use tokio::task::JoinHandle;
use tracing::{error, info};

use super::metrics::{ShadowsPublished, UPKEEP_INTERVAL_SECS};
use crate::{
    admin::worker_drains::DrainReceiptStore,
    config::bind_socket_addr,
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

#[derive(Clone)]
struct MetricsState {
    handle: PrometheusHandle,
    engine: Option<(&'static InProcess, Arc<ShadowsPublished>)>,
    receipts: Option<Arc<DrainReceiptStore>>,
}

async fn prometheus_handler(State(state): State<MetricsState>) -> impl IntoResponse {
    super::metrics::record_tokenizer_cache_activity();
    super::metrics::record_detokenize_activity();
    super::metrics::record_tokenizer_encode_activity();
    if let Some((engine, published)) = &state.engine {
        super::metrics::record_policy_shadow_activity(engine, published);
        super::metrics::record_policy_fault_activity(engine);
        super::metrics::record_policy_session_keys(engine);
    }
    let mut body = state.handle.render();
    worker_series::render_into(&mut body);
    if let Some((engine, _)) = &state.engine {
        engine.render_series(&mut body);
    }
    if let Some(receipts) = &state.receipts {
        receipts.render_series(&mut body);
    }
    (
        [(
            http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

async fn bind_metrics_listener(addr: SocketAddr) -> Result<tokio::net::TcpListener, String> {
    tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("failed to bind metrics server on {addr}: {e}"))
}

/// Binds eagerly so callers fail fast on port conflicts or bad addresses; port 0 binds an
/// OS-assigned ephemeral port.
pub async fn start_metrics_server(
    handle: PrometheusHandle,
    host: String,
    port: u16,
    engine: Option<&'static InProcess>,
    timeouts: ConnectionTimeouts,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    start_metrics_server_with_receipts(handle, host, port, engine, timeouts, None).await
}

pub(crate) async fn start_metrics_server_with_receipts(
    handle: PrometheusHandle,
    host: String,
    port: u16,
    engine: Option<&'static InProcess>,
    timeouts: ConnectionTimeouts,
    receipts: Option<Arc<DrainReceiptStore>>,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    // A bad host is a startup error: a silent fallback to 0.0.0.0 would hide a typo and leave an
    // IPv6-only network without metrics.
    let addr = bind_socket_addr(&host, port).map_err(|e| format!("metrics server: {e}"))?;

    let listener = bind_metrics_listener(addr).await?;
    let bound_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to read metrics server local address: {e}"))?;

    info!("Metrics server listening on {bound_addr} (/metrics)");

    // Spawn upkeep task — required by install_recorder() for histogram maintenance.
    let upkeep_handle = handle.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "upkeep task runs for the lifetime of the process"
    )]
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(UPKEEP_INTERVAL_SECS)).await;
            upkeep_handle.run_upkeep();
            worker_series::run_upkeep();
        }
    });

    let prom_state = MetricsState {
        handle,
        engine: engine.map(|engine| (engine, Arc::default())),
        receipts,
    };

    let app = Router::new().route("/metrics", get(prometheus_handler).with_state(prom_state));
    let server = listener
        .into_std()
        .and_then(axum_server::from_tcp)
        .map_err(|e| format!("failed to adopt metrics server socket: {e}"))?
        .acceptor(http_acceptor(timeouts));

    #[expect(
        clippy::disallowed_methods,
        reason = "metrics server runs for the lifetime of the process"
    )]
    let server_task = tokio::spawn(async move {
        if let Err(e) = server.serve(app.into_make_service()).await {
            error!("Metrics server error: {e}");
        }
    });

    Ok((bound_addr, server_task))
}

#[cfg(test)]
#[path = "../../tests/unit/observability/metrics_server/tests.rs"]
mod tests;
