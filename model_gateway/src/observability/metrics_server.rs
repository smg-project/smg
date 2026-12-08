//! HTTP server for the Prometheus metrics endpoint (default port 29000).
//! Serves `GET /metrics` (Prometheus).

use std::{net::SocketAddr, sync::Arc, time::Duration};

use axum::{extract::State, response::IntoResponse, routing::get, Router};
use metrics_exporter_prometheus::PrometheusHandle;
use smg_grand_central::engine::InProcess;
use smg_worker::metrics::series as worker_series;
use tokio::task::JoinHandle;
use tracing::{error, info};

use super::metrics::{ShadowsPublished, UPKEEP_INTERVAL_SECS};
use crate::{
    config::bind_socket_addr,
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

#[derive(Clone)]
struct MetricsState {
    handle: PrometheusHandle,
    /// Grand Central, where the gateway started one, and what the
    /// scrapes so far published of its shadow counts. A scrape reads the
    /// engine's fault counts and the size of its session table too, and
    /// keeps nothing of them.
    engine: Option<(&'static InProcess, Arc<ShadowsPublished>)>,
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

/// Start the metrics HTTP/WS server. Binds eagerly so callers fail fast on
/// port conflicts or bad addresses; port 0 binds an OS-assigned ephemeral
/// port. Returns the bound address and the server task handle.
///
/// `engine` is the Grand Central the gateway started, where it started one:
/// each scrape publishes that engine's shadow counts too
/// (`smg_policy_shadow_decisions_total`), and the panics it held and counted
/// (`smg_policy_faults_total`). With no engine neither family is published.
///
/// Each scrape sets the gauge of the classic manual cache too
/// (`smg_manual_policy_cache_entries`), to the size of that engine's session
/// table. With no engine a scrape writes nothing of that gauge: the classic
/// manual policy alone writes it.
///
/// The engine writes the series it keeps itself, behind the page's other
/// text (`InProcess::render_series`, whose doc lists them). Under every
/// spec it writes the two of the spec it runs, `smg_policy_spec_generation`
/// and `smg_policy_spec_apply_total`, and the count of gateways stated to
/// it last, `smg_policy_hosts`, which reads 0 while none was stated. It
/// writes the others where a spec asks for them, as the
/// `smg_policy_admission_*` families under an admission. No recorder of
/// the gateway holds one of them.
///
/// `timeouts` bound a connection that carries no request, as on the data
/// listener.
pub async fn start_metrics_server(
    handle: PrometheusHandle,
    host: String,
    port: u16,
    engine: Option<&'static InProcess>,
    timeouts: ConnectionTimeouts,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    // The same spellings as `--host` (`::` and `[::]` both bind IPv6), and a
    // bad host is a startup error: a silent fallback to 0.0.0.0 would hide a
    // typo and leave an IPv6-only network without metrics.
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
    };

    let app = Router::new().route("/metrics", get(prometheus_handler).with_state(prom_state));
    // A connection that carries no request ends at the bounds of the data
    // listener (`timeouts`), as there.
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
