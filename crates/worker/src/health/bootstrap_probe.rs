//! A bounded TCP probe of the rendezvous port a disaggregated worker advertises; a worker
//! registered without one is handed the default port on the request path, so that port is probed.

use std::time::Duration;

use tokio::net::TcpStream;
use tracing::{debug, info, warn};

use crate::{
    identity::{
        basic::{Worker, WorkerTypeExt, DEFAULT_BOOTSTRAP_PORT, MOONCAKE_CONNECTOR},
        endpoint::Endpoint,
    },
    metrics::writers::Metrics,
    pd::pairing::KvTransferProfile,
    worker::{RuntimeType, WorkerType},
};

pub(crate) const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) const PROBE_PHASE: &str = "probe";

/// The `phase` label when the request path runs the probe, after a decode engine failed a request
/// without a reason and its prefill partner's port did not accept a connection.
pub const REQUEST_PHASE: &str = "request";

/// A bootstrap port that did not accept the probe's connection: its host and port, where the port
/// came from, and the connect error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeadBootstrapPort {
    pub host: String,
    pub port: u16,
    pub source: BootstrapPortSource,
    pub error: String,
}

/// Where the port a probe connects to came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapPortSource {
    Registered,
    Default,
}

impl BootstrapPortSource {
    /// The value of the `bootstrap_port_source` log field.
    pub fn label(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Default => "default",
        }
    }
}

/// A prefill worker whose connector writes to a shared store: its partners read its blocks back
/// from the store and are handed no port, whatever port the worker was registered with.
fn is_store_prefill_worker(worker: &dyn Worker) -> bool {
    matches!(worker.worker_type(), WorkerType::Prefill)
        && worker.pd_pairing().profile() == Some(KvTransferProfile::Store)
}

/// `None` when no partner is handed a bootstrap port.
fn effective_bootstrap_port(worker: &dyn Worker) -> Option<(u16, BootstrapPortSource)> {
    if is_store_prefill_worker(worker) {
        return None;
    }
    if let Some(port) = worker.bootstrap_port() {
        return Some((port, BootstrapPortSource::Registered));
    }
    let spec = &worker.metadata().spec;
    let default_applies = match worker.worker_type() {
        WorkerType::Encode => true,
        WorkerType::Prefill => match spec.runtime_type {
            RuntimeType::Vllm => spec.kv_connector.as_deref() == Some(MOONCAKE_CONNECTOR),
            // Listed as the PD protocol table lists them, so that a runtime added later decides
            // its probe here instead of inheriting one.
            RuntimeType::Sglang
            | RuntimeType::TokenSpeed
            | RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::Generic
            | RuntimeType::External
            | RuntimeType::Unspecified => true,
        },
        WorkerType::Regular | WorkerType::Decode => false,
    };
    default_applies.then_some((DEFAULT_BOOTSTRAP_PORT, BootstrapPortSource::Default))
}

/// The bootstrap port the partners of `worker` are handed and where it came from, or `None` when
/// they are handed none; for a host's tests.
#[cfg(any(test, feature = "test-util"))]
pub fn effective_bootstrap_port_for_test(
    worker: &dyn Worker,
) -> Option<(u16, BootstrapPortSource)> {
    effective_bootstrap_port(worker)
}

fn partners_bootstrap_address(worker: &dyn Worker) -> Option<(String, u16, BootstrapPortSource)> {
    let (port, source) = effective_bootstrap_port(worker)?;
    let host = worker.bootstrap_host();
    (!host.is_empty()).then(|| (host.to_string(), port, source))
}

/// A port registered on a vLLM prefill side not on the Mooncake connector plays no part in the
/// handoff, so it never turns a request's failure into a rendezvous failure.
fn handed_on_the_request_path(worker: &dyn Worker) -> bool {
    let spec = &worker.metadata().spec;
    !(matches!(worker.worker_type(), WorkerType::Prefill)
        && matches!(spec.runtime_type, RuntimeType::Vllm)
        && spec.kv_connector.as_deref() != Some(MOONCAKE_CONNECTOR))
}

/// `None` for a worker that is not probed or whose port is not handed on the request path;
/// otherwise whether the port accepted the connection.
pub async fn probe_partners_bootstrap_port(
    worker: &dyn Worker,
) -> Option<Result<(), DeadBootstrapPort>> {
    if !handed_on_the_request_path(worker) {
        return None;
    }
    let (host, port, source) = partners_bootstrap_address(worker)?;
    let probed = probe_bootstrap_port(&host, port, PROBE_TIMEOUT).await;
    Some(probed.map_err(|error| DeadBootstrapPort {
        host,
        port,
        source,
        error,
    }))
}

async fn probe_bootstrap_port(host: &str, port: u16, timeout: Duration) -> Result<(), String> {
    let address = format!("{host}:{port}");
    match tokio::time::timeout(timeout, TcpStream::connect(address.as_str())).await {
        Ok(Ok(_connected)) => Ok(()),
        Ok(Err(error)) => Err(error.to_string()),
        Err(_elapsed) => Err(format!("no answer within {timeout:?}")),
    }
}

/// Probe, in a task of its own off the registration path, the bootstrap port the partners of
/// `worker` are handed.
pub fn spawn_bootstrap_port_probe(worker: &dyn Worker) {
    if is_store_prefill_worker(worker) {
        if let Some(port) = worker.bootstrap_port() {
            info!(
                worker = %worker.redacted_url(),
                bootstrap_port = port,
                kv_connector = worker.metadata().spec.kv_connector.as_deref().unwrap_or(""),
                "Bootstrap port registered on a prefill worker whose KV connector writes to a \
                 shared store is not used: its decode partners read the blocks back from \
                 the store, nothing rendezvous on the port"
            );
        }
        return;
    }
    let Some((host, port, source)) = partners_bootstrap_address(worker) else {
        return;
    };
    let url = worker.url().to_string();
    let worker_type = worker.worker_type().as_metric_label();
    #[expect(
        clippy::disallowed_methods,
        reason = "an advisory probe that ends within its own timeout; nothing waits on it at shutdown"
    )]
    tokio::spawn(async move {
        report_bootstrap_port_probe(&url, worker_type, &host, port, source).await;
    });
}

/// Returns whether the port accepted.
async fn report_bootstrap_port_probe(
    url: &str,
    worker_type: &'static str,
    host: &str,
    port: u16,
    source: BootstrapPortSource,
) -> bool {
    match probe_bootstrap_port(host, port, PROBE_TIMEOUT).await {
        Ok(()) => {
            debug!(
                worker = %Endpoint::redacted_str(url),
                worker_type = worker_type,
                bootstrap_host = host,
                bootstrap_port = port,
                bootstrap_port_source = source.label(),
                "Bootstrap port accepted a connection at registration"
            );
            true
        }
        Err(error) => {
            warn!(
                worker = %Endpoint::redacted_str(url),
                worker_type = worker_type,
                bootstrap_host = host,
                bootstrap_port = port,
                bootstrap_port_source = source.label(),
                error = %error,
                "Bootstrap port did not accept a connection at registration: the worker is \
                 registered, but its disaggregated partners cannot rendezvous there"
            );
            Metrics::record_pd_rendezvous_failure(worker_type, PROBE_PHASE);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use metrics_exporter_prometheus::PrometheusBuilder;

    use super::*;
    use crate::test_support::{BasicWorkerBuilder, RefusedAddress};

    fn worker_of(
        worker_type: WorkerType,
        runtime: RuntimeType,
        kv_connector: Option<&str>,
        bootstrap_port: Option<u16>,
    ) -> impl Worker {
        let mut builder = BasicWorkerBuilder::new("http://prefill-1:8000")
            .worker_type(worker_type)
            .runtime_type(runtime)
            .bootstrap_port(bootstrap_port);
        if let Some(connector) = kv_connector {
            builder = builder.kv_connector(connector);
        }
        builder.build()
    }

    #[test]
    fn a_registered_bootstrap_port_is_the_one_probed_whatever_the_worker() {
        for (worker_type, runtime, connector) in [
            (WorkerType::Prefill, RuntimeType::Sglang, None),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some("NixlConnector"),
            ),
            (WorkerType::Encode, RuntimeType::Sglang, None),
            (WorkerType::Decode, RuntimeType::TokenSpeed, None),
            (WorkerType::Regular, RuntimeType::Vllm, None),
        ] {
            let worker = worker_of(worker_type, runtime, connector, Some(9090));
            assert_eq!(
                effective_bootstrap_port(&worker),
                Some((9090, BootstrapPortSource::Registered)),
                "{worker_type} {runtime} {connector:?}"
            );
        }
    }

    #[test]
    fn a_worker_without_a_bootstrap_port_is_probed_on_the_default_its_partners_are_handed() {
        for (worker_type, runtime, connector) in [
            (WorkerType::Prefill, RuntimeType::Sglang, None),
            (WorkerType::Prefill, RuntimeType::TokenSpeed, None),
            (WorkerType::Prefill, RuntimeType::Unspecified, None),
            (WorkerType::Prefill, RuntimeType::Generic, None),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some(MOONCAKE_CONNECTOR),
            ),
            (WorkerType::Encode, RuntimeType::Sglang, None),
            (WorkerType::Encode, RuntimeType::Vllm, None),
        ] {
            let worker = worker_of(worker_type, runtime, connector, None);
            assert_eq!(
                effective_bootstrap_port(&worker),
                Some((DEFAULT_BOOTSTRAP_PORT, BootstrapPortSource::Default)),
                "{worker_type} {runtime} {connector:?}"
            );
        }
    }

    #[test]
    fn a_worker_no_partner_is_handed_a_bootstrap_port_for_is_not_probed() {
        for (worker_type, runtime, connector) in [
            (WorkerType::Decode, RuntimeType::Sglang, None),
            (
                WorkerType::Decode,
                RuntimeType::Vllm,
                Some(MOONCAKE_CONNECTOR),
            ),
            (WorkerType::Regular, RuntimeType::Sglang, None),
            (WorkerType::Prefill, RuntimeType::Vllm, None),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some("NixlConnector"),
            ),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some("MoRIIOConnector"),
            ),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some("LMCacheConnector"),
            ),
        ] {
            let worker = worker_of(worker_type, runtime, connector, None);
            assert_eq!(
                effective_bootstrap_port(&worker),
                None,
                "{worker_type} {runtime} {connector:?}"
            );
        }
    }

    #[test]
    fn a_store_prefill_worker_is_not_probed_whatever_port_it_was_registered_with() {
        for connector in [
            "MooncakeStoreConnector",
            "SharedStorageConnector",
            "FlexKVConnectorV1",
        ] {
            for port in [Some(8998), Some(9090), None] {
                let worker = worker_of(
                    WorkerType::Prefill,
                    RuntimeType::Vllm,
                    Some(connector),
                    port,
                );
                assert_eq!(
                    effective_bootstrap_port(&worker),
                    None,
                    "{connector} {port:?}"
                );
            }
        }
        let rendezvous = worker_of(
            WorkerType::Prefill,
            RuntimeType::Vllm,
            Some(MOONCAKE_CONNECTOR),
            Some(8998),
        );
        assert_eq!(
            effective_bootstrap_port(&rendezvous),
            Some((8998, BootstrapPortSource::Registered))
        );
    }

    #[tokio::test]
    async fn a_bootstrap_port_probe_passes_a_listening_port() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        assert_eq!(
            probe_bootstrap_port("127.0.0.1", port, PROBE_TIMEOUT).await,
            Ok(())
        );
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let accepted = {
            let _guard = metrics::set_default_local_recorder(&recorder);
            report_bootstrap_port_probe(
                "http://127.0.0.1:8000",
                WorkerType::Prefill.as_str(),
                "127.0.0.1",
                port,
                BootstrapPortSource::Registered,
            )
            .await
        };
        assert!(accepted);
        assert!(
            !handle.render().contains("smg_pd_rendezvous_failures_total"),
            "{}",
            handle.render()
        );
    }

    #[tokio::test]
    async fn a_bootstrap_port_probe_reaches_an_ipv6_host_as_a_worker_url_spells_it() {
        // No IPv6 loopback on this host: nothing to probe.
        let Ok(listener) = TcpListener::bind("[::1]:0") else {
            return;
        };
        let port = listener.local_addr().expect("address").port();
        assert_eq!(
            probe_bootstrap_port("[::1]", port, PROBE_TIMEOUT).await,
            Ok(())
        );
    }

    fn loopback_prefill(bootstrap_port: u16) -> impl Worker {
        BasicWorkerBuilder::new("grpc://127.0.0.1:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .bootstrap_port(Some(bootstrap_port))
            .build()
    }

    fn loopback_prefill_side(
        runtime: RuntimeType,
        kv_connector: Option<&str>,
        port: u16,
    ) -> impl Worker {
        let mut builder = BasicWorkerBuilder::new("grpc://127.0.0.1:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(runtime)
            .bootstrap_port(Some(port));
        if let Some(connector) = kv_connector {
            builder = builder.kv_connector(connector);
        }
        builder.build()
    }

    #[tokio::test]
    async fn a_port_the_request_path_does_not_hand_is_not_probed_for_a_request() {
        let refused = RefusedAddress::reserve();
        let port = refused.port();
        for connector in [None, Some("NixlConnector"), Some("MoRIIOConnector")] {
            let worker = loopback_prefill_side(RuntimeType::Vllm, connector, port);
            assert_eq!(
                effective_bootstrap_port(&worker),
                Some((port, BootstrapPortSource::Registered)),
                "{connector:?}"
            );
            assert_eq!(
                probe_partners_bootstrap_port(&worker).await,
                None,
                "{connector:?}"
            );
        }
        for (runtime, connector) in [
            (RuntimeType::Vllm, Some(MOONCAKE_CONNECTOR)),
            (RuntimeType::Sglang, None),
            (RuntimeType::TokenSpeed, None),
        ] {
            let dead =
                probe_partners_bootstrap_port(&loopback_prefill_side(runtime, connector, port))
                    .await
                    .expect("the port is handed on the request path")
                    .expect_err("nothing listens there");
            assert_eq!(
                (dead.port, dead.source),
                (port, BootstrapPortSource::Registered),
                "{runtime} {connector:?}"
            );
        }
    }

    #[tokio::test]
    async fn the_partners_port_probe_names_a_dead_port_and_passes_a_live_one() {
        let refused = RefusedAddress::reserve();
        let port = refused.port();
        let dead = probe_partners_bootstrap_port(&loopback_prefill(port))
            .await
            .expect("a prefill side is probed")
            .expect_err("nothing listens there");
        assert_eq!(
            (dead.host.as_str(), dead.port, dead.source),
            ("127.0.0.1", port, BootstrapPortSource::Registered)
        );
        assert!(!dead.error.is_empty());

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        assert_eq!(
            probe_partners_bootstrap_port(&loopback_prefill(port)).await,
            Some(Ok(()))
        );

        let decode = BasicWorkerBuilder::new("grpc://127.0.0.1:30001")
            .worker_type(WorkerType::Decode)
            .build();
        assert_eq!(probe_partners_bootstrap_port(&decode).await, None);
    }

    #[tokio::test]
    #[tracing_test::traced_test]
    async fn the_registration_probe_dials_the_host_a_client_dials() {
        let refused = RefusedAddress::reserve();
        let worker = BasicWorkerBuilder::new("http://s3cret-token@2130706433")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .bootstrap_port(Some(refused.port()))
            .build();

        let (host, port, source) = partners_bootstrap_address(&worker)
            .expect("a prefill side registered with a port is probed");
        assert_eq!(host, "127.0.0.1");
        let worker_type = worker.worker_type().as_metric_label();
        let accepted =
            report_bootstrap_port_probe(worker.url(), worker_type, &host, port, source).await;

        assert!(!accepted);
        assert!(logs_contain("bootstrap_host=\"127.0.0.1\""));
        assert!(!logs_contain("bootstrap_host=\"s3cret-token\""));
    }

    #[tokio::test]
    async fn a_bootstrap_port_probe_fails_a_closed_port_and_counts_it() {
        let refused = RefusedAddress::reserve();
        let port = refused.port();
        let error = probe_bootstrap_port("127.0.0.1", port, PROBE_TIMEOUT)
            .await
            .expect_err("nothing listens there");
        assert!(!error.is_empty());

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let accepted = {
            let _guard = metrics::set_default_local_recorder(&recorder);
            report_bootstrap_port_probe(
                "http://127.0.0.1:8000",
                WorkerType::Prefill.as_str(),
                "127.0.0.1",
                port,
                BootstrapPortSource::Default,
            )
            .await
        };
        assert!(!accepted);
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
            .unwrap_or_else(|| panic!("the failed probe is counted:\n{rendered}"));
        assert!(
            line.contains(r#"leg="prefill""#)
                && line.contains(r#"phase="probe""#)
                && line.ends_with(" 1"),
            "{line}"
        );
    }
}
