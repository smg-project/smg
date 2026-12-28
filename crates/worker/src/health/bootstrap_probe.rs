//! A bounded TCP probe of the rendezvous or receive port a disaggregated worker advertises;
//! a worker whose partners fall back to the default bootstrap port is probed there when no port
//! was registered.

use std::{net::IpAddr, time::Duration};

use tokio::net::TcpStream;
use tracing::{debug, info, warn};

use crate::{
    identity::{
        basic::{Worker, WorkerTypeExt, DEFAULT_BOOTSTRAP_PORT, MOONCAKE_CONNECTOR},
        endpoint::{Endpoint, Host, Scheme},
    },
    metrics::writers::Metrics,
    pd::{
        encode::{encode_handoff, EncodeHandoff},
        pairing::KvTransferProfile,
    },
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
    /// Explicitly configured or discovered on the worker as `bootstrap_port`.
    Registered,
    /// Advertised by the engine itself (for example, a managed encoder's `receive_endpoint`).
    Advertised,
    /// Fallback to [`DEFAULT_BOOTSTRAP_PORT`] when no port was registered.
    Default,
}

impl BootstrapPortSource {
    /// The value of the `bootstrap_port_source` log field.
    pub fn label(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Advertised => "advertised",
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

/// Host (IPv6 bracketed, as a worker URL spells it) and port of a managed encoder's advertised
/// HTTP receive facade, or the reason it cannot be probed.
fn parse_receive_endpoint(raw: &str) -> Result<(String, u16), &'static str> {
    if raw.trim().is_empty() {
        return Err("receive_endpoint is empty");
    }
    let endpoint = Endpoint::parse_unranked(raw).map_err(|_| "receive_endpoint is unparsable")?;
    if !matches!(endpoint.scheme(), None | Some(Scheme::Http | Scheme::Https)) {
        return Err("receive_endpoint scheme is not http or https");
    }
    let port = endpoint.port().ok_or("receive_endpoint has no port")?;
    let host = match endpoint.host() {
        Host::Ip(IpAddr::V6(addr)) => format!("[{addr}]"),
        Host::Ip(IpAddr::V4(addr)) => addr.to_string(),
        Host::Name(name) => name.clone(),
        Host::IpcPath(_) => return Err("receive_endpoint uses an IPC path"),
    };
    Ok((host, port))
}

/// Host and port of a managed SGLang encode worker's advertised HTTP receive facade.
///
/// Returns `None` when the worker advertises no `prepared_input` encoder capability, and
/// `Some(Err(reason))` when it advertises `role == "encoder"` with an unusable `receive_endpoint`.
fn prepared_input_receive_address(
    worker: &dyn Worker,
) -> Option<Result<(String, u16), &'static str>> {
    let capability = worker.prepared_input()?;
    (capability.role == "encoder").then(|| parse_receive_endpoint(&capability.receive_endpoint))
}

/// The host, port and port source that `worker`'s disaggregated partners dial; `None` when no
/// partner is handed a rendezvous or receive address, or when `worker.bootstrap_host()` is empty.
fn partners_bootstrap_address(worker: &dyn Worker) -> Option<(String, u16, BootstrapPortSource)> {
    if is_store_prefill_worker(worker) {
        return None;
    }
    let host_and = |port, source| {
        let host = worker.bootstrap_host();
        (!host.is_empty()).then(|| (host.to_string(), port, source))
    };
    let spec = &worker.metadata().spec;
    if matches!(worker.worker_type(), WorkerType::Encode) {
        return match encode_handoff(spec.runtime_type) {
            Some(EncodeHandoff::Rendezvous) => match worker.bootstrap_port() {
                Some(port) => host_and(port, BootstrapPortSource::Registered),
                None => host_and(DEFAULT_BOOTSTRAP_PORT, BootstrapPortSource::Default),
            },
            Some(EncodeHandoff::PreparedInput) => prepared_input_receive_address(worker)
                .and_then(Result::ok)
                .map(|(host, port)| (host, port, BootstrapPortSource::Advertised)),
            Some(EncodeHandoff::Push) | None => None,
        };
    }
    if let Some(port) = worker.bootstrap_port() {
        return host_and(port, BootstrapPortSource::Registered);
    }
    match worker.worker_type() {
        WorkerType::Prefill => {
            let default_applies = match spec.runtime_type {
                RuntimeType::Vllm => spec.kv_connector.as_deref() == Some(MOONCAKE_CONNECTOR),
                // Listed as the PD protocol table lists them, so that a runtime added later
                // decides its probe here instead of inheriting one.
                RuntimeType::Sglang
                | RuntimeType::TokenSpeed
                | RuntimeType::Trtllm
                | RuntimeType::Mlx
                | RuntimeType::Generic
                | RuntimeType::External
                | RuntimeType::Unspecified => true,
            };
            default_applies
                .then(|| host_and(DEFAULT_BOOTSTRAP_PORT, BootstrapPortSource::Default))
                .flatten()
        }
        WorkerType::Regular | WorkerType::Decode | WorkerType::Encode => None,
    }
}

/// `None` when no partner is handed a bootstrap or receive address, or `bootstrap_host()` is empty.
#[cfg(any(test, feature = "test-util"))]
fn effective_bootstrap_port(worker: &dyn Worker) -> Option<(u16, BootstrapPortSource)> {
    partners_bootstrap_address(worker).map(|(_, port, source)| (port, source))
}

/// The bootstrap or receive port the partners of `worker` are handed and where it came from, or
/// `None` when they are handed none or `worker.bootstrap_host()` is empty; for a host's tests.
#[cfg(any(test, feature = "test-util"))]
pub fn effective_bootstrap_port_for_test(
    worker: &dyn Worker,
) -> Option<(u16, BootstrapPortSource)> {
    effective_bootstrap_port(worker)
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

/// Probe, in a task of its own off the registration path, the bootstrap or receive port the
/// partners of `worker` are handed.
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
    if matches!(worker.worker_type(), WorkerType::Encode) {
        let handoff = encode_handoff(worker.metadata().spec.runtime_type);
        if handoff != Some(EncodeHandoff::Rendezvous) {
            if let Some(port) = worker.metadata().operator_bootstrap_port() {
                info!(
                    worker = %worker.redacted_url(),
                    bootstrap_port = port,
                    runtime = %worker.metadata().spec.runtime_type,
                    "Bootstrap port registered on a non-rendezvous encode worker is not used: \
                     its partners do not rendezvous on the port"
                );
            }
        }
        if handoff == Some(EncodeHandoff::PreparedInput) {
            if let Some(Err(reason)) = prepared_input_receive_address(worker) {
                let raw = worker
                    .prepared_input()
                    .map_or("", |cap| cap.receive_endpoint.as_str());
                let redacted = if raw.trim().is_empty() {
                    "<empty>".to_string()
                } else if Endpoint::parse_unranked(raw).is_ok_and(|ep| ep.is_ipc()) {
                    "<ipc address>".to_string()
                } else {
                    Endpoint::redacted_str_unranked(raw)
                };
                warn!(
                    worker = %worker.redacted_url(),
                    receive_endpoint = %redacted,
                    reason,
                    "Managed encode worker advertised an unusable receive_endpoint: the worker \
                     is registered, but prefill partners will fail to fetch embeddings"
                );
                return;
            }
        }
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
    fn a_registered_bootstrap_port_is_the_one_probed_when_the_handoff_uses_it() {
        for (worker_type, runtime, connector) in [
            (WorkerType::Prefill, RuntimeType::Sglang, None),
            (
                WorkerType::Prefill,
                RuntimeType::Vllm,
                Some("NixlConnector"),
            ),
            (WorkerType::Encode, RuntimeType::TokenSpeed, None),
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
        // Non-rendezvous encode workers never hand partners a registered bootstrap_port.
        for runtime in [
            RuntimeType::Sglang,
            RuntimeType::Vllm,
            RuntimeType::Trtllm,
            RuntimeType::Mlx,
            RuntimeType::Generic,
            RuntimeType::Unspecified,
        ] {
            let worker = worker_of(WorkerType::Encode, runtime, None, Some(9090));
            assert_eq!(
                effective_bootstrap_port(&worker),
                None,
                "encode {runtime} with registered port"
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
            (WorkerType::Encode, RuntimeType::TokenSpeed, None),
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
            (WorkerType::Encode, RuntimeType::Sglang, None),
            (WorkerType::Encode, RuntimeType::Vllm, None),
            (WorkerType::Encode, RuntimeType::Trtllm, None),
            (WorkerType::Encode, RuntimeType::Mlx, None),
            (WorkerType::Encode, RuntimeType::Generic, None),
            (WorkerType::Encode, RuntimeType::Unspecified, None),
        ] {
            let worker = worker_of(worker_type, runtime, connector, None);
            assert_eq!(
                effective_bootstrap_port(&worker),
                None,
                "{worker_type} {runtime} {connector:?}"
            );
        }
    }

    fn sglang_prepared_encode_worker(
        url: &str,
        role: &str,
        receive_endpoint: &str,
        bootstrap_port: Option<u16>,
    ) -> impl Worker {
        use crate::pd::prepared_input::CAPABILITY_LABEL;

        let capability = serde_json::json!({
            "version": 1,
            "role": role,
            "receive_endpoint": receive_endpoint,
        })
        .to_string();
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Sglang)
            .bootstrap_port(bootstrap_port)
            .label(CAPABILITY_LABEL, capability)
            .build()
    }

    #[test]
    fn a_managed_sglang_encode_worker_probes_its_advertised_receive_endpoint() {
        assert_eq!(BootstrapPortSource::Advertised.label(), "advertised");
        for (endpoint, expected_host, expected_port) in [
            ("http://10.0.0.9:30001", "10.0.0.9", 30001),
            (
                "https://encoder-0.internal:30002/",
                "encoder-0.internal",
                30002,
            ),
            ("10.0.0.10:30003", "10.0.0.10", 30003),
            ("http://[::1]:30004", "[::1]", 30004),
            ("[2001:db8::1]:30005", "[2001:db8::1]", 30005),
            ("http://s3cret@10.0.0.11:30006", "10.0.0.11", 30006),
        ] {
            let worker =
                sglang_prepared_encode_worker("grpc://192.0.2.1:30010", "encoder", endpoint, None);
            assert_eq!(
                partners_bootstrap_address(&worker),
                Some((
                    expected_host.to_string(),
                    expected_port,
                    BootstrapPortSource::Advertised,
                )),
                "receive_endpoint {endpoint:?} should supply both host and port"
            );
            assert_eq!(
                effective_bootstrap_port(&worker),
                Some((expected_port, BootstrapPortSource::Advertised)),
                "effective_bootstrap_port should match receive_endpoint {endpoint:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_registered_bootstrap_port_never_masks_a_dead_sglang_receive_endpoint() {
        let live_bootstrap = TcpListener::bind("127.0.0.1:0").expect("bind live bootstrap");
        let live_bootstrap_port = live_bootstrap.local_addr().expect("local addr").port();
        let closed_receiver = RefusedAddress::reserve();
        let closed_receive_port = closed_receiver.port();

        let worker = sglang_prepared_encode_worker(
            "grpc://127.0.0.1:30010",
            "encoder",
            &format!("http://127.0.0.1:{closed_receive_port}"),
            Some(live_bootstrap_port),
        );
        assert_eq!(
            partners_bootstrap_address(&worker),
            Some((
                "127.0.0.1".to_string(),
                closed_receive_port,
                BootstrapPortSource::Advertised,
            )),
            "prepared-input handoff must target receive_endpoint over registered bootstrap_port"
        );
        let dead = probe_partners_bootstrap_port(&worker)
            .await
            .expect("dead receive_endpoint is probed")
            .expect_err("live bootstrap_port must not mask a closed receive_endpoint");
        assert_eq!(
            (dead.host.as_str(), dead.port, dead.source),
            (
                "127.0.0.1",
                closed_receive_port,
                BootstrapPortSource::Advertised
            )
        );
    }

    #[test]
    fn a_managed_sglang_encode_worker_without_a_usable_receive_endpoint_is_not_probed() {
        for (role, endpoint, expect_err) in [
            ("encoder", "", true),
            ("encoder", "   ", true),
            ("encoder", "http://10.0.0.9", true),
            ("encoder", "http://10.0.0.9:0", true),
            ("encoder", "http://[::1", true),
            ("encoder", "not a url", true),
            ("encoder", "ipc:///tmp/encoder.sock", true),
            ("encoder", "grpc://10.0.0.9:30010", true),
            ("prefill", "http://10.0.0.9:30001", false),
        ] {
            let worker =
                sglang_prepared_encode_worker("grpc://10.0.0.1:30010", role, endpoint, None);
            assert_eq!(
                partners_bootstrap_address(&worker),
                None,
                "role={role:?} endpoint={endpoint:?} must not fall back to default port 8998"
            );
            assert_eq!(
                matches!(prepared_input_receive_address(&worker), Some(Err(_))),
                expect_err,
                "role={role:?} endpoint={endpoint:?} diagnostic classification"
            );
        }
    }

    #[tokio::test]
    #[tracing_test::traced_test]
    async fn registration_probe_warns_on_unusable_receive_endpoint_and_notes_unused_bootstrap_port()
    {
        let broken = sglang_prepared_encode_worker(
            "grpc://10.0.0.1:30010",
            "encoder",
            "http://s3cret-token@10.0.0.9",
            Some(9090),
        );
        spawn_bootstrap_port_probe(&broken);
        assert!(logs_contain(
            "Bootstrap port registered on a non-rendezvous encode worker is not used"
        ));
        assert!(logs_contain(
            "Managed encode worker advertised an unusable receive_endpoint"
        ));
        assert!(logs_contain("receive_endpoint has no port"));
        assert!(!logs_contain("s3cret-token"));

        let broken_ipc = sglang_prepared_encode_worker(
            "grpc://10.0.0.2:30010",
            "encoder",
            "ipc:///tmp/encoder.sock?token=ipc-s3cret",
            None,
        );
        spawn_bootstrap_port_probe(&broken_ipc);
        assert!(logs_contain("<ipc address>"));
        assert!(logs_contain("receive_endpoint scheme is not http or https"));
        assert!(!logs_contain("ipc-s3cret"));
        assert!(!logs_contain("/tmp/encoder.sock"));
    }

    #[tokio::test]
    #[tracing_test::traced_test]
    async fn registration_probe_stays_quiet_when_encode_bootstrap_port_is_discovered_only() {
        use std::collections::HashMap;

        use crate::identity::metadata::DISAGGREGATION_BOOTSTRAP_PORT_LABEL;

        let discovered_only = BasicWorkerBuilder::new("grpc://10.0.0.3:30010")
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Sglang)
            .label(DISAGGREGATION_BOOTSTRAP_PORT_LABEL, "8998")
            .discovered_labels(HashMap::from([(
                DISAGGREGATION_BOOTSTRAP_PORT_LABEL.to_string(),
                "8998".to_string(),
            )]))
            .build();
        assert_eq!(discovered_only.bootstrap_port(), Some(8998));
        assert_eq!(discovered_only.metadata().operator_bootstrap_port(), None);
        spawn_bootstrap_port_probe(&discovered_only);
        assert!(!logs_contain(
            "Bootstrap port registered on a non-rendezvous encode worker is not used"
        ));
    }

    #[tokio::test]
    async fn registration_probe_dials_advertised_receive_endpoint_and_ignores_bootstrap_port() {
        use tokio::net::TcpListener as AsyncTcpListener;

        let receiver = AsyncTcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind receiver");
        let receiver_port = receiver.local_addr().expect("receiver addr").port();
        let unused_bootstrap = AsyncTcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind bootstrap");
        let bootstrap_port = unused_bootstrap
            .local_addr()
            .expect("bootstrap addr")
            .port();

        let worker = sglang_prepared_encode_worker(
            "grpc://127.0.0.1:30010",
            "encoder",
            &format!("http://127.0.0.1:{receiver_port}"),
            Some(bootstrap_port),
        );
        spawn_bootstrap_port_probe(&worker);

        let accepted = tokio::time::timeout(PROBE_TIMEOUT, receiver.accept())
            .await
            .expect("registration probe dials advertised receive_endpoint in time");
        assert!(accepted.is_ok(), "receiver accepts probe connection");
        assert!(
            tokio::time::timeout(Duration::from_millis(50), unused_bootstrap.accept())
                .await
                .is_err(),
            "unused registered bootstrap_port must not be dialed"
        );
    }

    #[tokio::test]
    async fn a_managed_sglang_encode_probe_dials_its_live_or_closed_receive_endpoint() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ipv4 loopback");
        let live_port = listener.local_addr().expect("local addr").port();
        let live = sglang_prepared_encode_worker(
            "grpc://192.0.2.1:30010",
            "encoder",
            &format!("http://127.0.0.1:{live_port}"),
            None,
        );
        assert_eq!(
            probe_partners_bootstrap_port(&live).await,
            Some(Ok(())),
            "live receive_endpoint must pass the probe even when worker URL host differs"
        );

        let refused = RefusedAddress::reserve();
        let closed_port = refused.port();
        let closed = sglang_prepared_encode_worker(
            "grpc://192.0.2.1:30010",
            "encoder",
            &format!("http://127.0.0.1:{closed_port}"),
            None,
        );
        let dead = probe_partners_bootstrap_port(&closed)
            .await
            .expect("closed receive_endpoint is probed")
            .expect_err("closed receive_endpoint must report DeadBootstrapPort");
        assert_eq!(
            (dead.host.as_str(), dead.port, dead.source),
            ("127.0.0.1", closed_port, BootstrapPortSource::Advertised)
        );

        if let Ok(v6_listener) = TcpListener::bind("[::1]:0") {
            let v6_port = v6_listener.local_addr().expect("v6 local addr").port();
            let live_v6 = sglang_prepared_encode_worker(
                "grpc://192.0.2.1:30010",
                "encoder",
                &format!("http://[::1]:{v6_port}"),
                None,
            );
            assert_eq!(
                probe_partners_bootstrap_port(&live_v6).await,
                Some(Ok(())),
                "live IPv6 receive_endpoint must pass the probe"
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
