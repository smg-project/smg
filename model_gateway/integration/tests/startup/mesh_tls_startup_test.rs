//! Separate processes exercise each gateway's own rustls provider setup. The provider is
//! process-wide and the test binary installs none. `/health` can answer even if the mesh fails.
//! The worker replication tests use a plain mesh because replication is independent of TLS.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::allow_attributes)]

use std::{
    fs::{self, File},
    io::{self, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use common::{
    mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType},
    test_certs::TestCertificates,
};
use openssl::ssl::{HandshakeError, SslConnector, SslFiletype, SslMethod};
use smg_worker::test_support::RefusedAddress;

use crate::{
    common,
    gateway_launch::{base_args, free_ports, launch_with, serial, Until, EXIT_TIMEOUT},
};

const IP: Ipv4Addr = Ipv4Addr::LOCALHOST;
/// Per connect, read or write so a stalled peer fails the probe.
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const STARTUP_TIMEOUT: Duration = Duration::from_secs(90);
const MESH_TIMEOUT: Duration = Duration::from_secs(30);
const SPAWN_ATTEMPTS: usize = 3;
/// Allow for the 3 s broadcast timeout per peer and for the peer to log `Leaving`.
const LEAVE_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mesh {
    /// The listener requires a peer certificate from the mesh CA.
    Mtls,
    Plain,
}

/// Drop tries to stop and reap the process even if an assertion fails.
struct Gateway {
    name: &'static str,
    child: Child,
    log_path: PathBuf,
    http_port: u16,
    mesh_port: u16,
    metrics_port: u16,
}

impl Gateway {
    fn log(&self) -> String {
        fs::read_to_string(&self.log_path).unwrap_or_default()
    }

    fn exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }

    /// HTTP and metrics bind failures report the OS error. Without an address-in-use error,
    /// suspect a conflict on `Mesh server failed` only if the mesh port accepts a connection.
    fn lost_a_port(&self) -> bool {
        let log = self.log();
        log.contains("Address already in use")
            || (log.contains("Mesh server failed") && connect(self.mesh_port).is_ok())
    }

    /// After `/health`, look for an mTLS handshake with `probe` or a plain TCP connection.
    /// A mesh failure may surface about a second after the listener task starts.
    /// `Some` explains a failed health check. Even on `None`, callers must check
    /// `lost_a_port` and verify the mesh because the mesh wait can fail or time out.
    fn start_up(
        &mut self,
        certs: &TestCertificates,
        probe: &(PathBuf, PathBuf),
        mesh: Mesh,
    ) -> Option<&'static str> {
        wait_until(STARTUP_TIMEOUT, || {
            healthy(self) || self.lost_a_port() || self.exited()
        });
        if !healthy(self) {
            return if self.lost_a_port() {
                None
            } else if self.exited() {
                Some("exited before it was healthy")
            } else {
                Some("did not come up")
            };
        }
        wait_until(MESH_TIMEOUT, || {
            let ready = match mesh {
                Mesh::Mtls => matches!(
                    mesh_handshake(self.mesh_port, certs, Some(probe)),
                    Ok(Handshake::Accepted(_))
                ),
                Mesh::Plain => connect(self.mesh_port).is_ok(),
            };
            ready || self.log().contains("Mesh server failed")
        });
        None
    }
}

impl Drop for Gateway {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Pass HTTP, mesh and metrics ports in that order. `peers` lists mesh ports in join order.
/// Skip the drain settle time so the peer can observe API removals within `MESH_TIMEOUT`.
fn spawn_gateway(
    name: &'static str,
    certs: &TestCertificates,
    ports: [u16; 3],
    peers: &[u16],
    mesh: Mesh,
    worker_urls: &[&str],
) -> Gateway {
    let (cert, key) = certs.node_identity(name).expect("node identity");
    let [http_port, mesh_port, metrics_port] = ports;
    let ip = IP.to_string();
    let log_path = certs.temp_dir.path().join(format!("{name}.log"));
    let log = File::create(&log_path).expect("log file");
    let mut command = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"));
    command
        .args(["--host", &ip, "--port", &http_port.to_string()])
        .args(["--prometheus-host", &ip])
        .args(["--prometheus-port", &metrics_port.to_string()])
        .args(["--enable-mesh", "--mesh-server-name", name])
        .args(["--mesh-host", &ip, "--mesh-port", &mesh_port.to_string()])
        .args(["--drain-settle-secs", "0"])
        .args(["--log-level", "info"])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().expect("log handle")))
        .stderr(Stdio::from(log));
    if mesh == Mesh::Mtls {
        command
            .args(["--mesh-tls-ca-cert", certs.ca_cert_str()])
            .arg("--mesh-tls-cert")
            .arg(&cert)
            .arg("--mesh-tls-key")
            .arg(&key);
    }
    if !peers.is_empty() {
        command
            .arg("--mesh-peer-urls")
            .args(peers.iter().map(|port| format!("{IP}:{port}")));
    }
    if !worker_urls.is_empty() {
        command.arg("--worker-urls").args(worker_urls);
    }
    let child = command.spawn().expect("spawn the gateway");
    Gateway {
        name,
        child,
        log_path,
        http_port,
        mesh_port,
        metrics_port,
    }
}

/// Supply unserved ports in `peers_before_a` to test joining A through a later entry.
/// If either gateway appears to have lost a port, retry both within `SPAWN_ATTEMPTS` picks.
fn spawn_pair(
    certs: &TestCertificates,
    probe: &(PathBuf, PathBuf),
    mesh: Mesh,
    peers_before_a: &[u16],
    worker_urls: &[&str],
) -> (Gateway, Gateway) {
    // Keep other launches in this binary from picking any of the six ports during startup.
    let _serial = serial();
    let mut attempts = 0;
    loop {
        attempts += 1;
        let [http_a, mesh_a, metrics_a, http_b, mesh_b, metrics_b] = free_ports::<6>();
        let mut a = spawn_gateway(
            "nodea",
            certs,
            [http_a, mesh_a, metrics_a],
            &[],
            mesh,
            worker_urls,
        );
        let peers: Vec<u16> = peers_before_a.iter().copied().chain([mesh_a]).collect();
        let mut b = spawn_gateway(
            "nodeb",
            certs,
            [http_b, mesh_b, metrics_b],
            &peers,
            mesh,
            &[],
        );
        let failures = [
            a.start_up(certs, probe, mesh),
            b.start_up(certs, probe, mesh),
        ];
        if a.lost_a_port() || b.lost_a_port() {
            assert!(
                attempts < SPAWN_ATTEMPTS,
                "no gateway pair kept its ports in {SPAWN_ATTEMPTS} picks\n{}",
                logs(&[&a, &b])
            );
            continue;
        }
        for (gateway, failure) in [&a, &b].into_iter().zip(failures) {
            assert!(
                failure.is_none(),
                "{} {}\n{}",
                gateway.name,
                failure.unwrap_or_default(),
                logs(&[&a, &b])
            );
        }
        return (a, b);
    }
}

fn connect(port: u16) -> io::Result<TcpStream> {
    let stream = TcpStream::connect_timeout(&SocketAddr::from((IP, port)), IO_TIMEOUT)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    Ok(stream)
}

fn http_get(port: u16, path: &str) -> Option<String> {
    http_request(port, "GET", path, None)
}

/// Supply JSON if sending a body. The raw response includes headers. I/O errors yield `None`.
fn http_request(port: u16, method: &str, path: &str, body: Option<&str>) -> Option<String> {
    let mut stream = connect(port).ok()?;
    let body = body.unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {IP}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    Some(response)
}

fn is_success(response: Option<&str>) -> bool {
    response.is_some_and(|r| r.starts_with("HTTP/1.1 2"))
}

fn body_of(response: &str) -> &str {
    response.split_once("\r\n\r\n").map_or("", |(_, body)| body)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ListedWorker {
    id: String,
    url: String,
    healthy: bool,
}

/// Treat `None` as a failed read. A wait may retry, but only a readable list can prove removal.
fn workers_on(gateway: &Gateway) -> Option<Vec<ListedWorker>> {
    let response = http_get(gateway.http_port, "/workers")?;
    if !response.starts_with("HTTP/1.1 200") {
        return None;
    }
    let list: serde_json::Value = serde_json::from_str(body_of(&response)).ok()?;
    list.get("workers")?
        .as_array()?
        .iter()
        .map(|worker| {
            Some(ListedWorker {
                id: worker.get("id")?.as_str()?.to_owned(),
                url: worker.get("url")?.as_str()?.to_owned(),
                healthy: worker.get("is_healthy")?.as_bool()?,
            })
        })
        .collect()
}

fn healthy_worker_id(gateway: &Gateway, url: &str) -> Option<String> {
    workers_on(gateway)?
        .into_iter()
        .find(|worker| worker.url == url && worker.healthy)
        .map(|worker| worker.id)
}

fn lists_no_worker_at(gateway: &Gateway, url: &str) -> bool {
    workers_on(gateway).is_some_and(|workers| workers.iter().all(|worker| worker.url != url))
}

/// A dedicated runtime lets the worker outlive both gateways in these synchronous tests.
struct MockHttpWorker {
    runtime: tokio::runtime::Runtime,
    worker: MockWorker,
    url: String,
}

impl MockHttpWorker {
    /// Binding picks a port. Hold `serial` here and release it before `spawn_pair`
    /// because the lock is not reentrant.
    fn start() -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime for the mock worker");
        let mut worker = MockWorker::new(MockWorkerConfig {
            port: 0,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });
        let url = runtime
            .block_on(worker.start())
            .expect("the mock worker starts");
        Self {
            runtime,
            worker,
            url,
        }
    }
}

impl Drop for MockHttpWorker {
    fn drop(&mut self) {
        let Self {
            runtime, worker, ..
        } = self;
        runtime.block_on(worker.stop());
    }
}

fn healthy(gateway: &Gateway) -> bool {
    http_get(gateway.http_port, "/health").is_some_and(|r| r.starts_with("HTTP/1.1 200"))
}

/// Only the accepting end counts the sync stream in `router_mesh_peer_connections`.
fn peer_connected(gateway: &Gateway, peer: &str) -> bool {
    let label = format!("peer=\"{peer}\"");
    http_get(gateway.metrics_port, "/metrics").is_some_and(|metrics| {
        metrics.lines().any(|line| {
            line.starts_with("router_mesh_peer_connections")
                && line.contains(&label)
                && line.trim_end().ends_with(" 1")
        })
    })
}

/// The accepting end waits for the first nonempty peer ID before counting the stream.
/// Neither end may leave an empty peer label. `None` means the metrics read failed.
fn nameless_peer_series(gateway: &Gateway) -> Option<Vec<String>> {
    let metrics = http_get(gateway.metrics_port, "/metrics")?;
    Some(
        metrics
            .lines()
            .filter(|line| {
                line.starts_with("router_mesh_peer_connections") && line.contains("peer=\"\"")
            })
            .map(str::to_owned)
            .collect(),
    )
}

/// The gateway logs status changes, so the last transition gives its last reported view.
fn status_on(gateway: &Gateway, member: &str) -> Option<String> {
    let log = gateway.log();
    let prefix = format!("Member {member} is ");
    let line = log.lines().rev().find(|line| line.contains(&prefix))?;
    let status = &line[line.find(&prefix)? + prefix.len()..];
    Some(
        status
            .chars()
            .take_while(char::is_ascii_alphabetic)
            .collect(),
    )
}

fn signal(gateway: &Gateway, signal: &str) {
    let status = Command::new("kill")
        .args([signal, &gateway.child.id().to_string()])
        .status()
        .expect("send the signal");
    assert!(status.success(), "kill {signal} failed: {status}");
}

fn terminate(gateway: &Gateway) {
    signal(gateway, "-TERM");
}

fn pause(gateway: &Gateway) {
    signal(gateway, "-STOP");
}

fn resume(gateway: &Gateway) {
    signal(gateway, "-CONT");
}

#[derive(Debug)]
enum Handshake {
    /// TLS version and ALPN selection, if any.
    Accepted(String),
    /// OpenSSL's reason for the listener's TLS alert.
    Refused(String),
}

fn alert_reason(error: &openssl::ssl::Error) -> Option<String> {
    error
        .ssl_error()?
        .errors()
        .iter()
        .filter_map(|e| e.reason())
        .find(|reason| reason.contains("alert"))
        .map(str::to_owned)
}

/// Trust the mesh CA and present `identity` when supplied. Only a TLS alert counts as
/// refusal. Setup errors, stalls and closes without a verdict return `Err`.
fn mesh_handshake(
    port: u16,
    certs: &TestCertificates,
    identity: Option<&(PathBuf, PathBuf)>,
) -> Result<Handshake, String> {
    let mut builder = SslConnector::builder(SslMethod::tls()).map_err(|e| e.to_string())?;
    builder
        .set_ca_file(&certs.ca_cert_path)
        .map_err(|e| e.to_string())?;
    if let Some((cert, key)) = identity {
        builder
            .set_certificate_chain_file(cert)
            .map_err(|e| e.to_string())?;
        builder
            .set_private_key_file(key, SslFiletype::PEM)
            .map_err(|e| e.to_string())?;
    }
    builder
        .set_alpn_protos(b"\x02h2")
        .map_err(|e| e.to_string())?;
    let tcp = connect(port).map_err(|e| format!("connect: {e}"))?;
    // The socket uses the loopback IP. The node certificate also covers `localhost`.
    let mut tls = match builder.build().connect("localhost", tcp) {
        Ok(tls) => tls,
        Err(HandshakeError::Failure(stream)) => {
            return alert_reason(stream.error())
                .map(Handshake::Refused)
                .ok_or_else(|| format!("handshake: {}", stream.error()));
        }
        Err(HandshakeError::WouldBlock(_)) => {
            return Err(format!(
                "handshake: the listener stalled for {IO_TIMEOUT:?}"
            ));
        }
        Err(HandshakeError::SetupFailure(e)) => return Err(format!("handshake setup: {e}")),
    };
    if identity.is_none() {
        // In TLS 1.3 the client can finish its handshake before the server rejects a
        // missing certificate. Read once to receive the alert.
        return match tls.ssl_read(&mut [0u8; 1]) {
            Err(e) => alert_reason(&e)
                .map(Handshake::Refused)
                .ok_or_else(|| format!("no verdict from the listener: {e}")),
            Ok(n) => Err(format!("{n} bytes from the listener instead of a verdict")),
        };
    }
    let alpn = tls
        .ssl()
        .selected_alpn_protocol()
        .map(|p| String::from_utf8_lossy(p).into_owned());
    Ok(Handshake::Accepted(format!(
        "{} alpn={alpn:?}",
        tls.ssl().version_str()
    )))
}

fn wait_until(timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if condition() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(200));
    }
}

fn logs(gateways: &[&Gateway]) -> String {
    gateways
        .iter()
        .map(|g| format!("--- {} ---\n{}", g.name, g.log()))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn mesh_with_mtls_forms_between_two_gateway_processes() {
    let certs = TestCertificates::generate().expect("test certificates");
    let probe = certs.node_identity("probe").expect("probe identity");
    let (a, b) = spawn_pair(&certs, &probe, Mesh::Mtls, &[], &[]);

    let mut handshake = Err("not attempted".to_owned());
    assert!(
        wait_until(MESH_TIMEOUT, || {
            handshake = mesh_handshake(a.mesh_port, &certs, Some(&probe));
            handshake.is_ok()
        }),
        "no TLS handshake with {}'s mesh listener: {handshake:?}\n{}",
        a.name,
        logs(&[&a, &b])
    );
    assert!(
        matches!(
            &handshake,
            Ok(Handshake::Accepted(negotiated))
                if negotiated.starts_with("TLSv1.3")
                    && negotiated.contains("alpn=Some(\"h2\")")
        ),
        "unexpected handshake with the mesh listener: {handshake:?}"
    );

    let refusal = mesh_handshake(a.mesh_port, &certs, None);
    assert!(
        matches!(
            &refusal,
            Ok(Handshake::Refused(reason)) if reason.contains("certificate required")
        ),
        "a peer without a client certificate was not refused by {}'s mesh listener: \
         {refusal:?}\n{}",
        a.name,
        logs(&[&a, &b])
    );

    assert!(
        wait_until(MESH_TIMEOUT, || peer_connected(&a, "nodeb")
            || peer_connected(&b, "nodea")),
        "the two gateways did not form a mesh\n{}",
        logs(&[&a, &b])
    );
    for gateway in [&a, &b] {
        assert!(
            !gateway.log().contains("Mesh server failed"),
            "{}'s mesh server failed\n{}",
            gateway.name,
            gateway.log()
        );
    }

    // Either peer can prove formation, but both must answer to rule out empty peer labels.
    for gateway in [&a, &b] {
        let nameless = nameless_peer_series(gateway);
        assert!(
            nameless.is_some(),
            "{}'s /metrics did not answer\n{}",
            gateway.name,
            logs(&[&a, &b])
        );
        let nameless = nameless.expect("the endpoint answered");
        assert!(
            nameless.is_empty(),
            "{} carries a peer series without a name: {nameless:?}\n{}",
            gateway.name,
            logs(&[&a, &b])
        );
    }
}

/// On SIGTERM the gateway tries to send `Leaving` to live peers before it stops accepting.
#[test]
fn a_stopping_gateway_leaves_the_mesh() {
    let certs = TestCertificates::generate().expect("test certificates");
    let probe = certs.node_identity("probe").expect("probe identity");
    let (a, mut b) = spawn_pair(&certs, &probe, Mesh::Plain, &[], &[]);
    assert!(
        wait_until(MESH_TIMEOUT, || peer_connected(&a, "nodeb")
            || peer_connected(&b, "nodea")),
        "the two gateways did not form a mesh\n{}",
        logs(&[&a, &b])
    );
    assert!(
        wait_until(MESH_TIMEOUT, || status_on(&a, "nodeb").as_deref()
            == Some("Alive")),
        "{} never saw {} alive: {:?}\n{}",
        a.name,
        b.name,
        status_on(&a, "nodeb"),
        logs(&[&a, &b])
    );

    terminate(&b);

    assert!(
        wait_until(LEAVE_TIMEOUT, || status_on(&a, "nodeb").as_deref()
            == Some("Leaving")),
        "{} did not see {} leave after its SIGTERM; its status there: {:?}\n{}",
        a.name,
        b.name,
        status_on(&a, "nodeb"),
        logs(&[&a, &b])
    );
    assert!(
        wait_until(EXIT_TIMEOUT, || b.exited()),
        "{} did not exit after its SIGTERM\n{}",
        b.name,
        logs(&[&a, &b])
    );
}

#[test]
fn a_worker_registered_on_one_gateway_is_served_through_the_other() {
    let certs = TestCertificates::generate().expect("test certificates");
    let probe = certs.node_identity("probe").expect("probe identity");
    let engine = {
        let _serial = serial();
        MockHttpWorker::start()
    };
    let (a, b) = spawn_pair(&certs, &probe, Mesh::Plain, &[], &[&engine.url]);

    let mut id_on_a = None;
    assert!(
        wait_until(STARTUP_TIMEOUT, || {
            id_on_a = healthy_worker_id(&a, &engine.url);
            id_on_a.is_some()
        }),
        "{} did not register its worker: {:?}\n{}",
        a.name,
        workers_on(&a),
        logs(&[&a, &b])
    );
    let id_on_a = id_on_a.expect("registered");
    assert!(
        wait_until(MESH_TIMEOUT, || healthy_worker_id(&b, &engine.url)
            .as_deref()
            == Some(id_on_a.as_str())),
        "{} did not import {}'s worker under its id {id_on_a}: {:?}\n{}",
        b.name,
        a.name,
        workers_on(&b),
        logs(&[&a, &b])
    );

    // The import is the only worker B has: a completion through B is its.
    let request =
        r#"{"model":"mock-model","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#;
    let mut answer = None;
    assert!(
        wait_until(MESH_TIMEOUT, || {
            answer = http_request(b.http_port, "POST", "/v1/chat/completions", Some(request));
            is_success(answer.as_deref())
                && answer.as_deref().is_some_and(|r| r.contains("mock-model"))
        }),
        "a completion through {} was not served by the imported worker: {answer:?}\n{}",
        b.name,
        logs(&[&a, &b])
    );

    let removal = http_request(a.http_port, "DELETE", &format!("/workers/{id_on_a}"), None);
    assert!(
        is_success(removal.as_deref()),
        "{} did not accept the removal of its worker: {removal:?}\n{}",
        a.name,
        logs(&[&a, &b])
    );
    assert!(
        wait_until(MESH_TIMEOUT, || lists_no_worker_at(&b, &engine.url)),
        "{} kept the worker {} removed: {:?}\n{}",
        b.name,
        a.name,
        workers_on(&b),
        logs(&[&a, &b])
    );
}

/// If A registers a new ID on restart, it must tombstone its old key when B sends it back.
#[test]
fn an_owner_back_from_a_crash_tombstones_the_keys_of_its_earlier_life_so_its_peer_follows_its_removal(
) {
    let certs = TestCertificates::generate().expect("test certificates");
    let probe = certs.node_identity("probe").expect("probe identity");
    let engine = {
        let _serial = serial();
        MockHttpWorker::start()
    };
    let (a, b) = spawn_pair(&certs, &probe, Mesh::Plain, &[], &[&engine.url]);

    let mut first_id = None;
    assert!(
        wait_until(STARTUP_TIMEOUT, || {
            first_id = healthy_worker_id(&a, &engine.url);
            first_id.is_some()
        }),
        "{} did not register its worker: {:?}\n{}",
        a.name,
        workers_on(&a),
        logs(&[&a, &b])
    );
    let first_id = first_id.expect("registered");
    assert!(
        wait_until(MESH_TIMEOUT, || healthy_worker_id(&b, &engine.url)
            .as_deref()
            == Some(first_id.as_str())),
        "{} did not import {}'s worker under its id {first_id}: {:?}\n{}",
        b.name,
        a.name,
        workers_on(&b),
        logs(&[&a, &b])
    );

    let first_life = a.log();
    let ports = [a.http_port, a.mesh_port, a.metrics_port];
    // Hide A's restart under the same name from B's probes. Two failed rounds can mark
    // an unchanged member `Suspected` then `Down`, making the test depend on recovery.
    pause(&b);
    let a = {
        // Keep other launches in this binary off A's ports until it rebinds them.
        let _serial = serial();
        drop(a);
        let mut a = spawn_gateway("nodea", &certs, ports, &[], Mesh::Plain, &[&engine.url]);
        let failure = a.start_up(&certs, &probe, Mesh::Plain);
        assert!(
            failure.is_none() && !a.lost_a_port(),
            "{} did not come back after its crash: {failure:?}\n{}\n--- {} before the crash ---\n{first_life}",
            a.name,
            logs(&[&a]),
            a.name
        );
        a
    };
    // A has no peer URL. Keep B paused until A registers so B cannot return the old key first.
    // If the key arrives first, the startup upsert keeps the old ID. See the `worker_sync` test
    // `a_key_back_before_the_new_life_registers_its_endpoint_is_claimed_under_its_id`.
    let mut second_id = None;
    assert!(
        wait_until(STARTUP_TIMEOUT, || {
            second_id = healthy_worker_id(&a, &engine.url);
            second_id.is_some()
        }),
        "{} did not register its worker again: {:?}\n{}",
        a.name,
        workers_on(&a),
        logs(&[&a, &b])
    );
    let second_id = second_id.expect("registered again");
    assert_ne!(
        second_id, first_id,
        "a gateway back from a crash registers its worker under a fresh id"
    );
    resume(&b);

    // B must rebind its import to the new ID so A's later removal reaches it.
    assert!(
        wait_until(MESH_TIMEOUT, || healthy_worker_id(&b, &engine.url)
            .as_deref()
            == Some(second_id.as_str())),
        "{} kept its import of {}'s worker under the earlier id {first_id}: {:?}\n{}",
        b.name,
        a.name,
        workers_on(&b),
        logs(&[&a, &b])
    );

    let removal = http_request(
        a.http_port,
        "DELETE",
        &format!("/workers/{second_id}"),
        None,
    );
    assert!(
        is_success(removal.as_deref()),
        "{} did not accept the removal of its worker: {removal:?}\n{}",
        a.name,
        logs(&[&a, &b])
    );
    assert!(
        wait_until(MESH_TIMEOUT, || lists_no_worker_at(&b, &engine.url)),
        "{} kept the worker {} removed after its restart: {:?}\n{}",
        b.name,
        a.name,
        workers_on(&b),
        logs(&[&a, &b])
    );
}

/// Mesh TLS flags check file metadata. Preparation must reject bad material before HTTP binds.
#[test]
fn unusable_mesh_tls_material_refuses_the_start() {
    let _serial = serial();
    let certs = TestCertificates::generate().expect("test certificates");
    let (cert, key) = certs.node_identity("nodec").expect("node identity");
    let dir = certs.temp_dir.path();
    let garbage = dir.join("garbage.pem");
    fs::write(&garbage, "not a certificate\n").expect("write the file");
    let empty_ca = dir.join("empty-ca.pem");
    fs::write(&empty_ca, "").expect("write the file");
    let path = |p: &std::path::Path| p.to_str().expect("a UTF-8 path").to_string();
    let ca = path(&certs.ca_cert_path);
    let cases: [(&str, [String; 3]); 3] = [
        (
            "cert-not-a-certificate",
            [ca.clone(), path(&garbage), path(&key)],
        ),
        ("key-is-the-certificate", [ca, path(&cert), path(&cert)]),
        // The client certificate verifier needs a CA certificate.
        (
            "ca-without-a-certificate",
            [path(&empty_ca), path(&cert), path(&key)],
        ),
    ];
    let ip = IP.to_string();
    for (name, [ca, cert, key]) in cases {
        let [http_port, mesh_port, metrics_port] = free_ports();
        let mut args = base_args(http_port, metrics_port);
        args.extend(
            [
                "--enable-mesh",
                "--mesh-host",
                &ip,
                "--mesh-port",
                &mesh_port.to_string(),
                "--mesh-tls-ca-cert",
                &ca,
                "--mesh-tls-cert",
                &cert,
                "--mesh-tls-key",
                &key,
            ]
            .map(str::to_string),
        );
        // Metrics and optional probes bind before mesh preparation. Watch HTTP alone.
        let launch = launch_with(
            &args,
            &[http_port],
            Until::Bound,
            &dir.join(format!("{name}.log")),
        );
        let log = &launch.log;
        assert!(
            launch.bound.is_none(),
            "{name}: the HTTP port answered although the mesh TLS material is unusable\n{log}"
        );
        assert!(
            launch.status.is_some(),
            "{name}: the gateway neither exited nor served within {EXIT_TIMEOUT:?}\n{log}"
        );
        assert!(
            launch.status.is_some_and(|status| !status.success()),
            "{name}: the gateway exited successfully\n{log}"
        );
        assert!(
            !log.contains("panicked"),
            "{name}: a panic is not a configuration error\n{log}"
        );
        for text in [
            "Failed to start the mesh server",
            "--mesh-tls-",
            "mesh TLS material",
        ] {
            assert!(
                log.contains(text),
                "{name}: the error does not name {text:?}\n{log}"
            );
        }
        assert!(
            !log.contains("Mesh server listening on"),
            "{name}: the mesh server served\n{log}"
        );
    }
}

/// Without a live peer, try join URLs in turn with per-entry backoff. One live entry suffices.
#[test]
fn a_gateway_joins_through_its_second_peer_url_when_the_first_is_dead() {
    let certs = TestCertificates::generate().expect("test certificates");
    let probe = certs.node_identity("probe").expect("probe identity");
    // Reserve under `serial` to avoid taking another launch's port. Keep it bound without
    // listening so even our gateways cannot reuse it.
    let dead = {
        let _serial = serial();
        RefusedAddress::reserve()
    };
    let (a, b) = spawn_pair(&certs, &probe, Mesh::Plain, &[dead.port()], &[]);
    assert!(
        wait_until(MESH_TIMEOUT, || status_on(&a, "nodeb").as_deref()
            == Some("Alive")),
        "{} did not join through its second peer URL while the first is dead; its status on {}: {:?}\n{}",
        b.name,
        a.name,
        status_on(&a, "nodeb"),
        logs(&[&a, &b])
    );
}

/// With mesh enabled, every `--mesh-peer-urls` entry must parse as a socket address.
#[test]
fn a_bad_entry_of_the_peer_urls_refuses_the_start_in_any_position() {
    let _serial = serial();
    let certs = TestCertificates::generate().expect("test certificates");
    let [http_port, mesh_port, metrics_port, peer_port] = free_ports();
    let ip = IP.to_string();
    let mut args = base_args(http_port, metrics_port);
    args.extend(
        [
            "--enable-mesh",
            "--mesh-host",
            &ip,
            "--mesh-port",
            &mesh_port.to_string(),
            "--mesh-peer-urls",
            &format!("{IP}:{peer_port}"),
            "nowhere:x",
        ]
        .map(str::to_string),
    );
    let launch = launch_with(
        &args,
        &[http_port],
        Until::Bound,
        &certs.temp_dir.path().join("peer-urls.log"),
    );
    let log = &launch.log;
    assert!(
        launch.bound.is_none(),
        "the HTTP port answered although the second peer URL is no socket address\n{log}"
    );
    assert!(
        launch.status.is_some(),
        "the gateway neither exited nor served within {EXIT_TIMEOUT:?}\n{log}"
    );
    assert!(
        log.contains("nowhere:x"),
        "the refusal names the entry\n{log}"
    );
}
