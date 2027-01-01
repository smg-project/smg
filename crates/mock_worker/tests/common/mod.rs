#![allow(
    dead_code,
    clippy::allow_attributes,
    reason = "each test binary reads the helpers it needs; the others are unused there"
)]

use std::{
    io::{ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener as StdTcpListener, TcpStream, UdpSocket},
    process::{self, Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex, OnceLock, PoisonError,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::Context as _;
use futures::StreamExt;
use mock_worker::{admin, admin_ops::AdminOps, config::Config, grpc::serve_with_listener, http};
use serde_json::Value;
use smg_grpc_client::{tokenspeed_proto as ts, TokenSpeedSchedulerClient};
use tokio::net::TcpListener;

/// The client takes the process-level TLS crypto provider and panics at build time when there is
/// none, so the crate's installer runs first.
#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
pub fn http_client() -> reqwest::Client {
    mock_worker::tls::install_crypto_provider();
    reqwest::Client::new()
}

pub async fn get_json(client: &reqwest::Client, url: &str) -> anyhow::Result<Value> {
    Ok(client
        .get(url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

pub async fn wait_for_status(
    http: &reqwest::Client,
    url: &str,
    ready: impl Fn(&Value) -> bool,
) -> anyhow::Result<Value> {
    tokio::time::timeout(
        Duration::from_secs(5),
        poll_status(|| get_json(http, url), ready),
    )
    .await
    .with_context(|| format!("waiting for the worker at {url}"))?
}

pub async fn poll_status(
    mut read: impl AsyncFnMut() -> anyhow::Result<Value>,
    ready: impl Fn(&Value) -> bool,
) -> anyhow::Result<Value> {
    loop {
        let status = read().await?;
        if ready(&status) {
            return Ok(status);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

pub const MAX_BIND_ATTEMPTS: usize = 3;

pub fn free_port() -> anyhow::Result<u16> {
    Ok(free_ports::<1>()?[0])
}

pub fn free_ports<const N: usize>() -> anyhow::Result<[u16; N]> {
    let mut listeners = Vec::with_capacity(N);
    let mut ports = [0u16; N];
    for slot in &mut ports {
        let l = StdTcpListener::bind("127.0.0.1:0").context("bind a free port")?;
        *slot = l.local_addr().context("listener address")?.port();
        listeners.push(l);
    }
    Ok(ports)
}

// Mirrors kv_zmq::bind::port_leases (20000..30000, step 1, loopback UDP leases held for
// process lifetime, four-probe TCP check) so unit and integration test binaries exclude each other.
pub const LEASED_PORT_BASE: u16 = 20_000;
pub const LEASED_PORT_WIDTH: u16 = 10_000;

pub fn probe_tcp_free(port: u16, probe_ipv6: bool) -> bool {
    let loopback_in_use = |ip: &str| {
        matches!(
            StdTcpListener::bind((ip, port)),
            Err(e) if e.kind() == ErrorKind::AddrInUse
        )
    };
    if loopback_in_use("127.0.0.1") {
        return false;
    }
    let Ok(v4) = StdTcpListener::bind(("0.0.0.0", port)) else {
        return false;
    };
    drop(v4);
    if !probe_ipv6 {
        return true;
    }
    if loopback_in_use("::1") {
        return false;
    }
    StdTcpListener::bind(("::", port)).is_ok()
}

pub fn has_ipv6() -> bool {
    static HAS_IPV6: OnceLock<bool> = OnceLock::new();
    *HAS_IPV6.get_or_init(|| StdTcpListener::bind(("::", 0)).is_ok())
}

pub fn leased_port_from(
    cursor: &AtomicU32,
    leases: &Mutex<Vec<UdpSocket>>,
    base: u16,
    width: u16,
) -> anyhow::Result<u16> {
    anyhow::ensure!(width > 0, "port lease range width must be non-zero");
    let probe_ipv6 = has_ipv6();
    for _ in 0..width {
        let off = u16::try_from(cursor.fetch_add(1, Ordering::Relaxed) % u32::from(width))
            .context("offset fits in u16")?;
        let port = base + off;
        let Ok(lease) = UdpSocket::bind(("127.0.0.1", port)) else {
            continue;
        };
        if probe_tcp_free(port, probe_ipv6) {
            leases
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(lease);
            return Ok(port);
        }
    }
    anyhow::bail!(
        "no free non-ephemeral port in {base}..{}",
        u32::from(base) + u32::from(width)
    )
}

pub fn leased_non_ephemeral_ports<const N: usize>() -> anyhow::Result<[u16; N]> {
    static NEXT: OnceLock<AtomicU32> = OnceLock::new();
    static LEASES: OnceLock<Mutex<Vec<UdpSocket>>> = OnceLock::new();
    let cursor = NEXT.get_or_init(|| {
        let seed = (process::id().wrapping_mul(2_654_435_761) >> 16) % u32::from(LEASED_PORT_WIDTH);
        AtomicU32::new(seed)
    });
    let leases = LEASES.get_or_init(|| Mutex::new(Vec::new()));
    let mut ports = [0u16; N];
    for slot in &mut ports {
        *slot = leased_port_from(cursor, leases, LEASED_PORT_BASE, LEASED_PORT_WIDTH)?;
    }
    Ok(ports)
}

pub struct MockChild {
    child: Child,
    stdout: Arc<Mutex<String>>,
    stderr: Arc<Mutex<String>>,
    readers: Vec<JoinHandle<()>>,
}

impl Drop for MockChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn pipe_reader(mut pipe: impl Read + Send + 'static) -> (Arc<Mutex<String>>, JoinHandle<()>) {
    let buf = Arc::new(Mutex::new(String::new()));
    let sink = Arc::clone(&buf);
    let h = thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        while let Ok(n @ 1..) = pipe.read(&mut chunk) {
            sink.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push_str(&String::from_utf8_lossy(&chunk[..n]));
        }
    });
    (buf, h)
}

impl MockChild {
    pub fn spawn(binary: &str, args: &[String]) -> anyhow::Result<Self> {
        let mut child = Command::new(binary)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn {binary}"))?;
        let (stdout, out_h) = pipe_reader(child.stdout.take().context("piped stdout")?);
        let (stderr, err_h) = pipe_reader(child.stderr.take().context("piped stderr")?);
        Ok(Self {
            child,
            stdout,
            stderr,
            readers: vec![out_h, err_h],
        })
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn stdout_handle(&self) -> Arc<Mutex<String>> {
        Arc::clone(&self.stdout)
    }

    pub fn stdout(&self) -> String {
        self.stdout
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn stderr(&self) -> String {
        self.stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn join_readers(&mut self) {
        for h in self.readers.drain(..) {
            let _ = h.join();
        }
    }

    fn kill_and_wait(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.join_readers();
    }

    pub fn wait_exit(mut self, limit: Duration) -> anyhow::Result<(ExitStatus, Instant, String)> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(status) = self.child.try_wait().context("try_wait")? {
                let exited = Instant::now();
                self.join_readers();
                return Ok((status, exited, self.stdout()));
            }
            if Instant::now() >= deadline {
                self.kill_and_wait();
                anyhow::bail!(
                    "the mock worker did not exit within {limit:?}; log:\n{}\nstderr:\n{}",
                    self.stdout(),
                    self.stderr()
                );
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

pub fn bind_failed_for_chosen(stdout: &str, ports: &[u16]) -> bool {
    ports
        .iter()
        .any(|p| stdout.contains(&format!("bind 127.0.0.1:{p} failed:")))
}

fn retry_if_bind_failed(
    mock: &MockChild,
    ports: &[u16],
    attempt: usize,
    max_attempts: usize,
) -> anyhow::Result<bool> {
    if !bind_failed_for_chosen(&mock.stdout(), ports) {
        return Ok(false);
    }
    anyhow::ensure!(
        attempt < max_attempts,
        "mock-worker bind failed on chosen port(s) {ports:?} after {attempt} attempt(s)\nstdout:\n{}\nstderr:\n{}",
        mock.stdout(),
        mock.stderr()
    );
    Ok(true)
}

fn handle_deadline(
    mock: &mut MockChild,
    ports: &[u16],
    attempt: usize,
    max_attempts: usize,
    deadline: Duration,
) -> anyhow::Result<()> {
    let exited = mock.child.try_wait().context("try_wait mock-worker")?;
    mock.kill_and_wait();
    if retry_if_bind_failed(mock, ports, attempt, max_attempts)? {
        return Ok(());
    }
    if let Some(status) = exited {
        anyhow::bail!(
            "mock-worker exited before becoming ready ({status})\nstdout:\n{}\nstderr:\n{}",
            mock.stdout(),
            mock.stderr()
        );
    }
    anyhow::bail!(
        "mock-worker did not become ready on {ports:?} within {deadline:?}\nstdout:\n{}\nstderr:\n{}",
        mock.stdout(),
        mock.stderr()
    )
}

fn check_attempt(
    mock: &mut MockChild,
    ports: &[u16],
    attempt: usize,
    max_attempts: usize,
) -> anyhow::Result<bool> {
    let exited = mock.child.try_wait().context("try_wait mock-worker")?;
    if exited.is_some() {
        mock.join_readers();
    }
    if bind_failed_for_chosen(&mock.stdout(), ports) {
        if exited.is_none() {
            mock.kill_and_wait();
        }
        return retry_if_bind_failed(mock, ports, attempt, max_attempts);
    }
    if let Some(status) = exited {
        anyhow::bail!(
            "mock-worker exited before becoming ready ({status})\nstdout:\n{}\nstderr:\n{}",
            mock.stdout(),
            mock.stderr()
        );
    }
    Ok(false)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpProbe {
    Whole(String),
    Refused,
    Incomplete { body: String, reason: String },
}

#[derive(Debug, PartialEq, Eq)]
pub enum PortOwner {
    Ours(String),
    NotOurs,
    Unknown(String),
}

pub trait ProbeStream: Read + Write {
    fn set_write_limit(&mut self, _limit: Duration) {}
    fn set_read_limit(&mut self, _limit: Duration) {}
}

impl ProbeStream for TcpStream {
    fn set_write_limit(&mut self, limit: Duration) {
        let _ = self.set_write_timeout(Some(limit));
    }

    fn set_read_limit(&mut self, limit: Duration) {
        let _ = self.set_read_timeout(Some(limit));
    }
}

/// Writes `GET {path}` on a connected stream and reads to EOF (up to `max_bytes`) until `end`.
/// Any write/read error, reset, timeout, or byte-cap exit returns `HttpProbe::Incomplete`
/// carrying all in-limit bytes read so far.
pub fn http_get_whole_on<S: ProbeStream>(
    stream: &mut S,
    path: &str,
    end: Instant,
    max_bytes: usize,
) -> HttpProbe {
    let rem = end.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return HttpProbe::Incomplete {
            body: String::new(),
            reason: "timed out after connect".into(),
        };
    }
    stream.set_write_limit(rem);
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    if let Err(e) = stream.write_all(req.as_bytes()) {
        return HttpProbe::Incomplete {
            body: String::new(),
            reason: format!("write ({:?}): {e}", e.kind()),
        };
    }
    let mut body = Vec::new();
    let mut chunk = [0u8; 512];
    let reason = loop {
        let rem = end.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            break format!("timed out before EOF after {} byte(s)", body.len());
        }
        stream.set_read_limit(rem.max(Duration::from_micros(1)));
        match stream.read(&mut chunk) {
            Ok(0) => return HttpProbe::Whole(String::from_utf8_lossy(&body).into_owned()),
            Ok(n) => {
                if body.len() + n > max_bytes {
                    let keep = max_bytes.saturating_sub(body.len());
                    body.extend_from_slice(&chunk[..keep.min(n)]);
                    break format!("response exceeded {max_bytes} bytes without EOF");
                }
                body.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted
                ) =>
            {
                break format!("reset after {} byte(s) ({:?}): {e}", body.len(), e.kind());
            }
            Err(e) => {
                break format!("read after {} byte(s) ({:?}): {e}", body.len(), e.kind());
            }
        }
    };
    HttpProbe::Incomplete {
        body: String::from_utf8_lossy(&body).into_owned(),
        reason,
    }
}

/// Reads an HTTP response to EOF (up to `max_bytes`) within one overall `limit`.
/// Only a refused connect returns `HttpProbe::Refused`; any post-connect reset or I/O error
/// returns `HttpProbe::Incomplete` carrying whatever bytes were already read.
pub fn http_get_whole_sync(port: u16, path: &str, limit: Duration, max_bytes: usize) -> HttpProbe {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let end = Instant::now() + limit;
    let mut stream = match TcpStream::connect_timeout(&addr, limit) {
        Ok(s) => s,
        Err(e) if e.kind() == ErrorKind::ConnectionRefused => return HttpProbe::Refused,
        Err(e) => {
            return HttpProbe::Incomplete {
                body: String::new(),
                reason: format!("connect ({:?}): {e}", e.kind()),
            };
        }
    };
    http_get_whole_on(&mut stream, path, end, max_bytes)
}

pub fn classify_port_owner(
    max_tries: usize,
    needle: &str,
    mut probe: impl FnMut() -> HttpProbe,
) -> PortOwner {
    let mut last_incomplete = String::from("no attempts");
    for _ in 0..max_tries {
        match probe() {
            HttpProbe::Whole(body) if body.contains(needle) => return PortOwner::Ours(body),
            HttpProbe::Whole(_) | HttpProbe::Refused => return PortOwner::NotOurs,
            HttpProbe::Incomplete { body, .. } if body.contains(needle) => {
                return PortOwner::Ours(body);
            }
            HttpProbe::Incomplete { reason, .. } => last_incomplete = reason,
        }
    }
    PortOwner::Unknown(last_incomplete)
}

pub fn ensure_port_not_ours(
    port: u16,
    needle: &str,
    max_tries: usize,
    probe: impl FnMut() -> HttpProbe,
) -> anyhow::Result<()> {
    match classify_port_owner(max_tries, needle, probe) {
        PortOwner::NotOurs => Ok(()),
        PortOwner::Ours(_) => anyhow::bail!(
            "partial-bind child must be killed before retry (port {port} still serves {needle})"
        ),
        PortOwner::Unknown(why) => anyhow::bail!(
            "could not identify listener holding port {port} after {max_tries} tries: {why}"
        ),
    }
}

pub fn http_ok_sync(port: u16, path: &str) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(100)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 64];
    stream
        .read(&mut buf)
        .ok()
        .is_some_and(|n| String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 200"))
}

/// Starts `mock-worker` on ports from `pick`, retrying up to `max_attempts` only when stdout logs
/// a bind failure on one of those chosen ports. Never retries on non-bind exits or timeouts.
pub fn start_mock_on_ports<const N: usize>(
    binary: &str,
    max_attempts: usize,
    deadline: Duration,
    pick: impl FnMut() -> anyhow::Result<[u16; N]>,
    args: impl Fn(&[u16; N]) -> Vec<String>,
    mut ready: impl FnMut(&[u16; N]) -> bool,
) -> anyhow::Result<(MockChild, [u16; N])> {
    start_mock_on_ports_with_stdout(binary, max_attempts, deadline, pick, args, |ports, _| {
        ready(ports)
    })
}

pub fn start_mock_on_ports_with_stdout<const N: usize>(
    binary: &str,
    max_attempts: usize,
    deadline: Duration,
    mut pick: impl FnMut() -> anyhow::Result<[u16; N]>,
    args: impl Fn(&[u16; N]) -> Vec<String>,
    mut ready: impl FnMut(&[u16; N], Arc<Mutex<String>>) -> bool,
) -> anyhow::Result<(MockChild, [u16; N])> {
    for attempt in 1..=max_attempts {
        let ports = pick()?;
        let mut mock = MockChild::spawn(binary, &args(&ports))?;
        let end = Instant::now() + deadline;
        loop {
            if check_attempt(&mut mock, &ports, attempt, max_attempts)? {
                break;
            }
            if mock.stdout().contains("started ")
                && ready(&ports, mock.stdout_handle())
                && !bind_failed_for_chosen(&mock.stdout(), &ports)
            {
                return Ok((mock, ports));
            }
            if Instant::now() >= end {
                handle_deadline(&mut mock, &ports, attempt, max_attempts, deadline)?;
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    anyhow::bail!("mock-worker did not start within {max_attempts} attempt(s)")
}

/// Async counterpart of [`start_mock_on_ports`], bounding each readiness probe so an alien TCP
/// listener on a stolen port can never stall the loop past the deadline.
pub async fn start_mock_on_ports_async<const N: usize, T, Fut>(
    binary: &str,
    max_attempts: usize,
    deadline: Duration,
    pick: impl FnMut() -> anyhow::Result<[u16; N]>,
    args: impl Fn(&[u16; N]) -> Vec<String>,
    mut ready: impl FnMut(&[u16; N]) -> Fut,
) -> anyhow::Result<(MockChild, [u16; N], T)>
where
    Fut: std::future::Future<Output = Option<T>>,
{
    start_mock_on_ports_async_with_stdout(binary, max_attempts, deadline, pick, args, |ports, _| {
        ready(ports)
    })
    .await
}

pub async fn start_mock_on_ports_async_with_stdout<const N: usize, T, Fut>(
    binary: &str,
    max_attempts: usize,
    deadline: Duration,
    mut pick: impl FnMut() -> anyhow::Result<[u16; N]>,
    args: impl Fn(&[u16; N]) -> Vec<String>,
    mut ready: impl FnMut(&[u16; N], Arc<Mutex<String>>) -> Fut,
) -> anyhow::Result<(MockChild, [u16; N], T)>
where
    Fut: std::future::Future<Output = Option<T>>,
{
    for attempt in 1..=max_attempts {
        let ports = pick()?;
        let mut mock = MockChild::spawn(binary, &args(&ports))?;
        let end = Instant::now() + deadline;
        loop {
            if check_attempt(&mut mock, &ports, attempt, max_attempts)? {
                break;
            }
            let remaining = end.saturating_duration_since(Instant::now());
            if mock.stdout().contains("started ") && !remaining.is_zero() {
                let probe = Duration::from_millis(100).min(remaining);
                if let Ok(Some(v)) =
                    tokio::time::timeout(probe, ready(&ports, mock.stdout_handle())).await
                {
                    if !bind_failed_for_chosen(&mock.stdout(), &ports) {
                        return Ok((mock, ports, v));
                    }
                    continue;
                }
            }
            if Instant::now() >= end {
                handle_deadline(&mut mock, &ports, attempt, max_attempts, deadline)?;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    anyhow::bail!("mock-worker did not start within {max_attempts} attempt(s)")
}

/// The registry keeps a name's cumulative counts, so a worker served on a named port would not
/// start from zero.
pub async fn unnamed_listener() -> anyhow::Result<TcpListener> {
    loop {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .context("bind a free port")?;
        let port = listener.local_addr().context("listener address")?.port();
        let named = ["http", "grpc"]
            .iter()
            .any(|wire| AdminOps::find(&format!("{wire}:{port}")).is_some());
        if !named {
            return Ok(listener);
        }
    }
}

pub async fn start(cfg: Config) -> anyhow::Result<TokenSpeedSchedulerClient> {
    Ok(start_grpc(cfg).await?.0)
}

pub async fn start_grpc(cfg: Config) -> anyhow::Result<(TokenSpeedSchedulerClient, String)> {
    let port = grpc_port(cfg).await?;
    let client = TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
        .await
        .map_err(anyhow::Error::from_boxed)
        .context("connect to the mock worker")?;
    Ok((client, format!("grpc:{port}")))
}

pub async fn grpc_port(cfg: Config) -> anyhow::Result<u16> {
    let listener = unnamed_listener().await?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
    Ok(port)
}

pub async fn start_http(cfg: Config) -> anyhow::Result<(String, String)> {
    let listener = unnamed_listener().await?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server serves until the test process exits"
    )]
    let _server = tokio::spawn(http::serve_with_listener(Arc::new(cfg), listener));
    let base = format!("http://127.0.0.1:{port}");
    http_client()
        .get(format!("{base}/health"))
        .send()
        .await
        .context("the worker serves")?;
    Ok((base, format!("http:{port}")))
}

pub async fn start_admin(cfg: Config) -> anyhow::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .context("bind the admin listener")?;
    let port = listener.local_addr().context("listener address")?.port();
    #[expect(
        clippy::disallowed_methods,
        reason = "the admin server serves until the test process exits"
    )]
    let _admin = tokio::spawn(admin::serve_with_listener(Arc::new(cfg), listener));
    Ok(port)
}

pub async fn generate(
    client: &TokenSpeedSchedulerClient,
    req: ts::GenerateRequest,
) -> anyhow::Result<Vec<ts::GenerateResponse>> {
    let mut stream = client.generate(req).await.context("generate")?;
    let mut frames = Vec::new();
    while let Some(frame) = stream.next().await {
        frames.push(*frame.context("a response frame")?);
    }
    stream.mark_completed();
    Ok(frames)
}

pub async fn http_running_settles_to(
    http: &reqwest::Client,
    base: &str,
    running: u64,
) -> anyhow::Result<Value> {
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let body: Value = http
                .get(format!("{base}/v1/loads"))
                .send()
                .await
                .context("loads")?
                .json()
                .await
                .context("a JSON body")?;
            if body["loads"][0]["num_running_reqs"].as_u64() == Some(running) {
                return anyhow::Ok(body["loads"][0].clone());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .with_context(|| format!("the running count never read {running}"))?
}

pub fn ipc_endpoints() -> anyhow::Result<(tempfile::TempDir, String, String, String)> {
    let dir = tempfile::tempdir().context("a directory for the ipc endpoints")?;
    let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    let (handshake, input, output) = (
        endpoint("hs.sock"),
        endpoint("in.sock"),
        endpoint("out.sock"),
    );
    Ok((dir, handshake, input, output))
}
