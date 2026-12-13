//! The launcher the gateway's start-up tests share: the built binary on
//! fresh loopback ports, run until it exits, a watched port is bound or its
//! health route answers, within a deadline; what became of it is read from
//! [`Launch`]. Declared by path at the root of the start-up binary
//! (`startup_tests.rs`) and reached as `crate::gateway_launch` by its tests;
//! `runtime_worker_threads_startup_test.rs` includes it by path too. It stays
//! out of `smg-test-harness` because `CARGO_BIN_EXE_smg-test-gateway` is defined only for
//! the gateway's own test targets.
#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes
)]

use std::{
    fs::{self, File},
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

use tokio::net::TcpSocket;

/// The loopback address every listener of a launched gateway binds.
pub const IP: Ipv4Addr = Ipv4Addr::LOCALHOST;
/// How long a gateway gets to refuse or to serve; one that does neither is
/// killed at this deadline.
pub const EXIT_TIMEOUT: Duration = Duration::from_secs(60);

/// What ends a launch's polling, short of the gateway's exit or the
/// deadline; the gateway is killed at that point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    /// A watched port accepts a connection: the signal a refusal case must
    /// never see, so the gateway is killed as soon as it shows.
    Bound,
    /// The gateway answers `GET /health` with 200 on the first watched port:
    /// the proof that the gateway itself serves there, where a bare connect
    /// would also pass for another process on the port ([`free_ports`]
    /// keeps a picked port from one on Linux alone). The kill at the first
    /// answer takes the lines the gateway's writer thread has not written
    /// yet: a case that reads a line of the log keeps its gateway
    /// ([`Gateway`]) and waits for the line ([`log_with_line`]).
    Served,
}

/// What became of a launched gateway.
pub struct Launch {
    /// The exit status; `None` when the gateway had to be killed.
    pub status: Option<ExitStatus>,
    /// The first watched port that accepted a connection, if any did:
    /// latched on a bare connect, so a bind that precedes an exit is not
    /// missed.
    pub bound: Option<u16>,
    /// Whether the gateway answered `GET /health` with 200 on the first
    /// watched port (read only until [`Until::Served`]).
    pub served: bool,
    /// Its stdout and stderr.
    pub log: String,
}

/// The launches of one test binary run one at a time: a port a test picked
/// with [`free_ports`] for its gateway to bind must not be taken meanwhile by
/// another test's gateway, or by a listener it holds, which a poll of that
/// port would read as the first gateway's bind. [`launch`] holds the guard; a
/// test that picks its own ports and runs [`launch_with`] holds it itself,
/// from the first to the last. The ports picked under the guard are let go
/// with it.
pub fn serial() -> Serial {
    static SERIAL: Mutex<()> = Mutex::new(());
    Serial(SERIAL.lock().unwrap_or_else(PoisonError::into_inner))
}

/// The guard of [`serial`].
#[must_use = "launches run one at a time, and picked ports are kept, only while the guard lives"]
pub struct Serial(MutexGuard<'static, ()>);

impl Drop for Serial {
    fn drop(&mut self) {
        PICKED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

/// The sockets behind the ports [`free_ports`] keeps, until the guard of
/// [`serial`] they were picked under is let go.
static PICKED: Mutex<Vec<TcpSocket>> = Mutex::new(Vec::new());

/// `N` distinct free ports for the gateway the caller launches: each picked
/// by a socket that binds port 0 with `SO_REUSEADDR` and never listens, the
/// sockets bound at once so the kernel hands out different ports.
///
/// On Linux the sockets are kept until the caller lets go of [`serial`]. The
/// kernel then hands a kept port to no other socket that asks for a free one
/// and to no connection as its source port, a connect to it is refused, and
/// the gateway, whose listeners set `SO_REUSEADDR` too, binds it and listens
/// on it as on a free port. Released instead, a port was now and then handed
/// to another process on a busy host before the gateway bound it, and the
/// gateway was refused on a port its test did not hold. The crate's
/// `RefusedAddress` holds a port the same way for a worker that never
/// answers; held without `SO_REUSEADDR`, as its port is, a port could not be
/// bound by the gateway.
///
/// Elsewhere a second socket cannot bind a port the first still holds, so
/// the sockets are let go here and the gateway binds the ports moments later.
pub fn free_ports<const N: usize>() -> [u16; N] {
    let sockets: [TcpSocket; N] = std::array::from_fn(|_| {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket.set_reuseaddr(true).expect("SO_REUSEADDR");
        socket.bind(SocketAddr::from((IP, 0))).expect("a free port");
        socket
    });
    let ports = sockets
        .each_ref()
        .map(|socket| socket.local_addr().expect("the bound address").port());
    if cfg!(target_os = "linux") {
        PICKED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(sockets);
    }
    ports
}

/// The common flags: the HTTP listener on `port`, the metrics listener on
/// `metrics_port`, both on the loopback, and the log level whose lines the
/// tests' verdicts read (`RUST_LOG` outranks it in the gateway, so the
/// launchers remove it from the child's environment).
pub fn base_args(port: u16, metrics_port: u16) -> Vec<String> {
    let ip = IP.to_string();
    [
        "--enable-igw",
        "--host",
        &ip,
        "--port",
        &port.to_string(),
        "--prometheus-host",
        &ip,
        "--prometheus-port",
        &metrics_port.to_string(),
        "--log-level",
        "info",
    ]
    .map(str::to_string)
    .to_vec()
}

/// Runs the gateway with the common flags on two fresh ports plus `args`,
/// its output in `log_path`, until it exits, `until` is met (both ports are
/// watched for a bind; the health probe goes to the HTTP port) or
/// [`EXIT_TIMEOUT`] passes.
pub fn launch(args: &[&str], until: Until, log_path: &Path) -> Launch {
    let _serial = serial();
    let [port, metrics_port] = free_ports();
    let mut all = base_args(port, metrics_port);
    all.extend(args.iter().map(|arg| (*arg).to_string()));
    launch_with(&all, &[port, metrics_port], until, log_path)
}

/// Runs the gateway with `args` as its complete flag list, its output in
/// `log_path`, until it exits, `until` is met on the `watch`ed ports (the
/// first of them is the HTTP port the health probe goes to) or
/// [`EXIT_TIMEOUT`] passes. The ports are polled tightly: a listener that is
/// up for a tenth of a second must not go unnoticed. The caller holds
/// [`serial`] from the moment it picked the ports.
pub fn launch_with(args: &[String], watch: &[u16], until: Until, log_path: &Path) -> Launch {
    launch_in(args, &[], watch, until, log_path)
}

/// [`launch_with`], the gateway's environment holding `variables` beside
/// the test's own.
pub fn launch_in(
    args: &[String],
    variables: &[(&str, &str)],
    watch: &[u16],
    until: Until,
    log_path: &Path,
) -> Launch {
    let log = File::create(log_path).expect("log file");
    let mut child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(args)
        .env_remove("RUST_LOG")
        .envs(variables.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().expect("log handle")))
        .stderr(Stdio::from(log))
        .spawn()
        .expect("spawn the gateway");
    let deadline = Instant::now() + EXIT_TIMEOUT;
    let mut bound = None;
    let mut served = false;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the gateway") {
            break Some(status);
        }
        for (index, port) in watch.iter().copied().enumerate() {
            let address = SocketAddr::from((IP, port));
            if let Ok(stream) = TcpStream::connect_timeout(&address, Duration::from_millis(200)) {
                bound.get_or_insert(port);
                if index == 0 && until == Until::Served {
                    served = answers_health(stream);
                }
            }
        }
        let met = match until {
            Until::Bound => bound.is_some(),
            Until::Served => served,
        };
        if met || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(5));
    };
    Launch {
        status,
        bound,
        served,
        log: fs::read_to_string(log_path).unwrap_or_default(),
    }
}

/// The log at `log_path` once it holds `line`, or the log as it stands when
/// `timeout` passes first. A gateway's lines reach its log a moment after
/// the event they report (its writer thread batches them, and is late on a
/// busy host), so a verdict on a line waits for it, as the launches wait for
/// a port, rather than reading the file once.
pub fn log_with_line(log_path: &Path, line: &str, timeout: Duration) -> Result<String, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let log = fs::read_to_string(log_path).unwrap_or_default();
        if log.contains(line) {
            return Ok(log);
        }
        if Instant::now() >= deadline {
            return Err(log);
        }
        thread::sleep(Duration::from_millis(50));
    }
}

/// A gateway a test starts and keeps running until it drops it, for the
/// tests that drive a serving gateway (a request to its control plane, a
/// file it reads again) rather than read its start-up refusals.
pub struct Gateway {
    child: Child,
    /// Its stdout and stderr, as a file: read with [`Gateway::log`] or
    /// waited on with [`log_with_line`].
    pub log: PathBuf,
}

impl Gateway {
    /// Starts the gateway with `args` as its complete flag list and a bare
    /// environment (`PATH` alone: a credential must come from the flags or
    /// the files they name), its output in `log`, and waits until
    /// `GET /health` answers 200 on `addr`. A gateway that exits first, or
    /// does not serve within [`EXIT_TIMEOUT`], fails the test with its log.
    /// The caller holds [`serial`] from the moment it picked the ports.
    pub fn start(args: &[String], addr: SocketAddr, log: &Path) -> Self {
        let file = File::create(log).expect("log file");
        let child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::from(file.try_clone().expect("log handle")))
            .stderr(Stdio::from(file))
            .spawn()
            .expect("spawn the gateway");
        let mut gateway = Self {
            child,
            log: log.to_path_buf(),
        };
        let deadline = Instant::now() + EXIT_TIMEOUT;
        loop {
            if let Some(status) = gateway.child.try_wait().expect("poll the gateway") {
                panic!(
                    "the gateway exited ({status}) before serving\n{}",
                    gateway.log()
                );
            }
            if request(addr, "GET", "/health", None, None).is_some_and(|(status, _)| status == 200)
            {
                return gateway;
            }
            assert!(
                Instant::now() < deadline,
                "the gateway did not serve within {EXIT_TIMEOUT:?}\n{}",
                gateway.log()
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// The log as it stands.
    pub fn log(&self) -> String {
        fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for Gateway {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Whether the serving layer accepts `key` on a keyed serving route: the
/// layer alone answers 401, and the route behind it answers for itself (a
/// body error, since the probe sends none).
pub fn serving_accepts(addr: SocketAddr, key: Option<&str>) -> bool {
    request(addr, "POST", "/v1/tokenize", key, None)
        .expect("the gateway answers")
        .0
        != 401
}

/// One `method path` request to `addr` over a connection closed with the
/// response, with `key` as the bearer and `body` as a JSON body when given:
/// the status and the response body, or `None` when nothing answered.
pub fn request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    key: Option<&str>,
    body: Option<&str>,
) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let authorization = key.map_or(String::new(), |key| {
        format!("Authorization: Bearer {key}\r\n")
    });
    let (content_type, body) = match body {
        Some(body) => ("Content-Type: application/json\r\n", body),
        None => ("", ""),
    };
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{authorization}{content_type}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).ok()?;
    let mut response = Vec::new();
    let _ = stream.read_to_end(&mut response);
    let response = String::from_utf8_lossy(&response);
    let status = response
        .strip_prefix("HTTP/1.1 ")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let body = response
        .split_once("\r\n\r\n")
        .map_or(String::new(), |(_, body)| body.to_string());
    Some((status, body))
}

/// Whether the gateway answers `GET /health` with 200 over `stream`, a
/// connection to its port.
fn answers_health(mut stream: TcpStream) -> bool {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut head = [0u8; 64];
    let read = stream.read(&mut head).unwrap_or(0);
    head[..read].starts_with(b"HTTP/1.1 200")
}

/// A connection to `addr` with the tests' read timeout; `None` when the
/// kernel refuses it.
pub fn connect(addr: SocketAddr) -> Option<TcpStream> {
    let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    Some(stream)
}

/// What a keep-alive GET for `path` got back: the response (the head and the
/// `Content-Length` body), the connection closed or reset before a byte of
/// response arrived, or the read timing out with the connection still open
/// (which is not a closure, and fails a case that expects one).
#[derive(Debug)]
pub enum Reply {
    Answered(String),
    Closed,
    TimedOut,
}

/// One keep-alive `GET path` on `stream` (no `Connection: close`), and what
/// it got back.
pub fn keep_alive_get<S: Read + Write>(stream: &mut S, path: &str) -> Reply {
    let _ = stream.write_all(format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").as_bytes());
    let mut bytes = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) if bytes.is_empty() => return Reply::Closed,
            Err(e) if bytes.is_empty() => {
                return match e.kind() {
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => {
                        Reply::TimedOut
                    }
                    std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::UnexpectedEof => Reply::Closed,
                    _ => panic!("reading the response: {e}"),
                };
            }
            Ok(0) | Err(_) => break,
            Ok(n) => bytes.extend_from_slice(&buf[..n]),
        }
        let text = String::from_utf8_lossy(&bytes);
        if let Some(head_end) = text.find("\r\n\r\n") {
            let content_length: usize = text[..head_end]
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if bytes.len() >= head_end + 4 + content_length {
                break;
            }
        }
    }
    Reply::Answered(String::from_utf8_lossy(&bytes).into_owned())
}

/// Whether a reply is a 200.
pub fn answered_200(reply: Reply) -> bool {
    matches!(reply, Reply::Answered(response) if response.starts_with("HTTP/1.1 200"))
}

/// A connection the gateway serves and keeps on `addr`: connected and answered
/// 200 on `GET /health` within `within`, retried while the gateway refuses (a
/// permit on its way back). The read answer proves the connection holds a
/// permit, where a bare connect returns before the acceptor has admitted it.
/// At the deadline the panic carries the gateway's log at `log`: a leaked
/// permit shows as its refusal lines, which the retries alone would hide.
pub fn served_connection(addr: SocketAddr, within: Duration, log: &Path) -> TcpStream {
    let deadline = Instant::now() + within;
    loop {
        if let Some(mut stream) = connect(addr) {
            if answered_200(keep_alive_get(&mut stream, "/health")) {
                return stream;
            }
        }
        assert!(
            Instant::now() < deadline,
            "no connection on {addr} was served within {within:?}\n{}",
            fs::read_to_string(log).unwrap_or_default()
        );
        thread::sleep(Duration::from_millis(50));
    }
}
