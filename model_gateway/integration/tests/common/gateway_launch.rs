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

pub const IP: Ipv4Addr = Ipv4Addr::LOCALHOST;
pub const EXIT_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Until {
    Bound,
    /// The kill at the first answer takes lines the gateway's writer thread has not written yet; a
    /// case that reads a log line keeps its gateway and waits with [`log_with_line`].
    Served,
}

pub struct Launch {
    pub status: Option<ExitStatus>,
    pub bound: Option<u16>,
    pub served: bool,
    pub log: String,
}

/// Launches run one at a time so a port a test picked is not taken meanwhile by another test's
/// gateway; the ports picked under the guard are let go with it.
pub fn serial() -> Serial {
    static SERIAL: Mutex<()> = Mutex::new(());
    Serial(SERIAL.lock().unwrap_or_else(PoisonError::into_inner))
}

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

static PICKED: Mutex<Vec<TcpSocket>> = Mutex::new(Vec::new());

/// On Linux the sockets are kept until [`serial`] is let go, so no other socket gets the port and a
/// connect to it is refused; the gateway's `SO_REUSEADDR` listeners still bind it.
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

/// `RUST_LOG` outranks the log level in the gateway, so the launchers remove it from the child's
/// environment.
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

pub struct Gateway {
    child: Child,
    pub log: PathBuf,
}

impl Gateway {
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

pub fn serving_accepts(addr: SocketAddr, key: Option<&str>) -> bool {
    request(addr, "POST", "/v1/tokenize", key, None)
        .expect("the gateway answers")
        .0
        != 401
}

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

pub fn connect(addr: SocketAddr) -> Option<TcpStream> {
    let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    Some(stream)
}

#[derive(Debug)]
pub enum Reply {
    Answered(String),
    Closed,
    TimedOut,
}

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

pub fn answered_200(reply: Reply) -> bool {
    matches!(reply, Reply::Answered(response) if response.starts_with("HTTP/1.1 200"))
}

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
