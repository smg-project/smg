#![cfg(unix)]

use std::{
    io::Read,
    net::{SocketAddr, TcpListener, TcpStream},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, PoisonError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::Context as _;
use engine_zmq_client::{
    connect_handshake,
    mock_engine::MOCK_DEADLINE,
    protocol::vllm::{request::EngineCoreRequest, sampling::EngineCoreSamplingParams},
    EngineCoreClient,
};
use futures::StreamExt;

mod common;
use common::{free_port, ipc_endpoints};

const BIN: &str = env!("CARGO_BIN_EXE_mock-worker");

fn binary() -> String {
    std::env::var("MOCK_WORKER_BIN").unwrap_or_else(|_| BIN.to_string())
}

fn held_port() -> anyhow::Result<(TcpListener, String)> {
    let held = TcpListener::bind("127.0.0.1:0").context("hold a port")?;
    let port = held.local_addr().context("listener address")?.port();
    Ok((held, port.to_string()))
}

struct Process {
    child: Child,
    log: Arc<Mutex<String>>,
    reader: Option<JoinHandle<()>>,
}

/// A test that panics while the child runs leaves no mock worker behind on
/// the host (std's `Child` does not kill its process when dropped).
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Process {
    fn start(args: &[&str]) -> anyhow::Result<Self> {
        let mut child = Command::new(binary())
            .args(["--host", "127.0.0.1"])
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("spawn the mock worker")?;
        let mut out = child.stdout.take().context("piped stdout")?;
        let log = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&log);
        let reader = thread::spawn(move || {
            let mut buf = [0u8; 4096];
            loop {
                match out.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => sink
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push_str(&String::from_utf8_lossy(&buf[..n])),
                }
            }
        });
        Ok(Self {
            child,
            log,
            reader: Some(reader),
        })
    }

    fn log(&self) -> String {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn wait_for_log(&self, needle: &str, limit: Duration) {
        let deadline = Instant::now() + limit;
        while !self.log().contains(needle) {
            assert!(
                Instant::now() < deadline,
                "no {needle:?} in the log within {limit:?}; log:\n{}",
                self.log()
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn terminate(&self) -> anyhow::Result<()> {
        let status = Command::new("kill")
            .arg("-TERM")
            .arg(self.child.id().to_string())
            .status()
            .context("run kill")?;
        assert!(status.success(), "kill -TERM failed: {status}");
        Ok(())
    }

    fn exit(mut self, limit: Duration) -> anyhow::Result<(ExitStatus, String)> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(status) = self.child.try_wait().context("try_wait")? {
                self.join_reader()?;
                return Ok((status, self.log()));
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                self.join_reader()?;
                anyhow::bail!(
                    "the mock worker did not exit within {limit:?}; log:\n{}",
                    self.log()
                );
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn join_reader(&mut self) -> anyhow::Result<()> {
        if let Some(reader) = self.reader.take() {
            reader
                .join()
                .map_err(|_| anyhow::anyhow!("the stdout reader panicked"))?;
        }
        Ok(())
    }
}

fn wait_until_listening(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(20);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    while TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_err() {
        assert!(
            Instant::now() < deadline,
            "the mock worker did not listen on port {port} within 20 s"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn the_last_workers_stop_ends_the_process_with_a_failure_status() {
    let (held, held_port) = held_port().expect("a held port");
    let admin_port = free_port().expect("a free port").to_string();
    let mock = Process::start(&[
        "--grpc-base-port",
        &held_port,
        "--grpc-count",
        "1",
        "--admin-port",
        &admin_port,
    ])
    .expect("the mock worker starts");
    let (status, log) = mock
        .exit(Duration::from_secs(20))
        .expect("the mock worker exits");
    drop(held);
    assert_eq!(status.code(), Some(1), "exit code; log:\n{log}");
    let cause = log
        .find("grpc worker bind")
        .expect("the bind failure is in the log");
    let stop = log
        .find("the last mock worker stopped; nothing left to serve, exiting with a failure status")
        .expect("the stop is in the log");
    assert!(cause < stop, "the cause comes before the stop; log:\n{log}");
    assert!(!log.contains("still serving"), "log:\n{log}");
}

#[test]
fn a_worker_that_stops_leaves_the_others_serving() {
    let (held, held_port) = held_port().expect("a held port");
    let http_port = free_port().expect("a free port");
    let mock = Process::start(&[
        "--grpc-base-port",
        &held_port,
        "--grpc-count",
        "1",
        "--http-base-port",
        &http_port.to_string(),
        "--http-count",
        "1",
    ])
    .expect("the mock worker starts");
    wait_until_listening(http_port);
    // The stopped worker's line first: a signal that won the supervisor's
    // select against the join would take the drain path without it.
    mock.wait_for_log(
        "a mock worker stopped (likely a port bind failure); 1 still serving",
        Duration::from_secs(10),
    );
    mock.terminate().expect("the signal is sent");
    let (status, log) = mock
        .exit(Duration::from_secs(10))
        .expect("the mock worker exits");
    drop(held);
    assert_eq!(status.code(), Some(0), "exit code; log:\n{log}");
    assert!(
        log.contains("a mock worker stopped (likely a port bind failure); 1 still serving"),
        "log:\n{log}"
    );
    assert!(log.contains("drained; exiting"), "log:\n{log}");
}

fn past_the_mock_deadline() -> Duration {
    MOCK_DEADLINE + Duration::from_secs(2)
}

fn a_request(id: &str) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: id.to_string(),
        prompt_token_ids: Some(vec![1, 2, 3, 4]),
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens: 4,
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_zmq_rank_waits_for_a_frontend_that_binds_after_its_first_round() {
    let (_dir, handshake, input, output) = ipc_endpoints().expect("the ipc endpoints");
    let mock = Process::start(&["--zmq-handshake", &handshake, "--zmq-count", "1"])
        .expect("the mock worker starts");
    mock.wait_for_log(
        "again (round 2 of 3)",
        MOCK_DEADLINE + Duration::from_secs(20),
    );
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(20))
        .await
        .expect("the rank registers with a frontend that bound after its first round");
    let client = EngineCoreClient::new(transport);
    let mut answer = client
        .submit(a_request("after-the-late-bind"))
        .await
        .expect("submit a request to the rank");
    answer
        .next()
        .await
        .expect("a batch of the request")
        .expect("ok");
    mock.terminate().expect("the signal is sent");
    let (status, log) = mock
        .exit(Duration::from_secs(10))
        .expect("the mock worker exits");
    drop(answer);
    drop(client);
    assert_eq!(status.code(), Some(0), "exit code; log:\n{log}");
    assert!(log.contains("again (round 2 of 3)"), "log:\n{log}");
    assert!(log.contains("zmq mock engine 0 connected"), "log:\n{log}");
    assert!(!log.contains("handshake failed"), "log:\n{log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_connected_zmq_rank_waits_past_the_read_bound_for_its_requests() {
    let (_dir, handshake, input, output) = ipc_endpoints().expect("the ipc endpoints");
    let mock = Process::start(&["--zmq-handshake", &handshake, "--zmq-count", "1"])
        .expect("the mock worker starts");
    let transport = connect_handshake(&handshake, 1, &input, &output, Duration::from_secs(20))
        .await
        .expect("the rank registers in its first round");
    let client = EngineCoreClient::new(transport);
    tokio::time::sleep(past_the_mock_deadline()).await;
    let mut answer = client
        .submit(a_request("after-the-idle"))
        .await
        .expect("submit a request after the idle");
    answer
        .next()
        .await
        .expect("a batch of the request after the idle")
        .expect("ok");
    mock.terminate().expect("the signal is sent");
    let (status, log) = mock
        .exit(Duration::from_secs(10))
        .expect("the mock worker exits");
    drop(answer);
    drop(client);
    assert_eq!(status.code(), Some(0), "exit code; log:\n{log}");
    assert!(log.contains("zmq mock engine 0 connected"), "log:\n{log}");
    assert!(!log.contains("again (round"), "log:\n{log}");
    assert!(!log.contains("input closed"), "log:\n{log}");
}
