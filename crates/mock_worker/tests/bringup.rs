#![cfg(unix)]

use std::{
    collections::VecDeque,
    fs, future,
    io::{ErrorKind, Read, Write},
    net::TcpListener,
    process::{self, Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, PoisonError,
    },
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

#[test]
fn the_last_workers_stop_ends_the_process_with_a_failure_status() {
    let (held, held_port) = held_port().expect("a held port");
    let mut done = None;
    for _ in 0..common::MAX_BIND_ATTEMPTS {
        let admin_port = free_port().expect("a free port");
        let mock = Process::start(&[
            "--grpc-base-port",
            &held_port,
            "--grpc-count",
            "1",
            "--admin-port",
            &admin_port.to_string(),
        ])
        .expect("the mock worker starts");
        let (status, log) = mock
            .exit(Duration::from_secs(20))
            .expect("the mock worker exits");
        if !common::bind_failed_for_chosen(&log, &[admin_port]) {
            done = Some((status, log));
            break;
        }
    }
    drop(held);
    let (status, log) = done.expect("admin port stayed free within attempts");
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
    let (mock, _) = common::start_mock_on_ports(
        &binary(),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(20),
        common::free_ports,
        |&[http_port]| {
            [
                "--host",
                "127.0.0.1",
                "--grpc-base-port",
                &held_port,
                "--grpc-count",
                "1",
                "--http-base-port",
                &http_port.to_string(),
                "--http-count",
                "1",
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        },
        |&[http_port]| common::http_ok_sync(http_port, "/health"),
    )
    .expect("the mock worker starts");
    // The stopped worker's line first: a signal that won the supervisor's
    // select against the join would take the drain path without it.
    let needle = "a mock worker stopped (likely a port bind failure); 1 still serving";
    let deadline = Instant::now() + Duration::from_secs(10);
    while !mock.stdout().contains(needle) {
        assert!(
            Instant::now() < deadline,
            "no {needle:?} in log:\n{}",
            mock.stdout()
        );
        thread::sleep(Duration::from_millis(20));
    }
    let term = Command::new("kill")
        .args(["-TERM", &mock.id().to_string()])
        .status()
        .expect("run kill");
    assert!(term.success(), "kill -TERM failed: {term}");
    let (status, _, log) = mock
        .wait_exit(Duration::from_secs(10))
        .expect("the mock worker exits");
    drop(held);
    assert_eq!(status.code(), Some(0), "exit code; log:\n{log}");
    assert!(log.contains(needle), "log:\n{log}");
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

fn http_only_args(port: u16) -> Vec<String> {
    [
        "--http-base-port",
        &port.to_string(),
        "--http-count",
        "1",
        "--grpc-count",
        "0",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[tokio::test]
async fn child_port_helper_recovers_single_listener_bounds_attempts_and_kills_on_drop(
) -> anyhow::Result<()> {
    let held = TcpListener::bind("127.0.0.1:0").context("hold port")?;
    let taken = held.local_addr()?.port();
    let (http, bin) = (common::http_client(), binary());
    let mut attempts = 0usize;
    let (mock, [bound], ()) = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async(
            &bin,
            common::MAX_BIND_ATTEMPTS,
            Duration::from_secs(10),
            || {
                attempts += 1;
                if attempts == 1 {
                    Ok([taken])
                } else {
                    common::free_ports()
                }
            },
            |&[p]| http_only_args(p),
            |&[p]| {
                let http = http.clone();
                async move {
                    matches!(http.get(format!("http://127.0.0.1:{p}/health")).send().await, Ok(r) if r.status().is_success())
                        .then_some(())
                }
            },
        ),
    )
    .await
    .context("single-listener recovery test timed out")??;
    assert!(
        (2..=common::MAX_BIND_ATTEMPTS).contains(&attempts),
        "expected recovery in 2..={} attempts, got {attempts}",
        common::MAX_BIND_ATTEMPTS
    );
    assert_ne!(bound, taken);
    let pid = mock.id();
    drop(mock);
    let alive = Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("kill -0")?
        .success();
    assert!(
        !alive,
        "dropping MockChild must kill and reap child {pid} on port {bound}"
    );
    let mut capped = 0usize;
    let err = common::start_mock_on_ports(
        &bin,
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(10),
        || {
            capped += 1;
            assert!(capped <= common::MAX_BIND_ATTEMPTS, "unbounded attempts");
            Ok([taken])
        },
        |&[p]| http_only_args(p),
        |&[p]| common::http_ok_sync(p, "/health"),
    )
    .err()
    .expect("always-taken port must fail");
    assert_eq!(capped, common::MAX_BIND_ATTEMPTS);
    assert!(format!("{err:#}").contains(&format!("bind 127.0.0.1:{taken} failed:")));
    drop(held);
    Ok(())
}

#[tokio::test]
async fn child_port_helper_kills_partial_bind_child_and_recovers() -> anyhow::Result<()> {
    let held = TcpListener::bind("127.0.0.1:0").context("hold admin")?;
    let (taken_admin, first_http) = (held.local_addr()?.port(), free_port()?);
    let attempt1_model = format!("partial-bind-{}-{first_http}", process::id());
    let (http, bin) = (common::http_client(), binary());
    let mut attempts = 0usize;
    let (_mock, [http_port, admin_port], ()) = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async(
            &bin,
            common::MAX_BIND_ATTEMPTS,
            Duration::from_secs(10),
            || {
                attempts += 1;
                if attempts == 1 {
                    Ok([first_http, taken_admin])
                } else {
                    if attempts == 2 && TcpListener::bind(("127.0.0.1", first_http)).is_err() {
                        // Only fail if our attempt-1 child is still serving this port (or the
                        // listener gives no whole response across 3 tries).
                        common::ensure_port_not_ours(first_http, &attempt1_model, 3, || {
                            common::http_get_whole_sync(
                                first_http,
                                "/v1/models",
                                Duration::from_secs(1),
                                4096,
                            )
                        })
                        .expect("attempt 1 partial-bind child must not hold first_http");
                    }
                    common::free_ports()
                }
            },
            |&[h, a]| {
                let mut args = http_only_args(h);
                args.extend(["--admin-port".into(), a.to_string()]);
                if a == taken_admin {
                    args.extend(["--model".into(), attempt1_model.clone()]);
                }
                args
            },
            |&[h, a]| {
                let http = http.clone();
                async move {
                    let r1 = http.get(format!("http://127.0.0.1:{h}/health")).send().await;
                    let r2 = http.get(format!("http://127.0.0.1:{a}/admin/health")).send().await;
                    matches!((r1, r2), (Ok(x), Ok(y)) if x.status().is_success() && y.status().is_success())
                        .then_some(())
                }
            },
        ),
    )
    .await
    .context("partial-bind recovery test timed out")??;
    assert!(
        (2..=common::MAX_BIND_ATTEMPTS).contains(&attempts),
        "expected recovery in 2..={} attempts, got {attempts}",
        common::MAX_BIND_ATTEMPTS
    );
    assert_ne!(admin_port, taken_admin);
    assert!(http
        .get(format!("http://127.0.0.1:{http_port}/health"))
        .send()
        .await?
        .status()
        .is_success());
    drop(held);
    Ok(())
}

#[test]
fn child_port_helper_fails_at_once_with_stderr_on_non_bind_error() {
    let mut attempts = 0usize;
    let err = common::start_mock_on_ports(
        &binary(),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(5),
        || {
            attempts += 1;
            common::free_ports::<1>()
        },
        |_| vec!["--not-a-flag".into()],
        |_| false,
    )
    .err()
    .expect("bad flag must fail");
    assert_eq!(attempts, 1);
    assert!(
        format!("{err:#}").contains("unknown flag: --not-a-flag"),
        "{err:#}"
    );
}

#[test]
fn child_port_helper_fails_at_once_on_timeout_with_output() {
    let mut attempts = 0usize;
    let err = common::start_mock_on_ports(
        "/bin/sh",
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(1),
        || {
            attempts += 1;
            common::free_ports::<1>()
        },
        |_| {
            vec![
                "-c".into(),
                "printf 'started 1 mock workers\\n'; exec sleep 60".into(),
            ]
        },
        |_| false,
    )
    .err()
    .expect("unready child must time out");
    assert_eq!(attempts, 1);
    assert!(
        format!("{err:#}").contains("started 1 mock workers"),
        "{err:#}"
    );
}

#[test]
fn child_port_helper_does_not_retry_bind_failure_on_unchosen_port() {
    let (held, held_port) = held_port().expect("hold port");
    let mut attempts = 0usize;
    let err = common::start_mock_on_ports(
        &binary(),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(5),
        || {
            attempts += 1;
            common::free_ports::<1>()
        },
        |_| {
            [
                "--grpc-base-port",
                &held_port,
                "--grpc-count",
                "1",
                "--http-count",
                "0",
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        },
        |_| false,
    )
    .err()
    .expect("unchosen held port must fail without retry");
    drop(held);
    assert_eq!(attempts, 1);
    assert!(
        format!("{err:#}").contains(&format!("bind 127.0.0.1:{held_port} failed:")),
        "{err:#}"
    );
}

#[tokio::test]
async fn child_port_helper_bounds_async_probes_that_hang_or_hit_silent_listener(
) -> anyhow::Result<()> {
    let http = common::http_client();
    let started_sh = || {
        vec![
            "-c".to_string(),
            "printf 'started 1 mock workers\\n'; exec sleep 60".to_string(),
        ]
    };

    // Case 1: a ready future that never resolves must still fail at deadline.
    let mut attempts = 0usize;
    let mut chosen = 0u16;
    let res = tokio::time::timeout(
        Duration::from_secs(4),
        common::start_mock_on_ports_async(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            Duration::from_millis(500),
            || {
                attempts += 1;
                let [p] = common::free_ports::<1>()?;
                chosen = p;
                Ok([p])
            },
            |_| started_sh(),
            |_| future::pending::<Option<()>>(),
        ),
    )
    .await
    .expect("pending async ready probe hung past deadline");
    let err = res.err().expect("pending probe must fail at deadline");
    let msg = format!("{err:#}");
    assert_eq!(attempts, 1);
    assert!(msg.contains(&chosen.to_string()), "{msg}");
    assert!(msg.contains("started 1 mock workers"), "{msg}");

    // Case 2: a real silent TcpListener on a chosen port with an unbounded reqwest probe.
    let silent = TcpListener::bind("127.0.0.1:0").context("hold silent listener")?;
    let taken = silent.local_addr()?.port();
    let mut silent_attempts = 0usize;
    let res = tokio::time::timeout(
        Duration::from_secs(4),
        common::start_mock_on_ports_async(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            Duration::from_millis(500),
            || {
                silent_attempts += 1;
                Ok([taken])
            },
            |_| started_sh(),
            |&[t]| {
                let http = http.clone();
                async move {
                    matches!(
                        http.get(format!("http://127.0.0.1:{t}/health")).send().await,
                        Ok(r) if r.status().is_success()
                    )
                    .then_some(())
                }
            },
        ),
    )
    .await
    .expect("silent-listener HTTP probe hung past deadline");
    drop(silent);
    let err = res
        .err()
        .expect("silent listener probe must fail at deadline");
    let msg = format!("{err:#}");
    assert_eq!(silent_attempts, 1);
    assert!(msg.contains(&taken.to_string()), "{msg}");
    assert!(msg.contains("started 1 mock workers"), "{msg}");
    Ok(())
}

#[tokio::test]
async fn child_port_helper_waits_for_started_before_probing_ready() -> anyhow::Result<()> {
    let sh_args = |script: &str| vec!["-c".to_string(), script.to_string()];
    let no_start = "printf 'still booting\\n'; exec sleep 60";
    let with_start = "printf 'started 1 mock workers\\n'; exec sleep 60";

    // Blocking helper must not accept ready() before child prints "started ".
    let mut sync_attempts = 0usize;
    let mut sync_probes = 0usize;
    let err = common::start_mock_on_ports(
        "/bin/sh",
        common::MAX_BIND_ATTEMPTS,
        Duration::from_millis(300),
        || {
            sync_attempts += 1;
            common::free_ports::<1>()
        },
        |_| sh_args(no_start),
        |_| {
            sync_probes += 1;
            true
        },
    )
    .err()
    .expect("blocking helper must not accept ready before child logs started");
    assert_eq!(sync_attempts, 1);
    assert_eq!(sync_probes, 0, "ready must not run before started line");
    assert!(format!("{err:#}").contains("still booting"), "{err:#}");

    // Async helper must not accept ready() before child prints "started ".
    let mut async_attempts = 0usize;
    let mut async_probes = 0usize;
    let res = tokio::time::timeout(
        Duration::from_secs(4),
        common::start_mock_on_ports_async(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            Duration::from_millis(300),
            || {
                async_attempts += 1;
                common::free_ports::<1>()
            },
            |_| sh_args(no_start),
            |_| {
                async_probes += 1;
                async { Some(()) }
            },
        ),
    )
    .await
    .expect("async started-gate check timed out");
    let err = res
        .err()
        .expect("async helper must not accept ready before child logs started");
    assert_eq!(async_attempts, 1);
    assert_eq!(async_probes, 0, "async ready must not run before started");
    assert!(format!("{err:#}").contains("still booting"), "{err:#}");

    // Positive control: once "started " is logged, ready() runs and succeeds.
    let (_mock, _) = common::start_mock_on_ports(
        "/bin/sh",
        1,
        Duration::from_secs(4),
        common::free_ports::<1>,
        |_| sh_args(with_start),
        |_| true,
    )?;
    Ok(())
}

#[tokio::test]
async fn child_port_helper_rejects_ready_when_bind_failure_lands_mid_probe() -> anyhow::Result<()> {
    let mid_probe_script = "printf 'started 1 mock workers\\n'; \
        i=0; while [ ! -f \"$1\" ] && [ \"$i\" -lt 200 ]; do sleep 0.01; i=$((i+1)); done; \
        printf 'http worker bind 127.0.0.1:%s failed: Address already in use\\n' \"$2\"; \
        exec sleep 60";
    let clean_script = "printf 'started 1 mock workers\\n'; exec sleep 60";
    let read_buf =
        |buf: &Arc<Mutex<String>>| buf.lock().unwrap_or_else(PoisonError::into_inner).clone();

    // Blocking helper: bind failure arrives while ready() is running on attempt 1.
    let dir = tempfile::tempdir().context("tempdir")?;
    let entered = dir.path().join("s-entered");
    let [first_sync, second_sync] = common::free_ports()?;
    let mut sync_attempts = 0usize;
    let signaled = AtomicBool::new(false);
    let (_sync_mock, [sync_bound]) = common::start_mock_on_ports_with_stdout(
        "/bin/sh",
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(5),
        || {
            sync_attempts += 1;
            Ok([if sync_attempts == 1 {
                first_sync
            } else {
                second_sync
            }])
        },
        |&[p]| {
            if p == first_sync {
                vec![
                    "-c".into(),
                    mid_probe_script.into(),
                    "_".into(),
                    entered.display().to_string(),
                    p.to_string(),
                ]
            } else {
                vec!["-c".into(), clean_script.into()]
            }
        },
        |&[p], stdout| {
            if p == first_sync {
                if !signaled.swap(true, Ordering::SeqCst) {
                    let _ = fs::write(&entered, b"go");
                }
                let wait_end = Instant::now() + Duration::from_secs(4);
                while !common::bind_failed_for_chosen(&read_buf(&stdout), &[p]) {
                    assert!(
                        Instant::now() < wait_end,
                        "sync child stdout never captured bind failure for {p}; saw:\n{}",
                        read_buf(&stdout)
                    );
                    thread::sleep(Duration::from_millis(2));
                }
            }
            true
        },
    )?;
    assert_eq!(
        sync_attempts, 2,
        "blocking helper must retry mid-probe bind failure"
    );
    assert_eq!(sync_bound, second_sync);

    // Async helper: bind failure arrives while ready() is running on attempt 1.
    let a_entered = dir.path().join("a-entered");
    let [first_async, second_async] = common::free_ports()?;
    let mut async_attempts = 0usize;
    let a_signaled = Arc::new(AtomicBool::new(false));
    let (_async_mock, [async_bound], ()) = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async_with_stdout(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            Duration::from_secs(5),
            || {
                async_attempts += 1;
                Ok([if async_attempts == 1 {
                    first_async
                } else {
                    second_async
                }])
            },
            |&[p]| {
                if p == first_async {
                    vec![
                        "-c".into(),
                        mid_probe_script.into(),
                        "_".into(),
                        a_entered.display().to_string(),
                        p.to_string(),
                    ]
                } else {
                    vec!["-c".into(), clean_script.into()]
                }
            },
            |&[p], stdout| {
                let a_entered = a_entered.clone();
                let a_signaled = Arc::clone(&a_signaled);
                async move {
                    if p == first_async {
                        if !a_signaled.swap(true, Ordering::SeqCst) {
                            let _ = fs::write(&a_entered, b"go");
                        }
                        let wait_end = Instant::now() + Duration::from_millis(80);
                        while !common::bind_failed_for_chosen(&read_buf(&stdout), &[p]) {
                            if Instant::now() >= wait_end {
                                return None;
                            }
                            tokio::time::sleep(Duration::from_millis(2)).await;
                        }
                    }
                    Some(())
                }
            },
        ),
    )
    .await
    .context("async mid-probe bind failure test timed out")??;
    assert_eq!(
        async_attempts, 2,
        "async helper must retry mid-probe bind failure"
    );
    assert_eq!(async_bound, second_async);
    Ok(())
}

#[tokio::test]
async fn child_port_helper_retries_bind_failure_logged_during_final_probe() -> anyhow::Result<()> {
    let script = "printf 'started 1 mock workers\\n'; \
        i=0; while [ ! -f \"$1\" ] && [ \"$i\" -lt 400 ]; do sleep 0.01; i=$((i+1)); done; \
        printf 'http worker bind 127.0.0.1:%s failed: Address already in use\\n' \"$3\"; \
        : > \"$2\"; exec sleep 60";
    let clean_script = "printf 'started 1 mock workers\\n'; exec sleep 60";
    let deadline = Duration::from_secs(2);
    let dir = tempfile::tempdir().context("tempdir")?;

    // Blocking helper: bind failure arrives while the final unsuccessful probe runs past deadline.
    let (s_entered, s_logged) = (dir.path().join("fs-entered"), dir.path().join("fs-logged"));
    let [first_sync, second_sync] = common::free_ports()?;
    let mut sync_attempts = 0usize;
    let (_sync_mock, [sync_bound]) = common::start_mock_on_ports(
        "/bin/sh",
        common::MAX_BIND_ATTEMPTS,
        deadline,
        || {
            sync_attempts += 1;
            Ok([if sync_attempts == 1 {
                first_sync
            } else {
                second_sync
            }])
        },
        |&[p]| {
            if p == first_sync {
                vec![
                    "-c".into(),
                    script.into(),
                    "_".into(),
                    s_entered.display().to_string(),
                    s_logged.display().to_string(),
                    p.to_string(),
                ]
            } else {
                vec!["-c".into(), clean_script.into()]
            }
        },
        |&[p]| {
            if p == first_sync {
                let probe_start = Instant::now();
                let _ = fs::write(&s_entered, b"go");
                let wait_end = Instant::now() + Duration::from_secs(4);
                while !s_logged.exists() {
                    assert!(
                        Instant::now() < wait_end,
                        "sync child never logged bind failure during final probe"
                    );
                    thread::sleep(Duration::from_millis(2));
                }
                while Instant::now() < probe_start + deadline {
                    thread::sleep(Duration::from_millis(10));
                }
                return false;
            }
            true
        },
    )?;
    assert_eq!(
        sync_attempts, 2,
        "blocking helper must retry bind failure logged during final probe"
    );
    assert_eq!(sync_bound, second_sync);

    // Async helper: bind failure arrives while the final probe consumes the remaining deadline.
    let (a_entered, a_logged) = (dir.path().join("fa-entered"), dir.path().join("fa-logged"));
    let [first_async, second_async] = common::free_ports()?;
    let mut async_attempts = 0usize;
    let (_async_mock, [async_bound], ()) = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            deadline,
            || {
                async_attempts += 1;
                Ok([if async_attempts == 1 {
                    first_async
                } else {
                    second_async
                }])
            },
            |&[p]| {
                if p == first_async {
                    vec![
                        "-c".into(),
                        script.into(),
                        "_".into(),
                        a_entered.display().to_string(),
                        a_logged.display().to_string(),
                        p.to_string(),
                    ]
                } else {
                    vec!["-c".into(), clean_script.into()]
                }
            },
            |&[p]| {
                let a_entered = a_entered.clone();
                let a_logged = a_logged.clone();
                async move {
                    if p == first_async {
                        let probe_start = Instant::now();
                        let _ = fs::write(&a_entered, b"go");
                        let wait_end = Instant::now() + Duration::from_secs(4);
                        while !a_logged.exists() {
                            assert!(
                                Instant::now() < wait_end,
                                "async child never logged bind failure during final probe"
                            );
                            thread::sleep(Duration::from_millis(2));
                        }
                        while Instant::now() < probe_start + deadline {
                            thread::sleep(Duration::from_millis(10));
                        }
                        tokio::task::yield_now().await;
                        return None;
                    }
                    Some(())
                }
            },
        ),
    )
    .await
    .context("async final-probe bind failure test timed out")??;
    assert_eq!(
        async_attempts, 2,
        "async helper must retry bind failure logged during final probe"
    );
    assert_eq!(async_bound, second_async);
    Ok(())
}

#[tokio::test]
async fn child_port_helper_reports_early_exit_during_final_probe() -> anyhow::Result<()> {
    let script = "printf 'started 1 mock workers\\n'; \
        i=0; while [ ! -f \"$1\" ] && [ \"$i\" -lt 400 ]; do sleep 0.01; i=$((i+1)); done; \
        printf 'boom-on-stderr\\n' >&2; \
        printf 'exiting-now\\n'; \
        exit 3";
    let read_buf =
        |buf: &Arc<Mutex<String>>| buf.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let deadline = Duration::from_secs(2);
    let dir = tempfile::tempdir().context("tempdir")?;

    // Blocking helper: child exits with non-bind status 3 while the final probe runs past deadline.
    let s_entered = dir.path().join("es-entered");
    let mut sync_attempts = 0usize;
    let sync_err = common::start_mock_on_ports_with_stdout(
        "/bin/sh",
        common::MAX_BIND_ATTEMPTS,
        deadline,
        || {
            sync_attempts += 1;
            common::free_ports::<1>()
        },
        |_| {
            vec![
                "-c".into(),
                script.into(),
                "_".into(),
                s_entered.display().to_string(),
            ]
        },
        |_, stdout| {
            let probe_start = Instant::now();
            let _ = fs::write(&s_entered, b"go");
            let wait_end = Instant::now() + Duration::from_secs(4);
            while !read_buf(&stdout).contains("exiting-now") {
                assert!(
                    Instant::now() < wait_end,
                    "sync child never reached exit marker; saw:\n{}",
                    read_buf(&stdout)
                );
                thread::sleep(Duration::from_millis(2));
            }
            while Instant::now() < probe_start + deadline {
                thread::sleep(Duration::from_millis(10));
            }
            false
        },
    )
    .err()
    .expect("blocking non-bind exit during final probe must fail");
    let sync_msg = format!("{sync_err:#}");
    assert_eq!(
        sync_attempts, 1,
        "must not retry non-bind early exit: {sync_msg}"
    );
    assert!(
        sync_msg.contains("exited before becoming ready"),
        "must report early exit rather than timeout: {sync_msg}"
    );
    assert!(
        sync_msg.contains("(exit status: 3)"),
        "must carry exit status 3: {sync_msg}"
    );
    assert!(
        sync_msg.contains("boom-on-stderr"),
        "must carry child stderr: {sync_msg}"
    );

    // Async helper: child exits with non-bind status 3 while the final probe runs past deadline.
    let a_entered = dir.path().join("ea-entered");
    let mut async_attempts = 0usize;
    let async_res = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async_with_stdout(
            "/bin/sh",
            common::MAX_BIND_ATTEMPTS,
            deadline,
            || {
                async_attempts += 1;
                common::free_ports::<1>()
            },
            |_| {
                vec![
                    "-c".into(),
                    script.into(),
                    "_".into(),
                    a_entered.display().to_string(),
                ]
            },
            |_, stdout| {
                let a_entered = a_entered.clone();
                async move {
                    let probe_start = Instant::now();
                    let _ = fs::write(&a_entered, b"go");
                    let wait_end = Instant::now() + Duration::from_secs(4);
                    while !read_buf(&stdout).contains("exiting-now") {
                        assert!(
                            Instant::now() < wait_end,
                            "async child never reached exit marker; saw:\n{}",
                            read_buf(&stdout)
                        );
                        thread::sleep(Duration::from_millis(2));
                    }
                    while Instant::now() < probe_start + deadline {
                        thread::sleep(Duration::from_millis(10));
                    }
                    tokio::task::yield_now().await;
                    None::<()>
                }
            },
        ),
    )
    .await
    .context("async early-exit final-probe test timed out")?;
    let async_err = async_res
        .err()
        .expect("async non-bind exit during final probe must fail");
    let async_msg = format!("{async_err:#}");
    assert_eq!(
        async_attempts, 1,
        "must not retry non-bind early exit: {async_msg}"
    );
    assert!(
        async_msg.contains("exited before becoming ready"),
        "must report early exit rather than timeout: {async_msg}"
    );
    assert!(
        async_msg.contains("(exit status: 3)"),
        "must carry exit status 3: {async_msg}"
    );
    assert!(
        async_msg.contains("boom-on-stderr"),
        "must carry child stderr: {async_msg}"
    );
    Ok(())
}

const FIXTURE_ACCEPT_LIMIT: Duration = Duration::from_secs(5);

fn accept_within(listener: &TcpListener, limit: Duration) -> anyhow::Result<std::net::TcpStream> {
    listener
        .set_nonblocking(true)
        .context("set fixture listener nonblocking")?;
    let end = Instant::now() + limit;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream
                    .set_nonblocking(false)
                    .context("restore blocking mode on fixture stream")?;
                return Ok(stream);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                let rem = end.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    anyhow::bail!("fixture listener timed out waiting {limit:?} for connect");
                }
                thread::sleep(rem.min(Duration::from_millis(5)));
            }
            Err(e) => return Err(e).context("fixture accept"),
        }
    }
}

enum ReadStep {
    Bytes(&'static [u8]),
    Err(ErrorKind),
    WaitUntilThenBytes(Instant, &'static [u8]),
}

struct FakeStream {
    write_err: Option<ErrorKind>,
    reads: VecDeque<ReadStep>,
    writes: usize,
    reads_called: usize,
}

impl FakeStream {
    fn new(write_err: Option<ErrorKind>, reads: impl Into<VecDeque<ReadStep>>) -> Self {
        Self {
            write_err,
            reads: reads.into(),
            writes: 0,
            reads_called: 0,
        }
    }
}

impl Write for FakeStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        if let Some(kind) = self.write_err.take() {
            return Err(std::io::Error::new(kind, "injected write error"));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Read for FakeStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.reads_called += 1;
        match self.reads.pop_front() {
            None => Ok(0),
            Some(ReadStep::Err(kind)) => Err(std::io::Error::new(kind, "injected read error")),
            Some(ReadStep::Bytes(data)) => {
                let n = data.len().min(buf.len());
                buf[..n].copy_from_slice(&data[..n]);
                Ok(n)
            }
            Some(ReadStep::WaitUntilThenBytes(until, data)) => {
                while Instant::now() < until {
                    thread::sleep(Duration::from_millis(5));
                }
                let n = data.len().min(buf.len());
                buf[..n].copy_from_slice(&data[..n]);
                Ok(n)
            }
        }
    }
}

impl common::ProbeStream for FakeStream {}

fn is_zero_byte_timeout(probe: &common::HttpProbe) -> bool {
    matches!(
        probe,
        common::HttpProbe::Incomplete { body, reason }
            if body.is_empty()
                && (reason == "timed out after connect"
                    || reason == "timed out before EOF after 0 byte(s)"
                    || reason.starts_with("read after 0 byte(s) (WouldBlock):")
                    || reason.starts_with("read after 0 byte(s) (TimedOut):")
                    || reason.starts_with("connect (TimedOut):")
                    || reason.starts_with("connect (WouldBlock):"))
    )
}

fn retry_zero_byte_timeout<T>(
    max_tries: usize,
    mut attempt: impl FnMut() -> anyhow::Result<(common::HttpProbe, T)>,
) -> anyhow::Result<(common::HttpProbe, T)> {
    let mut stall_reasons = Vec::new();
    for _ in 0..max_tries {
        let (probe, ctx) = attempt()?;
        if is_zero_byte_timeout(&probe) {
            if let common::HttpProbe::Incomplete { reason, .. } = probe {
                stall_reasons.push(reason);
            }
            continue;
        }
        return Ok((probe, ctx));
    }
    anyhow::bail!("probe stalled before first byte on all {max_tries} tries: {stall_reasons:?}")
}

fn check_slow_partial(
    probe: &common::HttpProbe,
    server_res: anyhow::Result<()>,
) -> anyhow::Result<()> {
    match probe {
        common::HttpProbe::Incomplete { body, reason } => {
            anyhow::ensure!(
                body.contains("slow-model"),
                "timed-out partial read must preserve model id: {body:?} (reason: {reason})"
            );
            anyhow::ensure!(
                reason.contains("read after") || reason.contains("timed out before EOF"),
                "slow partial listener must end on read timeout: {reason}"
            );
            server_res.context("slow server")
        }
        other => anyhow::bail!(
            "partial response + read timeout must yield Incomplete carrying body, got {other:?} (server: {server_res:?})"
        ),
    }
}

#[test]
fn child_port_helper_whole_http_reader_and_owner_decision() -> anyhow::Result<()> {
    // (i) Split headers and body across two writes separated by > 100 ms, then EOF.
    let split_listener = TcpListener::bind("127.0.0.1:0").context("bind split listener")?;
    let split_port = split_listener.local_addr()?.port();
    let split_server = thread::spawn(move || -> anyhow::Result<()> {
        let mut stream = accept_within(&split_listener, FIXTURE_ACCEPT_LIMIT)?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(4)));
        let mut req = [0u8; 256];
        let _ = stream.read(&mut req);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n")
            .context("write headers")?;
        stream.flush().context("flush headers")?;
        thread::sleep(Duration::from_millis(150));
        stream
            .write_all(br#"{"data":[{"id":"split-model"}]}"#)
            .context("write body")?;
        stream.flush().context("flush body")?;
        Ok(())
    });
    let whole = common::http_get_whole_sync(split_port, "/v1/models", Duration::from_secs(4), 4096);
    let split_res = split_server.join().expect("split server thread panicked");
    let body = match whole {
        common::HttpProbe::Whole(body) => body,
        other => panic!("expected whole split response, got {other:?} (server: {split_res:?})"),
    };
    split_res.context("split server")?;
    assert_eq!(
        body,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"data\":[{\"id\":\"split-model\"}]}",
        "split headers and body must be read verbatim to EOF"
    );
    assert!(
        common::ensure_port_not_ours(split_port, "split-model", 1, || {
            common::HttpProbe::Whole(body.clone())
        })
        .is_err(),
        "whole answer naming our model must fail"
    );
    assert!(
        common::ensure_port_not_ours(split_port, "other-model", 1, || {
            common::HttpProbe::Whole(body.clone())
        })
        .is_ok(),
        "whole answer without our model must pass"
    );

    // (ii) Silent listener accepts and never writes: reader returns Incomplete within its limit,
    // and ensure_port_not_ours fails rather than silently passing.
    let silent_listener = TcpListener::bind("127.0.0.1:0").context("bind silent listener")?;
    let silent_port = silent_listener.local_addr()?.port();
    let (done_tx, done_rx) = mpsc::channel();
    let silent_server = thread::spawn(move || -> anyhow::Result<()> {
        let _accepted = accept_within(&silent_listener, FIXTURE_ACCEPT_LIMIT)?;
        done_rx
            .recv_timeout(Duration::from_secs(8))
            .context("silent server timed out waiting for test done signal")?;
        Ok(())
    });
    let (probe_tx, probe_rx) = mpsc::channel();
    let prober = thread::spawn(move || {
        let _ = probe_tx.send(common::http_get_whole_sync(
            silent_port,
            "/v1/models",
            Duration::from_millis(250),
            4096,
        ));
    });
    let silent_res = probe_rx
        .recv_timeout(Duration::from_secs(4))
        .expect("whole reader hung past bound on silent listener");
    let _ = done_tx.send(());
    let _ = prober.join();
    let silent_server_res = silent_server.join().expect("silent server thread panicked");
    match &silent_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert!(
                body.is_empty(),
                "silent listener must yield empty body: {body:?}"
            );
            assert!(
                reason.contains("WouldBlock")
                    || reason.contains("TimedOut")
                    || reason.contains("timed out"),
                "silent listener must end on read timeout, not reset: {reason}"
            );
        }
        other => panic!(
            "silent listener must yield Incomplete, got {other:?} (server: {silent_server_res:?})"
        ),
    }
    silent_server_res.context("silent server")?;
    let mut tries = 0usize;
    let unknown_err = common::ensure_port_not_ours(silent_port, "any-model", 3, || {
        tries += 1;
        common::HttpProbe::Incomplete {
            body: String::new(),
            reason: "silent".into(),
        }
    })
    .expect_err("all-Incomplete probes must fail, not pass silently");
    assert_eq!(tries, 3);
    assert!(
        format!("{unknown_err:#}").contains("could not identify listener"),
        "{unknown_err:#}"
    );

    // (iii) Bound, non-listening TcpSocket held through the probe refuses connections
    // deterministically without exposing the port to another test.
    let held = tokio::net::TcpSocket::new_v4().context("create closed TCP socket")?;
    held.bind("127.0.0.1:0".parse()?)
        .context("bind closed TCP socket")?;
    let closed_port = held.local_addr().context("closed socket address")?.port();
    assert!(
        TcpListener::bind(("127.0.0.1", closed_port)).is_err(),
        "held non-listening socket must prevent another listener from binding port {closed_port}"
    );
    let refused =
        common::http_get_whole_sync(closed_port, "/v1/models", Duration::from_secs(1), 4096);
    drop(held);
    assert_eq!(
        refused,
        common::HttpProbe::Refused,
        "bound non-listening socket must yield Refused"
    );
    assert!(
        common::ensure_port_not_ours(closed_port, "any-model", 3, || {
            common::HttpProbe::Refused
        })
        .is_ok(),
        "refused connection must count as not ours"
    );

    // (iv) Byte cap: scripted FakeStream deterministically forces one read that straddles the cap
    // (independent of TCP segmentation), while the live TCP case pins early stop on an open socket.
    const SCRIPTED_CAP: usize = 64;
    let scripted_payload =
        b"HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"cap-model\"}]}TRAILING_EXCESS_BYTES_PAST_64";
    assert!(scripted_payload.len() > SCRIPTED_CAP);
    let mut cap_stream = FakeStream::new(
        None,
        [
            ReadStep::Bytes(scripted_payload),
            ReadStep::Bytes(b"never-read"),
        ],
    );
    let cap_res = common::http_get_whole_on(
        &mut cap_stream,
        "/v1/models",
        Instant::now() + Duration::from_secs(4),
        SCRIPTED_CAP,
    );
    assert_eq!(
        cap_stream.reads_called, 1,
        "byte-cap exit must stop on the crossing read without reading further"
    );
    match &cap_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert_eq!(
                reason, "response exceeded 64 bytes without EOF",
                "oversized stream must report exact byte cap"
            );
            assert_eq!(
                body.as_bytes(),
                &scripted_payload[..SCRIPTED_CAP],
                "crossing read must keep exactly the in-limit prefix: {body:?}"
            );
            assert!(
                body.contains("cap-model"),
                "in-limit prefix must contain the model id tested below: {body:?}"
            );
        }
        other => panic!("oversized scripted stream must yield Incomplete, got {other:?}"),
    }
    let mut cap_ours_tries = 0usize;
    let cap_ours_err = common::ensure_port_not_ours(0, "cap-model", 3, || {
        cap_ours_tries += 1;
        cap_res.clone()
    })
    .expect_err("oversized response naming our model must fail as Ours");
    assert_eq!(cap_ours_tries, 1, "observed model match must fail on try 1");
    let cap_ours_msg = format!("{cap_ours_err:#}");
    assert!(
        cap_ours_msg.contains("partial-bind child must be killed before retry")
            && cap_ours_msg.contains("cap-model"),
        "{cap_ours_msg}"
    );
    let mut cap_other_tries = 0usize;
    let cap_other_err = common::ensure_port_not_ours(0, "other-model", 3, || {
        cap_other_tries += 1;
        cap_res.clone()
    })
    .expect_err("oversized response without our model must fail as Unknown");
    assert_eq!(cap_other_tries, 3);
    assert!(
        format!("{cap_other_err:#}").contains("could not identify listener"),
        "{cap_other_err:#}"
    );

    let cap_listener = TcpListener::bind("127.0.0.1:0").context("bind cap listener")?;
    let cap_port = cap_listener.local_addr()?.port();
    let (cap_done_tx, cap_done_rx) = mpsc::channel();
    let cap_server = thread::spawn(move || -> anyhow::Result<()> {
        let mut stream = accept_within(&cap_listener, FIXTURE_ACCEPT_LIMIT)?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(4)));
        let mut req = [0u8; 256];
        let _ = stream.read(&mut req);
        let _ = stream.write_all(&vec![b'x'; 8192]);
        let _ = stream.flush();
        let _ = cap_done_rx.recv_timeout(Duration::from_secs(6));
        Ok(())
    });
    let cap_started = Instant::now();
    let tcp_cap_res =
        common::http_get_whole_sync(cap_port, "/v1/models", Duration::from_secs(5), 4096);
    let cap_elapsed = cap_started.elapsed();
    let _ = cap_done_tx.send(());
    let cap_server_res = cap_server.join().expect("cap server thread panicked");
    match &tcp_cap_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert_eq!(
                reason, "response exceeded 4096 bytes without EOF",
                "oversized TCP stream must report exact byte cap"
            );
            assert_eq!(
                body.as_bytes(),
                vec![b'x'; 4096].as_slice(),
                "oversized TCP stream must keep exactly 4096 streamed bytes"
            );
        }
        other => {
            panic!("oversized TCP stream must yield Incomplete, got {other:?} (server: {cap_server_res:?})")
        }
    }
    cap_server_res.context("cap server")?;
    assert!(
        cap_elapsed < Duration::from_secs(4),
        "oversized TCP stream must stop at byte cap well before the 5 s limit; took {cap_elapsed:?}"
    );

    // (v) Post-connect read reset after reading our model id preserves the match as Ours.
    const RESET_OURS_BODY: &str = "HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"reset-model\"}]}";
    let mut reset_ours_stream = FakeStream::new(
        None,
        [
            ReadStep::Bytes(RESET_OURS_BODY.as_bytes()),
            ReadStep::Err(ErrorKind::ConnectionReset),
        ],
    );
    let reset_ours_res = common::http_get_whole_on(
        &mut reset_ours_stream,
        "/v1/models",
        Instant::now() + Duration::from_secs(4),
        4096,
    );
    assert_eq!(
        reset_ours_stream.reads_called, 2,
        "partial read reset must stop on the resetting second read"
    );
    match &reset_ours_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert_eq!(
                body, RESET_OURS_BODY,
                "partial body before RST must match exact bytes read (reason: {reason})"
            );
            assert!(
                reason.starts_with(&format!(
                    "reset after {} byte(s) (ConnectionReset):",
                    RESET_OURS_BODY.len()
                )),
                "must report exact byte count and ConnectionReset: {reason}"
            );
        }
        other => {
            panic!("partial response + RST must yield Incomplete carrying body, got {other:?}")
        }
    }
    let mut ours_tries = 0usize;
    let ours_err = common::ensure_port_not_ours(0, "reset-model", 3, || {
        ours_tries += 1;
        reset_ours_res.clone()
    })
    .expect_err("partial reset carrying our model id must fail as Ours");
    assert_eq!(ours_tries, 1, "observed model match must fail immediately");
    let ours_msg = format!("{ours_err:#}");
    assert!(
        ours_msg.contains("partial-bind child must be killed before retry")
            && ours_msg.contains("reset-model"),
        "{ours_msg}"
    );

    // (vi) Post-connect read reset, write reset, and already-expired deadline yield Incomplete.
    let mut reset_empty_stream = FakeStream::new(None, [ReadStep::Err(ErrorKind::ConnectionReset)]);
    let reset_empty_res = common::http_get_whole_on(
        &mut reset_empty_stream,
        "/v1/models",
        Instant::now() + Duration::from_secs(4),
        4096,
    );
    assert_eq!(
        reset_empty_stream.reads_called, 1,
        "empty read reset must stop after the first read"
    );
    match &reset_empty_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert!(body.is_empty(), "empty RST must have empty body: {body:?}");
            assert!(
                reason.starts_with("reset after 0 byte(s) (ConnectionReset):"),
                "must report zero-byte ConnectionReset: {reason}"
            );
        }
        other => panic!("empty read RST must yield Incomplete, got {other:?}"),
    }
    let mut empty_tries = 0usize;
    let empty_err = common::ensure_port_not_ours(0, "any-model", 3, || {
        empty_tries += 1;
        reset_empty_res.clone()
    })
    .expect_err("post-connect read RST with no match must fail as Unknown, never NotOurs");
    assert_eq!(empty_tries, 3);
    let empty_msg = format!("{empty_err:#}");
    assert!(
        empty_msg.contains("could not identify listener")
            && (empty_msg.contains("ConnectionReset") || empty_msg.contains("ConnectionAborted")),
        "{empty_msg}"
    );

    let mut write_reset_stream = FakeStream::new(Some(ErrorKind::ConnectionReset), []);
    let write_reset_res = common::http_get_whole_on(
        &mut write_reset_stream,
        "/v1/models",
        Instant::now() + Duration::from_secs(4),
        4096,
    );
    assert_eq!(write_reset_stream.writes, 1, "write RST must try one write");
    assert_eq!(
        write_reset_stream.reads_called, 0,
        "write RST must not read after write fails"
    );
    match &write_reset_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert!(body.is_empty(), "write RST must have empty body: {body:?}");
            assert!(
                reason.starts_with("write (ConnectionReset):"),
                "write RST must report write ConnectionReset, got: {reason}"
            );
        }
        other => panic!("write RST must yield Incomplete, never Refused, got {other:?}"),
    }
    let mut write_tries = 0usize;
    let write_err = common::ensure_port_not_ours(0, "any-model", 3, || {
        write_tries += 1;
        write_reset_res.clone()
    })
    .expect_err("post-connect write RST must fail as Unknown, never NotOurs");
    assert_eq!(write_tries, 3);
    assert!(
        format!("{write_err:#}").contains("could not identify listener"),
        "{write_err:#}"
    );

    let mut expired_stream = FakeStream::new(None, [ReadStep::Bytes(b"HTTP/1.1 200 OK\r\n\r\n")]);
    let expired_end = Instant::now()
        .checked_sub(Duration::from_millis(1))
        .unwrap_or_else(Instant::now);
    let expired_res =
        common::http_get_whole_on(&mut expired_stream, "/v1/models", expired_end, 4096);
    assert_eq!(
        expired_res,
        common::HttpProbe::Incomplete {
            body: String::new(),
            reason: "timed out after connect".into(),
        },
        "already-expired deadline must return timed out after connect"
    );
    assert_eq!(
        expired_stream.writes, 0,
        "already-expired deadline must not write"
    );
    assert_eq!(
        expired_stream.reads_called, 0,
        "already-expired deadline must not read"
    );

    // Overall deadline checked between two reads: read 1 waits past `end` and returns our model
    // id; the top-of-loop deadline check must stop before read 2 (`after-deadline`, then EOF).
    const DRIP_BODY: &str = "HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"drip-model\"}]}";
    let (drip_res, drip_reads) = retry_zero_byte_timeout(5, || {
        let end = Instant::now() + Duration::from_millis(80);
        let mut drip_stream = FakeStream::new(
            None,
            [
                ReadStep::WaitUntilThenBytes(end, DRIP_BODY.as_bytes()),
                ReadStep::Bytes(b"after-deadline"),
            ],
        );
        let res = common::http_get_whole_on(&mut drip_stream, "/v1/models", end, 4096);
        Ok((res, drip_stream.reads_called))
    })?;
    assert_eq!(
        drip_reads, 1,
        "between-reads deadline must stop before read 2"
    );
    match &drip_res {
        common::HttpProbe::Incomplete { body, reason } => {
            assert_eq!(
                body, DRIP_BODY,
                "between-reads timeout must keep exact read-1 bytes only (reason: {reason})"
            );
            assert_eq!(
                reason,
                &format!("timed out before EOF after {} byte(s)", DRIP_BODY.len()),
                "must stop at between-reads deadline with exact byte count"
            );
        }
        other => panic!("between-reads deadline must yield Incomplete, got {other:?}"),
    }
    let mut drip_tries = 0usize;
    let drip_err = common::ensure_port_not_ours(0, "drip-model", 3, || {
        drip_tries += 1;
        drip_res.clone()
    })
    .expect_err("between-reads timeout naming our model must fail as Ours");
    assert_eq!(drip_tries, 1);
    assert!(
        format!("{drip_err:#}").contains("partial-bind child must be killed before retry"),
        "{drip_err:#}"
    );

    // (vii) Partial response naming our model that then goes silent until the read timeout
    // preserves the read bytes so the owner check fails as Ours on try 1. Retry up to 5 times only
    // on an explicit zero-byte timeout or connect timeout, never on a zero-byte reset.
    const MAX_SLOW_TRIES: usize = 5;
    let mut reset_guard_attempts = 0usize;
    let (reset_guard_probe, ()) = retry_zero_byte_timeout(MAX_SLOW_TRIES, || {
        reset_guard_attempts += 1;
        let mut s = if reset_guard_attempts == 1 {
            FakeStream::new(None, [ReadStep::Err(ErrorKind::ConnectionReset)])
        } else {
            FakeStream::new(
                None,
                [
                    ReadStep::Bytes(b"HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"slow-model\"}]}"),
                    ReadStep::Err(ErrorKind::WouldBlock),
                ],
            )
        };
        Ok((
            common::http_get_whole_on(
                &mut s,
                "/v1/models",
                Instant::now() + Duration::from_secs(4),
                4096,
            ),
            (),
        ))
    })?;
    assert_eq!(
        reset_guard_attempts, 1,
        "zero-byte reset must not be retried as a stall"
    );
    assert!(
        check_slow_partial(&reset_guard_probe, Ok(())).is_err(),
        "zero-byte reset on attempt 1 must fail the case, not retry into a pass"
    );

    let mut timeout_guard_attempts = 0usize;
    let (timeout_guard_probe, ()) = retry_zero_byte_timeout(MAX_SLOW_TRIES, || {
        timeout_guard_attempts += 1;
        let mut s = if timeout_guard_attempts == 1 {
            FakeStream::new(None, [ReadStep::Err(ErrorKind::WouldBlock)])
        } else {
            FakeStream::new(
                None,
                [
                    ReadStep::Bytes(b"HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"slow-model\"}]}"),
                    ReadStep::Err(ErrorKind::WouldBlock),
                ],
            )
        };
        Ok((
            common::http_get_whole_on(
                &mut s,
                "/v1/models",
                Instant::now() + Duration::from_secs(4),
                4096,
            ),
            (),
        ))
    })?;
    assert_eq!(
        timeout_guard_attempts, 2,
        "zero-byte WouldBlock timeout must retry"
    );
    check_slow_partial(&timeout_guard_probe, Ok(()))?;

    let (slow_res, (slow_port, slow_server_res)) = retry_zero_byte_timeout(MAX_SLOW_TRIES, || {
        let slow_listener = TcpListener::bind("127.0.0.1:0").context("bind slow listener")?;
        let slow_port = slow_listener.local_addr()?.port();
        let (slow_done_tx, slow_done_rx) = mpsc::channel();
        let slow_server = thread::spawn(move || -> anyhow::Result<()> {
            let mut stream = accept_within(&slow_listener, FIXTURE_ACCEPT_LIMIT)?;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(4)));
            let mut req = [0u8; 256];
            let _ = stream.read(&mut req);
            let _ =
                stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n{\"data\":[{\"id\":\"slow-model\"}]}");
            let _ = stream.flush();
            let _ = slow_done_rx.recv_timeout(Duration::from_secs(8));
            Ok(())
        });
        let (slow_probe_tx, slow_probe_rx) = mpsc::channel();
        let slow_prober = thread::spawn(move || {
            let _ = slow_probe_tx.send(common::http_get_whole_sync(
                slow_port,
                "/v1/models",
                Duration::from_millis(250),
                4096,
            ));
        });
        let slow_res = slow_probe_rx
            .recv_timeout(Duration::from_secs(4))
            .expect("whole reader hung past bound on slow partial listener");
        let _ = slow_done_tx.send(());
        let _ = slow_prober.join();
        let slow_server_res = slow_server.join().expect("slow server thread panicked");
        Ok((slow_res, (slow_port, slow_server_res)))
    })?;
    check_slow_partial(&slow_res, slow_server_res)?;
    let mut slow_ours_tries = 0usize;
    let slow_ours_err = common::ensure_port_not_ours(slow_port, "slow-model", 3, || {
        slow_ours_tries += 1;
        slow_res.clone()
    })
    .expect_err("timed-out partial response naming our model must fail as Ours");
    assert_eq!(
        slow_ours_tries, 1,
        "observed model match must fail on try 1"
    );
    let slow_ours_msg = format!("{slow_ours_err:#}");
    assert!(
        slow_ours_msg.contains("partial-bind child must be killed before retry")
            && slow_ours_msg.contains("slow-model"),
        "{slow_ours_msg}"
    );
    let mut slow_other_tries = 0usize;
    let slow_other_err = common::ensure_port_not_ours(slow_port, "other-model", 3, || {
        slow_other_tries += 1;
        slow_res.clone()
    })
    .expect_err("timed-out partial response without our model must fail as Unknown");
    assert_eq!(slow_other_tries, 3);
    assert!(
        format!("{slow_other_err:#}").contains("could not identify listener"),
        "{slow_other_err:#}"
    );

    // (viii) accept_within bounds fixture threads when no client connects.
    let unused_listener = TcpListener::bind("127.0.0.1:0").context("bind unused listener")?;
    let (acc_tx, acc_rx) = mpsc::channel();
    let acc_thread = thread::spawn(move || {
        let _ = acc_tx.send(
            accept_within(&unused_listener, Duration::from_millis(100))
                .err()
                .map(|e| format!("{e:#}")),
        );
    });
    let acc_err = acc_rx
        .recv_timeout(Duration::from_secs(4))
        .expect("accept_within hung past bound when no client connected")
        .expect("accept_within must return Err when no client connects");
    acc_thread.join().expect("unused accept thread panicked");
    assert!(
        acc_err.contains("timed out waiting"),
        "accept_within must explain timeout: {acc_err}"
    );
    Ok(())
}

#[test]
fn child_port_helper_wait_exit_kills_live_child_at_deadline() -> anyhow::Result<()> {
    let (mock, _) = common::start_mock_on_ports(
        &binary(),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(10),
        common::free_ports::<1>,
        |&[p]| http_only_args(p),
        |&[p]| common::http_ok_sync(p, "/health"),
    )?;
    let pid = mock.id();
    let (tx, rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let _ = tx.send(mock.wait_exit(Duration::from_millis(300)));
    });
    let res = match rx.recv_timeout(Duration::from_secs(4)) {
        Ok(res) => {
            let _ = waiter.join();
            res
        }
        Err(_) => {
            let _ = Command::new("kill")
                .args(["-KILL", &pid.to_string()])
                .status();
            let _ = waiter.join();
            panic!("wait_exit(300ms) hung past outer deadline without killing live child {pid}");
        }
    };
    let err = res.expect_err("live child must time out in wait_exit");
    let msg = format!("{err:#}");
    assert!(msg.contains("300ms"), "error must name limit: {msg}");
    assert!(
        msg.contains("started 1 mock workers"),
        "error must carry child output: {msg}"
    );
    let alive = Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("kill -0")?
        .success();
    assert!(!alive, "wait_exit must kill and reap pid {pid}");
    Ok(())
}

#[test]
fn leased_port_helper_skips_held_udp_lease_and_tcp_listener_and_never_repeats() -> anyhow::Result<()>
{
    use std::{
        collections::BTreeSet,
        net::UdpSocket,
        sync::{atomic::AtomicU32, Barrier},
    };

    const TCP_BIND_TRIES: usize = 8;

    let [a, b] = common::leased_non_ephemeral_ports::<2>()?;
    let [c, d] = common::leased_non_ephemeral_ports::<2>()?;
    let mut seen = BTreeSet::new();
    let mut tcp_bound = false;
    for port in [a, b, c, d] {
        assert!(
            (common::LEASED_PORT_BASE..common::LEASED_PORT_BASE + common::LEASED_PORT_WIDTH)
                .contains(&port),
            "port {port} outside non-ephemeral range"
        );
        assert!(seen.insert(port), "duplicate leased port {port}");
        let err = UdpSocket::bind(("127.0.0.1", port))
            .expect_err("leased port must hold a loopback UDP socket");
        assert_eq!(err.kind(), ErrorKind::AddrInUse, "port {port}");
        if !tcp_bound {
            match TcpListener::bind(("127.0.0.1", port)) {
                Ok(_) => tcp_bound = true,
                Err(e) if e.kind() == ErrorKind::AddrInUse => {}
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("UDP lease on {port} must not block loopback TCP bind")
                    });
                }
            }
        }
    }
    let mut extra_tcp_tries = 0usize;
    while !tcp_bound && 4 + extra_tcp_tries < TCP_BIND_TRIES {
        let [port] = common::leased_non_ephemeral_ports::<1>()?;
        assert!(seen.insert(port), "duplicate leased port {port}");
        assert_eq!(
            UdpSocket::bind(("127.0.0.1", port))
                .expect_err("leased port must hold a loopback UDP socket")
                .kind(),
            ErrorKind::AddrInUse,
            "port {port}"
        );
        extra_tcp_tries += 1;
        match TcpListener::bind(("127.0.0.1", port)) {
            Ok(_) => tcp_bound = true,
            Err(e) if e.kind() == ErrorKind::AddrInUse => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("UDP lease on {port} must not block loopback TCP bind")
                });
            }
        }
    }
    anyhow::ensure!(
        tcp_bound,
        "UDP lease must not block loopback TCP bind: all {TCP_BIND_TRIES} leased ports returned AddrInUse"
    );

    let barrier = Arc::new(Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                common::leased_non_ephemeral_ports::<2>()
            })
        })
        .collect();
    for handle in handles {
        for port in handle.join().expect("thread ok")? {
            assert!(seen.insert(port), "concurrent leased port collided: {port}");
            assert_eq!(
                UdpSocket::bind(("127.0.0.1", port))
                    .expect_err("concurrent leased port must stay leased")
                    .kind(),
                ErrorKind::AddrInUse
            );
        }
    }
    assert_eq!(seen.len(), 12 + extra_tcp_tries);

    // Held UDP lease on the candidate port is skipped.
    let local_leases = Mutex::new(Vec::new());
    let probe_cursor = AtomicU32::new(0);
    let probe_leases = Mutex::new(Vec::new());
    let blocked = common::leased_port_from(
        &probe_cursor,
        &probe_leases,
        common::LEASED_PORT_BASE,
        common::LEASED_PORT_WIDTH,
    )?;
    let _held_udp = probe_leases
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .pop()
        .expect("probe lease");
    let cursor = AtomicU32::new(u32::from(blocked - common::LEASED_PORT_BASE));
    let got = common::leased_port_from(
        &cursor,
        &local_leases,
        common::LEASED_PORT_BASE,
        common::LEASED_PORT_WIDTH,
    )?;
    assert_ne!(
        got, blocked,
        "allocator must skip UDP-leased port {blocked}"
    );
    assert_eq!(
        UdpSocket::bind(("127.0.0.1", got))
            .expect_err("returned port after UDP skip must be leased")
            .kind(),
        ErrorKind::AddrInUse
    );
    drop(_held_udp);

    // Held TCP listeners (loopback and wildcard, plus IPv6 when supported) are skipped.
    let mut ips: Vec<(&str, bool)> = vec![("127.0.0.1", false), ("0.0.0.0", false)];
    if cfg!(target_os = "linux") && TcpListener::bind(("127.0.0.2", 0)).is_ok() {
        ips.push(("127.0.0.2", false));
    }
    if common::has_ipv6() {
        if TcpListener::bind(("::1", 0)).is_ok() {
            ips.push(("::1", true));
        }
        ips.push(("::", true));
    }
    for (ip, probe_ipv6) in ips {
        let probe_cursor = AtomicU32::new(0);
        let mut bound = None;
        for _ in 0..TCP_BIND_TRIES {
            let probe_leases = Mutex::new(Vec::new());
            let candidate = common::leased_port_from(
                &probe_cursor,
                &probe_leases,
                common::LEASED_PORT_BASE,
                common::LEASED_PORT_WIDTH,
            )?;
            match TcpListener::bind((ip, candidate)) {
                Ok(listener) => {
                    bound = Some((candidate, listener, probe_leases));
                    break;
                }
                Err(e) if e.kind() == ErrorKind::AddrInUse => {}
                Err(e) => {
                    return Err(e).with_context(|| format!("hold TCP {ip}:{candidate}"));
                }
            }
        }
        let Some((blocked, _held_tcp, probe_leases)) = bound else {
            anyhow::bail!(
                "could not bind TCP {ip} on any of {TCP_BIND_TRIES} leased ports (all AddrInUse)"
            );
        };
        assert!(
            !common::probe_tcp_free(blocked, probe_ipv6)?,
            "TCP probe must reject {ip}-bound port {blocked} (probe_ipv6={probe_ipv6})"
        );
        drop(probe_leases);
        let cursor = AtomicU32::new(u32::from(blocked - common::LEASED_PORT_BASE));
        let got = common::leased_port_from(
            &cursor,
            &local_leases,
            common::LEASED_PORT_BASE,
            common::LEASED_PORT_WIDTH,
        )?;
        assert_ne!(
            got, blocked,
            "allocator must skip {ip}-bound port {blocked}"
        );
        assert_eq!(
            UdpSocket::bind(("127.0.0.1", got))
                .expect_err("returned port after TCP skip must be leased")
                .kind(),
            ErrorKind::AddrInUse
        );
    }
    drop(local_leases);
    Ok(())
}

#[test]
fn leased_port_helper_reports_range_when_exhausted() -> anyhow::Result<()> {
    use std::{io, sync::atomic::AtomicU32};

    // Exhausting a width-2 range on the injected seam starting at offset 1 exercises wraparound.
    let seam_cursor = AtomicU32::new(1);
    let seam_leases = Mutex::new(vec![19_999u16]);
    let mut probed_ports = Vec::new();
    let seam_err = common::leased_ports_from_with::<1, u16, _, _>(
        &seam_cursor,
        &seam_leases,
        20_000,
        2,
        |port| {
            probed_ports.push(port);
            Err(io::Error::new(ErrorKind::AddrInUse, "taken"))
        },
        |_| Ok(true),
    )
    .expect_err("exhausted seam range must fail");
    assert_eq!(
        probed_ports,
        [20_001, 20_000],
        "must probe every port in width-2 range once with wraparound"
    );
    assert_eq!(
        format!("{seam_err:#}"),
        "no free non-ephemeral port in 20000..20002"
    );
    assert_eq!(
        *seam_leases.lock().unwrap_or_else(PoisonError::into_inner),
        [19_999],
        "exhausted seam range must preserve existing leases in shared vector"
    );

    // Real-socket 1-port exhaustion using a port held continuously by our own lease.
    let probe_cursor = AtomicU32::new(0);
    let held_lease = Mutex::new(Vec::new());
    let blocked = common::leased_port_from(
        &probe_cursor,
        &held_lease,
        common::LEASED_PORT_BASE,
        common::LEASED_PORT_WIDTH,
    )?;
    let cursor = AtomicU32::new(0);
    let local_leases = Mutex::new(Vec::new());
    let err = common::leased_port_from(&cursor, &local_leases, blocked, 1)
        .expect_err("exhausted 1-port real range must fail");
    assert_eq!(
        format!("{err:#}"),
        format!(
            "no free non-ephemeral port in {blocked}..{}",
            u32::from(blocked) + 1
        )
    );
    drop(held_lease);
    Ok(())
}

#[test]
fn leased_port_helper_propagates_unexpected_udp_and_tcp_errors() -> anyhow::Result<()> {
    use std::{io, sync::atomic::AtomicU32};

    let cursor = AtomicU32::new(0);
    let leases = Mutex::new(vec![19_999u16]);
    let mut udp_ports = Vec::new();
    let mut udp_tcp_ports = Vec::new();
    let udp_err = common::leased_ports_from_with::<1, u16, _, _>(
        &cursor,
        &leases,
        20_000,
        10,
        |port| {
            udp_ports.push(port);
            Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "fd limit reached",
            ))
        },
        |port| {
            udp_tcp_ports.push(port);
            Ok(true)
        },
    )
    .expect_err("non-AddrInUse UDP error must not retry or report exhaustion");
    assert_eq!(
        udp_ports,
        [20_000],
        "must fail on first unexpected UDP error"
    );
    assert!(
        udp_tcp_ports.is_empty(),
        "must not run TCP probe after unexpected UDP error: {udp_tcp_ports:?}"
    );
    assert_eq!(
        format!("{udp_err:#}"),
        "lease UDP 127.0.0.1:20000: fd limit reached",
        "unexpected UDP error must carry exact address and cause"
    );
    assert_eq!(
        *leases.lock().unwrap_or_else(PoisonError::into_inner),
        [19_999],
        "failed UDP bind must preserve existing shared leases"
    );

    for (fail_ip, probe_ipv6, expected_addr, expected_probed) in [
        ("127.0.0.1", false, "127.0.0.1:20001", &["127.0.0.1"][..]),
        (
            "0.0.0.0",
            false,
            "0.0.0.0:20001",
            &["127.0.0.1", "0.0.0.0"][..],
        ),
        (
            "::1",
            true,
            "[::1]:20001",
            &["127.0.0.1", "0.0.0.0", "::1"][..],
        ),
        (
            "::",
            true,
            "[::]:20001",
            &["127.0.0.1", "0.0.0.0", "::1", "::"][..],
        ),
    ] {
        let mut tcp_probed = Vec::new();
        let tcp_err = common::probe_tcp_free_with(20_001, probe_ipv6, |ip, port| {
            tcp_probed.push((ip.to_string(), port));
            if ip == fail_ip {
                Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "tcp bind fault",
                ))
            } else {
                Ok(())
            }
        })
        .expect_err("non-AddrInUse TCP error must propagate");
        let expected_pairs: Vec<(String, u16)> = expected_probed
            .iter()
            .map(|ip| ((*ip).to_string(), 20_001))
            .collect();
        assert_eq!(
            tcp_probed, expected_pairs,
            "TCP probe must stop at failing {fail_ip} and pass exact port"
        );
        assert_eq!(
            format!("{tcp_err:#}"),
            format!("probe TCP {expected_addr}: tcp bind fault"),
            "unexpected TCP error on {fail_ip} must carry exact address and cause"
        );
    }

    let cursor = AtomicU32::new(0);
    let mut tcp_udp_ports = Vec::new();
    let tcp_prop_err = common::leased_ports_from_with::<1, u16, _, _>(
        &cursor,
        &leases,
        20_002,
        10,
        |port| {
            tcp_udp_ports.push(port);
            Ok(port)
        },
        |port| {
            common::probe_tcp_free_with(port, false, |ip, _| {
                if ip == "0.0.0.0" {
                    Err(io::Error::new(
                        ErrorKind::PermissionDenied,
                        "tcp probe fault",
                    ))
                } else {
                    Ok(())
                }
            })
        },
    )
    .expect_err("unexpected TCP probe error must propagate out of allocator");
    assert_eq!(
        tcp_udp_ports,
        [20_002],
        "must fail on first unexpected TCP error"
    );
    assert_eq!(
        format!("{tcp_prop_err:#}"),
        "probe TCP 0.0.0.0:20002: tcp probe fault",
        "allocator TCP error must carry exact address and cause"
    );
    assert_eq!(
        *leases.lock().unwrap_or_else(PoisonError::into_inner),
        [19_999],
        "failed TCP probe must preserve existing shared leases"
    );

    // Unconfigured IPv6 loopback (AddrNotAvailable on ::1) falls through to the [::] probe.
    let mut probed = Vec::new();
    let v6_free = common::probe_tcp_free_with(20_003, true, |ip, port| {
        probed.push((ip.to_string(), port));
        if ip == "::1" {
            Err(io::Error::new(ErrorKind::AddrNotAvailable, "no ::1"))
        } else {
            Ok(())
        }
    })?;
    assert!(v6_free, "AddrNotAvailable on ::1 must not reject free port");
    assert_eq!(
        probed,
        [
            ("127.0.0.1".to_string(), 20_003),
            ("0.0.0.0".to_string(), 20_003),
            ("::1".to_string(), 20_003),
            ("::".to_string(), 20_003),
        ]
    );

    let mut v6_taken_probed = Vec::new();
    let v6_taken = common::probe_tcp_free_with(20_003, true, |ip, port| {
        v6_taken_probed.push((ip.to_string(), port));
        match ip {
            "::1" => Err(io::Error::new(ErrorKind::AddrNotAvailable, "no ::1")),
            "::" => Err(io::Error::new(ErrorKind::AddrInUse, "taken on ::")),
            _ => Ok(()),
        }
    })?;
    assert!(
        !v6_taken,
        "AddrInUse on :: after AddrNotAvailable on ::1 must report not free"
    );
    assert_eq!(v6_taken_probed, probed);

    // AddrInUse on UDP still retries and succeeds on the next port.
    let retry_cursor = AtomicU32::new(0);
    let mut retry_udp_ports = Vec::new();
    let mut retry_tcp_ports = Vec::new();
    let [picked] = common::leased_ports_from_with::<1, u16, _, _>(
        &retry_cursor,
        &leases,
        20_004,
        4,
        |port| {
            retry_udp_ports.push(port);
            if port == 20_004 {
                Err(io::Error::new(ErrorKind::AddrInUse, "taken"))
            } else {
                Ok(port)
            }
        },
        |port| {
            retry_tcp_ports.push(port);
            Ok(true)
        },
    )?;
    assert_eq!(picked, 20_005);
    assert_eq!(retry_udp_ports, [20_004, 20_005]);
    assert_eq!(retry_tcp_ports, [20_005]);
    assert_eq!(
        *leases.lock().unwrap_or_else(PoisonError::into_inner),
        [19_999, 20_005]
    );
    Ok(())
}

#[test]
fn leased_port_helper_releases_staged_leases_on_partial_failure() -> anyhow::Result<()> {
    use std::{io, sync::atomic::AtomicU32};

    struct TrackedLease {
        port: u16,
        dropped: Arc<Mutex<Vec<u16>>>,
    }
    impl Drop for TrackedLease {
        fn drop(&mut self) {
            self.dropped
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(self.port);
        }
    }

    // Partial failure on exhaustion: 2 fake leases handed out, then AddrInUse until exhausted.
    let dropped = Arc::new(Mutex::new(Vec::new()));
    let cursor = AtomicU32::new(0);
    let shared_leases = Mutex::new(vec![TrackedLease {
        port: 19_999,
        dropped: Arc::clone(&dropped),
    }]);
    let mut attempted = Vec::new();
    let mut issued = 0usize;
    let err = common::leased_ports_from_with::<3, TrackedLease, _, _>(
        &cursor,
        &shared_leases,
        20_000,
        3,
        |port| {
            attempted.push(port);
            if issued < 2 {
                issued += 1;
                Ok(TrackedLease {
                    port,
                    dropped: Arc::clone(&dropped),
                })
            } else {
                Err(io::Error::new(ErrorKind::AddrInUse, "taken"))
            }
        },
        |_| Ok(true),
    )
    .expect_err("3-port request with only 2 free ports must fail");
    assert_eq!(
        attempted,
        [20_000, 20_001, 20_002, 20_000, 20_001],
        "slot 3 must probe all 3 ports with wraparound before exhausting"
    );
    assert_eq!(
        format!("{err:#}"),
        "no free non-ephemeral port in 20000..20003"
    );
    {
        let held = shared_leases.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(
            held.iter().map(|l| l.port).collect::<Vec<_>>(),
            [19_999],
            "failed multi-port request must preserve existing leases without adding staged ones"
        );
    }
    let mut got_dropped = dropped
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    got_dropped.sort_unstable();
    assert_eq!(
        got_dropped,
        vec![20_000, 20_001],
        "both staged fake leases must be dropped while sentinel lease stays alive"
    );

    // Partial failure on an unexpected TCP probe error on slot 2 also drops slot 1's lease.
    let err_dropped = Arc::new(Mutex::new(Vec::new()));
    let err_cursor = AtomicU32::new(0);
    let err_leases = Mutex::new(vec![TrackedLease {
        port: 19_998,
        dropped: Arc::clone(&err_dropped),
    }]);
    let mut err_udp_ports = Vec::new();
    let mut err_tcp_ports = Vec::new();
    let tcp_err = common::leased_ports_from_with::<2, TrackedLease, _, _>(
        &err_cursor,
        &err_leases,
        20_010,
        4,
        |port| {
            err_udp_ports.push(port);
            Ok(TrackedLease {
                port,
                dropped: Arc::clone(&err_dropped),
            })
        },
        |port| {
            err_tcp_ports.push(port);
            if port == 20_010 {
                Ok(true)
            } else {
                Err(anyhow::anyhow!("injected probe error on {port}"))
            }
        },
    )
    .expect_err("slot-2 probe error must fail multi-port allocation");
    assert_eq!(err_udp_ports, [20_010, 20_011]);
    assert_eq!(err_tcp_ports, [20_010, 20_011]);
    assert_eq!(
        format!("{tcp_err:#}"),
        "injected probe error on 20011",
        "slot-2 probe error must propagate verbatim"
    );
    {
        let held = err_leases.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(
            held.iter().map(|l| l.port).collect::<Vec<_>>(),
            [19_998],
            "slot-2 probe error must preserve existing leases without adding staged ones"
        );
    }
    let mut got_err_dropped = err_dropped
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    got_err_dropped.sort_unstable();
    assert_eq!(
        got_err_dropped,
        vec![20_010, 20_011],
        "slot-2 lease and slot-1 staged lease must both be dropped while sentinel lease stays alive"
    );

    // Positive control: a succeeding 2-port request keeps both leases alive until ok_leases drops.
    let ok_dropped = Arc::new(Mutex::new(Vec::new()));
    let ok_cursor = AtomicU32::new(0);
    let ok_leases = Mutex::new(Vec::<TrackedLease>::new());
    let mut ok_udp_ports = Vec::new();
    let got = common::leased_ports_from_with::<2, TrackedLease, _, _>(
        &ok_cursor,
        &ok_leases,
        20_020,
        4,
        |port| {
            ok_udp_ports.push(port);
            Ok(TrackedLease {
                port,
                dropped: Arc::clone(&ok_dropped),
            })
        },
        |_| Ok(true),
    )?;
    assert_eq!(got, [20_020, 20_021]);
    assert_eq!(ok_udp_ports, [20_020, 20_021]);
    assert_eq!(
        ok_leases
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len(),
        2
    );
    assert!(
        ok_dropped
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "acquired leases must stay alive while held in shared vector"
    );
    drop(ok_leases);
    let mut got_ok_dropped = ok_dropped
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    got_ok_dropped.sort_unstable();
    assert_eq!(
        got_ok_dropped,
        vec![20_020, 20_021],
        "dropping shared vector must release both tracked leases"
    );
    Ok(())
}
