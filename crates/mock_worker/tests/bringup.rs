#![cfg(unix)]

use std::{
    fs, future,
    io::Read,
    net::TcpListener,
    process::{Child, Command, ExitStatus, Stdio},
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
    assert_eq!(attempts, 2);
    assert_ne!(bound, taken);
    drop(mock);
    assert!(
        TcpListener::bind(("127.0.0.1", bound)).is_ok(),
        "dropping MockChild must kill child and free port {bound}"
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
                    assert!(
                        TcpListener::bind(("127.0.0.1", first_http)).is_ok(),
                        "partial-bind child must be killed before retry"
                    );
                    common::free_ports()
                }
            },
            |&[h, a]| {
                let mut args = http_only_args(h);
                args.extend(["--admin-port".into(), a.to_string()]);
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
    assert_eq!(attempts, 2);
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
        &binary(),
        common::MAX_BIND_ATTEMPTS,
        Duration::from_secs(1),
        || {
            attempts += 1;
            common::free_ports::<1>()
        },
        |&[p]| http_only_args(p),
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
        printf 'http worker bind 127.0.0.1:%s failed: Address already in use\\n' \"$3\"; \
        : > \"$2\"; exec sleep 60";
    let clean_script = "printf 'started 1 mock workers\\n'; exec sleep 60";

    // Blocking helper: bind failure arrives while ready() is running on attempt 1.
    let dir = tempfile::tempdir().context("tempdir")?;
    let (entered, logged) = (dir.path().join("s-entered"), dir.path().join("s-logged"));
    let [first_sync, second_sync] = common::free_ports()?;
    let mut sync_attempts = 0usize;
    let signaled = AtomicBool::new(false);
    let (_sync_mock, [sync_bound]) = common::start_mock_on_ports(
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
                    logged.display().to_string(),
                    p.to_string(),
                ]
            } else {
                vec!["-c".into(), clean_script.into()]
            }
        },
        |&[p]| {
            if p == first_sync && !signaled.swap(true, Ordering::SeqCst) {
                let _ = fs::write(&entered, b"go");
                let wait_end = Instant::now() + Duration::from_secs(4);
                while !logged.exists() {
                    assert!(
                        Instant::now() < wait_end,
                        "sync child never wrote mid-probe bind failure"
                    );
                    thread::sleep(Duration::from_millis(2));
                }
                thread::sleep(Duration::from_millis(20));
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
    let (a_entered, a_logged) = (dir.path().join("a-entered"), dir.path().join("a-logged"));
    let [first_async, second_async] = common::free_ports()?;
    let mut async_attempts = 0usize;
    let a_signaled = Arc::new(AtomicBool::new(false));
    let (_async_mock, [async_bound], ()) = tokio::time::timeout(
        Duration::from_secs(15),
        common::start_mock_on_ports_async(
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
                let a_signaled = Arc::clone(&a_signaled);
                async move {
                    if p == first_async && !a_signaled.swap(true, Ordering::SeqCst) {
                        let _ = fs::write(&a_entered, b"go");
                        let wait_end = Instant::now() + Duration::from_millis(70);
                        while !a_logged.exists() {
                            if Instant::now() >= wait_end {
                                return None;
                            }
                            tokio::time::sleep(Duration::from_millis(2)).await;
                        }
                        tokio::time::sleep(Duration::from_millis(20)).await;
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
