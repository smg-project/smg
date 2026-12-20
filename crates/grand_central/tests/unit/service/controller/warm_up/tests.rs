use std::{
    future::pending,
    io::{self, Write as _},
    net::SocketAddr,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::TcpStream,
    sync::oneshot,
    time::timeout,
};
use tonic::transport::Channel;
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};

use super::{parse_map_line, read_ranges, run as run_with, warm_executable, BUDGET};
use crate::{
    service::{
        controller::{
            config::tests::valid, Config, Controller, ElectionConfig, LeasePlace, Scope, State,
            SERVICE_NAME,
        },
        proto::{grand_central_client::GrandCentralClient, LeaderRequest},
    },
    tests::logs::CapturedLogs,
};

const RICH_SPEC: &str = r#"
apiVersion: smg.policy/v1
view:
  headers: [x-session-id]
profiles:
  cache:
    filter: [healthy]
    score:
      - prefix-affinity: { weight: 4 }
      - least-load
    pick: best
  shadowed:
    filter: [healthy]
    pick: round-robin
sessions:
  sticky:
    sticky_header: x-session-id
    inflight_cap: 4
admissions:
  gate:
    rate_limits:
      - shared: true
        requests_per_minute: 100
        mode: enforce
    load_limits:
      single:
        - limit: 100
          metrics: [{ name: sent.requests }]
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 4
          timeout_ms: 5000
bindings:
  - match: { model: "*" }
    profile: cache
    admission: gate
    shadow: shadowed
    sessions: sticky
"#;

async fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
        )
        .await
        .expect("write");
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.expect("read");
    let text = String::from_utf8_lossy(&response).into_owned();
    let status = text
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("status line");
    let body = text.split("\r\n\r\n").nth(1).unwrap_or_default().to_owned();
    (status, body)
}

async fn grpc_health(addr: SocketAddr, service: &str) -> ServingStatus {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("uri")
        .connect()
        .await
        .expect("connect");
    HealthClient::new(channel)
        .check(HealthCheckRequest {
            service: service.to_owned(),
        })
        .await
        .expect("check")
        .into_inner()
        .status()
}

fn normalize_metrics(page: &str) -> Vec<String> {
    let mut lines: Vec<String> = page
        .lines()
        .filter(|line| {
            !line.is_empty() && !line.starts_with("smg_grand_central_start_time_seconds ")
        })
        .map(str::to_owned)
        .collect();
    lines.sort_unstable();
    lines
}

fn short_config() -> Config {
    let mut cfg = valid();
    cfg.shutdown_settle = Duration::ZERO;
    cfg.shutdown_grace = Duration::from_secs(5);
    cfg.decide_shards = 1;
    cfg
}

fn file_lease_config(lease: PathBuf) -> Config {
    let mut cfg = short_config();
    cfg.election = ElectionConfig::default();
    cfg.election.lease = LeasePlace::File(lease);
    cfg.election.settings.duration = Duration::from_millis(600);
    cfg.election.settings.renew_period = Duration::from_millis(50);
    cfg.election.settings.renew_deadline = Duration::from_millis(400);
    cfg.election.advertise = None;
    cfg
}

#[tokio::test]
async fn readiness_waits_for_warm_up_to_finish() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut controller = Controller::bind(file_lease_config(dir.path().join("lease")))
        .await
        .expect("bind");
    controller.identity_as_told("control").expect("control");
    let addresses = controller.addresses();
    let gateway = addresses.of(Scope::Gateway).expect("gateway");
    let control = addresses.of(Scope::Control).expect("control");
    let fence = controller.fence();
    let mut readiness = controller.readiness();

    let (release_warm, warm_gate) = oneshot::channel::<()>();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve_with(
        async {
            let _ = stopped.await;
        },
        pending(),
        async {
            let _ = warm_gate.await;
        },
    );

    let probe = async {
        // Wait until the admin server answers liveness so probes test the live warm-up window.
        let mut live = false;
        for _ in 0..100 {
            if TcpStream::connect(addresses.admin).await.is_ok() {
                let (status, body) = http_get(addresses.admin, "/liveness").await;
                if status == 200 && body == "OK" {
                    live = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(live, "admin listener serves /liveness during warm-up");

        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(readiness.state(), State::Starting);
        let (status, body) = http_get(addresses.admin, "/readiness").await;
        assert_eq!(
            (status, body.as_str()),
            (503, r#"{"status":"not ready","reason":"starting"}"#)
        );
        assert_eq!(grpc_health(gateway, "").await, ServingStatus::NotServing);
        assert_eq!(
            grpc_health(control, SERVICE_NAME).await,
            ServingStatus::NotServing
        );
        assert_eq!(fence.leader_term(Instant::now()), None);
        let mut client = GrandCentralClient::connect(format!("http://{gateway}"))
            .await
            .expect("connect");
        let nobody = client
            .leader(LeaderRequest::default())
            .await
            .expect("Leader")
            .into_inner();
        assert!(!nobody.is_leader);
        assert_eq!(
            (nobody.controller_id.as_str(), nobody.address.as_str()),
            ("", "")
        );

        release_warm.send(()).expect("release warm-up");
        assert_eq!(
            timeout(Duration::from_secs(5), readiness.wait_for(State::Leader))
                .await
                .expect("leader within timeout"),
            Some(State::Leader)
        );
        let (status, body) = http_get(addresses.admin, "/readiness").await;
        assert_eq!(
            (status, body.as_str()),
            (200, r#"{"status":"ready","role":"leader"}"#)
        );
        assert_eq!(grpc_health(gateway, "").await, ServingStatus::Serving);
        let leader = client
            .leader(LeaderRequest::default())
            .await
            .expect("Leader")
            .into_inner();
        assert!(leader.is_leader);

        stop.send(()).expect("stop");
    };

    let (served, ()) = tokio::join!(serve, probe);
    served.expect("clean stop");
}

#[tokio::test]
async fn shutdown_during_warm_up_exits_cleanly_without_taking_lease() {
    let dir = tempfile::tempdir().expect("tempdir");
    let controller = Controller::bind(file_lease_config(dir.path().join("lease")))
        .await
        .expect("bind");
    let fence = controller.fence();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve_with(
        async {
            let _ = stopped.await;
        },
        pending(),
        pending::<()>(),
    );
    let trigger = async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, trigger);
    served.expect("clean stop during warm-up");
    assert_eq!(fence.term(), 0);
}

#[tokio::test]
async fn warm_up_changes_nothing_on_metrics_or_engine_records() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec_path = dir.path().join("spec.yaml");
    std::fs::write(&spec_path, RICH_SPEC).expect("write spec");

    let run_one = |do_warm: bool| {
        let spec_path = spec_path.clone();
        async move {
            let mut controller = Controller::bind(short_config()).await.expect("bind");
            controller.spec_file(&spec_path).await.expect("spec file");
            let admin = controller.addresses().admin;
            let store = controller.store();
            let mut readiness = controller.readiness();
            let warmed = Arc::new(AtomicU64::new(0));
            let warmed_w = Arc::clone(&warmed);
            let logs = if do_warm {
                Some(CapturedLogs::start())
            } else {
                None
            };
            let warm_log_text = Arc::new(parking_lot::Mutex::new(String::new()));
            let warm_log_w = Arc::clone(&warm_log_text);

            let (stop, stopped) = oneshot::channel::<()>();
            let serve = controller.serve_with(
                async {
                    let _ = stopped.await;
                },
                pending(),
                async move {
                    if do_warm {
                        if let Some(bytes) =
                            run_with("test-controller".to_owned(), BUDGET, warm_executable).await
                        {
                            warmed_w.store(bytes, Ordering::Relaxed);
                        }
                        if let Some(logs) = logs {
                            *warm_log_w.lock() = logs.text();
                        }
                    }
                },
            );
            let probe = async {
                assert_eq!(
                    timeout(Duration::from_secs(5), readiness.wait_for(State::Leader))
                        .await
                        .expect("leader"),
                    Some(State::Leader)
                );
                let (status, page) = http_get(admin, "/metrics").await;
                assert_eq!(status, 200);
                let stats = store.stats();
                let epoch = store.epoch();
                stop.send(()).expect("stop");
                (
                    page,
                    stats,
                    epoch,
                    warmed.load(Ordering::Relaxed),
                    warm_log_text.lock().clone(),
                )
            };
            let (served, out) = tokio::join!(serve, probe);
            served.expect("clean stop");
            out
        }
    };

    let (page_warm, stats_warm, epoch_warm, bytes_warm, warm_logs) = run_one(true).await;
    let (page_cold, stats_cold, epoch_cold, _, _) = run_one(false).await;

    #[cfg(unix)]
    assert!(bytes_warm > 0, "warm-up read mapped executable bytes");
    assert!(
        warm_logs.is_empty(),
        "successful warm-up logs nothing at info or above: {warm_logs}"
    );
    assert_eq!(normalize_metrics(&page_warm), normalize_metrics(&page_cold));
    assert_eq!(stats_warm.lifecycle_faults, stats_cold.lifecycle_faults);
    assert_eq!(stats_warm.engine_faults, stats_cold.engine_faults);
    assert_eq!(epoch_warm, epoch_cold);
    assert_eq!(epoch_warm, 0);
}

#[tokio::test]
async fn warm_up_failure_and_timeout_still_reach_ready_with_one_warning() {
    let logs = CapturedLogs::start();
    let failed = run_with("ctl-err".to_owned(), BUDGET, |_| {
        Err(io::Error::other("disk"))
    })
    .await;
    assert_eq!(failed, None);
    let err_lines: Vec<_> = logs
        .text()
        .lines()
        .filter(|l| l.contains("WARN") && l.contains("warm-up failed"))
        .map(str::to_owned)
        .collect();
    assert_eq!(err_lines.len(), 1, "one warning on failure: {err_lines:?}");

    let stopped = Arc::new(AtomicBool::new(false));
    let stopped_bg = Arc::clone(&stopped);
    let logs = CapturedLogs::start();
    let started = Instant::now();
    let timed = run_with(
        "ctl-to".to_owned(),
        Duration::from_millis(30),
        move |stop| {
            for _ in 0..50 {
                if stop.load(Ordering::Relaxed) {
                    stopped_bg.store(true, Ordering::Relaxed);
                    return Ok(0);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(0)
        },
    )
    .await;
    assert_eq!(timed, None);
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "bounded by budget"
    );
    let to_lines: Vec<_> = logs
        .text()
        .lines()
        .filter(|l| l.contains("WARN") && l.contains("warm-up timed out"))
        .map(str::to_owned)
        .collect();
    assert_eq!(to_lines.len(), 1, "one warning on timeout: {to_lines:?}");
    for _ in 0..50 {
        if stopped.load(Ordering::Relaxed) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        stopped.load(Ordering::Relaxed),
        "cancel flag reaches blocking task"
    );

    let controller = Controller::bind(short_config()).await.expect("bind");
    let mut readiness = controller.readiness();
    let (stop, stopped_rx) = oneshot::channel::<()>();
    let serve = controller.serve_with(
        async {
            let _ = stopped_rx.await;
        },
        pending(),
        run_with("ctl-serve-err".to_owned(), BUDGET, |_| {
            Err(io::Error::other("io"))
        }),
    );
    let check = async {
        assert_eq!(
            timeout(Duration::from_secs(5), readiness.wait_for(State::Leader))
                .await
                .expect("ready after failed warm-up"),
            Some(State::Leader)
        );
        stop.send(()).expect("stop");
    };
    let (served, ()) = tokio::join!(serve, check);
    served.expect("clean stop");

    // Verify zero warnings on success as well.
    let logs = CapturedLogs::start();
    assert_eq!(
        run_with("ctl-ok".to_owned(), BUDGET, |_| Ok(42)).await,
        Some(42)
    );
    assert!(
        logs.text().is_empty(),
        "no logs on success: {}",
        logs.text()
    );
}

#[test]
fn parse_map_line_selects_readable_executable_segments_only() {
    let fixture = "\
55000000-55010000 r--p 00000000 103:02 4242 /usr/bin/smg-grand-central
55010000-55050000 r-xp 00010000 103:02 4242 /usr/bin/smg-grand-central (deleted)
55050000-55060000 ---p 00050000 103:02 4242 /usr/bin/smg-grand-central
55060000-55062000 rw-p 00060000 103:02 4242 /usr/bin/smg-grand-central
55070000-55080000 r-xp 00000000 103:02 9999 /lib/libc.so.6
55080000-55090000 r-xp 00000000 fd:01 4242 /other/dev
55090000-550a0000 rw-p 00000000 00:00 0 [heap]
malformed line
";
    let parsed: Vec<_> = fixture
        .lines()
        .filter_map(|line| parse_map_line(line, "103:02", "4242"))
        .collect();
    assert_eq!(
        parsed,
        vec![(0x0, 0x10000), (0x10000, 0x40000), (0x60000, 0x2000)]
    );
}

#[test]
fn read_ranges_handles_eof_and_stop() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    tmp.write_all(&vec![7u8; 4096]).expect("write");
    let mut file = tmp.reopen().expect("reopen");
    let stop = AtomicBool::new(false);

    // Range extends past EOF like an rw-p segment's .bss tail.
    assert_eq!(
        read_ranges(&mut file, [(0, 8192)], &stop).expect("read"),
        4096
    );
    stop.store(true, Ordering::Relaxed);
    assert_eq!(read_ranges(&mut file, [(0, 4096)], &stop).expect("read"), 0);
}
