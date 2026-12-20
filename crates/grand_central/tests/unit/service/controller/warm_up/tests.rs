use std::{
    fs,
    future::{pending, ready},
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
    task::JoinSet,
    time::timeout,
};
use tonic::transport::Channel;
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};

use super::{elf_load_ranges, read_ranges, run as run_with, warm_executable, BUDGET};
use crate::{
    service::{
        controller::{
            config::tests::valid, drain_early, Config, Controller, ElectionConfig, Error,
            LeasePlace, Scope, State, SERVICE_NAME,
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
    timeout(Duration::from_secs(5), async {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(
                format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
                    .as_bytes(),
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
    })
    .await
    .expect("http_get within timeout")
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

fn build_elf64(le: bool, phdrs: &[(u32, u64, u64)], tail_bytes: usize) -> Vec<u8> {
    let put16 = |buf: &mut [u8], v: u16| {
        buf.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
    };
    let put32 = |buf: &mut [u8], v: u32| {
        buf.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
    };
    let put64 = |buf: &mut [u8], v: u64| {
        buf.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
    };

    let phoff = 64usize;
    let phentsize = 56usize;
    let table_end = phoff + phdrs.len() * phentsize;
    let max_end = phdrs
        .iter()
        .map(|&(_, off, sz)| usize::try_from(off + sz).unwrap_or(0))
        .max()
        .unwrap_or(0)
        .max(table_end);
    let mut bytes = vec![0u8; max_end + tail_bytes];
    bytes[0..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2;
    bytes[5] = if le { 1 } else { 2 };
    put64(&mut bytes[32..40], phoff as u64);
    put16(&mut bytes[54..56], phentsize as u16);
    put16(&mut bytes[56..58], phdrs.len() as u16);
    for (idx, &(p_type, p_offset, p_filesz)) in phdrs.iter().enumerate() {
        let base = phoff + idx * phentsize;
        put32(&mut bytes[base..base + 4], p_type);
        put64(&mut bytes[base + 8..base + 16], p_offset);
        put64(&mut bytes[base + 32..base + 40], p_filesz);
    }
    bytes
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

    let (served, ()) = Box::pin(timeout(Duration::from_secs(60), async {
        tokio::join!(serve, probe)
    }))
    .await
    .expect("readiness_waits_for_warm_up_to_finish within timeout");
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
    let (served, ()) = Box::pin(timeout(Duration::from_secs(60), async {
        tokio::join!(serve, trigger)
    }))
    .await
    .expect("shutdown_during_warm_up within timeout");
    served.expect("clean stop during warm-up");
    assert_eq!(fence.term(), 0);
}

#[tokio::test]
async fn shutdown_ready_with_warm_up_never_takes_lease() {
    let dir = tempfile::tempdir().expect("tempdir");
    for round in 0..32 {
        let controller = Controller::bind(file_lease_config(dir.path().join(format!("l-{round}"))))
            .await
            .expect("bind");
        let fence = controller.fence();
        let served = Box::pin(timeout(
            Duration::from_secs(10),
            controller.serve_with(ready(()), pending(), ready(())),
        ))
        .await
        .expect("serve finishes");
        served.expect("clean stop");
        assert_eq!(
            fence.term(),
            0,
            "round {round}: lease taken despite shutdown"
        );
    }
}

#[tokio::test]
async fn shutdown_ready_with_failed_task_preserves_error() {
    let dir = tempfile::tempdir().expect("tempdir");
    for round in 0..32 {
        let controller = Controller::bind(file_lease_config(dir.path().join(format!("f-{round}"))))
            .await
            .expect("bind");
        let shared = Arc::clone(&controller.shared);
        shared.deciders.tell_unwound();
        let shutdown = async {
            // Yield once so the spawned decider-unwind watcher completes on the same poll.
            tokio::task::yield_now().await;
        };
        let served = Box::pin(timeout(
            Duration::from_secs(10),
            controller.serve_with(shutdown, pending(), pending::<()>()),
        ))
        .await
        .expect("serve finishes");
        assert!(
            matches!(served, Err(Error::DecisionThreadEnded)),
            "round {round}: expected Err(DecisionThreadEnded), got {served:?}"
        );

        let controller = Controller::bind(file_lease_config(dir.path().join(format!("e-{round}"))))
            .await
            .expect("bind");
        let served = Box::pin(timeout(
            Duration::from_secs(10),
            controller.serve_with(ready(()), ready(Error::Stopped), pending::<()>()),
        ))
        .await
        .expect("serve finishes");
        assert!(
            matches!(served, Err(Error::Stopped)),
            "round {round}: expected Err(Stopped), got {served:?}"
        );
    }
}

#[tokio::test]
async fn drain_early_preserves_completed_task_failures() {
    let mut tasks: JoinSet<Result<(), Error>> = JoinSet::new();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    tasks.spawn(async move {
        let _ = done_tx.send(());
        Err(Error::DecisionThreadEnded)
    });
    tasks.spawn(async { pending().await });
    done_rx.await.expect("failing task started");
    tokio::task::yield_now().await;
    let out = drain_early(&mut tasks, Ok(())).await;
    assert!(matches!(out, Err(Error::DecisionThreadEnded)), "{out:?}");

    let mut tasks: JoinSet<Result<(), Error>> = JoinSet::new();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    tasks.spawn(async move {
        let _ = done_tx.send(());
        panic!("boom");
    });
    tasks.spawn(async { pending().await });
    done_rx.await.expect("panicking task started");
    tokio::task::yield_now().await;
    let out = drain_early(&mut tasks, Ok(())).await;
    assert!(matches!(out, Err(Error::Task(_))), "{out:?}");

    let mut tasks: JoinSet<Result<(), Error>> = JoinSet::new();
    tasks.spawn(async { pending().await });
    assert!(drain_early(&mut tasks, Ok(())).await.is_ok());

    let mut tasks: JoinSet<Result<(), Error>> = JoinSet::new();
    tasks.spawn(async { Err(Error::DecisionThreadEnded) });
    tokio::task::yield_now().await;
    let out = drain_early(&mut tasks, Err(Error::Stopped)).await;
    assert!(matches!(out, Err(Error::Stopped)), "{out:?}");
}

#[tokio::test]
async fn warm_up_changes_nothing_on_metrics_or_engine_records() {
    let dir = tempfile::tempdir().expect("tempdir");
    let spec_path = dir.path().join("spec.yaml");
    fs::write(&spec_path, RICH_SPEC).expect("write spec");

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
                        if let Some(bytes) = run_with(
                            "test-controller".to_owned(),
                            Duration::from_secs(60),
                            warm_executable,
                        )
                        .await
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
            let (served, out) = Box::pin(timeout(Duration::from_secs(60), async {
                tokio::join!(serve, probe)
            }))
            .await
            .expect("side-effects check within timeout");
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
        .filter(|l| {
            l.contains("WARN")
                && l.contains("warm-up failed; starting without it")
                && !l.contains("reporting ready")
        })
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
        .filter(|l| {
            l.contains("WARN")
                && l.contains("warm-up timed out; starting without it")
                && !l.contains("reporting ready")
        })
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
    let (served, ()) = Box::pin(timeout(Duration::from_secs(60), async {
        tokio::join!(serve, check)
    }))
    .await
    .expect("serve after failed warm-up within timeout");
    served.expect("clean stop");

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
fn elf_load_ranges_reads_pt_load_segments_and_falls_back_on_non_elf() {
    for le in [true, false] {
        // Two PT_LOAD segments, a PT_NOTE (skipped), a zero-sized PT_LOAD (skipped), plus trailing debug bytes.
        let phdrs = [(1, 0, 512), (4, 512, 64), (1, 1024, 2048), (1, 3072, 0)];
        let data = build_elf64(le, &phdrs, 4096);
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&data).expect("write");
        let mut file = tmp.reopen().expect("reopen");
        let len = file.metadata().expect("meta").len();
        assert_eq!(
            elf_load_ranges(&mut file, len).expect("parse"),
            Some(vec![(0, 512), (1024, 2048)])
        );
    }

    // PT_LOAD segments with p_offset beyond EOF (both non-zero and zero p_filesz) are skipped without underflow.
    {
        let phdrs: [(u32, u64, u64); 3] = [(1, 0, 512), (1, 100_000, 64), (1, 200_000, 0)];
        let mut data = build_elf64(true, &[(1, 0, 512)], 0);
        // Overwrite the program header table in place with the 3 phdrs inside a 512-byte file.
        data.resize(512, 0);
        data[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes());
        for (idx, &(p_type, p_offset, p_filesz)) in phdrs.iter().enumerate() {
            let base = 64 + idx * 56;
            data[base..base + 4].copy_from_slice(&p_type.to_le_bytes());
            data[base + 8..base + 16].copy_from_slice(&p_offset.to_le_bytes());
            data[base + 32..base + 40].copy_from_slice(&p_filesz.to_le_bytes());
        }
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(&data).expect("write");
        let mut file = tmp.reopen().expect("reopen");
        let len = file.metadata().expect("meta").len();
        assert_eq!(len, 512);
        assert_eq!(
            elf_load_ranges(&mut file, len).expect("parse out-of-file phdr"),
            Some(vec![(0, 512)])
        );
    }

    // Non-ELF (Mach-O magic) and short files return None so warm_executable falls back to whole-file reads.
    for sample in [&[0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0][..], &[0u8; 128][..]] {
        let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
        tmp.write_all(sample).expect("write");
        let mut file = tmp.reopen().expect("reopen");
        let len = file.metadata().expect("meta").len();
        assert_eq!(elf_load_ranges(&mut file, len).expect("parse"), None);
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        let mut exe = fs::File::open("/proc/self/exe").expect("open exe");
        let file_len = exe.metadata().expect("meta").len();
        let ranges = elf_load_ranges(&mut exe, file_len)
            .expect("parse self")
            .expect("ELF64 PT_LOAD ranges");
        let load_bytes: u64 = ranges.iter().map(|&(_, sz)| sz).sum();
        assert!(load_bytes > 0 && load_bytes < file_len);
        assert_eq!(
            warm_executable(&AtomicBool::new(false)).expect("warm self"),
            load_bytes
        );
    }

    #[cfg(all(target_os = "linux", not(target_pointer_width = "64")))]
    {
        let mut exe = fs::File::open("/proc/self/exe").expect("open exe");
        let file_len = exe.metadata().expect("meta").len();
        assert_eq!(
            elf_load_ranges(&mut exe, file_len).expect("parse self"),
            None
        );
        assert_eq!(
            warm_executable(&AtomicBool::new(false)).expect("warm self"),
            file_len
        );
    }
}

#[test]
fn read_ranges_handles_eof_and_stop() {
    let mut tmp = tempfile::NamedTempFile::new().expect("temp file");
    tmp.write_all(&vec![7u8; 4096]).expect("write");
    let mut file = tmp.reopen().expect("reopen");
    let stop = AtomicBool::new(false);

    // Range extends past EOF like a segment whose declared size exceeds file length.
    assert_eq!(
        read_ranges(&mut file, [(0, 8192)], &stop).expect("read"),
        4096
    );
    stop.store(true, Ordering::Relaxed);
    assert_eq!(read_ranges(&mut file, [(0, 4096)], &stop).expect("read"), 0);
}
