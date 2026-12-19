//! Run the gateway as a process because `main` builds the runtime before `startup`.
//! Reject zero and counts above the host-independent ceiling before creating threads or binding.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::allow_attributes)]

#[path = "common/gateway_launch.rs"]
mod gateway_launch;

use std::{
    net::SocketAddr,
    path::Path,
    time::{Duration, Instant},
};

use gateway_launch::{base_args, free_ports, launch, serial, Gateway, Until, EXIT_TIMEOUT, IP};

/// Hold `serial` through launch because this helper picks the ports before the health check.
fn serving(args: &[&str], log: &Path) -> Gateway {
    let [port, metrics_port] = free_ports();
    let mut all = base_args(port, metrics_port);
    all.extend(args.iter().map(|arg| (*arg).to_string()));
    Gateway::start(&all, SocketAddr::from((IP, port)), log)
}

/// Keep the gateway running past the first health response. Its writer batches log lines and
/// may lag on a busy host. Wait up to `EXIT_TIMEOUT` for a complete matching JSON line.
fn logged(gateway: &Gateway, named: impl Fn(&str) -> bool) -> Option<serde_json::Value> {
    let deadline = Instant::now() + EXIT_TIMEOUT;
    loop {
        let line = gateway
            .log()
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|line| line["message"].as_str().is_some_and(&named));
        if line.is_some() || Instant::now() >= deadline {
            return line;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn a_zero_runtime_worker_thread_count_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let launch = launch(
        &["--runtime-worker-threads", "0"],
        Until::Bound,
        &dir.path().join("zero.log"),
    );
    let log = &launch.log;
    assert!(
        launch.bound.is_none(),
        "the gateway bound port {:?} with a zero worker-thread count\n{log}",
        launch.bound
    );
    let status = launch.status.unwrap_or_else(|| {
        panic!("the gateway neither exited nor listened within {EXIT_TIMEOUT:?}\n{log}")
    });
    assert!(!status.success(), "the gateway exited successfully\n{log}");
    assert!(
        !log.contains("panicked"),
        "a panic is not a configuration error\n{log}"
    );
    assert!(
        log.contains("runtime_worker_threads"),
        "the error does not name the field\n{log}"
    );
}

#[test]
fn a_runtime_worker_thread_count_above_the_ceiling_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let started = Instant::now();
    let launch = launch(
        &["--runtime-worker-threads", "100000"],
        Until::Bound,
        &dir.path().join("huge.log"),
    );
    let elapsed = started.elapsed();
    let log = &launch.log;
    assert!(
        launch.bound.is_none(),
        "the gateway bound port {:?} with 100,000 worker threads\n{log}",
        launch.bound
    );
    let status = launch.status.unwrap_or_else(|| {
        panic!("the gateway neither exited nor listened within {EXIT_TIMEOUT:?}\n{log}")
    });
    assert!(!status.success(), "the gateway exited successfully\n{log}");
    assert!(
        !log.contains("panicked"),
        "a panic is not a configuration error\n{log}"
    );
    assert!(
        log.contains("runtime_worker_threads") && log.contains("Must be at most"),
        "the error does not name the field and the bound\n{log}"
    );
    // Allow for a busy host when timing validation.
    assert!(
        elapsed < Duration::from_secs(20),
        "the refusal took {elapsed:?}\n{log}"
    );
}

/// Within the ceiling, the available CPU count is advisory so operators can oversubscribe.
/// The child inherits this process's affinity mask and cgroup.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "a host the case cannot run on is told so, instead of a silent pass"
)]
fn a_runtime_worker_thread_count_above_four_per_cpu_serves_with_a_warning() {
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    let advised = cpus * 4;
    let threads = advised + 1;
    if threads > smg::config::RUNTIME_WORKER_THREADS_CEILING {
        eprintln!(
            "skipped: {cpus} CPUs advise {advised} worker threads, and one more is above the \
             ceiling of {}",
            smg::config::RUNTIME_WORKER_THREADS_CEILING
        );
        return;
    }
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let gateway = serving(
        &[
            "--runtime-worker-threads",
            &threads.to_string(),
            "--log-json",
        ],
        &dir.path().join("over.log"),
    );
    let expected = format!("runtime_worker_threads {threads} is above {advised}");
    let warned = logged(&gateway, |message| message.starts_with(&expected))
        .unwrap_or_else(|| panic!("the warning did not reach the log\n{}", gateway.log()));
    assert_eq!(warned["level"], "WARN", "{warned}");
    assert!(
        warned["message"]
            .as_str()
            .is_some_and(|message| message.contains(&format!("{cpus} CPUs available"))),
        "{warned}"
    );
}

/// Log the pinned size after the subscriber starts so the smallest valid count is observable.
#[test]
fn a_runtime_worker_thread_count_of_one_serves() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let gateway = serving(
        &["--runtime-worker-threads", "1", "--log-json"],
        &dir.path().join("one.log"),
    );
    // Match the JSON field exactly. A default count such as 16 also starts with 1.
    let sized = logged(&gateway, |message| message == "Tokio runtime sized").unwrap_or_else(|| {
        panic!(
            "the runtime's size did not reach the log\n{}",
            gateway.log()
        )
    });
    assert_eq!(sized["worker_threads"], 1, "{sized}");
    assert_eq!(sized["pinned"], true, "{sized}");
}

/// The line gives rayon's own thread count. A pool that rayon's first use built, and not the
/// start, holds one thread for each CPU and writes no such line.
#[test]
fn a_gateway_builds_rayons_pool_at_its_start_with_a_thread_for_each_runtime_worker() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let gateway = serving(
        &["--runtime-worker-threads", "3", "--log-json"],
        &dir.path().join("pool.log"),
    );
    let sized = logged(&gateway, |message| message == "Rayon pool sized")
        .unwrap_or_else(|| panic!("the pool's size did not reach the log\n{}", gateway.log()));
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    assert_eq!(sized["threads"], cpus.min(3), "{sized}");
}
