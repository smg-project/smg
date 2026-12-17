//! Run the binary because `--log-dir` validation must precede the runtime, log appender
//! and listener. For a missing path, the nearest existing ancestor must be a writable directory.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::allow_attributes)]

use std::{
    fs::{self, File},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    path::Path,
    process::{Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

use crate::gateway_launch::{free_ports, serial};

const IP: Ipv4Addr = Ipv4Addr::LOCALHOST;
const EXIT_TIMEOUT: Duration = Duration::from_secs(60);

struct Launch {
    /// `None` if the harness tried to kill the child after it served or timed out.
    status: Option<ExitStatus>,
    listened: bool,
    log: String,
}

fn launch(args: &[&str], log_path: &Path) -> Launch {
    // Hold `serial` across the bind so another test in this binary cannot take a picked port.
    let _serial = serial();
    let [port, metrics_port] = free_ports();
    let ip = IP.to_string();
    let log = File::create(log_path).expect("log file");
    let mut child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(["--enable-igw", "--host", &ip, "--port", &port.to_string()])
        .args(["--prometheus-host", &ip])
        .args(["--prometheus-port", &metrics_port.to_string()])
        // `RUST_LOG` overrides `--log-level` and could hide the info line that proves the bind.
        .args(["--log-level", "info"])
        .env_remove("RUST_LOG")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().expect("log handle")))
        .stderr(Stdio::from(log))
        .spawn()
        .expect("spawn the gateway");
    let deadline = Instant::now() + EXIT_TIMEOUT;
    let address = SocketAddr::from((IP, port));
    // Outside Linux, `free_ports` releases ports before bind. Another process may answer,
    // so a connection counts only with the gateway's own bind message.
    let bound = format!("Starting server on {address}");
    let mut listened = false;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the gateway") {
            break Some(status);
        }
        listened = TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_ok()
            && fs::read_to_string(log_path)
                .unwrap_or_default()
                .contains(&bound);
        if listened || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    Launch {
        status,
        listened,
        log: fs::read_to_string(log_path).unwrap_or_default(),
    }
}

#[test]
fn an_unusable_log_dir_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let file = dir.path().join("a-file");
    fs::write(&file, "not a directory").expect("write the file");
    let under_a_file = file.join("logs");
    for (name, path) in [("file", &file), ("under-a-file", &under_a_file)] {
        let path = path.to_str().expect("a UTF-8 path");
        let launch = launch(
            &["--log-dir", path],
            &dir.path().join(format!("{name}.log")),
        );
        let log = &launch.log;
        assert!(
            !launch.listened,
            "{name}: the gateway served with a log directory it cannot use\n{log}"
        );
        let status = launch.status.unwrap_or_else(|| {
            panic!("{name}: the gateway neither exited nor listened within {EXIT_TIMEOUT:?}\n{log}")
        });
        assert!(
            !status.success(),
            "{name}: the gateway exited successfully\n{log}"
        );
        assert!(
            !log.contains("panicked"),
            "{name}: a panic is not a configuration error\n{log}"
        );
        assert!(
            log.contains("log_dir") && log.contains(path),
            "{name}: the error names neither the field nor the path\n{log}"
        );
    }
    assert!(!under_a_file.exists(), "nothing was created under the file");
}

#[test]
fn a_missing_log_dir_is_created_and_the_gateway_serves() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let logs = dir.path().join("created").join("logs");
    let launch = launch(
        &["--log-dir", logs.to_str().expect("a UTF-8 path")],
        &dir.path().join("created.log"),
    );
    let log = &launch.log;
    assert!(
        launch.listened,
        "the gateway did not serve with a log directory it can create (status {:?})\n{log}",
        launch.status
    );
    let log_files: Vec<_> = fs::read_dir(&logs)
        .expect("the created log directory")
        .map(|entry| entry.expect("a directory entry").file_name())
        .filter(|name| name.to_string_lossy().starts_with("smg."))
        .collect();
    assert!(
        !log_files.is_empty(),
        "no log file in the created directory\n{log}"
    );
}
