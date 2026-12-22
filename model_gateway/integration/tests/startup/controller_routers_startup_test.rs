use std::{
    net::{SocketAddr, TcpListener},
    process::Command,
};

use anyhow::{anyhow, Result};
use smg_grand_central::document::PolicySpec;

use crate::gateway_launch::{
    base_args, free_ports, log_with_line, serial, Gateway, EXIT_TIMEOUT, IP,
};

#[test]
fn a_controller_address_and_explicit_igw_print_the_same_policy() -> Result<()> {
    let print = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(flags)
            .arg("--print-policy-spec")
            .output()
    };
    let under = [
        "--grand-central",
        "on",
        "--grand-central-address",
        "ctl:30100",
    ];
    let explicit = print(&["--enable-igw"])?;
    assert!(explicit.status.success(), "{explicit:?}");
    let expected: PolicySpec = serde_yaml::from_slice(&explicit.stdout)?;
    assert_eq!(expected.bindings.len(), 2);
    let automatic = print(&under)?;
    assert!(automatic.status.success(), "{automatic:?}");
    assert_eq!(
        serde_yaml::from_slice::<PolicySpec>(&automatic.stdout)?,
        expected
    );

    for backend in ["openai", "anthropic", "gemini"] {
        let flags = [&under[..], &["--backend", backend]].concat();
        let refused = print(&flags)?;
        assert_eq!(refused.status.code(), Some(1), "{backend}: {refused:?}");
        assert!(refused.stdout.is_empty(), "{backend}: {refused:?}");
        let error = String::from_utf8_lossy(&refused.stderr);
        assert!(error.contains(&format!("mode = {backend}")), "{error}");
    }
    Ok(())
}

#[test]
fn launch_mounts_every_router_family_before_the_controllers_first_worker_list() -> Result<()> {
    let _serial = serial();
    let dir = tempfile::tempdir()?;
    let [port, metrics_port, controller_port] = free_ports();
    let mut args = base_args(port, metrics_port);
    args.retain(|arg| arg != "--enable-igw");
    args.insert(0, "launch".to_owned());
    args.extend(["--grand-central", "on", "--grand-central-address"].map(str::to_owned));
    args.push(format!("{IP}:{controller_port}"));

    let addr = SocketAddr::from((IP, port));
    let log_path = dir.path().join("gateway.log");
    let _gateway = Gateway::start(&args, addr, &log_path);
    let bound = format!("Starting server on {addr}");
    let log = log_with_line(&log_path, &bound, EXIT_TIMEOUT)
        .map_err(|log| anyhow!("missing server bind in the startup log\n{log}"))?;
    let reason = "IGW mode automatically enabled because the gateway follows its controller's worker list (--grand-central-address)";
    assert_eq!(log.matches(reason).count(), 1, "{log}");
    for family in [
        "HTTP Regular",
        "gRPC Regular",
        "HTTP PD",
        "gRPC PD",
        "gRPC EPD",
    ] {
        assert!(
            log.contains(&format!("Created {family} router")),
            "missing {family} router at startup\n{log}"
        );
    }
    Ok(())
}

#[test]
fn launch_refuses_grand_central_address_beside_zmq_settings() -> Result<()> {
    let under = [
        "launch",
        "--grand-central",
        "on",
        "--grand-central-address",
        "ctl:30100",
    ];
    for (flags, expected) in [
        (
            &["--worker-urls", "ipc:///tmp/smg-zmq/engine.ipc"][..],
            "ipc:// or tcp:// worker URL",
        ),
        (
            &["--worker-urls", "tcp://127.0.0.1:5555"][..],
            "ipc:// or tcp:// worker URL",
        ),
        (
            &[
                "--pd-disaggregation",
                "--prefill",
                "ipc:///tmp/smg-zmq/prefill.ipc",
                "--decode",
                "http://decode:8000",
            ][..],
            "ipc:// or tcp:// worker URL",
        ),
        (&["--zmq-engine-count", "2"][..], "--zmq-engine-count"),
        (
            &["--decode-zmq-engine-count", "2"][..],
            "--decode-zmq-engine-count",
        ),
        (
            &["--zmq-startup-timeout-secs", "600"][..],
            "--zmq-startup-timeout-secs",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(under)
            .args(flags)
            .output()?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{flags:?}: {stderr}");
        assert!(
            stderr.contains("grand_central_address")
                && stderr.contains("ZMQ")
                && stderr.contains(expected),
            "{flags:?}: {stderr}"
        );
    }

    let held_port = TcpListener::bind("127.0.0.1:0")?;
    let held_metrics = TcpListener::bind("127.0.0.1:0")?;
    let port = held_port.local_addr()?.port().to_string();
    let metrics = held_metrics.local_addr()?.port().to_string();
    let output = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args([
            "launch",
            "--grand-central",
            "on",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine.ipc",
            "--zmq-startup-timeout-secs",
            "600",
            "--host",
            "127.0.0.1",
            "--port",
            &port,
            "--prometheus-host",
            "127.0.0.1",
            "--prometheus-port",
            &metrics,
        ])
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(!stderr.contains("grand_central_address"), "{stderr}");
    assert!(!stderr.contains("ZMQ"), "{stderr}");
    assert!(stderr.contains(&format!("127.0.0.1:{metrics}")), "{stderr}");
    Ok(())
}
