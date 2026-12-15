//! The CLI must reject duplicate router ports before starting the runtime. The server checks
//! the mesh port separately because it sits outside `RouterConfig`. After validation, a missing
//! storage hook or a `--tls-key-path` file without a key must still fail before any bind.
//! In the held-port cases, metrics bind first, then optional probes, mesh and HTTP.
//! The mesh must wait for all binds before serving so a port conflict cannot cause a brief join.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes
)]

use std::{fs, net::TcpListener};

use gateway_launch::{base_args, free_ports, launch_with, serial, Launch, Until, EXIT_TIMEOUT, IP};
#[cfg(target_os = "linux")]
use tokio::net::TcpSocket;

use crate::gateway_launch;

/// The mesh server on `mesh_port`, bound and advertised on the loopback.
fn mesh_args(mesh_port: u16) -> Vec<String> {
    let ip = IP.to_string();
    [
        "--enable-mesh",
        "--mesh-host",
        &ip,
        "--mesh-port",
        &mesh_port.to_string(),
    ]
    .map(str::to_string)
    .to_vec()
}

fn assert_refused(name: &str, launch: &Launch, named: &[&str]) {
    let log = &launch.log;
    assert!(
        launch.bound.is_none(),
        "{name}: port {:?} answered although the configuration is unusable\n{log}",
        launch.bound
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
    for text in named {
        assert!(
            log.contains(text),
            "{name}: the error does not name {text:?}\n{log}"
        );
    }
}

#[test]
fn equal_listener_ports_refuse_to_start() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let [port, metrics_port, _] = free_ports();
    let p = port.to_string();
    let m = metrics_port.to_string();

    let same_metrics_port = base_args(port, port);
    let mut probe_on_http_port = base_args(port, metrics_port);
    probe_on_http_port.extend(["--health-check-port", &p].map(str::to_string));
    let mut probe_on_metrics_port = base_args(port, metrics_port);
    probe_on_metrics_port.extend(["--health-check-port", &m].map(str::to_string));
    let mut mesh_on_http_port = base_args(port, metrics_port);
    mesh_on_http_port.extend(mesh_args(port));
    let mut admin_on_http_port = base_args(port, metrics_port);
    admin_on_http_port.extend(["--admin-port", &p].map(str::to_string));
    let mut admin_on_metrics_port = base_args(port, metrics_port);
    admin_on_metrics_port.extend(["--admin-port", &m].map(str::to_string));

    let cases: [(&str, Vec<String>, [&str; 2]); 6] = [
        (
            "prometheus-port-eq-port",
            same_metrics_port,
            ["--prometheus-port", "--port"],
        ),
        (
            "health-check-port-eq-port",
            probe_on_http_port,
            ["--health-check-port", "--port"],
        ),
        (
            "health-check-port-eq-prometheus-port",
            probe_on_metrics_port,
            ["--health-check-port", "--prometheus-port"],
        ),
        (
            "mesh-port-eq-port",
            mesh_on_http_port,
            ["--mesh-port", "--port"],
        ),
        (
            "admin-port-eq-port",
            admin_on_http_port,
            ["--admin-port", "--port"],
        ),
        (
            "admin-port-eq-prometheus-port",
            admin_on_metrics_port,
            ["--admin-port", "--prometheus-port"],
        ),
    ];
    for (name, args, flags) in cases {
        let launch = launch_with(
            &args,
            &[port, metrics_port],
            Until::Bound,
            &dir.path().join(format!("{name}.log")),
        );
        assert_refused(name, &launch, &flags);
        assert!(
            launch.log.contains("each listener needs its own port"),
            "{name}: the error does not say what is wrong\n{}",
            launch.log
        );
    }
}

#[test]
fn a_late_configuration_error_binds_nothing() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let empty = dir.path().join("empty.pem");
    fs::write(&empty, "").expect("write the file");
    let empty = empty.to_str().expect("a UTF-8 path").to_string();
    let missing_hook = dir
        .path()
        .join("missing.wasm")
        .to_str()
        .expect("a UTF-8 path")
        .to_string();

    let [port, metrics_port, _] = free_ports();
    let mut tls = base_args(port, metrics_port);
    tls.extend(["--tls-cert-path", &empty, "--tls-key-path", &empty].map(str::to_string));
    let mut hook = base_args(port, metrics_port);
    hook.extend(["--enable-wasm", "--storage-hook-wasm-path", &missing_hook].map(str::to_string));

    let cases: [(&str, Vec<String>, Vec<&str>); 2] = [
        ("tls-material-without-a-key", tls, vec!["TLS"]),
        ("storage-hook-missing", hook, vec![missing_hook.as_str()]),
    ];
    for (name, args, named) in cases {
        let launch = launch_with(
            &args,
            &[metrics_port, port],
            Until::Bound,
            &dir.path().join(format!("{name}.log")),
        );
        assert_refused(name, &launch, &named);
    }
}

#[test]
fn a_held_listener_port_starts_no_mesh_member() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    for hold_http_port in [false, true] {
        let held = TcpListener::bind((IP, 0)).expect("a port to hold");
        let held_port = held.local_addr().expect("the held address").port();
        let [free_port, mesh_port, _] = free_ports();
        let (name, port, metrics_port, watch) = if hold_http_port {
            // A TCP probe could connect to the bound mesh socket before startup drops it.
            // Use the log to distinguish serving from binding.
            ("port-held", held_port, free_port, vec![])
        } else {
            (
                "metrics-port-held",
                free_port,
                held_port,
                vec![mesh_port, free_port],
            )
        };
        let mut args = base_args(port, metrics_port);
        args.extend(mesh_args(mesh_port));

        let launch = launch_with(
            &args,
            &watch,
            Until::Bound,
            &dir.path().join(format!("{name}.log")),
        );
        assert_refused(name, &launch, &["Address already in use"]);
        assert!(
            !launch.log.contains("Mesh server listening on"),
            "{name}: the mesh server started although a listener port was held\n{}",
            launch.log
        );
        drop(held);
    }
}

#[test]
fn a_held_mesh_port_refuses_to_start() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let held = TcpListener::bind((IP, 0)).expect("a port to hold");
    let held_port = held.local_addr().expect("the held address").port();
    let [port, metrics_port, _] = free_ports();
    let mut args = base_args(port, metrics_port);
    args.extend(mesh_args(held_port));
    // Watch HTTP alone. Earlier listeners can already answer when the mesh bind fails.
    let launch = launch_with(
        &args,
        &[port],
        Until::Bound,
        &dir.path().join("mesh-port-held.log"),
    );
    assert_refused(
        "mesh-port-held",
        &launch,
        &["--mesh-port", "Address already in use"],
    );
    drop(held);
}

/// Only on Linux does `free_ports` reserve ports until the `serial` guard drops.
#[cfg(target_os = "linux")]
#[test]
fn a_picked_port_is_kept_from_another_socket() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let held = TcpListener::bind((IP, 0)).expect("a port to hold");
    let held_port = held.local_addr().expect("the held address").port();
    let [port, metrics_port, _] = free_ports();
    // If another process held this source port exclusively, metrics would fail before mesh.
    let other = TcpSocket::new_v4().expect("a TCP socket");
    let taken = other.bind((IP, metrics_port).into());
    let mut args = base_args(port, metrics_port);
    args.extend(mesh_args(held_port));
    let launch = launch_with(
        &args,
        &[port],
        Until::Bound,
        &dir.path().join("picked-port.log"),
    );
    assert_refused(
        "picked-port",
        &launch,
        &["--mesh-port", "Address already in use"],
    );
    assert!(
        taken.is_err(),
        "another socket took the picked port {metrics_port}\n{}",
        launch.log
    );
    drop(held);
}
