//! A controller can supply workers of any family after the gateway starts.

use std::net::SocketAddr;

use anyhow::{anyhow, Result};

use crate::gateway_launch::{
    base_args, free_ports, log_with_line, serial, Gateway, EXIT_TIMEOUT, IP,
};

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
