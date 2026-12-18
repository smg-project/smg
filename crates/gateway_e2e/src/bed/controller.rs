//! The controller of a bed: its leading replica, which reads the bed's
//! workers from a manifest file and decides for every gateway under it.

use std::{path::Path, time::Instant};

use anyhow::{Context, Result};
use serde_json::json;
use tokio::process::Command;

use super::{gateway::LOAD_READ_MS, topology::ControllerPlace, Bed, HOST};
use crate::{cell::SPEC_FILE, files};

/// The manifest of the bed's workers in the run folder, which the
/// controller's file discovery reads.
const WORKERS_FILE: &str = "workers.json";

/// The leading controller replica of a bed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Controller {
    pub(super) name: String,
    /// The address the gateways dial the controller at.
    pub(super) address: String,
    /// The address of the controller's metrics page.
    pub(super) metrics: String,
}

impl Bed {
    /// Starts the controller replica at `place` with the cell's spec and a
    /// manifest of the workers that have started, and waits by `deadline`
    /// until its admin listener answers ready.
    pub(super) async fn start_controller(
        &mut self,
        place: &ControllerPlace,
        deadline: Instant,
    ) -> Result<()> {
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let urls: Vec<String> = self
            .workers
            .iter()
            .map(|worker| worker.url.clone())
            .collect();
        self.publish_controller_workers(&urls)?;
        let program =
            (self.paths.controller.as_deref()).context("no controller program is named")?;
        let command = controller_command(program, &dir, place);
        self.spawn(place.name.clone(), command, &dir).await?;
        self.controller = Some(Controller {
            name: place.name.clone(),
            address: format!("{HOST}:{}", place.gateway_port),
            metrics: format!("http://{HOST}:{}/metrics", place.admin_port),
        });
        let readiness = format!("http://{HOST}:{}/readiness", place.admin_port);
        self.until_ready(&client, &readiness, deadline, |_| true)
            .await
    }

    pub(super) fn publish_controller_workers(&self, urls: &[String]) -> Result<()> {
        let workers: Vec<_> = urls.iter().map(|url| json!({ "url": url })).collect();
        let manifest = json!({ "version": 1, "workers": workers }).to_string();
        files::publish(&self.dir.join(WORKERS_FILE), manifest.as_bytes())
    }
}

/// The command of the controller `program` at `place`, its files in `dir`.
fn controller_command(program: &Path, dir: &Path, place: &ControllerPlace) -> Command {
    let listen = |port: u16| format!("{HOST}:{port}");
    let mut command = Command::new(program);
    command
        .args(["--controller-id", &place.name])
        .arg("--spec-file")
        .arg(dir.join(SPEC_FILE))
        .args(["--gateway-listen", &listen(place.gateway_port)])
        .args(["--control-listen", &listen(place.control_port)])
        .args(["--replication-listen", &listen(place.replication_port)])
        .args(["--admin-listen", &listen(place.admin_port)])
        .args(["--identity-as-told", "gateway,control"])
        .args(["--load-monitor-interval-ms", LOAD_READ_MS])
        .args([
            "--discovery-provider",
            "file",
            "--discovery-check-interval-secs",
            "1",
            "--discovery-file",
        ])
        .arg(dir.join(WORKERS_FILE));
    command
}
