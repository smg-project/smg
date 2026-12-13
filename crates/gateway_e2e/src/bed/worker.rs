//! The mock workers of a bed: each started on ports of its own and waited
//! for, then found by the cell's name or by the address the gateway names.

use std::{path::Path, time::Instant};

use anyhow::{anyhow, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::process::Command;

use super::{rows, Bed, HOST};
use crate::{cell, http};

/// One mock worker of a bed that is up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worker {
    /// The cell's name of the worker.
    pub name: String,
    /// The address the gateway knows the worker by.
    pub url: String,
    /// The mock worker's admin API: its scripts and its own counts.
    pub(super) admin: String,
    /// The worker's name in its own process, which the admin API calls it by.
    pub(super) listener: String,
}

impl Bed {
    /// Starts the mock worker `program` for a worker of the cell, on a port
    /// and an admin port, with its output in the run folder `dir`.
    pub(super) fn start_worker(
        &mut self,
        program: &Path,
        worker: &cell::Worker,
        ports: (u16, u16),
        dir: &Path,
    ) -> Result<()> {
        let (worker_port, admin_port) = ports;
        let command = mock_worker(program, worker, ports);
        self.spawn(format!("worker-{}", worker.name), command, dir)?;
        self.workers.push(Worker {
            name: worker.name.clone(),
            url: format!("http://{HOST}:{worker_port}"),
            admin: format!("http://{HOST}:{admin_port}"),
            listener: format!("http:{worker_port}"),
        });
        Ok(())
    }

    /// Waits until every worker of the bed answers, by `deadline`.
    pub(super) async fn until_workers_ready(
        &mut self,
        client: &Client,
        deadline: Instant,
    ) -> Result<()> {
        for worker in self.workers.clone() {
            // The admin API answers before the worker's own port does.
            for url in [
                format!("{}/admin/health", worker.admin),
                format!("{}/health", worker.url),
            ] {
                self.until_ready(client, &url, deadline, |_| true).await?;
            }
        }
        Ok(())
    }

    /// The worker of that name in the cell.
    pub fn worker(&self, name: &str) -> Result<&Worker> {
        self.workers
            .iter()
            .find(|worker| worker.name == name)
            .ok_or_else(|| anyhow!("the bed has no worker `{name}`"))
    }

    /// The cell's name of the worker the gateway names in an answer's
    /// routed-worker header.
    pub fn name_of(&self, routed: &str) -> Option<&str> {
        let routed = routed.trim_end_matches('/');
        self.workers
            .iter()
            .find(|worker| worker.url == routed)
            .map(|worker| worker.name.as_str())
    }

    /// Makes a worker state `load` in its reports from now on. The worker
    /// refuses a field it does not take.
    pub async fn state_load(&self, client: &Client, worker: &Worker, load: &Value) -> Result<()> {
        let url = format!("{}/admin/load/{}", worker.admin, worker.listener);
        http::post_json(client, &url, load).await.map(drop)
    }

    /// How many generation requests a worker says it received, whoever sent
    /// them.
    pub async fn received(&self, client: &Client, worker: &Worker) -> Result<u64> {
        let url = format!("{}/admin/ops/all", worker.admin);
        let ops = http::get_json(client, &url).await?;
        let count = rows(&ops)
            .find(|row| row["worker"] == worker.listener.as_str())
            .and_then(|row| row["requests"].as_u64());
        count.ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))
    }
}

/// The command of the mock worker `program` for a worker of a cell, on
/// loopback, a port and an admin port: the harness's own words, then the
/// worker's.
fn mock_worker(program: &Path, worker: &cell::Worker, ports: (u16, u16)) -> Command {
    let mut command = Command::new(program);
    command
        .args(["--host", HOST])
        .args(["--http-base-port", &ports.0.to_string()])
        .args(["--http-count", "1"])
        .args(["--admin-port", &ports.1.to_string()])
        .args(&worker.args);
    command
}

#[cfg(test)]
#[path = "../../tests/unit/bed/worker/tests.rs"]
mod tests;
