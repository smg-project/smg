//! The mock workers of a bed: their commands, their start, and what their
//! admin API says and is told.

use std::{path::Path, time::Instant};

use anyhow::{anyhow, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::process::Command;

use super::{rows, Bed, Worker, HOST};
use crate::{cell, http};

impl Bed {
    /// Starts the cell's `worker` on loopback `ports`, its own and its admin
    /// API's, with its output in `worker-<name>.log` of the run folder `dir`.
    pub(super) fn start_worker(
        &mut self,
        program: &Path,
        worker: &cell::Worker,
        dir: &Path,
        ports: (u16, u16),
    ) -> Result<()> {
        let command = mock_worker(program, worker, ports);
        self.spawn(format!("worker-{}", worker.name), command, dir)?;
        let (worker_port, admin_port) = ports;
        self.workers.push(Worker {
            name: worker.name.clone(),
            url: format!("http://{HOST}:{worker_port}"),
            admin: format!("http://{HOST}:{admin_port}"),
            listener: format!("http:{worker_port}"),
        });
        Ok(())
    }

    /// Waits by `deadline` until every worker answers on its admin API and
    /// on its own port.
    pub(super) async fn until_workers_answer(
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
