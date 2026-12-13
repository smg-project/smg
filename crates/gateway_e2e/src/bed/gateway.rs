//! The gateway of a bed: its command, the wait until it reads every worker
//! as healthy, and what its worker list says of a worker's load.

use std::{path::Path, time::Instant};

use anyhow::Result;
use reqwest::Client;
use serde_json::Value;
use tokio::process::Command;

use super::{rows, Bed, Worker, HOST};
use crate::{
    cell::{self, ATTEMPTS, SPEC_FILE},
    http,
};

/// How often the gateway reads its workers' load reports, in milliseconds:
/// a cell waits for a report to be read, so the read is frequent.
const LOAD_READ_MS: &str = "100";

/// What a load report counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Load {
    /// The requests that run.
    pub running: u64,
    /// The requests that wait in the worker's own queue.
    pub waiting: u64,
}

impl Bed {
    /// Starts the gateway `program` in front of the bed's workers, and waits
    /// until it reads every one of them as healthy.
    pub(super) async fn start_gateway(
        &mut self,
        program: &Path,
        cell: &cell::Cell,
        dir: &Path,
        ports: (u16, u16),
        client: &Client,
        deadline: Instant,
    ) -> Result<()> {
        let command = self.launch(program, cell, dir, ports);
        self.spawn("gateway".to_string(), command, dir)?;
        // The list is this bed's own gateway's when it names this bed's
        // workers: another process on the gateway's port would name others.
        let urls: Vec<String> = self
            .workers
            .iter()
            .map(|worker| worker.url.clone())
            .collect();
        let workers = format!("{}/workers", self.gateway);
        self.until_ready(client, &workers, deadline, |list| all_healthy(list, &urls))
            .await
    }

    /// The command of the gateway `program` for a cell and this bed's
    /// workers, on a port and a metrics port: the harness's own words, then
    /// the cell's. The gateway of a cell that leaves requests to it open
    /// gets one attempt a request: each request then reaches one worker,
    /// once, and the wait for the workers' count is exact. The limit stands
    /// among the harness's own words, ahead of the cell's: none of those can
    /// take it for a value. Every other cell's gateway retries as the cell's
    /// own words say.
    fn launch(&self, program: &Path, cell: &cell::Cell, dir: &Path, ports: (u16, u16)) -> Command {
        let one_attempt = cell.opens_to_gateway().then_some([ATTEMPTS, "1"]);
        let mut command = Command::new(program);
        command
            .arg("launch")
            .args(["--host", HOST, "--port", &ports.0.to_string()])
            .args(["--prometheus-host", HOST])
            .args(["--prometheus-port", &ports.1.to_string()])
            .args(["--grand-central", "on", "--policy-spec"])
            .arg(dir.join(SPEC_FILE))
            .arg("--debug-headers")
            .args(["--load-monitor-interval-ms", LOAD_READ_MS])
            .args(one_attempt.into_iter().flatten())
            .arg("--worker-urls")
            .args(self.workers.iter().map(|worker| worker.url.as_str()))
            .args(&cell.gateway.args);
        command
    }

    /// What the gateway last read of a worker's load report, or `None`
    /// where it has read none yet.
    pub async fn load_read(&self, client: &Client, worker: &Worker) -> Result<Option<Load>> {
        let list = http::get_json(client, &format!("{}/workers", self.gateway)).await?;
        Ok(load_of(&list, &worker.url))
    }
}

/// Whether the gateway's worker list names every one of `urls` as a healthy
/// worker.
fn all_healthy(list: &str, urls: &[String]) -> bool {
    serde_json::from_str::<Value>(list).is_ok_and(|list| {
        urls.iter().all(|url| {
            rows(&list).any(|row| row["url"] == url.as_str() && row["is_healthy"] == true)
        })
    })
}

/// The load the gateway's worker list states for the worker at `url`: the
/// sum over the ranks of its last report.
fn load_of(list: &Value, url: &str) -> Option<Load> {
    let row = rows(list).find(|row| row["url"] == url)?;
    let ranks = row["engine_load"]["loads"].as_array()?;
    let sum = |field: &str| {
        ranks
            .iter()
            .filter_map(|rank| rank[field].as_u64())
            .sum::<u64>()
    };
    Some(Load {
        running: sum("num_running_reqs"),
        waiting: sum("num_waiting_reqs"),
    })
}

#[cfg(test)]
#[path = "../../tests/unit/bed/gateway/tests.rs"]
mod tests;
