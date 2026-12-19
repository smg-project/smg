//! The mock workers of a bed: each started on ports of its own and waited
//! for, then found by the cell's name or by the address the gateway names.

use std::{path::Path, time::Instant};

use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;

use super::{rows, tokenizer::TOKENIZER, topology::WorkerPlace, Bed, HOST};
use crate::{cell, http, receipts::Receipt};

const RECEIPTS_PAGE_LIMIT: usize = 100_000;

#[derive(Deserialize)]
struct ReceivedPage {
    records: Vec<WireReceipt>,
    next: u64,
}

#[derive(Deserialize)]
struct WireReceipt {
    seq: u64,
    arrived_unix_ns: u64,
    role: Option<String>,
    request_id: String,
    x_request_id: Option<String>,
}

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
    /// The cell's worker specification and reserved ports, kept for `restart`.
    pub(super) place: WorkerPlace,
    /// Whether the worker is currently listed on the gateways.
    pub(super) listed: bool,
    pub(super) alive: bool,
    /// Generation requests counted before earlier stops of this worker.
    pub(super) prior_received: u64,
    /// Snapshot of `prior_received` taken at the worker's latest `replace`.
    pub(super) prior_received_at_replace: u64,
    /// Generation-request receipts collected before earlier stops of this worker.
    pub(super) prior_receipts: Vec<Receipt>,
}

impl Worker {
    pub(crate) fn is_listed(&self) -> bool {
        self.listed
    }

    /// The part of a request this worker serves.
    pub(crate) fn role(&self) -> cell::Role {
        self.place.spec.role()
    }

    /// Generation requests counted before the worker's current registration.
    pub(crate) fn prior_before_registration(&self) -> u64 {
        self.prior_received_at_replace
    }

    #[cfg(test)]
    pub(crate) fn set_prior_before_registration(&mut self, count: u64) {
        self.prior_received_at_replace = count;
    }

    #[cfg(test)]
    pub(crate) fn set_prior_received_for_test(&mut self, count: u64) {
        self.prior_received = count;
    }
}

impl Bed {
    /// Starts the workers at `places` and waits by `deadline` until each of them answers.
    pub(super) async fn start_workers(
        &mut self,
        places: &[WorkerPlace],
        deadline: Instant,
    ) -> Result<()> {
        let dir = self.dir.clone();
        let mut started = Vec::with_capacity(places.len());
        for place in places {
            let command = mock_worker(
                &self.paths.mock_worker,
                &place.spec,
                place.ports,
                place.bootstrap_port,
            );
            self.spawn(place.program(), command, &dir).await?;
            let (worker_port, admin_port) = place.ports;
            let scheme = scheme(&place.spec);
            started.push(Worker {
                name: place.spec.name.clone(),
                url: format!("{scheme}://{HOST}:{worker_port}"),
                admin: format!("http://{HOST}:{admin_port}"),
                listener: format!("{scheme}:{worker_port}"),
                place: place.clone(),
                listed: true,
                alive: true,
                prior_received: 0,
                prior_received_at_replace: 0,
                prior_receipts: Vec::new(),
            });
        }
        self.workers.extend(started.iter().cloned());
        for worker in started {
            self.wait_worker(&worker, deadline).await?;
        }
        Ok(())
    }

    /// Waits by `deadline` until `worker`'s admin API lists its listener and its HTTP health
    /// route answers.
    pub(super) async fn wait_worker(&mut self, worker: &Worker, deadline: Instant) -> Result<()> {
        let client = self.client.clone();
        // A mock worker lists a listener only once it has bound the worker's port.
        let ops = format!("{}/admin/ops/all", worker.admin);
        let own = |ops: &str| lists(ops, &worker.listener);
        self.until_ready(&client, &ops, deadline, own).await?;
        // A gRPC worker has no HTTP health route: its listing is its readiness.
        if worker.url.starts_with("http:") {
            let health = format!("{}/health", worker.url);
            self.until_ready(&client, &health, deadline, |_| true)
                .await?;
        }
        Ok(())
    }

    /// The worker of that name, once it has started.
    pub fn worker(&self, name: &str) -> Result<&Worker> {
        self.workers
            .iter()
            .find(|worker| worker.name == name)
            .ok_or_else(|| anyhow!("the bed has no worker `{name}`"))
    }

    pub(super) fn worker_mut(&mut self, name: &str) -> Result<&mut Worker> {
        self.workers
            .iter_mut()
            .find(|worker| worker.name == name)
            .ok_or_else(|| anyhow!("the bed has no worker `{name}`"))
    }

    /// The cell's name of the worker the gateway names in an answer's
    /// routed-worker header.
    pub fn name_of(&self, routed: &str) -> Option<&str> {
        name_of_url(
            self.workers
                .iter()
                .map(|worker| (worker.name.as_str(), worker.url.as_str())),
            routed,
        )
    }

    /// Makes a worker state `load` in its reports from now on. The worker
    /// refuses a field it does not take.
    pub async fn state_load(&self, client: &Client, worker: &Worker, load: &Value) -> Result<()> {
        post_load(client, &worker.admin, &worker.listener, load).await
    }

    /// Makes a worker's health check answer as `serving` from now on. The
    /// mock worker keeps that word by port and takes it for a port that
    /// nothing serves on, so the call names the port this worker started on.
    pub async fn set_serving(&self, client: &Client, worker: &Worker, serving: bool) -> Result<()> {
        let url = format!("{}/admin/serving/{}", worker.admin, worker.place.ports.0);
        let body = json!({ "serving": serving });
        http::post_json(client, &url, &body).await.map(drop)
    }

    /// How many generation requests a worker says it received, whoever sent
    /// them, across any restarts or kills in this bed.
    pub async fn received(&self, client: &Client, worker: &Worker) -> Result<u64> {
        if !worker.alive {
            return Ok(worker.prior_received);
        }
        let url = format!("{}/admin/ops/all", worker.admin);
        let ops = http::get_json(client, &url).await?;
        let count = rows(&ops)
            .find(|row| row["worker"] == worker.listener.as_str())
            .and_then(|row| row["requests"].as_u64());
        let current =
            count.ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))?;
        Ok(worker.prior_received + current)
    }

    /// Generation-request receipts recorded by `worker` across any restarts or
    /// kills in this bed, mapped to the cell's worker name.
    pub async fn receipts(&self, client: &Client, worker: &Worker) -> Result<Vec<Receipt>> {
        if !worker.alive {
            return Ok(worker.prior_receipts.clone());
        }
        let mut since = 0_u64;
        let mut all = worker.prior_receipts.clone();
        loop {
            let url = format!(
                "{}/admin/received/{}?since={since}&limit={RECEIPTS_PAGE_LIMIT}",
                worker.admin, worker.listener
            );
            let page: ReceivedPage = serde_json::from_value(http::get_json(client, &url).await?)
                .with_context(|| format!("GET {url}: unexpected receipts shape"))?;
            let count = page.records.len();
            all.extend(page.records.into_iter().map(|record| Receipt {
                worker: worker.name.clone(),
                role: record.role,
                seq: record.seq,
                arrived_unix_ns: record.arrived_unix_ns,
                request_id: record.request_id,
                x_request_id: record.x_request_id,
            }));
            if count < RECEIPTS_PAGE_LIMIT || page.next <= since {
                break;
            }
            since = page.next;
        }
        Ok(all)
    }

    /// Generation-request receipts across every started worker, keeping all
    /// readable workers' receipts alongside the first read error.
    pub async fn collect_receipts(&self, client: &Client) -> (Vec<Receipt>, Result<()>) {
        let mut all = Vec::new();
        let mut first_error = Ok(());
        for worker in &self.workers {
            match self.receipts(client, worker).await {
                Ok(records) => all.extend(records),
                Err(error) => {
                    all.extend(worker.prior_receipts.iter().cloned());
                    if first_error.is_ok() {
                        first_error = Err(error);
                    }
                }
            }
        }
        (all, first_error)
    }
}

/// The cell's name of the worker at `routed`.
pub(crate) fn name_of_url<'a>(
    mut workers: impl Iterator<Item = (&'a str, &'a str)>,
    routed: &str,
) -> Option<&'a str> {
    let routed = routed.trim_end_matches('/');
    workers
        .find(|(_, url)| *url == routed)
        .map(|(name, _)| name)
}

/// Posts `load` to a mock worker's admin load endpoint for `listener`.
pub(crate) async fn post_load(
    client: &Client,
    admin: &str,
    listener: &str,
    load: &Value,
) -> Result<()> {
    let url = format!("{admin}/admin/load/{listener}");
    http::post_json(client, &url, load).await.map(drop)
}

/// Whether a mock worker's admin API lists the listener called `listener`.
pub(crate) fn lists(ops: &str, listener: &str) -> bool {
    serde_json::from_str::<Value>(ops)
        .is_ok_and(|ops| rows(&ops).any(|row| row["worker"] == listener))
}

/// The scheme of a worker's address, which also starts the name of its
/// listener in the mock worker.
fn scheme(worker: &cell::Worker) -> &'static str {
    if worker.speaks_grpc() {
        "grpc"
    } else {
        "http"
    }
}

/// The command of the mock worker `program` for a worker of a cell, on
/// loopback, a port of its wire, an admin port, and (for prefill) a bootstrap
/// port: the harness's own words, then the worker's.
pub(super) fn mock_worker(
    program: &Path,
    worker: &cell::Worker,
    ports: (u16, u16),
    bootstrap_port: Option<u16>,
) -> Command {
    let port = ports.0.to_string();
    let mut command = Command::new(program);
    command.args(["--host", HOST]);
    if worker.speaks_grpc() {
        command.args([
            "--http-count",
            "0",
            "--grpc-base-port",
            &port,
            "--grpc-count",
            "1",
            "--tokenizer",
            TOKENIZER,
        ]);
    } else {
        command.args(["--http-base-port", &port, "--http-count", "1"]);
    }
    if worker.is_pair_side() {
        command.args(["--worker-type", worker.role().as_str()]);
    }
    if let Some(bootstrap) = bootstrap_port {
        command.args(["--bootstrap-base-port", &bootstrap.to_string()]);
    }
    command
        .args(["--admin-port", &ports.1.to_string()])
        .args(&worker.args);
    command
}

#[cfg(test)]
#[path = "../../tests/unit/bed/worker/tests.rs"]
mod tests;
