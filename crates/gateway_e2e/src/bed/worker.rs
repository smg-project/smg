use std::{collections::BTreeMap, path::Path, time::Instant};

use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;

use super::{rows, tokenizer::TOKENIZER, topology::WorkerPlace, Bed, HOST};
use crate::{cell, http, invariants::rate_limit::flag_value, receipts::Receipt};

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worker {
    pub name: String,
    pub url: String,
    pub(super) admin: String,
    pub(super) listener: String,
    pub(super) place: WorkerPlace,
    pub(super) listed: bool,
    pub(super) alive: bool,
    pub(super) prior_received: u64,
    pub(super) prior_aborts: u64,
    pub(super) prior_received_at_replace: u64,
    pub(super) replaced_at: Option<Instant>,
    pub(super) prior_receipts: Vec<Receipt>,
    pub(super) prior_calls: BTreeMap<String, u64>,
}

impl Worker {
    pub(crate) fn is_listed(&self) -> bool {
        self.listed
    }

    pub(crate) fn role(&self) -> cell::Role {
        self.place.spec.role()
    }

    pub(crate) fn expected_urls(&self, gateway_args: &[String]) -> Vec<String> {
        let flag = match self.role() {
            cell::Role::Single => None,
            cell::Role::Prefill => Some("--prefill-dp-aware"),
            cell::Role::Decode => Some("--decode-dp-aware"),
            cell::Role::Encode => Some("--encode-dp-aware"),
        };
        let dp_aware = flag.is_none_or(|f| flag_value(gateway_args, f) != Some("false"));
        let dp_size = flag_value(&self.place.spec.args, "--grpc-dp-size")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 1 && self.place.spec.speaks_grpc() && dp_aware);
        match dp_size {
            Some(n) => (0..n).map(|r| format!("{}@{r}", self.url)).collect(),
            None => vec![self.url.clone()],
        }
    }

    pub(crate) fn expected_engines(&self) -> Vec<String> {
        if !self.place.spec.is_realistic() {
            return Vec::new();
        }
        let dp_size = self
            .place
            .spec
            .mock_flag_value("--grpc-dp-size")
            .and_then(|v| v.parse::<u16>().ok())
            .filter(|&n| n > 1 && self.place.spec.speaks_grpc());
        match dp_size {
            Some(n) => (0..n).map(|r| format!("{}:r{r}", self.listener)).collect(),
            None => vec![self.listener.clone()],
        }
    }

    pub(crate) fn prior_before_registration(&self) -> u64 {
        self.prior_received_at_replace
    }

    pub(crate) fn replaced_at(&self) -> Option<Instant> {
        self.replaced_at
    }

    pub(crate) fn prior_receipts_before_registration(&self) -> &[Receipt] {
        let n =
            usize::try_from(self.prior_received_at_replace).unwrap_or(self.prior_receipts.len());
        &self.prior_receipts[..n.min(self.prior_receipts.len())]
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
                &dir,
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
                prior_aborts: 0,
                prior_received_at_replace: 0,
                replaced_at: None,
                prior_receipts: Vec::new(),
                prior_calls: BTreeMap::new(),
            });
        }
        self.workers.extend(started.iter().cloned());
        for worker in started {
            self.wait_worker(&worker, deadline).await?;
        }
        Ok(())
    }

    pub(super) async fn wait_worker(&mut self, worker: &Worker, deadline: Instant) -> Result<()> {
        let client = self.client.clone();
        // A mock worker lists a listener only once it has bound the worker's port.
        let ops = format!("{}/admin/ops/all", worker.admin);
        let own = |ops: &str| lists(ops, &worker.listener);
        self.until_ready(&client, &ops, deadline, own).await?;
        let engines = worker.expected_engines();
        if !engines.is_empty() {
            let fault = format!("{}/admin/fault/{}", worker.admin, worker.listener);
            self.until_ready(&client, &fault, deadline, |body| lists_all(body, &engines))
                .await?;
        }
        Ok(())
    }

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

    pub fn name_of(&self, routed: &str) -> Option<&str> {
        name_of_url(
            self.workers
                .iter()
                .map(|worker| (worker.name.as_str(), worker.url.as_str())),
            routed,
        )
    }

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

    pub async fn set_reports_muted(
        &self,
        client: &Client,
        worker: &Worker,
        muted: bool,
    ) -> Result<()> {
        let status = if muted { 503 } else { 0 };
        let mute = format!(
            "{}/admin/fault/{}/load-mute?on={muted}",
            worker.admin, worker.listener
        );
        let fail = format!(
            "{}/admin/fault/{}/load-fail?status={status}",
            worker.admin, worker.listener
        );
        http::post_empty(client, &mute).await?;
        http::post_empty(client, &fail).await?;
        Ok(())
    }

    /// Arms or clears the worker's `/admin/fault/{listener}/fail` hook.
    pub async fn set_fault(&self, client: &Client, worker: &Worker, query: &str) -> Result<()> {
        let (a, l) = (&worker.admin, &worker.listener);
        http::post_empty(client, &format!("{a}/admin/fault/{l}/fail?{query}")).await?;
        Ok(())
    }

    /// How many generation requests (or encode calls, for an encode worker) a
    /// worker says it received, whoever sent them, across any restarts or kills
    /// in this bed.
    pub async fn received(&self, client: &Client, worker: &Worker) -> Result<u64> {
        Ok(self.ops_counts(client, worker).await?.0)
    }

    /// Reads both received request counts and per-method RPC/HTTP call counts in one admin call,
    /// accumulating across worker restarts and kills.
    pub async fn ops_counts(
        &self,
        client: &Client,
        worker: &Worker,
    ) -> Result<(u64, BTreeMap<String, u64>)> {
        if !worker.alive {
            return Ok((worker.prior_received, worker.prior_calls.clone()));
        }
        let field = if worker.role() == cell::Role::Encode {
            "encodes"
        } else {
            "requests"
        };
        let url = format!("{}/admin/ops/all", worker.admin);
        let ops = http::get_json(client, &url).await?;
        let row = rows(&ops)
            .find(|row| row["worker"] == worker.listener.as_str())
            .ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))?;
        let current = row[field]
            .as_u64()
            .ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))?;
        Ok((
            worker.prior_received + current,
            merge_calls(&worker.prior_calls, row),
        ))
    }

    pub(super) async fn counters(
        &self,
        client: &Client,
        worker: &Worker,
    ) -> Result<(u64, u64, BTreeMap<String, u64>)> {
        if !worker.alive {
            return Ok((
                worker.prior_received,
                worker.prior_aborts,
                worker.prior_calls.clone(),
            ));
        }
        let field = if worker.role() == cell::Role::Encode {
            "encodes"
        } else {
            "requests"
        };
        let url = format!("{}/admin/ops/all", worker.admin);
        let ops = http::get_json(client, &url).await?;
        let row = rows(&ops)
            .find(|r| r["worker"] == worker.listener.as_str())
            .ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))?;
        let reqs = row[field]
            .as_u64()
            .ok_or_else(|| anyhow!("{url} states no count of {}", worker.listener))?;
        let aborts = row["aborts"]["count"]
            .as_u64()
            .ok_or_else(|| anyhow!("{url} states no abort count of {}", worker.listener))?;
        Ok((
            worker.prior_received + reqs,
            worker.prior_aborts + aborts,
            merge_calls(&worker.prior_calls, row),
        ))
    }

    /// How many aborted requests a worker says it observed across any restarts or kills.
    pub async fn aborts(&self, client: &Client, worker: &Worker) -> Result<u64> {
        self.counters(client, worker).await.map(|(_, a, _)| a)
    }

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

pub(crate) fn strip_dp_rank(url: &str) -> &str {
    url.rsplit_once('@')
        .filter(|(_, rank)| !rank.is_empty() && rank.bytes().all(|b| b.is_ascii_digit()))
        .map_or(url, |(base, _)| base)
}

pub(crate) fn name_of_url<'a>(
    mut workers: impl Iterator<Item = (&'a str, &'a str)>,
    routed: &str,
) -> Option<&'a str> {
    let routed = routed.trim_end_matches('/');
    let base = strip_dp_rank(routed);
    workers
        .find(|(_, url)| *url == routed || *url == base)
        .map(|(name, _)| name)
}

pub(crate) async fn post_load(
    client: &Client,
    admin: &str,
    listener: &str,
    load: &Value,
) -> Result<()> {
    let url = format!("{admin}/admin/load/{listener}");
    http::post_json(client, &url, load).await.map(drop)
}

pub(crate) fn lists(ops: &str, listener: &str) -> bool {
    serde_json::from_str::<Value>(ops)
        .is_ok_and(|ops| rows(&ops).any(|row| row["worker"] == listener))
}

pub(crate) fn lists_all(body: &str, expected: &[String]) -> bool {
    serde_json::from_str::<Value>(body).is_ok_and(|body| {
        expected
            .iter()
            .all(|name| rows(&body).any(|row| row["worker"] == name.as_str()))
    })
}

fn scheme(worker: &cell::Worker) -> &'static str {
    if worker.speaks_grpc() {
        "grpc"
    } else {
        "http"
    }
}

pub(super) fn mock_worker(
    program: &Path,
    dir: &Path,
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
        if worker.remote_tokenizer() {
            command
                .arg("--advertised-tokenizer-path")
                .arg(dir.join("no-local-tokenizer"))
                .args(["--tokenizer-bundle", TOKENIZER]);
        }
    } else {
        command.args(["--http-base-port", &port, "--http-count", "1"]);
    }
    if worker.is_disaggregated() {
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

fn merge_calls(prior: &BTreeMap<String, u64>, row: &Value) -> BTreeMap<String, u64> {
    let mut calls = prior.clone();
    if let Some(methods) = row["calls"].as_object() {
        for (method, count) in methods {
            if let Some(count) = count.as_u64() {
                *calls.entry(method.clone()).or_default() += count;
            }
        }
    }
    calls
}

#[cfg(test)]
#[path = "../../tests/unit/bed/worker/tests.rs"]
mod tests;
