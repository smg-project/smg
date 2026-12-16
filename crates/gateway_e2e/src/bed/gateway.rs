//! The gateway of a bed: its command, the wait until it serves every
//! worker, and what its worker list says of a worker's load.

use std::{ffi::OsStr, path::Path, time::Instant};

use anyhow::{anyhow, ensure, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::process::Command;

use super::{rows, tokenizer::TOKENIZER, topology::GatewayPlace, Bed, Worker, HOST};
use crate::{
    cell::{self, HarnessFlag, SPEC_FILE},
    http,
};

/// How often the gateway, or the controller above it, reads the workers'
/// load reports, in milliseconds: a cell waits for a report to be read, so
/// the read is frequent.
pub(super) const LOAD_READ_MS: &str = "100";

/// One gateway of a bed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Gateway {
    pub(super) name: String,
    pub(super) url: String,
    /// The address of the gateway's metrics page.
    pub(super) metrics: String,
}

/// What a load report counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Load {
    /// The requests that run.
    pub running: u64,
    /// The requests that wait in the worker's own queue.
    pub waiting: u64,
}

impl Bed {
    /// Starts the gateways at `places` for `cell`, each with its output in
    /// `<name>.log` of the run folder, and waits by `deadline` until every one
    /// serves every worker that has started.
    pub(super) async fn start_gateways(
        &mut self,
        places: &[GatewayPlace],
        cell: &cell::Cell,
        deadline: Instant,
    ) -> Result<()> {
        if places.is_empty() {
            return Ok(());
        }
        // The list is this bed's own gateway's when it names this bed's
        // workers: another process on the gateway's port would name others.
        let urls: Vec<String> = self
            .workers
            .iter()
            .map(|worker| worker.url.clone())
            .collect();
        ensure!(
            !urls.is_empty(),
            "the gateway starts with no worker: the bed tells its own gateway by the workers it lists"
        );
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let mut started = Vec::with_capacity(places.len());
        for place in places {
            let command = self.launch(&self.paths.gateway, cell, &dir, place.ports);
            self.spawn(place.name.clone(), command, &dir)?;
            let (port, metrics_port) = place.ports;
            let url = format!("http://{HOST}:{port}");
            self.gateways.push(Gateway {
                name: place.name.clone(),
                url: url.clone(),
                metrics: format!("http://{HOST}:{metrics_port}/metrics"),
            });
            started.push(url);
        }
        let tokenizes = cell.workers.iter().any(cell::Worker::speaks_grpc);
        for url in started {
            self.until_serves(&client, &url, &urls, tokenizes, deadline)
                .await?;
        }
        Ok(())
    }

    /// Waits by `deadline` until the gateway at `url` reads every one of
    /// `urls` as healthy and, where it `tokenizes` for gRPC workers, answers
    /// ready: it loads such a worker's tokenizer after it reads it healthy.
    async fn until_serves(
        &mut self,
        client: &Client,
        url: &str,
        urls: &[String],
        tokenizes: bool,
        deadline: Instant,
    ) -> Result<()> {
        let workers = format!("{url}/workers");
        self.until_ready(client, &workers, deadline, |list| all_healthy(list, urls))
            .await?;
        if tokenizes {
            let readiness = format!("{url}/readiness");
            self.until_ready(client, &readiness, deadline, |_| true)
                .await?;
        }
        Ok(())
    }

    /// The gateways' names, in the order they started.
    pub fn gateway_names(&self) -> Vec<String> {
        self.gateways
            .iter()
            .map(|gateway| gateway.name.clone())
            .collect()
    }

    /// The leading controller replica's name, where the bed runs one.
    pub fn controller_name(&self) -> Option<&str> {
        self.controller
            .as_ref()
            .map(|controller| controller.name.as_str())
    }

    /// The address of the gateway `name`, or of the bed's first gateway
    /// where none is named.
    pub fn gateway(&self, name: Option<&str>) -> Result<&str> {
        Ok(&self.gateway_named(name)?.url)
    }

    /// The address of the metrics page of the gateway or controller `name`,
    /// or of the bed's first gateway where none is named.
    pub fn metrics_page(&self, name: Option<&str>) -> Result<&str> {
        if let Some(name) = name {
            if let Some(controller) = self
                .controller
                .as_ref()
                .filter(|controller| controller.name == name)
            {
                return Ok(&controller.metrics);
            }
        }
        Ok(&self.gateway_named(name)?.metrics)
    }

    fn gateway_named(&self, name: Option<&str>) -> Result<&Gateway> {
        let mut gateways = self.gateways.iter();
        let found = gateways.find(|gateway| name.is_none_or(|name| gateway.name == name));
        found.ok_or_else(|| match name {
            Some(name) => anyhow!("the bed has no gateway `{name}`"),
            None => anyhow!("the bed has no gateway"),
        })
    }

    /// The command of the gateway `program` for a cell, on a port and a
    /// metrics port: the harness's own words, then the cell's. Under the
    /// bed's controller it follows the controller's workers, and else it
    /// is given this bed's workers and reads their load itself. The flags
    /// the harness sets for the cell stand among its own words, ahead of
    /// the cell's: none of those can take one for a value.
    fn launch(&self, program: &Path, cell: &cell::Cell, dir: &Path, ports: (u16, u16)) -> Command {
        let harness: Vec<_> = cell
            .harness_flags()
            .map(|flag| {
                let value = match flag {
                    HarnessFlag::OneAttempt => "1",
                    HarnessFlag::Tokenizer => TOKENIZER,
                };
                (flag.word(), value)
            })
            .collect();
        let spec = dir.join(SPEC_FILE);
        let workers: Vec<&str> = self
            .workers
            .iter()
            .map(|worker| worker.url.as_str())
            .collect();
        let mut command = Command::new(program);
        command.arg("launch");
        each_bed_flag(
            &spec,
            ports,
            self.controller
                .as_ref()
                .map(|controller| controller.address.as_str()),
            &workers,
            &harness,
            |flag, _, values| {
                command.arg(flag).args(values);
            },
        );
        command.args(&cell.gateway.args);
        command
    }

    /// What the gateway last read of a worker's load report, or `None`
    /// where it has read none yet (of a gRPC worker, none pushed).
    pub async fn load_read(&self, client: &Client, worker: &Worker) -> Result<Option<Load>> {
        let list = http::get_json(client, &format!("{}/workers", self.gateway(None)?)).await?;
        Ok(load_of(&list, &worker.url))
    }
}

/// Emits every gateway flag the bed sets itself, in command order: the flag,
/// any other CLI word the gateway reads as the same setting, and its values.
/// Both `Bed::launch` and `owned_flags` read from here so they cannot drift.
fn each_bed_flag<'a>(
    spec: &'a Path,
    ports: (u16, u16),
    controller: Option<&'a str>,
    workers: &[&'a str],
    harness: &[(&'static str, &'static str)],
    mut emit: impl FnMut(&'static str, &'static [&'static str], &[&OsStr]),
) {
    let port = ports.0.to_string();
    let metrics_port = ports.1.to_string();
    emit("--host", &[], &[HOST.as_ref()]);
    emit("--port", &[], &[port.as_ref()]);
    emit("--prometheus-host", &[], &[HOST.as_ref()]);
    emit("--prometheus-port", &[], &[metrics_port.as_ref()]);
    emit(
        "--grand-central",
        &["--policy-controller"],
        &["on".as_ref()],
    );
    emit("--policy-spec", &[], &[spec.as_os_str()]);
    emit("--debug-headers", &[], &[]);
    match controller {
        None => {
            emit(
                "--load-monitor-interval-ms",
                &["--load-monitor-interval"],
                &[LOAD_READ_MS.as_ref()],
            );
            for &(flag, value) in harness {
                emit(flag, &[], &[value.as_ref()]);
            }
            let urls: Vec<&OsStr> = workers.iter().map(OsStr::new).collect();
            emit("--worker-urls", &[], &urls);
        }
        Some(address) => {
            for &(flag, value) in harness {
                emit(flag, &[], &[value.as_ref()]);
            }
            emit("--grand-central-address", &[], &[address.as_ref()]);
        }
    }
}

/// Every gateway flag the bed sets itself (standalone or under a controller),
/// paired with any other CLI word the gateway reads as the same setting.
pub(crate) fn owned_flags() -> Vec<(&'static str, &'static [&'static str])> {
    let mut flags = Vec::new();
    for controller in [None, Some("")] {
        each_bed_flag(
            Path::new(""),
            (0, 0),
            controller,
            &[],
            &[],
            |flag, aliases, _| {
                if !flags.iter().any(|&(seen, _)| seen == flag) {
                    flags.push((flag, aliases));
                }
            },
        );
    }
    flags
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
/// sum over the ranks of its last report. A gRPC worker's load counts only
/// from its push, since the gateway's fallback poll states the same load.
fn load_of(list: &Value, url: &str) -> Option<Load> {
    let row = rows(list).find(|row| row["url"] == url)?;
    let report = &row["engine_load"];
    // The worker crate's mark on a report published from pushed records.
    if row["connection_mode"] == "grpc" && report["version"] != "pushed" {
        return None;
    }
    let ranks = report["loads"].as_array()?;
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
