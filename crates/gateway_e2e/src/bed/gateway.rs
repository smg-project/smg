//! The gateway of a bed: its command, the wait until it serves every
//! worker, and what its worker list says of a worker's load.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    path::Path,
    time::Instant,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{
    process::Command,
    time::{sleep, timeout_at},
};

use super::{
    rows, tokenizer::TOKENIZER, topology::GatewayPlace, try_again, Bed, Program, Worker, HOST,
    POLL, START_TIMEOUT,
};
use crate::{
    cell::{self, HarnessFlag, SPEC_FILE},
    files, http,
};

/// The model-less ring key (`openai_protocol::UNKNOWN_MODEL_ID`), warmed
/// beside every named model over all registered workers.
const UNKNOWN_MODEL: &str = "unknown";

/// Environment variables that override `--log-level debug` or inject ANSI
/// escapes into the gateway's text log file.
const LOG_OVERRIDES: [&str; 3] = ["RUST_LOG", "FORCE_COLOR", "CLICOLOR_FORCE"];

/// How often the gateway, or the controller above it, reads the workers' load reports, in
/// milliseconds. Short, because a cell waits for a report to be read.
pub(crate) const LOAD_READ_MS: &str = "100";

/// `HOSTNAME` exported to gateways under a controller so same-port restarts keep `$HOSTNAME-$port`.
pub(super) const GATEWAY_HOST: &str = "gateway-e2e";

/// One gateway of a bed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Gateway {
    pub(super) name: String,
    pub(super) url: String,
    /// The address of the gateway's metrics page.
    pub(super) metrics: String,
    pub(super) ports: (u16, u16),
    pub(super) alive: bool,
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
        self.cell = Some(cell.clone());
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let mut started = Vec::with_capacity(places.len());
        for place in places {
            let command = self.launch(&self.paths.gateway, cell, &dir, place.ports);
            self.spawn(place.name.clone(), command, &dir).await?;
            let (port, metrics_port) = place.ports;
            let url = format!("http://{HOST}:{port}");
            self.gateways.push(Gateway {
                name: place.name.clone(),
                url: url.clone(),
                metrics: format!("http://{HOST}:{metrics_port}/metrics"),
                ports: place.ports,
                alive: true,
            });
            started.push((place.name.clone(), url));
        }
        let tokenizes = cell.workers.iter().any(cell::Worker::speaks_grpc);
        let wait_rings = self.controller.is_none() && debug_ring_logs(&cell.gateway.args);
        for (name, url) in started {
            let log = wait_rings.then(|| dir.join(format!("{name}.log")));
            self.until_serves(&client, &url, &urls, tokenizes, log.as_deref(), deadline)
                .await?;
        }
        Ok(())
    }

    /// Waits by `deadline` until the gateway at `url` reads every one of
    /// `urls` as healthy, answers ready where it `tokenizes` for gRPC workers,
    /// and (when `ring_log` is given) records a filled hash ring for every
    /// model's full worker count.
    async fn until_serves(
        &mut self,
        client: &Client,
        url: &str,
        urls: &[String],
        tokenizes: bool,
        ring_log: Option<&Path>,
        deadline: Instant,
    ) -> Result<()> {
        let workers = format!("{url}/workers");
        let list = self
            .until_ready_answer(client, &workers, deadline, |list| all_healthy(list, urls))
            .await?;
        if tokenizes {
            let readiness = format!("{url}/readiness");
            self.until_ready(client, &readiness, deadline, |_| true)
                .await?;
        }
        if let Some(log) = ring_log {
            self.until_rings_filled(log, &ring_targets(&list, urls), deadline)
                .await?;
        }
        Ok(())
    }

    /// Waits by `deadline` until `log` records `Filled the hash ring` for
    /// every `(model_id, workers)` target.
    async fn until_rings_filled(
        &mut self,
        log: &Path,
        targets: &[(String, usize)],
        deadline: Instant,
    ) -> Result<()> {
        ensure!(
            !targets.is_empty(),
            "no hash-ring target found in /workers response"
        );
        let wanted: Vec<String> = targets
            .iter()
            .map(|(model, count)| ring_filled_event(model, *count))
            .collect();
        let waited = timeout_at(deadline.into(), async {
            loop {
                if wanted.iter().all(|event| files::log_holds(log, event)) {
                    return Ok(());
                }
                self.standing()?;
                sleep(POLL).await;
            }
        })
        .await;
        waited.unwrap_or_else(|_| {
            let missing: Vec<&str> = wanted
                .iter()
                .filter(|event| !files::log_holds(log, event))
                .map(String::as_str)
                .collect();
            let logs: Vec<String> = self.programs.iter().map(Program::tail).collect();
            bail!(
                "the bed was not up within {} s: hash ring log missing {} in {}\n{}",
                START_TIMEOUT.as_secs(),
                missing.join(", "),
                log.display(),
                logs.join("\n")
            )
        })
    }

    /// The gateways' names, in the order they started.
    pub fn gateway_names(&self) -> Vec<String> {
        self.gateways
            .iter()
            .map(|gateway| gateway.name.clone())
            .collect()
    }

    pub(crate) fn gateway_alive(&self, name: &str) -> Option<bool> {
        self.gateways
            .iter()
            .find(|g| g.name == name)
            .map(|g| g.alive)
    }

    pub async fn kill_gateway(&mut self, name: &str) -> Result<()> {
        let idx = self.gateway_index(name)?;
        let (at, running) = self.signal_program(name)?;
        self.gateways[idx].alive = false;
        self.reap_program(at, running).await?;
        for i in 0..self.workers.len() {
            let count = self.received(&self.client, &self.workers[i]).await?;
            self.workers[i].prior_received_at_replace = count;
        }
        Ok(())
    }

    pub(crate) async fn start_gateway(&mut self, name: &str, new_ports: bool) -> Result<()> {
        ensure!(
            self.controller.is_some(),
            "gateway restart needs a controller"
        );
        let idx = self.gateway_index(name)?;
        let cell = self.cell.clone().context("the bed has no saved cell")?;
        let urls: Vec<_> = self
            .workers
            .iter()
            .filter(|w| w.listed && w.alive)
            .map(|w| w.url.clone())
            .collect();
        let tokenizes = cell.workers.iter().any(cell::Worker::speaks_grpc);
        let dir = self.dir.clone();
        let client = self.client.clone();
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            let ports = if new_ports {
                let picked = self.ports.pick_more(2)?;
                (picked[0], picked[1])
            } else {
                self.gateways[idx].ports
            };
            let cmd = self.launch(&self.paths.gateway, &cell, &dir, ports);
            let url = format!("http://{HOST}:{}", ports.0);
            self.spawn(name.to_string(), cmd, &dir).await?;
            let up = self
                .until_serves(&client, &url, &urls, tokenizes, None, deadline)
                .await;
            match up.and_then(|()| self.standing()) {
                Ok(()) => {
                    let g = &mut self.gateways[idx];
                    (g.ports, g.url, g.metrics, g.alive) = (
                        ports,
                        url,
                        format!("http://{HOST}:{}/metrics", ports.1),
                        true,
                    );
                    return Ok(());
                }
                Err(err) if try_again(&err, tries, deadline) => {
                    self.stop_program(name).await?;
                    sleep(POLL).await;
                    tries += 1;
                }
                Err(err) => return Err(err),
            }
        }
    }

    fn gateway_index(&self, name: &str) -> Result<usize> {
        self.gateways
            .iter()
            .position(|g| g.name == name)
            .ok_or_else(|| anyhow!("the bed has no gateway `{name}`"))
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

    /// The command of the gateway `program` for a cell, on a port and a metrics port: the
    /// harness's own words, then the cell's. Under the bed's controller it follows the
    /// controller's workers; else it is given this bed's workers and reads their load itself.
    /// The flags the harness sets for the cell stand among its own words, ahead of the cell's:
    /// none of those can take one for a value.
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
        let disaggregated = self
            .workers
            .iter()
            .any(|worker| worker.role() != cell::Role::Single);
        let regular: Vec<&str>;
        let prefills: Vec<(&str, Option<u16>)>;
        let decodes: Vec<&str>;
        let bed_workers = if disaggregated {
            prefills = self
                .workers
                .iter()
                .filter(|worker| worker.role() == cell::Role::Prefill)
                .map(|worker| (worker.url.as_str(), worker.place.bootstrap_port))
                .collect();
            decodes = self
                .workers
                .iter()
                .filter(|worker| worker.role() == cell::Role::Decode)
                .map(|worker| worker.url.as_str())
                .collect();
            BedWorkers::Pairs {
                prefills: &prefills,
                decodes: &decodes,
            }
        } else {
            regular = self
                .workers
                .iter()
                .map(|worker| worker.url.as_str())
                .collect();
            BedWorkers::Regular(&regular)
        };
        let mut command = Command::new(program);
        command.arg("launch");
        if self.controller.is_some() {
            command.env("HOSTNAME", GATEWAY_HOST);
        } else if debug_ring_logs(&cell.gateway.args) {
            for name in LOG_OVERRIDES {
                command.env_remove(name);
            }
        }
        each_bed_flag(
            &spec,
            ports,
            self.controller
                .as_ref()
                .map(|controller| controller.address.as_str()),
            bed_workers,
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

/// The worker flags a standalone gateway receives at start: one regular list
/// or disaggregated prefill and decode lists.
#[derive(Clone, Copy)]
enum BedWorkers<'a> {
    Regular(&'a [&'a str]),
    Pairs {
        prefills: &'a [(&'a str, Option<u16>)],
        decodes: &'a [&'a str],
    },
}

/// Emits every gateway flag the bed sets itself, in command order: the flag,
/// any other CLI word the gateway reads as the same setting, and its values.
/// Both `Bed::launch` and `owned_flags` read from here so they cannot drift.
/// The cell's `harness` flags come with no other words: `owned_flags` leaves
/// them out, and `Cell::check` refuses them, and theirs, from `HarnessFlag`.
fn each_bed_flag<'a>(
    spec: &'a Path,
    ports: (u16, u16),
    controller: Option<&'a str>,
    workers: BedWorkers<'a>,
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
            match workers {
                BedWorkers::Regular(urls) => {
                    let urls: Vec<&OsStr> = urls.iter().map(OsStr::new).collect();
                    emit("--worker-urls", &[], &urls);
                }
                BedWorkers::Pairs { prefills, decodes } => {
                    emit("--pd-disaggregation", &[], &[]);
                    for &(url, bootstrap_port) in prefills {
                        if let Some(port) = bootstrap_port {
                            let port = port.to_string();
                            emit("--prefill", &[], &[OsStr::new(url), port.as_ref()]);
                        } else {
                            emit("--prefill", &[], &[OsStr::new(url)]);
                        }
                    }
                    for &url in decodes {
                        emit("--decode", &[], &[OsStr::new(url)]);
                    }
                }
            }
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
    let sample_pairs = BedWorkers::Pairs {
        prefills: &[("", Some(1))],
        decodes: &[""],
    };
    for (controller, workers) in [
        (None, BedWorkers::Regular(&[])),
        (None, sample_pairs),
        (Some(""), BedWorkers::Regular(&[])),
    ] {
        each_bed_flag(
            Path::new(""),
            (0, 0),
            controller,
            workers,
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
pub(super) fn all_healthy(list: &str, urls: &[String]) -> bool {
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

/// Whether `args` turns on text debug logging for the gateway, so its log
/// records each hash-ring fill.
fn debug_ring_logs(args: &[String]) -> bool {
    let mut level = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--log-json" || arg.starts_with("--log-json=") {
            return false;
        }
        if arg == "--log-level" {
            level = iter.next().map(String::as_str);
        } else if let Some(value) = arg.strip_prefix("--log-level=") {
            level = Some(value);
        }
    }
    level == Some("debug")
}

/// The `(model_id, worker_count)` pairs of `urls` as the gateway's `/workers`
/// response `list` reports them, plus the model-less ring over every worker.
fn ring_targets(list: &str, urls: &[String]) -> Vec<(String, usize)> {
    let Ok(list) = serde_json::from_str::<Value>(list) else {
        return Vec::new();
    };
    let mut counts = BTreeMap::<String, usize>::new();
    let mut wildcards = 0usize;
    for url in urls {
        let Some(row) = rows(&list).find(|row| row["url"] == url.as_str()) else {
            continue;
        };
        let mut models = BTreeSet::<&str>::new();
        if let Some(cards) = row["models"].as_array() {
            for card in cards {
                if let Some(id) = card["id"].as_str().filter(|id| !id.is_empty()) {
                    models.insert(id);
                }
            }
        }
        if models.is_empty() {
            if let Some(id) = row["model_id"].as_str().filter(|id| !id.is_empty()) {
                models.insert(id);
            }
        }
        if models.is_empty() {
            wildcards += 1;
        } else {
            for id in models {
                *counts.entry(id.to_string()).or_default() += 1;
            }
        }
    }
    if wildcards > 0 {
        for count in counts.values_mut() {
            *count += wildcards;
        }
    }
    if !urls.is_empty() {
        counts.insert(UNKNOWN_MODEL.to_string(), urls.len());
    }
    counts.into_iter().collect()
}

/// The text log line `KeptRings::warm` writes once it fills a model's hash
/// ring for `workers` workers (trailing space excludes longer worker counts).
fn ring_filled_event(model_id: &str, workers: usize) -> String {
    format!("Filled the hash ring model_id={model_id:?} workers={workers} ")
}

#[cfg(test)]
#[path = "../../tests/unit/bed/gateway/tests.rs"]
mod tests;
