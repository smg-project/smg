use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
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

/// Equals `smg_worker::UNKNOWN_MODEL_ID`, the key of the ring the gateway warms over every worker.
const UNKNOWN_MODEL: &str = "unknown";

/// Environment variables that override `--log-level debug` or inject ANSI
/// escapes into the gateway's text log file.
const LOG_OVERRIDES: [&str; 3] = ["RUST_LOG", "FORCE_COLOR", "CLICOLOR_FORCE"];

pub(crate) const LOAD_READ_MS: &str = "100";

/// `HOSTNAME` exported to gateways under a controller so same-port restarts keep `$HOSTNAME-$port`.
pub(super) const GATEWAY_HOST: &str = "gateway-e2e";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Gateway {
    pub(super) name: String,
    pub(super) url: String,
    pub(super) metrics: String,
    pub(super) ports: (u16, u16),
    pub(super) alive: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Load {
    pub running: u64,
    pub waiting: u64,
}

impl Bed {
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
            .flat_map(|worker| worker.expected_urls(&cell.gateway.args))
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

    pub fn gateway_names(&self) -> Vec<String> {
        self.gateways
            .iter()
            .map(|gateway| gateway.name.clone())
            .collect()
    }

    pub(crate) fn gateway_alive(&self, name: &str) -> Option<bool> {
        self.gateways
            .iter()
            .find_map(|g| (g.name == name).then_some(g.alive))
    }

    pub async fn kill_gateway(&mut self, name: &str) -> Result<()> {
        self.kill_gateway_flag(name, None).await
    }

    pub(crate) async fn kill_gateway_flag(
        &mut self,
        name: &str,
        killing: Option<&AtomicBool>,
    ) -> Result<()> {
        let idx = self.gateway_index(name)?;
        let at = self
            .programs
            .iter()
            .position(|program| program.name == name)
            .ok_or_else(|| anyhow!("the bed has no running program `{name}`"))?;
        let program = &mut self.programs[at];
        if let Some(status) = program.try_wait()? {
            bail!(
                "the gateway `{name}` exited unexpectedly before kill ({status})\n{}",
                program.tail()
            );
        }
        if let Some(flag) = killing {
            flag.store(true, Ordering::Release);
        }
        if let Err(err) = program
            .child
            .start_kill()
            .with_context(|| format!("stopping `{name}`"))
        {
            if let Some(flag) = killing {
                flag.store(false, Ordering::Release);
            }
            return Err(err);
        }
        self.gateways[idx].alive = false;
        self.reap_program(at, true).await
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
            .flat_map(|w| w.expected_urls(&cell.gateway.args))
            .collect();
        let grpc = urls.iter().any(|u| u.starts_with("grpc:"));
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let end = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            let ports = if new_ports {
                let p = self.ports.pick_more(2)?;
                (p[0], p[1])
            } else {
                self.gateways[idx].ports
            };
            let cmd = self.launch(&self.paths.gateway, &cell, &dir, ports);
            let url = format!("http://{HOST}:{}", ports.0);
            self.spawn(name.to_string(), cmd, &dir).await?;
            match self
                .until_serves(&client, &url, &urls, grpc, None, end)
                .await
                .and_then(|()| self.standing())
            {
                Ok(()) => {
                    let g = &mut self.gateways[idx];
                    g.ports = ports;
                    g.url = url;
                    g.metrics = format!("http://{HOST}:{}/metrics", ports.1);
                    g.alive = true;
                    return Ok(());
                }
                Err(err) if try_again(&err, tries, end) => {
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

    pub fn controller_name(&self) -> Option<&str> {
        self.controller
            .as_ref()
            .map(|controller| controller.name.as_str())
    }

    pub fn gateway(&self, name: Option<&str>) -> Result<&str> {
        Ok(&self.gateway_named(name)?.url)
    }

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
        let encodes: Vec<(&str, Option<u16>)>;
        let prefills: Vec<(&str, Option<u16>)>;
        let decodes: Vec<&str>;
        let bed_workers = if disaggregated {
            encodes = self
                .workers
                .iter()
                .filter(|w| w.role() == cell::Role::Encode)
                .map(|w| (w.url.as_str(), w.place.bootstrap_port))
                .collect();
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
                encodes: &encodes,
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

    pub async fn load_read(
        &self,
        client: &Client,
        of: Option<&str>,
        worker: &Worker,
    ) -> Result<Option<Load>> {
        let list = http::get_json(client, &format!("{}/workers", self.gateway(of)?)).await?;
        Ok(load_of(&list, &worker.url))
    }
}

#[derive(Clone, Copy)]
enum BedWorkers<'a> {
    Regular(&'a [&'a str]),
    Pairs {
        encodes: &'a [(&'a str, Option<u16>)],
        prefills: &'a [(&'a str, Option<u16>)],
        decodes: &'a [&'a str],
    },
}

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
                BedWorkers::Pairs {
                    encodes,
                    prefills,
                    decodes,
                } => {
                    let mode = if encodes.is_empty() {
                        "--pd-disaggregation"
                    } else {
                        "--epd-disaggregation"
                    };
                    emit(mode, &[], &[]);
                    for (flag, nodes) in [("--encode", encodes), ("--prefill", prefills)] {
                        for &(url, bootstrap_port) in nodes {
                            if let Some(port) = bootstrap_port {
                                let port = port.to_string();
                                emit(flag, &[], &[OsStr::new(url), port.as_ref()]);
                            } else {
                                emit(flag, &[], &[OsStr::new(url)]);
                            }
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

pub(crate) fn owned_flags() -> Vec<(&'static str, &'static [&'static str])> {
    let mut flags = Vec::new();
    let pair = |encodes| BedWorkers::Pairs {
        encodes,
        prefills: &[("", Some(1))],
        decodes: &[""],
    };
    for (controller, workers) in [
        (None, BedWorkers::Regular(&[])),
        (None, pair(&[])),
        (None, pair(&[("", Some(1))])),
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

pub(super) fn all_healthy(list: &str, urls: &[String]) -> bool {
    serde_json::from_str::<Value>(list).is_ok_and(|list| {
        list["workers"].is_array()
            && urls.iter().all(|url| {
                rows(&list).any(|row| row["url"] == url.as_str() && row["is_healthy"] == true)
            })
    })
}

/// A gRPC worker's load counts only from its push, since the gateway's fallback poll states the
/// same load.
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

/// The line `KeptRings::warm` logs once it fills a model's hash ring; the trailing space excludes
/// longer worker counts.
fn ring_filled_event(model_id: &str, workers: usize) -> String {
    format!("Filled the hash ring model_id={model_id:?} workers={workers} ")
}

#[cfg(test)]
#[path = "../../tests/unit/bed/gateway/tests.rs"]
mod tests;
