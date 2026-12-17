//! Checks that routing flags and the policy spec printed by `--print-policy-spec`
//! produce identical placement decisions on real mock workers.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    path::Path,
    slice,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::{
    process::Command,
    time::{sleep, timeout_at},
};

use crate::{
    bed::{self, Ports, Program, HANDED, HOST},
    cell::is_plain_name,
    files, http,
};

const START_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const POLL: Duration = Duration::from_millis(50);
const LOAD_READ_MS: &str = "100";
const ROUTED_WORKER_HEADER: &str = "x-smg-routed-worker-id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Decisions {
    workers: Vec<WorkerSpec>,
    requests: Vec<RequestSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerSpec {
    name: String,
    #[serde(default)]
    load: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestSpec {
    #[serde(default = "one")]
    count: NonZeroUsize,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default = "default_prompt")]
    prompt: String,
    #[serde(default = "ok_status")]
    status: u16,
    #[serde(default)]
    worker: Option<String>,
}

fn one() -> NonZeroUsize {
    NonZeroUsize::MIN
}

fn default_prompt() -> String {
    "hi".to_owned()
}

const fn ok_status() -> u16 {
    200
}

impl Decisions {
    pub(super) fn validate(self) -> Result<Self> {
        ensure!(
            !self.workers.is_empty(),
            "`decisions.workers` needs at least one worker"
        );
        ensure!(
            !self.requests.is_empty(),
            "`decisions.requests` needs at least one request"
        );
        let mut names = BTreeSet::new();
        for worker in &self.workers {
            ensure!(
                is_plain_name(&worker.name),
                "worker name `{}` must use lowercase letters, digits and dashes",
                worker.name
            );
            ensure!(
                names.insert(worker.name.as_str()),
                "duplicate worker name `{}`",
                worker.name
            );
            ensure!(
                worker.load.as_ref().is_none_or(Value::is_object),
                "worker `{}` load must be a JSON object",
                worker.name
            );
        }
        for request in &self.requests {
            if let Some(worker) = &request.worker {
                ensure!(
                    names.contains(worker.as_str()),
                    "request expects unknown worker `{worker}`"
                );
            }
            for header in request.headers.keys() {
                ensure!(!header.trim().is_empty(), "request header name is empty");
            }
        }
        Ok(self)
    }

    fn total_requests(&self) -> usize {
        self.requests.iter().map(|req| req.count.get()).sum()
    }
}

#[derive(Clone)]
pub(super) struct RunningWorker {
    pub(super) name: String,
    pub(super) url: String,
    pub(super) admin: String,
    pub(super) listener: String,
    pub(super) load: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Answer {
    pub(super) status: u16,
    pub(super) worker: Option<String>,
}

struct WorkerBed {
    workers: Vec<RunningWorker>,
    procs: Vec<Program>,
    _ports: Ports,
}

impl WorkerBed {
    async fn stop(mut self) {
        bed::stop_all(&mut self.procs).await;
    }
}

struct Runner<'a> {
    client: Client,
    gateway: &'a Path,
    dir: &'a Path,
    workers: Vec<RunningWorker>,
}

impl Runner<'_> {
    async fn run_gateway(
        &self,
        label: &str,
        flags: &[String],
        spec: Option<&Path>,
        requests: &[RequestSpec],
        worker_procs: &mut [Program],
    ) -> Result<Vec<Answer>> {
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        let mut failed_ports = Vec::new();
        let (proc, gw_url, _ports) = loop {
            let ports = HANDED.pick(2)?;
            match self
                .start_gateway_once(label, &ports, flags, spec, worker_procs, deadline)
                .await
            {
                Ok((proc, gw_url)) => break (proc, gw_url, ports),
                Err(error) if bed::try_again(&error, tries, deadline) => {
                    failed_ports.push(ports);
                    tries += 1;
                }
                Err(error) => return Err(error),
            }
        };
        drop(failed_ports);
        let result = self.send_requests(&gw_url, requests).await;
        proc.stop().await;
        result
    }

    async fn start_gateway_once(
        &self,
        label: &str,
        ports: &Ports,
        flags: &[String],
        spec: Option<&Path>,
        worker_procs: &mut [Program],
        deadline: Instant,
    ) -> Result<(Program, String)> {
        let [port, metrics_port] = ports.numbers() else {
            bail!("expected 2 gateway ports");
        };
        let mut cmd = Command::new(self.gateway);
        cmd.env_clear().args([
            "launch",
            "--host",
            HOST,
            "--port",
            &port.to_string(),
            "--prometheus-host",
            HOST,
            "--prometheus-port",
            &metrics_port.to_string(),
            "--grand-central",
            "on",
            "--debug-headers",
            "--load-monitor-interval-ms",
            LOAD_READ_MS,
        ]);
        if let Some(spec) = spec {
            cmd.arg("--policy-spec").arg(spec);
        }
        cmd.args(flags);
        cmd.arg("--worker-urls")
            .args(self.workers.iter().map(|worker| worker.url.as_str()));
        let mut proc = Program::spawn(label.to_owned(), cmd, self.dir)?;
        let gw_url = format!("http://{HOST}:{port}");
        if let Err(error) = self
            .wait_ready(&gw_url, &mut proc, worker_procs, deadline)
            .await
        {
            proc.stop().await;
            return Err(error);
        }
        Ok((proc, gw_url))
    }

    async fn wait_ready(
        &self,
        gw_url: &str,
        proc: &mut Program,
        worker_procs: &mut [Program],
        deadline: Instant,
    ) -> Result<()> {
        let url = format!("{gw_url}/workers");
        timeout_at(deadline.into(), async {
            loop {
                if let Ok(list) = http::get_json(&self.client, &url).await {
                    if workers_ready(&list, &self.workers) {
                        return Ok::<(), anyhow::Error>(());
                    }
                }
                bed::standing(slice::from_mut(proc))?;
                bed::standing(worker_procs)?;
                sleep(POLL).await;
            }
        })
        .await
        .with_context(|| {
            format!(
                "{} gateway did not observe healthy workers and loads\n{}",
                proc.name,
                proc.tail()
            )
        })??;
        bed::standing(slice::from_mut(proc))?;
        bed::standing(worker_procs)
    }

    async fn send_requests(&self, gw_url: &str, requests: &[RequestSpec]) -> Result<Vec<Answer>> {
        let endpoint = format!("{gw_url}/v1/chat/completions");
        let mut answers = Vec::new();
        for request in requests {
            let body = json!({
                "model": "mock-model",
                "messages": [{ "role": "user", "content": request.prompt }],
            });
            for _ in 0..request.count.get() {
                let mut builder = http::with_json(self.client.post(&endpoint), &body);
                for (name, value) in &request.headers {
                    builder = builder.header(name, value);
                }
                let response = builder
                    .timeout(REQUEST_TIMEOUT)
                    .send()
                    .await
                    .with_context(|| format!("POST {endpoint}"))?;
                let status = response.status().as_u16();
                let routed = response
                    .headers()
                    .get(ROUTED_WORKER_HEADER)
                    .and_then(|val| val.to_str().ok())
                    .map(|raw| {
                        let trimmed = raw.trim_end_matches('/');
                        self.workers
                            .iter()
                            .find(|worker| worker.url == trimmed)
                            .map_or_else(|| raw.to_owned(), |worker| worker.name.clone())
                    });
                let _ = response.bytes().await?;
                answers.push(Answer {
                    status,
                    worker: routed,
                });
            }
        }
        Ok(answers)
    }
}

pub(super) async fn check(
    gateway: &Path,
    mock_worker: &Path,
    dir: &Path,
    flags: &[String],
    printed_spec: &Path,
    decisions: &Decisions,
) -> Result<()> {
    let client = http::client()?;
    let mut worker_bed = start_workers(&client, mock_worker, dir, &decisions.workers).await?;
    let runner = Runner {
        client,
        gateway,
        dir,
        workers: worker_bed.workers.clone(),
    };
    let outcome = async {
        let from_flags = runner
            .run_gateway(
                "flags",
                flags,
                None,
                &decisions.requests,
                &mut worker_bed.procs,
            )
            .await
            .context("running gateway with flags")?;
        let from_spec = runner
            .run_gateway(
                "spec",
                &[],
                Some(printed_spec),
                &decisions.requests,
                &mut worker_bed.procs,
            )
            .await
            .context("running gateway with printed spec")?;
        compare(dir, decisions, &from_flags, &from_spec)
    }
    .await;
    worker_bed.stop().await;
    outcome
}

async fn start_workers(
    client: &Client,
    mock_worker: &Path,
    dir: &Path,
    specs: &[WorkerSpec],
) -> Result<WorkerBed> {
    let deadline = Instant::now() + START_TIMEOUT;
    let mut tries = 1;
    let mut failed_ports = Vec::new();
    loop {
        let ports = HANDED.pick(specs.len() * 2)?;
        match start_workers_once(client, mock_worker, dir, specs, ports, deadline).await {
            Ok(bed) => return Ok(bed),
            Err((error, ports)) if bed::try_again(&error, tries, deadline) => {
                failed_ports.push(ports);
                tries += 1;
            }
            Err((error, _)) => return Err(error),
        }
    }
}

async fn start_workers_once(
    client: &Client,
    mock_worker: &Path,
    dir: &Path,
    specs: &[WorkerSpec],
    ports: Ports,
    deadline: Instant,
) -> std::result::Result<WorkerBed, (anyhow::Error, Ports)> {
    let mut procs = Vec::with_capacity(specs.len());
    let mut workers = Vec::with_capacity(specs.len());
    let (pairs, _) = ports.numbers().as_chunks::<2>();
    let started = async {
        for (spec, &[port, admin_port]) in specs.iter().zip(pairs) {
            let mut cmd = Command::new(mock_worker);
            cmd.env_clear().args([
                "--host",
                HOST,
                "--http-base-port",
                &port.to_string(),
                "--http-count",
                "1",
                "--admin-port",
                &admin_port.to_string(),
            ]);
            procs.push(Program::spawn(format!("worker-{}", spec.name), cmd, dir)?);
            workers.push(RunningWorker {
                name: spec.name.clone(),
                url: format!("http://{HOST}:{port}"),
                admin: format!("http://{HOST}:{admin_port}"),
                listener: format!("http:{port}"),
                load: spec.load.clone(),
            });
        }
        for worker in &workers {
            wait_worker_ready(client, worker, &mut procs, deadline).await?;
        }
        bed::standing(&mut procs)?;
        for worker in &workers {
            if let Some(load) = &worker.load {
                let url = format!("{}/admin/load/{}", worker.admin, worker.listener);
                http::post_json(client, &url, load).await?;
            }
        }
        Ok(())
    }
    .await;
    match started {
        Ok(()) => Ok(WorkerBed {
            workers,
            procs,
            _ports: ports,
        }),
        Err(error) => {
            bed::stop_all(&mut procs).await;
            Err((error, ports))
        }
    }
}

pub(super) async fn wait_worker_ready(
    client: &Client,
    worker: &RunningWorker,
    procs: &mut [Program],
    deadline: Instant,
) -> Result<()> {
    let ops = format!("{}/admin/ops/all", worker.admin);
    let health = format!("{}/health", worker.url);
    timeout_at(deadline.into(), async {
        loop {
            let listed = http::get_text(client, &ops)
                .await
                .is_ok_and(|body| bed::worker_lists(&body, &worker.listener));
            if listed && http::get_text(client, &health).await.is_ok() {
                return Ok::<(), anyhow::Error>(());
            }
            bed::standing(procs)?;
            sleep(POLL).await;
        }
    })
    .await
    .with_context(|| {
        let logs: Vec<String> = procs.iter().map(Program::tail).collect();
        format!(
            "worker `{}` did not answer {health}\n{}",
            worker.name,
            logs.join("\n")
        )
    })??;
    bed::standing(procs)
}

fn workers_ready(list: &Value, workers: &[RunningWorker]) -> bool {
    let Some(rows) = list
        .get("workers")
        .and_then(Value::as_array)
        .or_else(|| list.as_array())
    else {
        return false;
    };
    workers.iter().all(|worker| {
        let Some(row) = rows
            .iter()
            .find(|row| row["url"] == worker.url.as_str() && row["is_healthy"] == true)
        else {
            return false;
        };
        let Some(expected) = worker.load.as_ref().and_then(Value::as_object) else {
            return true;
        };
        let Some(first) = row["engine_load"]["loads"]
            .as_array()
            .and_then(|loads| loads.first())
        else {
            return false;
        };
        expected.iter().all(|(key, want)| match want {
            Value::Number(num) => match (num.as_i64(), first[key].as_i64()) {
                (Some(a), Some(b)) => a == b,
                _ => match (num.as_f64(), first[key].as_f64()) {
                    (Some(a), Some(b)) => (a - b).abs() < 1e-6,
                    _ => false,
                },
            },
            _ => &first[key] == want,
        })
    })
}

pub(super) fn compare(
    dir: &Path,
    decisions: &Decisions,
    from_flags: &[Answer],
    from_spec: &[Answer],
) -> Result<()> {
    let total = decisions.total_requests();
    ensure!(
        from_flags.len() == total && from_spec.len() == total,
        "expected {total} answers, got {} from flags and {} from spec",
        from_flags.len(),
        from_spec.len()
    );
    let mut index = 0usize;
    for request in &decisions.requests {
        for _ in 0..request.count.get() {
            let (flag, spec) = (&from_flags[index], &from_spec[index]);
            if flag != spec {
                write_decisions(dir, from_flags, from_spec)?;
                bail!(
                    "request {index}: flags decided (status {}, worker {:?}), printed spec decided (status {}, worker {:?})",
                    flag.status,
                    flag.worker,
                    spec.status,
                    spec.worker
                );
            }
            ensure!(
                flag.status == request.status,
                "request {index}: expected status {}, got {} (worker {:?})",
                request.status,
                flag.status,
                flag.worker
            );
            if let Some(expected) = &request.worker {
                ensure!(
                    flag.worker.as_deref() == Some(expected.as_str()),
                    "request {index}: expected worker `{expected}`, got {:?}",
                    flag.worker
                );
            } else if (200..300).contains(&request.status) {
                ensure!(
                    flag.worker
                        .as_deref()
                        .is_some_and(|name| decisions.workers.iter().any(|w| w.name == name)),
                    "request {index}: expected a known routed worker on status {}, got {:?}",
                    flag.status,
                    flag.worker
                );
            }
            index += 1;
        }
    }
    Ok(())
}

fn write_decisions(dir: &Path, from_flags: &[Answer], from_spec: &[Answer]) -> Result<()> {
    let format = |answers: &[Answer]| -> Vec<Value> {
        answers
            .iter()
            .map(|ans| json!({ "status": ans.status, "worker": ans.worker }))
            .collect()
    };
    let report = json!({
        "flags": format(from_flags),
        "spec": format(from_spec),
    });
    let text = serde_json::to_string_pretty(&report)?;
    files::publish(&dir.join("decisions.json"), text.as_bytes())
}
