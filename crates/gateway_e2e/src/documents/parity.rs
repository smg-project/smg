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
    bed::{
        self, name_of_url, ports::Source, post_load, Ports, Program, HANDED, HOST, LOAD_READ_MS,
    },
    cell::is_plain_name,
    files, http,
    script::{self, CHAT, MODEL, ROUTED_WORKER},
};

const START_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const POLL: Duration = Duration::from_millis(50);
// On `--runtime-worker-threads 1` the monitor asks an engine again only after publishing its
// answer, so the 2nd `/v1/loads` call counted after `/workers` (the 3rd after a mid-run POST) means
// it published, yielded, and Grand Central's woken `keep_loads` task ran.
const STARTUP_LOAD_POLLS: u64 = 2;
const UPDATE_LOAD_POLLS: u64 = 3;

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
    loads: BTreeMap<String, Value>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default = "default_prompt")]
    prompt: String,
    #[serde(default = "ok_status")]
    status: u16,
    #[serde(default)]
    worker: Option<String>,
    #[serde(default)]
    error_code: Option<String>,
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

fn normalize_rank0_load(load: &Value) -> Result<serde_json::Map<String, Value>> {
    let object = load.as_object().context("load must be a JSON object")?;
    let mut merged = serde_json::Map::new();
    for (key, value) in object {
        if key != "ranks" {
            merged.insert(key.clone(), value.clone());
        }
    }
    if let Some(ranks) = object.get("ranks") {
        let ranks = ranks
            .as_array()
            .context("`load.ranks` must be a JSON array")?;
        ensure!(
            ranks.len() == 1,
            "`load.ranks` must have one entry for single-rank parity workers, got {}",
            ranks.len()
        );
        let rank0 = ranks[0]
            .as_object()
            .context("`load.ranks[0]` must be a JSON object")?;
        for (key, value) in rank0 {
            merged.insert(key.clone(), value.clone());
        }
    }
    Ok(merged)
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
            if let Some(load) = &worker.load {
                normalize_rank0_load(load).with_context(|| format!("worker `{}`", worker.name))?;
            }
        }
        for request in &self.requests {
            for (worker, load) in &request.loads {
                ensure!(
                    names.contains(worker.as_str()),
                    "request sets load for unknown worker `{worker}`"
                );
                normalize_rank0_load(load)
                    .with_context(|| format!("request load for worker `{worker}`"))?;
            }
            if let Some(worker) = &request.worker {
                ensure!(
                    names.contains(worker.as_str()),
                    "request expects unknown worker `{worker}`"
                );
            }
            if let Some(code) = &request.error_code {
                ensure!(
                    !code.trim().is_empty(),
                    "request `error_code` must not be blank"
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

    fn has_loads(&self) -> bool {
        self.workers.iter().any(|worker| worker.load.is_some())
            || self.requests.iter().any(|req| !req.loads.is_empty())
    }
}

fn runtime_worker_threads_flag(flags: &[String]) -> Option<&str> {
    let mut args = flags.iter();
    while let Some(arg) = args.next() {
        if let Some(value) = arg.strip_prefix("--runtime-worker-threads=") {
            return Some(value);
        }
        if arg == "--runtime-worker-threads" {
            return args.next().map(String::as_str);
        }
    }
    None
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
    pub(super) error_code: Option<String>,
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
    source: &'a Source,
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
        if requests.iter().any(|req| !req.loads.is_empty()) {
            self.reset_loads().await?;
        }
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        let mut failed_ports = Vec::new();
        let (mut proc, gw_url, _ports) = loop {
            let ports = self.source.pick(2)?;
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
        let result = self
            .send_requests(&gw_url, requests, &mut proc, worker_procs)
            .await;
        proc.stop().await;
        result
    }

    async fn reset_loads(&self) -> Result<()> {
        for worker in &self.workers {
            if let Some(load) = &worker.load {
                post_load(&self.client, &worker.admin, &worker.listener, load).await?;
            } else {
                let url = format!("{}/admin/load/{}", worker.admin, worker.listener);
                let resp = self
                    .client
                    .delete(&url)
                    .timeout(http::CONTROL_TIMEOUT)
                    .send()
                    .await?;
                ensure!(
                    resp.status().is_success(),
                    "DELETE {url} returned {}",
                    resp.status()
                );
            }
        }
        Ok(())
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
        if runtime_worker_threads_flag(flags).is_none() {
            cmd.args(["--runtime-worker-threads", "1"]);
        }
        if let Some(spec) = spec {
            cmd.arg("--policy-spec").arg(spec);
        }
        cmd.args(flags);
        cmd.arg("--worker-urls")
            .args(self.workers.iter().map(|worker| worker.url.as_str()));
        let mut proc = Program::spawn(label.to_owned(), cmd, self.dir).await?;
        let gw_url = format!("http://{HOST}:{port}");
        if let Err(error) = self
            .wait_loads_ready(&gw_url, &self.workers, &mut proc, worker_procs, deadline)
            .await
        {
            proc.stop().await;
            return Err(error);
        }
        Ok((proc, gw_url))
    }

    async fn wait_loads_ready(
        &self,
        gw_url: &str,
        workers: &[RunningWorker],
        proc: &mut Program,
        worker_procs: &mut [Program],
        deadline: Instant,
    ) -> Result<()> {
        let url = format!("{gw_url}/workers");
        let mut blocked = format!("reading {url}");
        let waited = timeout_at(deadline.into(), async {
            loop {
                match http::get_json(&self.client, &url).await {
                    Ok(list) => match workers_not_ready_reason(&list, workers) {
                        None => return Ok::<(), anyhow::Error>(()),
                        Some(reason) => blocked = reason,
                    },
                    Err(error) => blocked = format!("reading {url}: {error:#}"),
                }
                bed::standing(slice::from_mut(proc))?;
                bed::standing(worker_procs)?;
                sleep(POLL).await;
            }
        })
        .await;
        match waited {
            Ok(inner) => inner?,
            Err(_) => bail!(
                "{} gateway did not observe healthy workers and loads: {blocked}\n{}",
                proc.name,
                proc.tail()
            ),
        }

        let targets: Vec<(&RunningWorker, u64)> = {
            let mut out = Vec::new();
            for worker in workers.iter().filter(|w| w.load.is_some()) {
                let target = http_load_count(&self.client, worker)
                    .await?
                    .saturating_add(STARTUP_LOAD_POLLS);
                out.push((worker, target));
            }
            out
        };
        if !targets.is_empty() {
            wait_load_polls(
                &self.client,
                gw_url,
                workers,
                &targets,
                proc,
                worker_procs,
                deadline,
            )
            .await?;
        }
        bed::standing(slice::from_mut(proc))?;
        bed::standing(worker_procs)
    }

    async fn send_requests(
        &self,
        gw_url: &str,
        requests: &[RequestSpec],
        proc: &mut Program,
        worker_procs: &mut [Program],
    ) -> Result<Vec<Answer>> {
        let endpoint = format!("{gw_url}{CHAT}");
        let mut active = self.workers.clone();
        let mut answers = Vec::new();
        let mut request_index = 0usize;
        for request in requests {
            if !request.loads.is_empty() {
                for (name, load) in &request.loads {
                    let worker = active
                        .iter_mut()
                        .find(|w| w.name == *name)
                        .with_context(|| format!("unknown worker `{name}`"))?;
                    post_load(&self.client, &worker.admin, &worker.listener, load).await?;
                    worker.load = Some(load.clone());
                }
                let mut targets = Vec::new();
                for worker in active.iter().filter(|w| w.load.is_some()) {
                    let target = http_load_count(&self.client, worker)
                        .await?
                        .saturating_add(UPDATE_LOAD_POLLS);
                    targets.push((worker, target));
                }
                wait_load_polls(
                    &self.client,
                    gw_url,
                    &active,
                    &targets,
                    proc,
                    worker_procs,
                    Instant::now() + START_TIMEOUT,
                )
                .await
                .with_context(|| format!("waiting for loads before request {request_index}"))?;
            }
            let body = json!({
                "model": MODEL,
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
                    .get(ROUTED_WORKER)
                    .and_then(|val| val.to_str().ok())
                    .map(|raw| {
                        name_of_url(
                            self.workers
                                .iter()
                                .map(|worker| (worker.name.as_str(), worker.url.as_str())),
                            raw,
                        )
                        .unwrap_or(raw)
                        .to_owned()
                    });
                let text = response.text().await?;
                let error_code = script::error_code(&text);
                answers.push(Answer {
                    status,
                    worker: routed,
                    error_code,
                });
                request_index += 1;
            }
        }
        Ok(answers)
    }
}

pub(super) async fn wait_load_polls(
    client: &Client,
    gw_url: &str,
    workers: &[RunningWorker],
    targets: &[(&RunningWorker, u64)],
    proc: &mut Program,
    worker_procs: &mut [Program],
    deadline: Instant,
) -> Result<()> {
    let url = format!("{gw_url}/workers");
    let mut blocked = "waiting for follow-up /v1/loads polls".to_owned();
    let waited = timeout_at(deadline.into(), async {
        loop {
            let mut all_advanced = true;
            for &(worker, min_polls) in targets {
                match http_load_count(client, worker).await {
                    Ok(now) if now >= min_polls => {}
                    Ok(now) => {
                        blocked = format!(
                            "`{}` answered {now} of {min_polls} /v1/loads polls",
                            worker.name
                        );
                        all_advanced = false;
                        break;
                    }
                    Err(error) => {
                        blocked = format!(
                            "reading `{}`'s /v1/loads polls: {error:#}",
                            worker.name
                        );
                        all_advanced = false;
                        break;
                    }
                }
            }
            if all_advanced {
                match http::get_json(client, &url).await {
                    Ok(list) => match workers_not_ready_reason(&list, workers) {
                        None => return Ok::<(), anyhow::Error>(()),
                        Some(reason) => {
                            blocked = format!(
                                "follow-up /v1/loads polls completed, but /workers does not show stated loads: {reason}"
                            );
                        }
                    },
                    Err(error) => {
                        blocked = format!(
                            "follow-up /v1/loads polls completed, but reading {url} failed: {error:#}"
                        );
                    }
                }
            }
            bed::standing(slice::from_mut(proc))?;
            bed::standing(worker_procs)?;
            sleep(POLL).await;
        }
    })
    .await;
    match waited {
        Ok(inner) => inner?,
        Err(_) => bail!("{} gateway: {blocked}\n{}", proc.name, proc.tail()),
    }
    bed::standing(slice::from_mut(proc))?;
    bed::standing(worker_procs)
}

async fn http_load_count(client: &Client, worker: &RunningWorker) -> Result<u64> {
    let url = format!("{}/admin/ops/all", worker.admin);
    let ops = http::get_json(client, &url).await?;
    let count = bed::rows(&ops)
        .find(|row| row["worker"] == worker.listener.as_str())
        .and_then(|row| row["calls"]["http_load"].as_u64());
    count.with_context(|| format!("{url} states no http_load count for {}", worker.listener))
}

pub(super) async fn check(
    gateway: &Path,
    mock_worker: &Path,
    dir: &Path,
    flags: &[String],
    printed_spec: &Path,
    decisions: &Decisions,
) -> Result<()> {
    check_from(
        gateway,
        mock_worker,
        dir,
        flags,
        printed_spec,
        decisions,
        &Source::Handed(&HANDED),
    )
    .await
}

pub(super) async fn check_from(
    gateway: &Path,
    mock_worker: &Path,
    dir: &Path,
    flags: &[String],
    printed_spec: &Path,
    decisions: &Decisions,
    source: &Source,
) -> Result<()> {
    if decisions.has_loads() {
        if let Some(threads) = runtime_worker_threads_flag(flags) {
            ensure!(
                threads == "1",
                "decision parity with stated loads requires `--runtime-worker-threads 1`, got `{threads}`"
            );
        }
    }
    let client = http::client()?;
    let mut worker_bed =
        start_workers(&client, mock_worker, dir, &decisions.workers, source).await?;
    let runner = Runner {
        client,
        gateway,
        dir,
        workers: worker_bed.workers.clone(),
        source,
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
    source: &Source,
) -> Result<WorkerBed> {
    let deadline = Instant::now() + START_TIMEOUT;
    let mut tries = 1;
    let mut failed_ports = Vec::new();
    loop {
        let ports = source.pick(specs.len() * 2)?;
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
            procs.push(Program::spawn(format!("worker-{}", spec.name), cmd, dir).await?);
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
                post_load(client, &worker.admin, &worker.listener, load).await?;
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

fn workers_not_ready_reason(list: &Value, workers: &[RunningWorker]) -> Option<String> {
    for worker in workers {
        let Some(row) = bed::rows(list)
            .find(|row| row["url"] == worker.url.as_str() && row["is_healthy"] == true)
        else {
            return Some(format!(
                "worker `{}` ({}) is not healthy in /workers",
                worker.name, worker.url
            ));
        };
        let Some(load) = &worker.load else {
            continue;
        };
        let Ok(expected) = normalize_rank0_load(load) else {
            return Some(format!("worker `{}` has invalid stated load", worker.name));
        };
        let Some(first) = row["engine_load"]["loads"]
            .as_array()
            .and_then(|loads| loads.first())
        else {
            return Some(format!(
                "worker `{}` has no engine_load in /workers",
                worker.name
            ));
        };
        for (key, want) in &expected {
            let matches = match want {
                Value::Number(num) => match (num.as_i64(), first[key].as_i64()) {
                    (Some(a), Some(b)) => a == b,
                    _ => match (num.as_f64(), first[key].as_f64()) {
                        (Some(a), Some(b)) => (a - b).abs() < 1e-6,
                        _ => false,
                    },
                },
                _ => &first[key] == want,
            };
            if !matches {
                return Some(format!(
                    "worker `{}` field `{key}` is {} in /workers, expected {want}",
                    worker.name, first[key]
                ));
            }
        }
    }
    None
}

#[cfg(test)]
pub(super) fn workers_ready(list: &Value, workers: &[RunningWorker]) -> bool {
    workers_not_ready_reason(list, workers).is_none()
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
                    "request {index}: flags decided (status {}, worker {:?}, error_code {:?}), printed spec decided (status {}, worker {:?}, error_code {:?})",
                    flag.status,
                    flag.worker,
                    flag.error_code,
                    spec.status,
                    spec.worker,
                    spec.error_code
                );
            }
            ensure!(
                flag.status == request.status,
                "request {index}: expected status {}, got {} (worker {:?}, error_code {:?})",
                request.status,
                flag.status,
                flag.worker,
                flag.error_code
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
            } else if request.status >= 400 {
                ensure!(
                    flag.worker.is_none(),
                    "request {index}: expected no routed worker on status {}, got {:?}",
                    flag.status,
                    flag.worker
                );
            }
            if let Some(expected) = &request.error_code {
                ensure!(
                    flag.error_code.as_deref() == Some(expected.as_str()),
                    "request {index}: expected error_code `{expected}`, got {:?}",
                    flag.error_code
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
            .map(|ans| {
                json!({
                    "status": ans.status,
                    "worker": ans.worker,
                    "error_code": ans.error_code,
                })
            })
            .collect()
    };
    let report = json!({
        "flags": format(from_flags),
        "spec": format(from_spec),
    });
    let text = serde_json::to_string_pretty(&report)?;
    files::publish(&dir.join("decisions.json"), text.as_bytes())
}
