//! The programs of one cell: its mock workers and the gateway in front of
//! them.
//!
//! Each program is a process of its own on free loopback ports, with its
//! output in a file of the cell's run folder. The workers start first, then
//! the gateway with their addresses and the cell's spec. The bed is up once
//! the gateway reads every worker as healthy and answers ready, and every
//! program ends when the bed is stopped or dropped. A worker the cell
//! registers later is started with the others and handed to no gateway.

use std::{
    collections::BTreeSet,
    fs,
    io::ErrorKind,
    net::TcpListener,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{
    process::{Child, Command},
    time::{sleep, timeout_at},
};

use crate::{
    cell::{self, Loaded, ATTEMPTS, SPEC_FILE},
    files::{self, make_way},
    http, suite,
};

/// The file that marks a run folder as one the harness made.
pub(crate) const RUN_MARKER: &str = ".gateway-e2e-run";
/// The one line the marker file holds.
const RUN_MARKER_TEXT: &str =
    "a run folder of gateway-e2e: each run removes and writes its files\n";
/// Every program listens on loopback alone.
const HOST: &str = "127.0.0.1";
/// How long a bed may take to come up.
const START_TIMEOUT: Duration = Duration::from_secs(60);
/// The pause between two looks at a program that is coming up.
const POLL: Duration = Duration::from_millis(50);
/// How often a bed is started again where a program found its port taken:
/// a port is free when the harness picks it, and another process can take
/// it before the program binds it.
const START_TRIES: u32 = 3;
/// What a program's log says where its port was taken.
const PORT_TAKEN: &str = "Address already in use";
/// The async runtime threads of each program: a cell's traffic is small,
/// and a runtime thread for every core of a large machine is not.
const RUNTIME_THREADS: &str = "4";
/// How often the gateway reads its workers' load reports, in milliseconds:
/// a cell waits for a report to be read, so the read is frequent.
const LOAD_READ_MS: &str = "100";
/// What no program of a bed is handed of the harness's environment: the
/// proxy settings, and the settings by which a gateway asks its callers for
/// a key or a token. A gateway that took one of those there would shut its
/// worker list to the harness, which reads it with neither.
const NOT_HANDED: [&str; 15] = [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "SMG_API_KEY",
    "SMG_API_KEY_FILE",
    "SMG_TENANT_API_KEYS",
    "SMG_TENANT_API_KEYS_FILE",
    "CONTROL_PLANE_API_KEYS",
    "CONTROL_PLANE_API_KEYS_FILE",
    "JWT_ISSUER",
    "JWT_AUDIENCE",
    "JWT_JWKS_URI",
];

/// The ports handed to beds and not taken back. A port is free when it is
/// picked, and the program it is for binds it a moment later. Until then the
/// system may offer the same port again, and a bed that took it would answer
/// in the first one's place.
#[derive(Debug)]
struct Handed(Mutex<BTreeSet<u16>>);

/// The ports this process has handed to its beds.
static HANDED: Handed = Handed::new();

impl Handed {
    const fn new() -> Self {
        Self(Mutex::new(BTreeSet::new()))
    }

    /// `count` loopback ports that are free now, each a different one and
    /// none handed to a bed that still stands. Every port stays bound while
    /// the others are picked, and so does a port another bed holds, so that
    /// the system does not offer it twice.
    fn pick(&'static self, count: usize) -> Result<Ports> {
        // Declared first, so that a failure gives the ports back once the
        // lock below is let go.
        let mut ports = Ports {
            numbers: Vec::with_capacity(count),
            from: self,
        };
        let mut handed = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut listeners = Vec::new();
        while ports.numbers.len() < count {
            let listener = TcpListener::bind((HOST, 0)).context("binding a free loopback port")?;
            let port = listener.local_addr()?.port();
            if handed.insert(port) {
                ports.numbers.push(port);
            }
            listeners.push(listener);
        }
        Ok(ports)
    }
}

/// The ports handed to one bed. They go back when the bed is gone.
#[derive(Debug)]
struct Ports {
    numbers: Vec<u16>,
    /// Where they were handed, and where they go back.
    from: &'static Handed,
}

impl Drop for Ports {
    fn drop(&mut self) {
        let mut handed = self.from.0.lock().unwrap_or_else(PoisonError::into_inner);
        for port in &self.numbers {
            handed.remove(port);
        }
    }
}

/// The programs a cell runs.
#[derive(Debug, Clone)]
pub struct Programs {
    /// The gateway.
    pub gateway: PathBuf,
    /// The mock worker.
    pub mock_worker: PathBuf,
}

/// The whole path of the program file that stands at `path`. A bare name
/// handed on as it is written would be looked for on the search path, and
/// another program of that name could start in its place.
pub fn program(path: &Path) -> Result<PathBuf> {
    let whole = path.canonicalize().ok().filter(|whole| whole.is_file());
    whole.with_context(|| {
        let path = path.display();
        format!("no program at {path} (build it, or name it with its flag)")
    })
}

/// One mock worker of a bed that is up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worker {
    /// The cell's name of the worker.
    pub name: String,
    /// The address the gateway knows the worker by.
    pub url: String,
    /// The mock worker's admin API: its scripts and its own counts.
    admin: String,
    /// The worker's name in its own process, which the admin API calls it by.
    listener: String,
}

/// What a load report counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Load {
    /// The requests that run.
    pub running: u64,
    /// The requests that wait in the worker's own queue.
    pub waiting: u64,
}

/// One program of the bed.
struct Program {
    name: String,
    log: PathBuf,
    child: Child,
}

/// The programs of one cell, up.
pub struct Bed {
    /// The gateway's address.
    pub gateway: String,
    /// The address of the gateway's metrics page.
    pub metrics: String,
    /// The workers, in the cell's order.
    pub workers: Vec<Worker>,
    programs: Vec<Program>,
    /// The bed's ports. Nothing reads them: they are held here so that they
    /// go back when the bed is gone.
    _ports: Ports,
}

impl Bed {
    /// Starts the cell's programs under `dir`, the cell's run folder, and
    /// waits until the gateway reads every worker as healthy. A start that
    /// fails leaves no program behind. The run folder is the harness's own
    /// before any file in it is removed or written: see `own_run_folder`.
    /// The cell's own folder is refused first, by a message that says so.
    pub(crate) async fn start(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
    ) -> Result<Self> {
        ensure!(
            !suite::same(dir, &cell.dir)?,
            "the run folder {} is the folder of the cell {} itself",
            dir.display(),
            cell.name
        );
        // The cell's files were read at load (see `Loaded`). A start that
        // fails early shows no log of an earlier run as its own.
        own_run_folder(dir)?;
        for worker in &cell.cell.workers {
            make_way(&dir.join(format!("worker-{}.log", worker.name)))?;
        }
        make_way(&dir.join("gateway.log"))?;
        files::publish(&dir.join(SPEC_FILE), &cell.spec_text)?;
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            match Self::start_once(&cell.cell, programs, dir, client, deadline).await {
                Ok(bed) => return Ok(bed),
                Err(error) if try_again(&error, tries, deadline) => tries += 1,
                Err(error) => return Err(error),
            }
        }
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
            .args(self.at_start(cell))
            .args(&cell.gateway.args);
        command
    }

    /// The addresses of the workers the gateway starts with: all but those
    /// the cell registers later.
    fn at_start<'a>(&'a self, cell: &'a cell::Cell) -> impl Iterator<Item = &'a str> {
        let workers = self.workers.iter().zip(&cell.workers);
        workers
            .filter(|(_, written)| !written.later)
            .map(|(worker, _)| worker.url.as_str())
    }

    /// One start, by `deadline`. A failure drops the bed, which ends what
    /// had started.
    async fn start_once(
        cell: &cell::Cell,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        deadline: Instant,
    ) -> Result<Self> {
        let ports = HANDED.pick(2 * cell.workers.len() + 2)?;
        let mut numbers = ports.numbers.clone().into_iter();
        let mut port = || numbers.next().ok_or_else(|| anyhow!("too few free ports"));
        let (gateway_port, metrics_port) = (port()?, port()?);
        let mut bed = Self {
            gateway: format!("http://{HOST}:{gateway_port}"),
            metrics: format!("http://{HOST}:{metrics_port}/metrics"),
            workers: Vec::new(),
            programs: Vec::new(),
            _ports: ports,
        };
        for worker in &cell.workers {
            let (worker_port, admin_port) = (port()?, port()?);
            let command = mock_worker(&programs.mock_worker, worker, (worker_port, admin_port));
            bed.spawn(format!("worker-{}", worker.name), command, dir)?;
            bed.workers.push(Worker {
                name: worker.name.clone(),
                url: format!("http://{HOST}:{worker_port}"),
                admin: format!("http://{HOST}:{admin_port}"),
                listener: format!("http:{worker_port}"),
            });
        }
        for worker in bed.workers.clone() {
            // The admin API answers before the worker's own port does.
            for url in [
                format!("{}/admin/health", worker.admin),
                format!("{}/health", worker.url),
            ] {
                bed.until_ready(client, &url, deadline, |_| true).await?;
            }
        }
        let command = bed.launch(&programs.gateway, cell, dir, (gateway_port, metrics_port));
        bed.spawn("gateway".to_string(), command, dir)?;
        // The list is this bed's own gateway's when it names this bed's
        // workers: another process on the gateway's port would name others.
        let urls: Vec<String> = bed.at_start(cell).map(str::to_owned).collect();
        let workers = format!("{}/workers", bed.gateway);
        bed.until_ready(client, &workers, deadline, |list| all_healthy(list, &urls))
            .await?;
        // A spec can hold readiness past the workers' health: a load limit
        // waits for a first report of each worker.
        let readiness = format!("{}/readiness", bed.gateway);
        bed.until_ready(client, &readiness, deadline, |_| true)
            .await?;
        // An answer can come from another process that holds a port of this
        // bed: the bed is up only with every program of its own alive on
        // the ports it was given.
        bed.all_alive()?;
        bed.on_their_ports()?;
        Ok(bed)
    }

    /// Starts one program with its output in `<name>.log` of the run folder.
    fn spawn(&mut self, name: String, mut command: Command, dir: &Path) -> Result<()> {
        let log = dir.join(format!("{name}.log"));
        make_way(&log)?;
        let out =
            files::create_own_file(&log).with_context(|| format!("creating {}", log.display()))?;
        let err = out.try_clone()?;
        for name in NOT_HANDED {
            command.env_remove(name);
        }
        let child = command
            .env("TOKIO_WORKER_THREADS", RUNTIME_THREADS)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting {name}: {:?}", command.as_std().get_program()))?;
        self.programs.push(Program { name, log, child });
        Ok(())
    }

    /// Waits until `url` answers and `ready` takes the answer. It fails
    /// when a program has ended, or at `deadline`, the bed's time to come
    /// up, whatever a probe still on its way would answer.
    async fn until_ready(
        &mut self,
        client: &Client,
        url: &str,
        deadline: Instant,
        ready: impl Fn(&str) -> bool,
    ) -> Result<()> {
        let waited = timeout_at(deadline.into(), async {
            loop {
                if let Ok(answer) = http::get_text(client, url).await {
                    if ready(&answer) {
                        return Ok(());
                    }
                }
                self.all_alive()?;
                // A program can live on without a port it could not bind. The
                // bed is then started again at once, as for one that ended.
                self.on_their_ports()?;
                sleep(POLL).await;
            }
        })
        .await;
        waited.unwrap_or_else(|_| {
            let logs: Vec<String> = self.programs.iter().map(Program::tail).collect();
            bail!(
                "the bed was not up within {} s: {url} not ready\n{}",
                START_TIMEOUT.as_secs(),
                logs.join("\n")
            )
        })
    }

    /// Fails where a program's log says that a port it was given was taken.
    fn on_their_ports(&self) -> Result<()> {
        match self.programs.iter().find(|program| program.port_taken()) {
            Some(program) => bail!(
                "{} found a port taken ({PORT_TAKEN})\n{}",
                program.name,
                program.tail()
            ),
            None => Ok(()),
        }
    }

    /// Fails where a program of the bed has ended, with the end of its log.
    pub fn all_alive(&mut self) -> Result<()> {
        for program in &mut self.programs {
            if let Some(status) = program.child.try_wait()? {
                bail!("{} ended: {status}\n{}", program.name, program.tail());
            }
        }
        Ok(())
    }

    /// Ends every program, the gateway first, and waits for each to be gone.
    pub async fn stop(mut self) {
        for program in self.programs.iter_mut().rev() {
            // A program that has ended already is no failure of the stop.
            let _ = program.child.start_kill();
        }
        for program in &mut self.programs {
            let _ = program.child.wait().await;
        }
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

    /// What the gateway last read of a worker's load report, or `None`
    /// where it has read none yet.
    pub async fn load_read(&self, client: &Client, worker: &Worker) -> Result<Option<Load>> {
        let list = http::get_json(client, &format!("{}/workers", self.gateway)).await?;
        Ok(load_of(&list, &worker.url))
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

impl Program {
    /// Whether the program's log says that a port it was given was taken.
    fn port_taken(&self) -> bool {
        files::log_holds(&self.log, PORT_TAKEN)
    }

    /// The end of the program's log, for a failure's text.
    fn tail(&self) -> String {
        const LINES: usize = 20;
        const WIDTH: usize = 300;
        let text = files::log_end(&self.log);
        let lines: Vec<&str> = text.lines().collect();
        let tail: Vec<String> = lines
            .iter()
            .skip(lines.len().saturating_sub(LINES))
            .map(|line| line.chars().take(WIDTH).collect())
            .collect();
        format!(
            "-- the end of {} --\n{}",
            self.log.display(),
            tail.join("\n")
        )
    }
}

/// Whether a start that failed with `error` on its try `tries` is tried
/// again by `deadline`: where a program found its port taken.
fn try_again(error: &anyhow::Error, tries: u32, deadline: Instant) -> bool {
    tries < START_TRIES && Instant::now() < deadline && format!("{error:#}").contains(PORT_TAKEN)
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

/// Makes sure the harness owns the run folder `dir` before it removes or
/// writes any file there. The harness owns a folder it makes here, an
/// empty folder, and a folder that holds the marker file `RUN_MARKER` as a
/// plain file, which an earlier run wrote. It writes the marker into a
/// folder it made or found empty. Any other folder is refused, whatever
/// path leads to it: a cell's folder, a folder a link leads to, or a mount
/// of either holds files and no marker.
pub(crate) fn own_run_folder(dir: &Path) -> Result<()> {
    let marker = dir.join(RUN_MARKER);
    let refused = || {
        anyhow!(
            "the run folder {} holds files that no run of the harness made: name an empty \
             folder, or one that an earlier run made",
            dir.display()
        )
    };
    match fs::symlink_metadata(&marker) {
        Ok(is) if is.is_file() && files::read_document(&marker)? == RUN_MARKER_TEXT.as_bytes() => {
            return Ok(())
        }
        Ok(_) => return Err(refused()),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("reading {}", marker.display())),
    }
    files::own_folders()
        .recursive(true)
        .create(dir)
        .with_context(|| format!("creating {}", dir.display()))?;
    let mut entries = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?;
    if entries
        .next()
        .transpose()
        .with_context(|| format!("reading {}", dir.display()))?
        .is_some()
    {
        return Err(refused());
    }
    files::publish(&marker, RUN_MARKER_TEXT.as_bytes())
}

/// The rows of a `{"workers": [...]}` answer, which the gateway's worker
/// list and the mock worker's admin API both give.
fn rows(answer: &Value) -> impl Iterator<Item = &Value> {
    answer["workers"].as_array().into_iter().flatten()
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
#[path = "../tests/unit/bed/tests.rs"]
pub(crate) mod tests;
