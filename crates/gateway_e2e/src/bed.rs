//! The programs of one cell: its mock workers and the gateway in front of
//! them.
//!
//! Each program is a process of its own on free loopback ports, with its
//! output in a file of the cell's run folder. The workers start first, then
//! the gateway with their addresses and the cell's spec. The bed is up once
//! the gateway reads every worker as healthy, and every program ends when
//! the bed is stopped or dropped.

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
    cell::{self, Loaded, SPEC_FILE},
    files::{self, make_way},
    http, suite,
};

mod gateway;
mod worker;

pub use gateway::Load;
pub use worker::Worker;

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
            let worker_ports = (port()?, port()?);
            bed.start_worker(&programs.mock_worker, worker, worker_ports, dir)?;
        }
        bed.until_workers_ready(client, deadline).await?;
        let gateway_ports = (gateway_port, metrics_port);
        bed.start_gateway(
            &programs.gateway,
            cell,
            dir,
            gateway_ports,
            client,
            deadline,
        )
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

#[cfg(test)]
#[path = "../tests/unit/bed/tests.rs"]
pub(crate) mod tests;
