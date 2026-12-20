//! The programs of one cell: its mock workers, the controller where the cell
//! states one, and the gateways in front of them, each where the cell's
//! topology places it.
//!
//! Each program is a process of its own on free loopback ports, with its
//! output in a file of the cell's run folder. The workers start first, then
//! the controller with their addresses and the cell's spec, then the
//! gateways with the cell's spec and the controller's address, or the
//! workers' addresses where no controller runs. The bed is up once
//! each gateway reads every worker as healthy. A worker stated for later
//! starts when the bed is told, and every program ends when the bed is
//! stopped or dropped.

mod controller;
mod gateway;
mod membership;
mod ports;
mod run_folder;
mod tokenizer;
mod topology;
mod worker;

use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{ExitStatus, Stdio},
    slice,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{
    process::{Child, Command},
    time::{sleep, timeout_at},
};

#[cfg(test)]
pub(crate) use self::run_folder::RUN_MARKER;
use self::{
    controller::Controller,
    gateway::Gateway,
    ports::Source,
    topology::{ControllerPlace, Topology, WorkerPlace},
};
pub use self::{gateway::Load, worker::Worker};
pub(crate) use self::{
    gateway::{owned_flags as gateway_flags, LOAD_READ_MS},
    ports::{Ports, HANDED},
    run_folder::{clear_stale_pid, own_run_folder},
    worker::{lists as worker_lists, name_of_url, post_load},
};
use crate::{
    cell::{self, Loaded, SPEC_FILE},
    files::{self, make_way, PublishedFile},
    http, suite,
};

/// Every program listens on loopback alone.
pub(crate) const HOST: &str = "127.0.0.1";
/// How long a bed may take to come up.
const START_TIMEOUT: Duration = Duration::from_secs(60);
/// The pause between two looks at a program that is coming up.
const POLL: Duration = Duration::from_millis(50);
/// How often a start is tried again where the program file is held open for
/// writing, and the pause between two tries.
const BUSY_TRIES: u32 = 100;
const BUSY_PAUSE: Duration = Duration::from_millis(10);
/// How long a drop waits for a killed program to be reaped, and the pause
/// between two checks.
const REAP_TIMEOUT: Duration = Duration::from_secs(5);
const REAP_POLL: Duration = Duration::from_millis(5);
/// How often a bed is started again where a program found its port taken:
/// a port is free when the harness picks it, and another process can take
/// it before the program binds it.
const START_TRIES: u32 = 3;
/// What a program's log says where its port was taken.
const PORT_TAKEN: &str = "Address already in use";
/// The async runtime threads of each program: a cell's traffic is small,
/// and a runtime thread for every core of a large machine is not.
pub(crate) const RUNTIME_THREADS: &str = "4";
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

/// The programs a cell runs.
#[derive(Debug, Clone)]
pub struct Programs {
    /// The gateway.
    pub gateway: PathBuf,
    /// The mock worker.
    pub mock_worker: PathBuf,
    /// The controller, where a cell to run states one.
    pub controller: Option<PathBuf>,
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
pub(crate) struct Program {
    pub(crate) name: String,
    log: PathBuf,
    pid: Option<u32>,
    pid_file: Option<PublishedFile>,
    child: Child,
}

/// The programs of one cell, up.
pub struct Bed {
    /// The gateways, the default one first.
    gateways: Vec<Gateway>,
    /// The cell's spec, kept for restarting or replacing a gateway.
    cell: Option<cell::Cell>,
    /// The leading controller replica, where the cell states one.
    controller: Option<Controller>,
    /// That replica's ports, kept for its `restart`.
    controller_place: Option<ControllerPlace>,
    /// The workers that have started, in the order they did.
    pub workers: Vec<Worker>,
    /// The workers that start later, each on the ports kept for it.
    later: Vec<WorkerPlace>,
    programs: Vec<Program>,
    /// What a later start needs: the programs' files, the run folder and
    /// the client.
    paths: Programs,
    dir: PathBuf,
    specs: BTreeMap<String, Vec<u8>>,
    client: Client,
    /// The bed's ports, held here so that they go back when the bed is gone.
    ports: Ports,
    /// Shared sink for cleanup failures observed during `stop` or `Drop`.
    cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    #[cfg(test)]
    before_reap: Option<Arc<tokio::sync::Notify>>,
}

impl Bed {
    /// Starts the cell's programs under `dir`, the cell's run folder, and
    /// waits until each gateway reads every worker as healthy. A start that
    /// fails leaves no program behind. The run folder is the harness's own
    /// before any file in it is removed or written: see `own_run_folder`.
    /// The cell's own folder is refused first, by a message that says so.
    /// A cell that does not pass its check starts no program.
    #[cfg(test)]
    pub(crate) async fn start(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
    ) -> Result<Self> {
        Self::start_from(cell, programs, dir, client, &Source::Handed(&HANDED)).await
    }

    /// As `start`, with the bed's ports drawn from `source`: unit tests hand
    /// it ports they have already bound.
    #[cfg(test)]
    async fn start_from(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        source: &Source,
    ) -> Result<Self> {
        Self::start_with_cleanup(cell, programs, dir, client, source, None).await
    }

    /// Like [`Self::start`], recording any teardown reaping or pid-file removal
    /// failure in `cleanup_errors` so the suite can surface it.
    pub(crate) async fn start_reporting(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        cleanup_errors: Arc<Mutex<Vec<String>>>,
    ) -> Result<Self> {
        Self::start_with_cleanup(
            cell,
            programs,
            dir,
            client,
            &Source::Handed(&HANDED),
            Some(cleanup_errors),
        )
        .await
    }

    async fn start_with_cleanup(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        source: &Source,
        cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Result<Self> {
        ensure!(
            !suite::same(dir, &cell.dir)?,
            "the run folder {} is the folder of the cell {} itself",
            dir.display(),
            cell.name
        );
        cell.check()?;
        Self::start_checked_from(cell, programs, dir, client, source, cleanup_errors).await
    }

    /// As `start_checked_from`, on ports from `HANDED`; unit tests call it
    /// directly to exercise shapes `check` refuses.
    #[cfg(test)]
    async fn start_checked(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
    ) -> Result<Self> {
        Self::start_checked_from(cell, programs, dir, client, &Source::Handed(&HANDED), None).await
    }

    /// What `start_from` does once the cell has passed its check, drawing ports
    /// from `source`.
    async fn start_checked_from(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        source: &Source,
        cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Result<Self> {
        // The cell's files were read at load (see `Loaded`). A start that
        // fails early shows no log of an earlier run as its own.
        own_run_folder(dir)?;
        for program in cell.cell.programs()? {
            clear_stale_pid(&dir.join(format!("{program}.pid")))?;
            make_way(&dir.join(format!("{program}.log")))?;
        }
        files::publish(&dir.join(SPEC_FILE), &cell.spec_text)?;
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            match Self::start_once(
                &cell.cell,
                programs,
                dir,
                client,
                deadline,
                source,
                cleanup_errors.clone(),
            )
            .await
            {
                Ok(mut bed) => {
                    bed.specs = cell.specs.clone();
                    return Ok(bed);
                }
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
        source: &Source,
        cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Result<Self> {
        let ports = source.pick(Topology::ports(cell))?;
        let topology = Topology::of(cell, ports.numbers())?;
        let mut bed = Self::empty(programs, dir, client, ports, cleanup_errors);
        bed.start_topology(topology, cell, deadline).await?;
        // An answer can come from another process that holds a port of this
        // bed: the bed is up only with every program of its own alive on
        // the ports it was given.
        bed.standing()?;
        Ok(bed)
    }

    /// A bed with no program yet.
    fn empty(
        paths: &Programs,
        dir: &Path,
        client: &Client,
        ports: Ports,
        cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Self {
        Self {
            gateways: Vec::new(),
            cell: None,
            controller: None,
            controller_place: None,
            workers: Vec::new(),
            later: Vec::new(),
            programs: Vec::new(),
            paths: paths.clone(),
            dir: dir.to_path_buf(),
            specs: BTreeMap::new(),
            client: client.clone(),
            ports,
            cleanup_errors,
            #[cfg(test)]
            before_reap: None,
        }
    }

    /// Starts the programs of `topology` in the order they need each other:
    /// the workers, then the controller, then the gateways. The workers
    /// that start later are kept, each for its `start_later`.
    async fn start_topology(
        &mut self,
        topology: Topology,
        cell: &cell::Cell,
        deadline: Instant,
    ) -> Result<()> {
        self.later = topology.later;
        self.start_workers(&topology.workers, deadline).await?;
        if let Some(place) = &topology.controller {
            self.start_controller(place, deadline).await?;
        }
        self.start_gateways(&topology.gateways, cell, deadline)
            .await?;
        Ok(())
    }

    /// Starts the worker `name`, which the cell states for later, as the
    /// bed's start starts a worker: on the ports kept for it, and on new
    /// ones where it finds one taken. A start that fails leaves no program
    /// behind and the worker still to start. No gateway is told of it here.
    pub async fn start_later(&mut self, name: &str) -> Result<()> {
        let at = self.later.iter().position(|place| place.spec.name == name);
        let at = at.ok_or_else(|| anyhow!("the bed has no worker `{name}` that starts later"))?;
        let deadline = Instant::now() + START_TIMEOUT;
        let mut tries = 1;
        loop {
            match self.started_apart(&self.later[at], deadline).await {
                Ok(mut started) => {
                    self.later.remove(at);
                    for worker in &mut started.workers {
                        worker.listed = false;
                    }
                    self.workers.append(&mut started.workers);
                    self.programs.append(&mut started.programs);
                    return Ok(());
                }
                Err(error) if try_again(&error, tries, deadline) => {
                    // The old ports stay the bed's: no other bed gets a port found taken.
                    let need = 2 + usize::from(self.later[at].spec.needs_bootstrap_port());
                    let ports = self.ports.pick_more(need)?;
                    self.later[at].ports = (ports[0], ports[1]);
                    self.later[at].bootstrap_port = ports.get(2).copied();
                    tries += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// The worker at `place`, started in a bed of its own, which ends the
    /// worker's program when dropped: by a start that failed or was given up.
    async fn started_apart(&self, place: &WorkerPlace, deadline: Instant) -> Result<Self> {
        let mut apart = Self::empty(
            &self.paths,
            &self.dir,
            &self.client,
            HANDED.pick(0)?,
            self.cleanup_errors.clone(),
        );
        let place = slice::from_ref(place);
        apart.start_workers(place, deadline).await?;
        // An answer can come from another process that holds one of its ports.
        apart.standing()?;
        Ok(apart)
    }

    /// Starts one program with its output in `<name>.log` and its process id
    /// in `<name>.pid` of the run folder.
    async fn spawn(&mut self, name: String, mut command: Command, dir: &Path) -> Result<()> {
        let pid_name = format!("{name}.pid");
        clear_stale_pid(&dir.join(&pid_name))?;
        for name in NOT_HANDED {
            command.env_remove(name);
        }
        let program = Program::spawn(name, command, dir).await?;
        let pid = program.pid;
        self.programs.push(program);
        if let Some(pid) = pid {
            let published = PublishedFile::publish(dir, &pid_name, format!("{pid}\n").as_bytes())?;
            if let Some(program) = self.programs.last_mut() {
                program.pid_file = Some(published);
            }
        }
        Ok(())
    }

    /// Waits until `url` answers and `ready` takes the answer, returning that
    /// answer. It fails when a program has ended, or at `deadline`, the bed's
    /// time to come up, whatever a probe still on its way would answer.
    async fn until_ready_answer(
        &mut self,
        client: &Client,
        url: &str,
        deadline: Instant,
        ready: impl Fn(&str) -> bool,
    ) -> Result<String> {
        let waited = timeout_at(deadline.into(), async {
            loop {
                if let Ok(answer) = http::get_text(client, url).await {
                    if ready(&answer) {
                        return Ok(answer);
                    }
                }
                self.standing()?;
                sleep(POLL).await;
            }
        })
        .await;
        waited.unwrap_or_else(|_| {
            bail!(
                "the bed was not up within {} s: {url} not ready\n{}",
                START_TIMEOUT.as_secs(),
                self.program_tails()
            )
        })
    }

    /// Waits until `url` answers and `ready` takes the answer.
    async fn until_ready(
        &mut self,
        client: &Client,
        url: &str,
        deadline: Instant,
        ready: impl Fn(&str) -> bool,
    ) -> Result<()> {
        self.until_ready_answer(client, url, deadline, ready)
            .await
            .map(|_| ())
    }

    /// Fails where a program has ended or found a port taken.
    fn standing(&mut self) -> Result<()> {
        standing(&mut self.programs)
    }

    /// Fails where a program of the bed has ended, with the end of its log.
    pub fn all_alive(&mut self) -> Result<()> {
        for program in &mut self.programs {
            if let Some(status) = program.try_wait()? {
                bail!("{} ended: {status}\n{}", program.name, program.tail());
            }
        }
        Ok(())
    }

    /// Stops and reaps the named program, removing it from the bed's live list
    /// only once it has ended.
    pub(super) async fn stop_program(&mut self, name: &str) -> Result<()> {
        let (at, running) = self.signal_program(name)?;
        self.reap_program(at, running).await
    }

    pub(super) fn signal_program(&mut self, name: &str) -> Result<(usize, bool)> {
        let at = self
            .programs
            .iter()
            .position(|program| program.name == name)
            .ok_or_else(|| anyhow!("the bed has no running program `{name}`"))?;
        let program = &mut self.programs[at];
        let running = program.try_wait()?.is_none();
        if running {
            program
                .child
                .start_kill()
                .with_context(|| format!("stopping `{name}`"))?;
        }
        Ok((at, running))
    }

    pub(super) async fn reap_program(&mut self, at: usize, running: bool) -> Result<()> {
        if running {
            #[cfg(test)]
            if let Some(entered) = self.before_reap.take() {
                entered.notify_one();
                std::future::pending::<()>().await;
            }
            self.programs[at].wait().await?;
        }
        self.programs.remove(at);
        Ok(())
    }

    pub(super) fn program_tails(&self) -> String {
        let logs: Vec<String> = self.programs.iter().map(Program::tail).collect();
        logs.join("\n")
    }

    /// Atomically replaces the run folder's `spec.yaml` with the loaded spec
    /// named `name`.
    pub(crate) fn replace_spec(&self, name: &str) -> Result<()> {
        let bytes = self
            .specs
            .get(name)
            .with_context(|| format!("the cell loaded no spec file `{name}`"))?;
        files::publish(&self.dir.join(SPEC_FILE), bytes)
    }

    /// Ends every program, the last started first, and waits for each to be gone.
    pub async fn stop(mut self) {
        stop_all_reporting(&mut self.programs, self.cleanup_errors.as_ref()).await;
        self.programs.clear();
    }
}

impl Drop for Bed {
    fn drop(&mut self) {
        for program in self.programs.iter_mut().rev() {
            let _ = program.child.start_kill();
        }
        let deadline = Instant::now() + REAP_TIMEOUT;
        for program in &mut self.programs {
            if let Err(error) = program.reap(deadline) {
                record_cleanup_error(self.cleanup_errors.as_ref(), &error);
            }
        }
        self.programs.clear();
    }
}

fn record_cleanup_error(sink: Option<&Arc<Mutex<Vec<String>>>>, error: &anyhow::Error) {
    let message = format!("{error:#}");
    if let Some(errors) = sink {
        errors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(message);
    } else {
        let _ = writeln!(io::stderr(), "gateway-e2e: {message}");
    }
}

/// Fails where a program has ended or found a port taken. An end counts as
/// a taken port only where the ended program's own log names one, read once
/// after the end: any other end is the failure, whatever the other logs say.
/// Else it names the first ended, then the first live, program whose log does.
pub(crate) fn standing(programs: &mut [Program]) -> Result<()> {
    let mut ended_on_a_taken_port = None;
    for (at, program) in programs.iter_mut().enumerate() {
        if let Some(status) = program.try_wait()? {
            ensure!(
                program.port_taken(),
                "{} ended: {status}\n{}",
                program.name,
                program.tail()
            );
            ended_on_a_taken_port.get_or_insert(at);
        }
    }
    let taken = match ended_on_a_taken_port {
        Some(at) => programs.get(at),
        None => programs.iter().find(|program| program.port_taken()),
    };
    match taken {
        Some(program) => bail!(
            "{} found a port taken ({PORT_TAKEN})\n{}",
            program.name,
            program.tail()
        ),
        None => Ok(()),
    }
}

/// Ends every program, the last started first, and waits for each to be gone.
pub(crate) async fn stop_all(programs: &mut [Program]) {
    for program in programs.iter_mut().rev() {
        // A program that has ended already is no failure of the stop.
        let _ = program.child.start_kill();
    }
    for program in programs {
        let _ = program.child.wait().await;
    }
}

async fn stop_all_reporting(programs: &mut [Program], sink: Option<&Arc<Mutex<Vec<String>>>>) {
    for program in programs.iter_mut().rev() {
        // A program that has ended already is no failure of the stop.
        let _ = program.child.start_kill();
    }
    for program in programs {
        if let Err(error) = program.wait().await {
            record_cleanup_error(sink, &error);
        }
    }
}

impl Program {
    /// Starts one program with its output in `<name>.log` of `dir`.
    pub(crate) async fn spawn(name: String, mut command: Command, dir: &Path) -> Result<Self> {
        let log = dir.join(format!("{name}.log"));
        make_way(&log)?;
        let out =
            files::create_own_file(&log).with_context(|| format!("creating {}", log.display()))?;
        let err = out.try_clone()?;
        command
            .env("TOKIO_WORKER_THREADS", RUNTIME_THREADS)
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .kill_on_drop(true);
        let child = spawn_past_busy_file(&mut command)
            .await
            .with_context(|| format!("starting {name}: {:?}", command.as_std().get_program()))?;
        let pid = child.id();
        Ok(Self {
            name,
            log,
            pid,
            pid_file: None,
            child,
        })
    }

    /// Ends the program and waits for it to be gone.
    pub(crate) async fn stop(mut self) {
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
    }

    fn pid_label(&self) -> String {
        self.pid
            .map_or_else(|| "unknown".to_string(), |pid| pid.to_string())
    }

    fn retained_note(&self) -> String {
        match &self.pid_file {
            Some(file) => format!(" (pid file kept at {})", file.path().display()),
            None => String::new(),
        }
    }

    /// Checks whether the program has ended, removing its pid file once reaped.
    fn try_wait(&mut self) -> Result<Option<ExitStatus>> {
        let status = self
            .child
            .try_wait()
            .with_context(|| format!("checking {} (pid {})", self.name, self.pid_label()))?;
        if status.is_some() {
            self.clear_pid()?;
        }
        Ok(status)
    }

    /// Waits for the program to end, removing its pid file once reaped.
    async fn wait(&mut self) -> Result<ExitStatus> {
        let status = self.child.wait().await.with_context(|| {
            format!(
                "failed to reap {} (pid {}){}",
                self.name,
                self.pid_label(),
                self.retained_note()
            )
        })?;
        self.clear_pid()?;
        Ok(status)
    }

    /// Waits until the program has been reaped, or until `deadline`.
    fn reap(&mut self, deadline: Instant) -> Result<()> {
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return self.clear_pid(),
                Err(error) => {
                    bail!(
                        "failed to reap {} (pid {}): {error}{}",
                        self.name,
                        self.pid_label(),
                        self.retained_note()
                    );
                }
                Ok(None) if Instant::now() >= deadline => {
                    bail!(
                        "{} (pid {}) did not exit within {} s{}",
                        self.name,
                        self.pid_label(),
                        REAP_TIMEOUT.as_secs(),
                        self.retained_note()
                    );
                }
                Ok(None) => std::thread::sleep(REAP_POLL),
            }
        }
    }

    /// Removes the program's pid file once its child has been reaped.
    fn clear_pid(&mut self) -> Result<()> {
        let Some(pid_file) = self.pid_file.as_ref() else {
            return Ok(());
        };
        pid_file.remove()?;
        self.pid_file = None;
        Ok(())
    }

    /// Whether the program's log says that a port it was given was taken.
    fn port_taken(&self) -> bool {
        files::log_holds(&self.log, PORT_TAKEN)
    }

    /// The end of the program's log, for a failure's text.
    pub(crate) fn tail(&self) -> String {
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
pub(crate) fn try_again(error: &anyhow::Error, tries: u32, deadline: Instant) -> bool {
    tries < START_TRIES && Instant::now() < deadline && format!("{error:#}").contains(PORT_TAKEN)
}

/// The rows of a `{"workers": [...]}` answer, which the gateway's worker
/// list and the mock worker's admin API both give.
pub(crate) fn rows(answer: &Value) -> impl Iterator<Item = &Value> {
    answer["workers"].as_array().into_iter().flatten()
}

/// Starts `command`. A program file that was written a moment ago can still
/// be held open for writing by a child that another thread forked and that
/// has not yet become its own program: the start then fails with "text file
/// busy" until that child has gone on, which takes no more than a moment.
pub(crate) async fn spawn_past_busy_file(command: &mut Command) -> io::Result<Child> {
    let mut tries = 0;
    loop {
        match command.spawn() {
            Err(error)
                if error.kind() == io::ErrorKind::ExecutableFileBusy && tries < BUSY_TRIES =>
            {
                tries += 1;
                sleep(BUSY_PAUSE).await;
            }
            started => return started,
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/bed/tests.rs"]
pub(crate) mod tests;
