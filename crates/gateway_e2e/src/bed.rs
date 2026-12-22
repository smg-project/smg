mod controller;
mod gateway;
mod membership;
pub(crate) mod ports;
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
    worker::{lists as worker_lists, name_of_url, post_load, strip_dp_rank},
};
use crate::{
    cell::{self, Loaded, SPEC_FILE},
    files::{self, make_way, PublishedFile},
    http, suite,
};

pub(crate) const HOST: &str = "127.0.0.1";
const START_TIMEOUT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(50);
const BUSY_TRIES: u32 = 100;
const BUSY_PAUSE: Duration = Duration::from_millis(10);
const REAP_TIMEOUT: Duration = Duration::from_secs(5);
const REAP_POLL: Duration = Duration::from_millis(5);
/// A port is free when the harness picks it, and another process can take it before the program
/// binds it, so a start is tried up to this many times in all.
const START_TRIES: u32 = 3;
const PORT_TAKEN: &str = "Address already in use";
pub(crate) const RUNTIME_THREADS: &str = "4";
/// The harness's proxy and key/token settings are not handed on: a gateway that took them would
/// shut its worker list to the harness, which reads it with neither.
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

#[derive(Debug, Clone)]
pub struct Programs {
    pub gateway: PathBuf,
    pub mock_worker: PathBuf,
    pub controller: Option<PathBuf>,
}

pub fn program(path: &Path) -> Result<PathBuf> {
    let whole = path.canonicalize().ok().filter(|whole| whole.is_file());
    whole.with_context(|| {
        let path = path.display();
        format!("no program at {path} (build it, or name it with its flag)")
    })
}

pub(crate) struct Program {
    pub(crate) name: String,
    log: PathBuf,
    pid: Option<u32>,
    pid_file: Option<PublishedFile>,
    child: Child,
}

pub struct Bed {
    gateways: Vec<Gateway>,
    cell: Option<cell::Cell>,
    pub(crate) explain_sample: bool,
    controller: Option<Controller>,
    controller_place: Option<ControllerPlace>,
    pub workers: Vec<Worker>,
    later: Vec<WorkerPlace>,
    programs: Vec<Program>,
    paths: Programs,
    dir: PathBuf,
    specs: BTreeMap<String, Vec<u8>>,
    client: Client,
    ports: Ports,
    cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    #[cfg(test)]
    before_reap: Option<Arc<tokio::sync::Notify>>,
}

impl Bed {
    #[cfg(test)]
    pub(crate) async fn start(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
    ) -> Result<Self> {
        Self::start_from(cell, programs, dir, client, &Source::Handed(&HANDED)).await
    }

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

    #[cfg(test)]
    async fn start_checked(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
    ) -> Result<Self> {
        Self::start_checked_from(cell, programs, dir, client, &Source::Handed(&HANDED), None).await
    }

    async fn start_checked_from(
        cell: &Loaded,
        programs: &Programs,
        dir: &Path,
        client: &Client,
        source: &Source,
        cleanup_errors: Option<Arc<Mutex<Vec<String>>>>,
    ) -> Result<Self> {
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
                    bed.explain_sample =
                        crate::trace::spec_explain_sample(&cell.spec_text).is_some();
                    return Ok(bed);
                }
                Err(error) if try_again(&error, tries, deadline) => tries += 1,
                Err(error) => return Err(error),
            }
        }
    }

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
        // An answer can come from another process that holds a port of this bed: the bed is up only
        // with every program of its own alive on the ports it was given.
        bed.standing()?;
        Ok(bed)
    }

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
            explain_sample: false,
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

    /// The workers start first, then the controller, then the gateways, in the order they need each
    /// other.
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
        apart.standing()?;
        Ok(apart)
    }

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

    fn standing(&mut self) -> Result<()> {
        standing(&mut self.programs)
    }

    pub fn all_alive(&mut self) -> Result<()> {
        for program in &mut self.programs {
            if let Some(status) = program.try_wait()? {
                bail!("{} ended: {status}\n{}", program.name, program.tail());
            }
        }
        Ok(())
    }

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

    pub(crate) fn replace_spec(&self, name: &str) -> Result<()> {
        let bytes = self
            .specs
            .get(name)
            .with_context(|| format!("the cell loaded no spec file `{name}`"))?;
        files::publish(&self.dir.join(SPEC_FILE), bytes)
    }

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

pub(crate) async fn stop_all(programs: &mut [Program]) {
    for program in programs.iter_mut().rev() {
        let _ = program.child.start_kill();
    }
    for program in programs {
        let _ = program.child.wait().await;
    }
}

async fn stop_all_reporting(programs: &mut [Program], sink: Option<&Arc<Mutex<Vec<String>>>>) {
    for program in programs.iter_mut().rev() {
        let _ = program.child.start_kill();
    }
    for program in programs {
        if let Err(error) = program.wait().await {
            record_cleanup_error(sink, &error);
        }
    }
}

impl Program {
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

    fn clear_pid(&mut self) -> Result<()> {
        let Some(pid_file) = self.pid_file.as_ref() else {
            return Ok(());
        };
        pid_file.remove()?;
        self.pid_file = None;
        Ok(())
    }

    fn port_taken(&self) -> bool {
        files::log_holds(&self.log, PORT_TAKEN)
    }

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

pub(crate) fn try_again(error: &anyhow::Error, tries: u32, deadline: Instant) -> bool {
    tries < START_TRIES && Instant::now() < deadline && format!("{error:#}").contains(PORT_TAKEN)
}

pub(crate) fn rows(answer: &Value) -> impl Iterator<Item = &Value> {
    answer["workers"].as_array().into_iter().flatten()
}

/// A program file written a moment ago can still be held open for writing by a forked child, so the
/// start can fail with "text file busy" until that child has gone on.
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
