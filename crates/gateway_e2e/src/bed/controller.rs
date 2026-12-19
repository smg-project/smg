//! The controller of a bed: its leading replica, which reads the bed's
//! workers from a manifest file and decides for every gateway under it.

use std::{io, mem, path::Path, time::Instant};

use anyhow::{ensure, Context, Result};
use serde_json::json;
use tokio::{process::Command, time::sleep};

use super::{
    gateway::LOAD_READ_MS, topology::ControllerPlace, Bed, HOST, REAP_POLL, START_TIMEOUT,
};
use crate::{cell::SPEC_FILE, files};

/// The manifest of the bed's workers in the run folder, which the
/// controller's file discovery reads.
const WORKERS_FILE: &str = "workers.json";

/// The leading controller replica of a bed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Controller {
    pub(super) name: String,
    /// The address the gateways dial the controller at.
    pub(super) address: String,
    /// The address of the controller's metrics page.
    pub(super) metrics: String,
}

impl Bed {
    /// Starts the controller replica at `place` with the cell's spec and a
    /// manifest of the workers that have started, and waits by `deadline`
    /// until its admin listener answers ready.
    pub(super) async fn start_controller(
        &mut self,
        place: &ControllerPlace,
        deadline: Instant,
    ) -> Result<()> {
        let urls: Vec<String> = self
            .workers
            .iter()
            .map(|worker| worker.url.clone())
            .collect();
        self.publish_controller_workers(&urls)?;
        self.controller_place = Some(place.clone());
        self.spawn_controller(place, deadline).await
    }

    /// Starts the controller's program at `place` over the manifest that
    /// stands in the run folder, and waits by `deadline` until it answers ready.
    async fn spawn_controller(&mut self, place: &ControllerPlace, deadline: Instant) -> Result<()> {
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let program =
            (self.paths.controller.as_deref()).context("no controller program is named")?;
        let command = controller_command(program, &dir, place);
        self.spawn(place.name.clone(), command, &dir).await?;
        self.controller = Some(Controller {
            name: place.name.clone(),
            address: format!("{HOST}:{}", place.gateway_port),
            metrics: format!("http://{HOST}:{}/metrics", place.admin_port),
        });
        self.until_ready(&client, &readiness(place), deadline, |_| true)
            .await
    }

    /// Ends the controller abruptly: its gateways are left to decide alone.
    pub async fn kill_controller(&mut self) -> Result<()> {
        let place = self.controller_place()?;
        self.stop_program(&place.name).await
    }

    /// Ends the controller where it still runs, frozen or not, and starts a
    /// new process on its ports, which keeps nothing of the one before.
    pub async fn restart_controller(&mut self) -> Result<()> {
        let place = self.controller_place()?;
        if self
            .programs
            .iter()
            .any(|program| program.name == place.name)
        {
            self.stop_program(&place.name).await?;
        }
        let deadline = Instant::now() + START_TIMEOUT;
        self.spawn_controller(&place, deadline).await
    }

    /// Freezes the controller, and waits until its process stands stopped: one
    /// that has not yet taken the signal still answers, and a wake discards it.
    pub async fn pause_controller(&mut self) -> Result<()> {
        let pid = self.signal_controller(libc::SIGSTOP)?;
        let end = Instant::now() + START_TIMEOUT;
        while !stopped(pid)? {
            self.all_alive()?;
            ensure!(
                Instant::now() < end,
                "the controller did not stop within {START_TIMEOUT:?}"
            );
            sleep(REAP_POLL).await;
        }
        Ok(())
    }

    /// Wakes the frozen controller, and waits until it answers ready again.
    pub async fn resume_controller(&mut self) -> Result<()> {
        self.signal_controller(libc::SIGCONT)?;
        let (place, client) = (self.controller_place()?, self.client.clone());
        let deadline = Instant::now() + START_TIMEOUT;
        self.until_ready(&client, &readiness(&place), deadline, |_| true)
            .await
    }

    fn controller_place(&self) -> Result<ControllerPlace> {
        (self.controller_place.clone()).context("the bed has no controller")
    }

    #[expect(unsafe_code, reason = "no safe call freezes or wakes a child process")]
    fn signal_controller(&self, signal: libc::c_int) -> Result<u32> {
        let name = self.controller_place()?.name;
        let running = self.programs.iter().find(|program| program.name == name);
        // A child that was reaped states no id: its number may be another process's by now.
        let pid = running
            .and_then(|program| program.child.id())
            .with_context(|| format!("the bed has no running program `{name}`"))?;
        // SAFETY: `kill` reads two numbers, and the pid is this bed's own unreaped child's.
        let sent = unsafe { libc::kill(libc::pid_t::try_from(pid)?, signal) };
        ensure!(
            sent == 0,
            "signaling `{name}`: {}",
            io::Error::last_os_error()
        );
        Ok(pid)
    }

    pub(super) fn publish_controller_workers(&self, urls: &[String]) -> Result<()> {
        let workers: Vec<_> = urls.iter().map(|url| json!({ "url": url })).collect();
        let manifest = json!({ "version": 1, "workers": workers }).to_string();
        files::publish(&self.dir.join(WORKERS_FILE), manifest.as_bytes())
    }
}

/// Whether the system states the child `pid` as stopped. It reaps no child.
#[expect(unsafe_code, reason = "no safe call reads whether a child is stopped")]
fn stopped(pid: u32) -> Result<bool> {
    // SAFETY: `waitid` writes one `siginfo_t`, of which all zeroes is a value.
    let (read, info) = unsafe {
        let mut info: libc::siginfo_t = mem::zeroed();
        let options = libc::WSTOPPED | libc::WNOHANG | libc::WNOWAIT;
        (libc::waitid(libc::P_PID, pid, &raw mut info, options), info)
    };
    match (read, io::Error::last_os_error()) {
        (0, _) => Ok(info.si_code == libc::CLD_STOPPED),
        // A child that has ended can stop no more: the system then states no such child.
        (_, ended) if ended.raw_os_error() == Some(libc::ECHILD) => Ok(false),
        (_, error) => Err(error).context("reading the controller's state"),
    }
}

/// The address of the readiness route of the controller at `place`.
fn readiness(place: &ControllerPlace) -> String {
    format!("http://{HOST}:{}/readiness", place.admin_port)
}

/// The command of the controller `program` at `place`, its files in `dir`.
fn controller_command(program: &Path, dir: &Path, place: &ControllerPlace) -> Command {
    let listen = |port: u16| format!("{HOST}:{port}");
    let mut command = Command::new(program);
    command
        .args(["--controller-id", &place.name])
        .arg("--spec-file")
        .arg(dir.join(SPEC_FILE))
        .args(["--gateway-listen", &listen(place.gateway_port)])
        .args(["--control-listen", &listen(place.control_port)])
        .args(["--replication-listen", &listen(place.replication_port)])
        .args(["--admin-listen", &listen(place.admin_port)])
        .args(["--identity-as-told", "gateway,control"])
        .args(["--load-monitor-interval-ms", LOAD_READ_MS])
        .args([
            "--discovery-provider",
            "file",
            "--discovery-check-interval-secs",
            "1",
            "--discovery-file",
        ])
        .arg(dir.join(WORKERS_FILE));
    command
}

#[cfg(test)]
#[path = "../../tests/unit/bed/controller/tests.rs"]
mod tests;
