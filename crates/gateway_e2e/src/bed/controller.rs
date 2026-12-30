use std::{io, mem, path::Path, time::Instant};

use anyhow::{ensure, Context, Result};
use serde_json::json;
use tokio::{process::Command, time::sleep};

use super::{
    gateway::LOAD_READ_MS, topology::ControllerPlace, Bed, Worker, HOST, REAP_POLL, START_TIMEOUT,
};
use crate::{
    cell::{Role, SPEC_FILE},
    files,
};

const WORKERS_FILE: &str = "workers.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Controller {
    pub(super) name: String,
    pub(super) address: String,
    pub(super) metrics: String,
}

impl Bed {
    pub(super) async fn start_controller(
        &mut self,
        place: &ControllerPlace,
        deadline: Instant,
    ) -> Result<()> {
        let workers: Vec<&Worker> = self.workers.iter().collect();
        self.publish_controller_workers(&workers)?;
        self.controller_place = Some(place.clone());
        self.spawn_controller(place, deadline).await
    }

    async fn spawn_controller(&mut self, place: &ControllerPlace, deadline: Instant) -> Result<()> {
        let (dir, client) = (self.dir.clone(), self.client.clone());
        let program =
            (self.paths.controller.as_deref()).context("no controller program is named")?;
        let command = controller_command(program, &dir, place, self.controller_role_flag());
        self.spawn(place.name.clone(), command, &dir).await?;
        self.controller = Some(Controller {
            name: place.name.clone(),
            address: format!("{HOST}:{}", place.gateway_port),
            metrics: format!("http://{HOST}:{}/metrics", place.admin_port),
        });
        self.until_ready(&client, &readiness(place), deadline, |_| true)
            .await
    }

    pub async fn kill_controller(&mut self) -> Result<()> {
        let place = self.controller_place()?;
        self.stop_program(&place.name).await
    }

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

    fn controller_role_flag(&self) -> Option<&'static str> {
        let mut has_encode = false;
        let mut disaggregated = false;
        for role in self
            .workers
            .iter()
            .map(Worker::role)
            .chain(self.later.iter().map(|place| place.spec.role()))
        {
            if role == Role::Encode {
                has_encode = true;
            }
            if role != Role::Single {
                disaggregated = true;
            }
        }
        if has_encode {
            Some("--epd-disaggregation")
        } else if disaggregated {
            Some("--pd-disaggregation")
        } else {
            None
        }
    }

    pub(super) fn publish_controller_workers(&self, workers: &[&Worker]) -> Result<()> {
        let entries: Vec<_> = workers
            .iter()
            .map(|worker| {
                let mut entry = json!({ "url": worker.url });
                if worker.role() != Role::Single {
                    entry["worker_type"] = json!(worker.role().as_str());
                }
                if let Some(port) = worker.place.bootstrap_port {
                    entry["bootstrap_port"] = json!(port);
                }
                entry
            })
            .collect();
        let manifest = json!({ "version": 1, "workers": entries }).to_string();
        files::publish(&self.dir.join(WORKERS_FILE), manifest.as_bytes())
    }
}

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
        (_, ended) if ended.raw_os_error() == Some(libc::ECHILD) => Ok(false),
        (_, error) => Err(error).context("reading the controller's state"),
    }
}

fn readiness(place: &ControllerPlace) -> String {
    format!("http://{HOST}:{}/readiness", place.admin_port)
}

fn controller_command(
    program: &Path,
    dir: &Path,
    place: &ControllerPlace,
    role_flag: Option<&str>,
) -> Command {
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
    if let Some(flag) = role_flag {
        command.arg(flag);
    }
    command
}

#[cfg(test)]
#[path = "../../tests/unit/bed/controller/tests.rs"]
mod tests;
