use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};

use super::{
    each_text, not_supported_yet, placeholders, Cell, Condition, Kill, ReportRead, Step,
    REQUEST_NUMBER,
};
use crate::metrics::EACH_GATEWAY;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Replica {
    Running,
    Frozen,
    Killed,
}

pub(super) struct Tracker<'a> {
    later: BTreeSet<&'a str>,
    started: BTreeSet<&'a str>,
    registered: BTreeSet<&'a str>,
    alive: BTreeSet<&'a str>,
    gateways: &'a [String],
    live_gateways: BTreeSet<&'a str>,
    gateway_gen: BTreeMap<&'a str, u32>,
    leader: Option<&'a str>,
    replica: Replica,
    replica_gen: u32,
}

impl<'a> Tracker<'a> {
    pub(super) fn new(cell: &'a Cell, gateways: &'a [String]) -> Result<Self> {
        let mut later = BTreeSet::new();
        let mut started = BTreeSet::new();
        let mut registered = BTreeSet::new();
        let mut alive = BTreeSet::new();
        for worker in &cell.workers {
            let name = worker.name.as_str();
            // A step that names a process reaches the replica or gateway of that name first.
            ensure!(
                cell.leader() != Some(name),
                "a worker and the controller replica are both named `{name}`"
            );
            ensure!(
                !gateways.iter().any(|gateway| gateway == name),
                "a worker and a gateway are both named `{name}`"
            );
            if worker.starts_later() {
                later.insert(name);
            } else {
                started.insert(name);
                registered.insert(name);
                alive.insert(name);
            }
        }
        ensure!(
            !started.is_empty(),
            "`workers` has no worker that starts at the start"
        );
        Ok(Self {
            later,
            started,
            registered,
            alive,
            gateways,
            live_gateways: gateways.iter().map(String::as_str).collect(),
            gateway_gen: gateways.iter().map(|g| (g.as_str(), 0)).collect(),
            leader: cell.leader(),
            replica: Replica::Running,
            replica_gen: 0,
        })
    }

    pub(super) fn controller_generation(&self) -> Option<u32> {
        (self.replica == Replica::Running).then_some(self.replica_gen)
    }

    pub(super) fn freeze_or_wake(
        &mut self,
        step: &Step,
        name: &str,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        let (from, to, refused) = match step {
            Step::Pause(_) => (Replica::Running, Replica::Frozen, "not running"),
            _ => (Replica::Frozen, Replica::Running, "not frozen"),
        };
        if self.leader == Some(name) {
            ensure!(
                self.replica == from,
                "the controller replica `{name}` is {refused}"
            );
            self.replica = to;
            return Ok(());
        }
        let word = format!("`{}`", step.word());
        self.refuse_non_worker(&word, name)?;
        known(name)?;
        Err(not_supported_yet(&format!("{word} of a worker")))
    }

    pub(super) fn join(
        &mut self,
        name: &'a str,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        known(name)?;
        ensure!(
            self.later.contains(name),
            "the worker `{name}` does not state `joins: later`"
        );
        ensure!(
            self.started.insert(name),
            "the worker `{name}` has already joined"
        );
        self.registered.insert(name);
        self.alive.insert(name);
        Ok(())
    }

    pub(super) fn leave(&mut self, name: &str, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(name)?;
        if self.gateways.is_empty() {
            return Err(not_supported_yet("`leave` with no gateway"));
        }
        ensure!(
            self.started.contains(name),
            "the worker `{name}` has not joined yet"
        );
        ensure!(
            self.registered.remove(name),
            "the worker `{name}` has already left"
        );
        Ok(())
    }

    pub(super) fn restart(
        &mut self,
        name: &'a str,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        if self.leader == Some(name) {
            self.replica = Replica::Running;
            self.replica_gen += 1;
            return Ok(());
        }
        if self.gateway_op("`restart`", name, false)? {
            return Ok(());
        }
        known(name)?;
        ensure!(
            self.started.contains(name),
            "the worker `{name}` has not joined yet"
        );
        self.alive.insert(name);
        Ok(())
    }

    pub(super) fn replace(
        &mut self,
        name: &'a str,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        if self.gateway_op("`replace`", name, false)? {
            return Ok(());
        }
        self.refuse_non_worker("`replace`", name)?;
        known(name)?;
        if self.gateways.is_empty() {
            return Err(not_supported_yet("`replace` with no gateway"));
        }
        ensure!(
            self.started.contains(name),
            "the worker `{name}` has not joined yet"
        );
        ensure!(
            self.registered.contains(name),
            "the worker `{name}` has already left"
        );
        self.alive.insert(name);
        Ok(())
    }

    pub(super) fn kill(
        &mut self,
        kill: &'a Kill,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        let Kill::Process(name) = kill else {
            return Err(not_supported_yet("`kill` at a lease point"));
        };
        if self.leader == Some(name.as_str()) {
            ensure!(
                self.replica != Replica::Killed,
                "the controller replica `{name}` is already stopped"
            );
            self.replica = Replica::Killed;
            return Ok(());
        }
        if self.gateway_op("`kill`", name, true)? {
            return Ok(());
        }
        known(name)?;
        ensure!(
            self.started.contains(name.as_str()),
            "the worker `{name}` has not joined yet"
        );
        ensure!(
            self.alive.remove(name.as_str()),
            "the worker `{name}` is already stopped"
        );
        Ok(())
    }

    pub(super) fn check_step(&self, step: &Step) -> Result<()> {
        match step {
            Step::Send(send) => {
                if let Some(worker) = &send.to {
                    self.require_running(worker)?;
                } else {
                    self.require_gateways(send.via.as_ref().and_then(Option::as_deref), "")?;
                }
                for value in send.headers.values() {
                    self.require_placeholders(value, true)?;
                }
                if let Some(body) = &send.body {
                    each_text(body, &mut |text| self.require_placeholders(text, true))?;
                }
            }
            Step::Until(until) => match &until.condition {
                Condition::ReportRead(ReportRead::Worker(reads)) => {
                    self.require_started(&reads.worker)?;
                    ensure!(
                        self.registered.contains(reads.worker.as_str()),
                        "the worker `{}` has left",
                        reads.worker
                    );
                }
                Condition::Metric(metric) => {
                    let of = metric.of.as_ref().and_then(Option::as_deref);
                    ensure!(
                        of.is_none() || of != self.leader || self.replica == Replica::Running,
                        "the controller replica is not running: its page cannot be read"
                    );
                    self.require_gateways(of, ": its page cannot be read")?;
                    metric.check(
                        &|text, of_req| self.require_placeholders(text, of_req),
                        &|_| Ok(()),
                    )?;
                }
                Condition::Aborts(aborts) => self.require_started(&aborts.worker)?,
                Condition::Ready(of) => self.require_gateways(Some(of), "")?,
                _ => {}
            },
            Step::StateLoad(state) => self.require_running(&state.worker)?,
            Step::Health(health) => self.require_running(&health.worker)?,
            Step::Fault(fault) => self.require_running(&fault.worker)?,
            Step::Reports(reports) => self.require_running(&reports.worker)?,
            // Under a controller the gateways hear of a worker from the controller alone.
            Step::Join(_) | Step::Leave(_) | Step::Replace(_) | Step::Restart(_) => {
                let gw = matches!(step, Step::Restart(n) | Step::Replace(n) if self.is_gateway(n));
                let why = if gw {
                    "a gateway cannot learn its workers"
                } else {
                    "no gateway learns of a worker's change"
                };
                ensure!(
                    self.replica == Replica::Running,
                    "the controller replica is not running: {why} until it runs"
                );
                if !gw && !matches!(step, Step::Restart(n) if self.leader == Some(n.as_str())) {
                    self.require_gateways(
                        Some(EACH_GATEWAY),
                        ": it cannot report a worker's change until it runs",
                    )?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        ensure!(
            self.replica == Replica::Running,
            "the script ends with the controller replica not running: the rules read its page"
        );
        for name in self.gateways {
            let live = self.live_gateways.contains(name.as_str());
            ensure!(
                live,
                "the script ends with the gateway `{name}` not running: the rules read its page"
            );
        }
        for name in &self.later {
            ensure!(
                self.started.contains(name),
                "the worker `{name}` states `joins: later`, and no `join` step joins it"
            );
        }
        Ok(())
    }

    fn is_gateway(&self, name: &str) -> bool {
        self.gateways.iter().any(|g| g == name)
    }

    fn gateway_op(&mut self, word: &str, name: &'a str, stop: bool) -> Result<bool> {
        if !self.is_gateway(name) {
            return Ok(false);
        }
        if self.leader.is_none() {
            return Err(not_supported_yet(&format!(
                "{word} of a gateway without `controller`"
            )));
        }
        if stop {
            let ok = self.live_gateways.remove(name);
            ensure!(ok, "the gateway `{name}` is already stopped");
        } else {
            self.live_gateways.insert(name);
            *self.gateway_gen.entry(name).or_default() += 1;
        }
        Ok(true)
    }

    pub(super) fn gateway_generations(&self) -> BTreeMap<&'a str, Option<u32>> {
        self.gateways
            .iter()
            .map(|g| {
                let s = g.as_str();
                (
                    s,
                    self.live_gateways.contains(s).then(|| self.gateway_gen[s]),
                )
            })
            .collect()
    }

    fn require_gateways(&self, of: Option<&str>, why: &str) -> Result<()> {
        for name in self.gateways {
            let hit = of.map_or(name == &self.gateways[0], |o| {
                o == EACH_GATEWAY || o == name
            });
            let live = self.live_gateways.contains(name.as_str());
            ensure!(!hit || live, "the gateway `{name}` is not running{why}");
        }
        Ok(())
    }

    fn refuse_non_worker(&self, word: &str, name: &str) -> Result<()> {
        if self.gateways.iter().any(|gateway| gateway == name) {
            return Err(not_supported_yet(&format!("{word} of a gateway")));
        }
        if self.leader == Some(name) {
            return Err(not_supported_yet(&format!(
                "{word} of a controller replica"
            )));
        }
        Ok(())
    }

    fn require_started(&self, worker: &str) -> Result<()> {
        ensure!(
            self.started.contains(worker),
            "the worker `{worker}` has not joined yet"
        );
        Ok(())
    }

    fn require_running(&self, worker: &str) -> Result<()> {
        self.require_started(worker)?;
        ensure!(
            self.alive.contains(worker),
            "the worker `{worker}` is not running"
        );
        Ok(())
    }

    fn require_placeholders(&self, text: &str, of_a_request: bool) -> Result<()> {
        for name in placeholders(text) {
            if !(of_a_request && name == REQUEST_NUMBER) {
                self.require_started(name)
                    .with_context(|| format!("the placeholder `${{{name}}}`"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/cell/membership/tests.rs"]
mod tests;
