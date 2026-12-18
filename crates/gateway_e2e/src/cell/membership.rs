//! Checks of membership steps (`join`, `leave`, `restart`, `replace`, `kill`) and `joins: later`.

use std::collections::BTreeSet;

use anyhow::{ensure, Context, Result};

use super::{
    each_text, not_supported_yet, placeholders, Cell, Condition, Kill, ReportRead, Step,
    REQUEST_NUMBER,
};

pub(super) struct Tracker<'a> {
    later: BTreeSet<&'a str>,
    started: BTreeSet<&'a str>,
    registered: BTreeSet<&'a str>,
    alive: BTreeSet<&'a str>,
    gateways: &'a [String],
    leader: Option<&'a str>,
}

impl<'a> Tracker<'a> {
    pub(super) fn new(cell: &'a Cell, gateways: &'a [String]) -> Result<Self> {
        let mut later = BTreeSet::new();
        let mut started = BTreeSet::new();
        let mut registered = BTreeSet::new();
        let mut alive = BTreeSet::new();
        for worker in &cell.workers {
            let name = worker.name.as_str();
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
            leader: cell.leader(),
        })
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
        self.refuse_non_worker("`restart`", name)?;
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
        self.refuse_non_worker("`replace`", name)?;
        known(name)?;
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

    pub(super) fn kill(&mut self, kill: &Kill, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        let Kill::Process(name) = kill else {
            return Err(not_supported_yet("`kill` at a lease point"));
        };
        self.refuse_non_worker("`kill`", name)?;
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
                    metric.check(
                        &|text, of_req| self.require_placeholders(text, of_req),
                        &|_| Ok(()),
                    )?;
                }
                _ => {}
            },
            Step::StateLoad(state) => self.require_running(&state.worker)?,
            _ => {}
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        for name in &self.later {
            ensure!(
                self.started.contains(name),
                "the worker `{name}` states `joins: later`, and no `join` step joins it"
            );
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
