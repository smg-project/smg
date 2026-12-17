//! Checks of membership steps (`join`, `leave`, `restart`) and `joins: later`.

use std::collections::BTreeSet;

use anyhow::{ensure, Context, Result};

use super::{
    each_text, not_supported_yet, placeholders, Cell, Condition, ReportRead, Step, Worker,
    REQUEST_NUMBER,
};

pub(super) struct Tracker<'a> {
    later: BTreeSet<&'a str>,
    started: BTreeSet<&'a str>,
    registered: BTreeSet<&'a str>,
    gateways: &'a [String],
    controller: bool,
    grpc: bool,
}

impl<'a> Tracker<'a> {
    pub(super) fn new(cell: &'a Cell, gateways: &'a [String]) -> Result<Self> {
        let controller = cell.states_controller();
        let grpc = cell.workers.iter().any(Worker::speaks_grpc);
        let mut later = BTreeSet::new();
        let mut started = BTreeSet::new();
        let mut registered = BTreeSet::new();
        for worker in &cell.workers {
            let name = worker.name.as_str();
            if worker.starts_later() {
                later.insert(name);
            } else {
                started.insert(name);
                registered.insert(name);
            }
        }
        if !later.is_empty() {
            if controller {
                return Err(not_supported_yet(
                    "`workers[].joins: later` under `controller`",
                ));
            }
            if grpc {
                return Err(not_supported_yet("`workers[].joins: later` over gRPC"));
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
            gateways,
            controller,
            grpc,
        })
    }

    pub(super) fn join(
        &mut self,
        name: &'a str,
        known: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        self.check_mode("`join`")?;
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
        Ok(())
    }

    pub(super) fn leave(&mut self, name: &str, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        self.check_mode("`leave`")?;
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

    pub(super) fn restart(&self, name: &str, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        self.check_mode("`restart`")?;
        if self.gateways.iter().any(|gateway| gateway == name) {
            return Err(not_supported_yet("`restart` of a gateway"));
        }
        known(name)?;
        ensure!(
            self.started.contains(name),
            "the worker `{name}` has not joined yet"
        );
        Ok(())
    }

    pub(super) fn check_step(&self, step: &Step) -> Result<()> {
        match step {
            Step::Send(send) => {
                if let Some(worker) = &send.to {
                    self.require_started(worker)?;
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
            Step::StateLoad(state) => self.require_started(&state.worker)?,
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

    fn check_mode(&self, word: &str) -> Result<()> {
        if self.controller {
            return Err(not_supported_yet(&format!("{word} under `controller`")));
        }
        if self.grpc {
            return Err(not_supported_yet(&format!("{word} over gRPC")));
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
