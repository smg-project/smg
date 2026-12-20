//! The topology of a bed: every program a cell states, by name, on ports of its own.

use anyhow::{anyhow, Result};

use crate::cell::{worker_program, Cell, Joins, Worker};

/// The ports of a controller replica: its gateway, control, replication and
/// admin listeners.
const CONTROLLER_PORTS: usize = 4;

/// The leading replica of the controller, on its four listeners' ports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ControllerPlace {
    pub(super) name: String,
    pub(super) gateway_port: u16,
    pub(super) control_port: u16,
    pub(super) replication_port: u16,
    pub(super) admin_port: u16,
}

/// A gateway, on its own port and its metrics page's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct GatewayPlace {
    pub(super) name: String,
    pub(super) ports: (u16, u16),
}

/// A mock worker, on its own port, its admin API's, and (for prefill or encode) its bootstrap port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WorkerPlace {
    pub(super) spec: Worker,
    pub(super) ports: (u16, u16),
    pub(super) bootstrap_port: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Topology {
    pub(super) controller: Option<ControllerPlace>,
    /// The default one first.
    pub(super) gateways: Vec<GatewayPlace>,
    pub(super) workers: Vec<WorkerPlace>,
    /// The workers that start when the bed is told, not with it.
    pub(super) later: Vec<WorkerPlace>,
}

impl Topology {
    pub(super) fn ports(cell: &Cell) -> usize {
        let controller = cell.leader().map_or(0, |_| CONTROLLER_PORTS);
        let bootstrap = cell
            .workers
            .iter()
            .filter(|worker| worker.needs_bootstrap_port())
            .count();
        2 * (cell.gateway_names().len() + cell.workers.len()) + bootstrap + controller
    }

    /// The programs of `cell`, each on its own ports from `numbers`.
    pub(super) fn of(cell: &Cell, numbers: &[u16]) -> Result<Self> {
        cell.programs()?;
        let mut numbers = numbers.iter().copied();
        let mut next = || numbers.next().ok_or_else(|| anyhow!("too few free ports"));
        let controller = match cell.leader() {
            Some(name) => Some(ControllerPlace {
                name: name.to_string(),
                gateway_port: next()?,
                control_port: next()?,
                replication_port: next()?,
                admin_port: next()?,
            }),
            None => None,
        };
        let mut gateways = Vec::new();
        for name in cell.gateway_names() {
            let ports = (next()?, next()?);
            gateways.push(GatewayPlace { name, ports });
        }
        let (mut workers, mut later) = (Vec::new(), Vec::new());
        for spec in cell.workers.iter().cloned() {
            let starts_later = spec.joins.flatten() == Some(Joins::Later);
            let pair = (next()?, next()?);
            let bootstrap_port = if spec.needs_bootstrap_port() {
                Some(next()?)
            } else {
                None
            };
            let place = WorkerPlace {
                spec,
                ports: pair,
                bootstrap_port,
            };
            if starts_later {
                later.push(place);
            } else {
                workers.push(place);
            }
        }
        Ok(Self {
            controller,
            gateways,
            workers,
            later,
        })
    }
}

impl WorkerPlace {
    pub(super) fn program(&self) -> String {
        worker_program(&self.spec.name)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/bed/topology/tests.rs"]
mod tests;
