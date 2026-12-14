//! The topology of a bed: every program a cell states, by name, on ports of its own.

use std::collections::BTreeSet;

use anyhow::{anyhow, ensure, Result};

use crate::cell::{is_plain_name, Cell, Controller, Joins, Worker};

const DEFAULT_GATEWAY: &str = "gateway";

/// A gateway, on its own port and its metrics page's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct GatewayPlace {
    pub(super) name: String,
    pub(super) ports: (u16, u16),
}

/// A mock worker, on its own port and its admin API's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WorkerPlace {
    pub(super) spec: Worker,
    pub(super) ports: (u16, u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Topology {
    /// It has no ports: no bed starts a controller yet.
    pub(super) controller: Option<Controller>,
    /// The default one first.
    pub(super) gateways: Vec<GatewayPlace>,
    pub(super) workers: Vec<WorkerPlace>,
    /// The workers that start when the bed is told, not with it.
    pub(super) later: Vec<WorkerPlace>,
}

impl Topology {
    pub(super) fn ports(cell: &Cell) -> usize {
        2 * (gateway_names(cell).len() + cell.workers.len())
    }

    /// The name of each program of `cell`, its log's in the run folder: plain,
    /// and no other program's. A cell that names no gateway is refused.
    pub(super) fn programs(cell: &Cell) -> Result<Vec<String>> {
        let gateways = gateway_names(cell);
        ensure!(!gateways.is_empty(), "the cell names no gateway");
        let workers = cell.workers.iter().map(|worker| program_of(&worker.name));
        let programs: Vec<String> = gateways.into_iter().chain(workers).collect();
        let mut named = BTreeSet::new();
        for name in &programs {
            ensure!(
                is_plain_name(name),
                "the program name `{name}` is not small letters, digits and dashes"
            );
            let new = named.insert(name);
            ensure!(new, "two programs of the cell are named `{name}`");
        }
        Ok(programs)
    }

    /// The programs of `cell`, each on two of `numbers`.
    pub(super) fn of(cell: &Cell, numbers: &[u16]) -> Result<Self> {
        Self::programs(cell)?;
        let mut numbers = numbers.iter().copied();
        let mut ports = || match (numbers.next(), numbers.next()) {
            (Some(own), Some(beside)) => Ok((own, beside)),
            _ => Err(anyhow!("too few free ports")),
        };
        let mut gateways = Vec::new();
        for name in gateway_names(cell) {
            let ports = ports()?;
            gateways.push(GatewayPlace { name, ports });
        }
        let (mut workers, mut later) = (Vec::new(), Vec::new());
        for spec in cell.workers.iter().cloned() {
            let starts_later = spec.joins.flatten() == Some(Joins::Later);
            let place = WorkerPlace {
                spec,
                ports: ports()?,
            };
            if starts_later {
                later.push(place);
            } else {
                workers.push(place);
            }
        }
        Ok(Self {
            controller: cell.controller.clone().flatten(),
            gateways,
            workers,
            later,
        })
    }
}

impl WorkerPlace {
    pub(super) fn program(&self) -> String {
        program_of(&self.spec.name)
    }
}

fn gateway_names(cell: &Cell) -> Vec<String> {
    let stated = cell.gateways.clone().flatten();
    stated.unwrap_or_else(|| vec![DEFAULT_GATEWAY.to_string()])
}

fn program_of(name: &str) -> String {
    format!("worker-{name}")
}

#[cfg(test)]
#[path = "../../tests/unit/bed/topology/tests.rs"]
mod tests;
