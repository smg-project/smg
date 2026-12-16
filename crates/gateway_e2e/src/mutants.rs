//! Runs each cell under each of its mutants and fails when a cell still passes.

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use tokio::{sync::Semaphore, task::JoinSet, time::timeout};

use crate::{
    bed::{self, Bed},
    cell::Loaded,
    expect, files, http, invariants,
    script::{self, Seen},
    suite::{self, Outcome, RunFolder, Settings},
};

/// The mutated cells to run and the selected cells that carry no mutant yet.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    cases: Vec<MutantCase>,
    pub unmutated: Vec<String>,
    pub mutated_cells: usize,
    pub cells: usize,
}

impl Plan {
    pub fn len(&self) -> usize {
        self.cases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cases.is_empty()
    }

    /// Whether any mutated cell in this plan states `controller`.
    pub fn states_controller(&self) -> bool {
        self.cases
            .iter()
            .any(|case| case.cell.cell.states_controller())
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MutantCase {
    cell_name: String,
    mutant: String,
    cell: Loaded,
}

/// How one mutant of one cell ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutantOutcome {
    pub cell: String,
    pub mutant: String,
    /// Passed when the cell failed under the mutant; failed when the cell
    /// still passed or its bed did not come up.
    pub outcome: Outcome,
    /// The first finding of the cell that killed the mutant, where killed.
    pub killed_by: Option<String>,
}

impl MutantOutcome {
    pub fn passed(&self) -> bool {
        self.outcome.passed()
    }
}

/// The result of running every mutant of the selected cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub outcomes: Vec<MutantOutcome>,
    pub unmutated: Vec<String>,
    pub cells: usize,
}

impl Report {
    /// 0 when every mutant was killed, 1 when any survived or failed to start.
    pub fn exit_code(&self) -> u8 {
        if self.outcomes.iter().all(MutantOutcome::passed) {
            suite::ALL_PASSED
        } else {
            suite::A_CELL_FAILED
        }
    }

    /// Reports a failed run's path, or removes a passing temporary folder.
    pub fn close_run_folder(&self, out: &Path, made: Option<RunFolder>) -> Result<Option<String>> {
        let outcomes: Vec<Outcome> = self.outcomes.iter().map(|e| e.outcome.clone()).collect();
        suite::close_run_folder(out, made, &outcomes)
    }
}

/// Validates every selected cell's mutants, applies each spec patch, and lists
/// the selected cells that carry no mutant yet.
pub fn plan(cells: &[Loaded], names: &[String]) -> Result<Plan> {
    suite::known(cells, names)?;
    let (mut cases, mut unmutated) = (Vec::new(), Vec::new());
    let (mut mutated_cells, mut total) = (0, 0);
    for cell in cells.iter().filter(|cell| suite::named(cell, names)) {
        let of = || format!("the cell {}", cell.name);
        cell.cell.check().with_context(of)?;
        total += 1;
        let mutants = cell.cell.mutants();
        if mutants.is_empty() {
            unmutated.push(cell.name.clone());
            continue;
        }
        mutated_cells += 1;
        for mutant in mutants {
            let spec_text = mutant.patch_spec(&cell.spec_text).with_context(of)?;
            cases.push(MutantCase {
                cell_name: cell.name.clone(),
                mutant: mutant.name.clone(),
                cell: Loaded {
                    name: format!("{}/{}", cell.name, mutant.name),
                    dir: cell.dir.clone(),
                    cell: cell.cell.clone(),
                    spec_text,
                },
            });
        }
    }
    Ok(Plan {
        cases,
        unmutated,
        mutated_cells,
        cells: total,
    })
}

/// Plans and runs every mutant of the cells `names` select, `settings.jobs` at once.
pub async fn run(cells: Vec<Loaded>, names: &[String], settings: Settings) -> Result<Report> {
    let planned = plan(&cells, names)?;
    run_plan(cells, planned, settings).await
}

/// Runs a planned mutant set, `settings.jobs` at once.
pub async fn run_plan(cells: Vec<Loaded>, plan: Plan, mut settings: Settings) -> Result<Report> {
    if plan.cases.is_empty() {
        return Ok(Report {
            outcomes: Vec::new(),
            unmutated: plan.unmutated,
            cells: plan.cells,
        });
    }
    settings.out = suite::whole(&settings.out)?;
    suite::outside(&cells, &settings.out)?;
    suite::claim_folders(plan.cases.iter().map(|case| &case.cell), &settings.out)?;
    let client = http::client()?;
    let settings = Arc::new(settings);
    let slots = Arc::new(Semaphore::new(settings.jobs.clamp(1, plan.cases.len())));
    let mut running = JoinSet::new();
    for (index, case) in plan.cases.into_iter().enumerate() {
        let (client, settings, slots) = (client.clone(), settings.clone(), slots.clone());
        running.spawn(async move {
            let _slot = slots.acquire().await;
            (index, one(&case, &settings, &client).await)
        });
    }
    let mut outcomes = Vec::new();
    while let Some(joined) = running.join_next().await {
        outcomes.push(joined.context("a mutant's task ended on its own")?);
    }
    outcomes.sort_by_key(|(index, _)| *index);
    Ok(Report {
        outcomes: outcomes.into_iter().map(|(_, outcome)| outcome).collect(),
        unmutated: plan.unmutated,
        cells: plan.cells,
    })
}

async fn one(case: &MutantCase, settings: &Settings, client: &Client) -> MutantOutcome {
    let start = Instant::now();
    let dir = settings.out.join(&case.cell.name);
    let (findings, killed_by) =
        match timeout(suite::CELL_TIMEOUT, evaluate(case, settings, &dir, client)).await {
            Ok(Ok(Some(reason))) => (Vec::new(), Some(reason)),
            Ok(Ok(None)) => (
                vec![format!(
                    "the cell still passed under mutant `{}`",
                    case.mutant
                )],
                None,
            ),
            Ok(Err(error)) => (vec![format!("{error:#}")], None),
            Err(_) => (
                vec![format!(
                    "the cell did not end within {} s under mutant `{}`",
                    suite::CELL_TIMEOUT.as_secs(),
                    case.mutant
                )],
                None,
            ),
        };
    MutantOutcome {
        cell: case.cell_name.clone(),
        mutant: case.mutant.clone(),
        outcome: Outcome {
            name: format!("{} [{}]", case.cell_name, case.mutant),
            findings,
            took: start.elapsed(),
            dir,
        },
        killed_by,
    }
}

async fn evaluate(
    case: &MutantCase,
    settings: &Settings,
    dir: &Path,
    client: &Client,
) -> Result<Option<String>> {
    bed::own_run_folder(dir)
        .and_then(|()| files::make_way(&dir.join(suite::SEEN_FILE)))
        .with_context(|| {
            format!(
                "the run folder was not ready under mutant `{}`",
                case.mutant
            )
        })?;
    // A bed that fails to start never ran the cell's checks, so it cannot kill a mutant.
    let mut bed = Bed::start(&case.cell, &settings.programs, dir, client)
        .await
        .with_context(|| format!("the bed did not come up under mutant `{}`", case.mutant))?;
    let seen = script::run(&case.cell.cell, &mut bed, client).await;
    let result = match seen {
        Err(error) => Ok(Some(format!("{error:#}"))),
        Ok(seen) => match write_seen(dir, &seen) {
            Err(error) => Err(error).with_context(|| {
                format!(
                    "writing {} failed under mutant `{}`",
                    suite::SEEN_FILE,
                    case.mutant
                )
            }),
            Ok(()) => {
                let fill = |text: &str| script::fill(text, None, &bed);
                let mut findings = expect::check(&case.cell.cell.expect, &seen, &fill);
                findings.extend(invariants::check(&case.cell, &seen, &bed, client).await);
                Ok(findings.into_iter().next())
            }
        },
    };
    bed.stop().await;
    result
}

fn write_seen(dir: &Path, seen: &Seen) -> Result<()> {
    let text = serde_json::to_string_pretty(seen).map_err(|error| anyhow!(error))?;
    files::publish(&dir.join(suite::SEEN_FILE), text.as_bytes())
}

#[cfg(test)]
#[path = "../tests/unit/mutants/tests.rs"]
mod tests;
