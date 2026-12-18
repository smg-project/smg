//! Runs each cell under each of its mutants and fails when a cell still passes.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    future::{pending, ready, Future},
    path::{Path, PathBuf},
    pin::pin,
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use reqwest::Client;
use tokio::{sync::Semaphore, task::JoinSet, time::timeout};

use crate::{
    cell::{Cell, Loaded},
    http,
    suite::{self, CellRun, Checks, Joined, Outcome, RunFolder, Settings},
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
        self.cases.iter().any(|case| case.cell.states_controller())
    }
}

#[derive(Debug, Clone, PartialEq)]
struct MutantCase {
    cell_name: String,
    mutant: String,
    run_name: String,
    dir: PathBuf,
    // Shared across siblings with `mutants` cleared so planning avoids quadratic copies.
    cell: Arc<Cell>,
    spec_text: Vec<u8>,
}

/// How one mutant of one cell ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutantOutcome {
    pub cell: String,
    pub mutant: String,
    /// Passed when the cell failed on gateway behavior under the mutant; failed
    /// when the cell still passed, timed out, failed to start, or hit a harness
    /// observation error.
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
    /// 0 when every mutant was killed, 1 when any survived, timed out, failed
    /// to start, or hit a harness observation error.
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
        cell.check().with_context(of)?;
        total += 1;
        let mutants = cell.cell.mutants();
        if mutants.is_empty() {
            unmutated.push(cell.name.clone());
            continue;
        }
        mutated_cells += 1;
        let mut base_cell = cell.cell.clone();
        base_cell.mutants = None;
        base_cell.not_under = None;
        let shared_cell = Arc::new(base_cell);
        for mutant in mutants {
            let spec_text = mutant.patch_spec(&cell.spec_text).with_context(of)?;
            cases.push(MutantCase {
                cell_name: cell.name.clone(),
                mutant: mutant.name.clone(),
                run_name: format!("{}/{}", cell.name, mutant.name),
                dir: cell.dir.clone(),
                cell: Arc::clone(&shared_cell),
                spec_text,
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

/// How a cancellable mutant run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Run<S> {
    /// Every planned mutant ran to its end, alongside any bed teardown errors.
    Completed {
        report: Report,
        cleanup_errors: Vec<String>,
    },
    /// The run stopped before finishing, alongside any bed teardown errors.
    Stopped {
        signal: S,
        cleanup_errors: Vec<String>,
    },
}

/// Plans and runs every mutant of the cells `names` select, `settings.jobs` at once.
pub async fn run(cells: Vec<Loaded>, names: &[String], settings: Settings) -> Result<Report> {
    let planned = plan(&cells, names)?;
    run_plan(cells, planned, settings).await
}

/// Runs a planned mutant set, `settings.jobs` at once.
pub async fn run_plan(cells: Vec<Loaded>, plan: Plan, settings: Settings) -> Result<Report> {
    match run_plan_until(cells, plan, settings, pending::<Infallible>()).await? {
        Run::Completed {
            report,
            cleanup_errors,
        } => {
            ensure!(
                cleanup_errors.is_empty(),
                "failed to clean up every bed program:\n{}",
                cleanup_errors.join("\n")
            );
            Ok(report)
        }
        Run::Stopped { signal, .. } => match signal {},
    }
}

/// Like [`run_plan`], stopping early when `stop` resolves. Every running mutant
/// task is cancelled and joined so its bed kills and reaps its programs before
/// this returns [`Run::Stopped`], carrying any teardown errors alongside the result.
pub async fn run_plan_until<F, S>(
    cells: Vec<Loaded>,
    plan: Plan,
    mut settings: Settings,
    stop: F,
) -> Result<Run<S>>
where
    F: Future<Output = S>,
{
    if plan.cases.is_empty() {
        return Ok(Run::Completed {
            report: Report {
                outcomes: Vec::new(),
                unmutated: plan.unmutated,
                cells: plan.cells,
            },
            cleanup_errors: Vec::new(),
        });
    }
    settings.out = suite::whole(&settings.out)?;
    suite::outside(&cells, &settings.out)?;
    drop(cells);
    suite::claim_folders(
        plan.cases
            .iter()
            .map(|case| (case.run_name.as_str(), case.cell.as_ref())),
        &settings.out,
    )?;
    let client = http::client()?;
    let mut stop = pin!(stop);
    tokio::select! {
        biased;
        signal = &mut stop => return Ok(Run::Stopped {
            signal,
            cleanup_errors: Vec::new(),
        }),
        () = ready(()) => {}
    }
    let settings = Arc::new(settings);
    let slots = Arc::new(Semaphore::new(settings.jobs.clamp(1, plan.cases.len())));
    let cleanup_errors = Arc::new(Mutex::new(Vec::new()));
    let mut running = JoinSet::new();
    for (index, case) in plan.cases.into_iter().enumerate() {
        let (client, settings, slots, cleanup_errors) = (
            client.clone(),
            settings.clone(),
            slots.clone(),
            cleanup_errors.clone(),
        );
        running.spawn(async move {
            let _slot = slots.acquire().await;
            (index, one(case, &settings, &client, cleanup_errors).await)
        });
    }
    match suite::join_until_items(
        running,
        stop,
        cleanup_errors,
        "a mutant's task ended on its own",
    )
    .await?
    {
        Joined::Completed {
            items,
            cleanup_errors,
        } => Ok(Run::Completed {
            report: Report {
                outcomes: items,
                unmutated: plan.unmutated,
                cells: plan.cells,
            },
            cleanup_errors,
        }),
        Joined::Stopped {
            signal,
            cleanup_errors,
        } => Ok(Run::Stopped {
            signal,
            cleanup_errors,
        }),
    }
}

async fn one(
    case: MutantCase,
    settings: &Settings,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> MutantOutcome {
    let start = Instant::now();
    let dir = settings.out.join(&case.run_name);
    let loaded = Loaded {
        name: case.run_name,
        dir: case.dir,
        cell: (*case.cell).clone(),
        spec_text: case.spec_text,
        specs: BTreeMap::new(),
    };
    let (findings, killed_by) = match timeout(
        suite::CELL_TIMEOUT,
        suite::run_cell(
            &loaded,
            settings,
            &dir,
            client,
            Checks::UntilBroken,
            cleanup_errors,
        ),
    )
    .await
    {
        Ok(run) => verdict(&case.mutant, run),
        Err(_) => (
            vec![format!(
                "the cell did not end within {} s under mutant `{}`",
                suite::CELL_TIMEOUT.as_secs(),
                case.mutant
            )],
            None,
        ),
    };
    let name = format!("{} [{}]", case.cell_name, case.mutant);
    MutantOutcome {
        cell: case.cell_name,
        mutant: case.mutant,
        outcome: Outcome {
            name,
            findings,
            took: start.elapsed(),
            dir,
        },
        killed_by,
    }
}

fn verdict(mutant: &str, run: CellRun) -> (Vec<String>, Option<String>) {
    match run {
        CellRun::StartFailed(error) => (
            vec![format!(
                "the bed did not come up under mutant `{mutant}`: {error:#}"
            )],
            None,
        ),
        CellRun::HarnessError(error) => (
            vec![format!(
                "the harness could not observe mutant `{mutant}`: {error:#}"
            )],
            None,
        ),
        CellRun::ScriptFailed(error) => (Vec::new(), Some(format!("{error:#}"))),
        CellRun::Checked(findings) => match findings.into_iter().next() {
            Some(reason) => (Vec::new(), Some(reason)),
            None => (
                vec![format!("the cell still passed under mutant `{mutant}`")],
                None,
            ),
        },
    }
}

#[cfg(test)]
#[path = "../tests/unit/mutants/tests.rs"]
mod tests;
