//! Runs each cell under each of its mutants and fails when a cell still passes.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    future::{pending, Future},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use tokio::time::timeout;

use crate::{
    bed::{self, Bed},
    cell::{Cell, Loaded},
    expect, files, script,
    suite::{self, Outcome, RunFolder, Settings},
};

/// How a cancellable mutant run ended.
pub type Run<S> = suite::Run<S, Report>;

/// The mutated cells to run and the selected cells that carry neither
/// `mutants` nor `not_under` specs.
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
    // Shared across siblings with `mutants` and `not_under` cleared.
    cell: Arc<Cell>,
    spec_text: Vec<u8>,
}

/// How one mutant of one cell ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutantOutcome {
    pub cell: String,
    pub mutant: String,
    /// Passed when an expectation failed while every send got an answer and
    /// all invariants and traces held; failed otherwise.
    pub outcome: Outcome,
    /// The first expectation finding that killed the mutant, where killed.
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
    /// 0 when every mutant was killed, 1 when any survived, timed out, or errored.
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
/// the selected cells that carry neither `mutants` nor `not_under` specs.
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
            if cell.cell.not_under_files().next().is_none() {
                unmutated.push(cell.name.clone());
            }
            continue;
        }
        mutated_cells += 1;
        let mut base = cell.cell.clone();
        (base.mutants, base.not_under) = (None, None);
        let shared = Arc::new(base);
        for mutant in mutants {
            let spec_text = mutant.patch_spec(&cell.spec_text).with_context(of)?;
            cases.push(MutantCase {
                cell_name: cell.name.clone(),
                mutant: mutant.name.clone(),
                run_name: format!("{}/{}", cell.name, mutant.name),
                dir: cell.dir.clone(),
                cell: Arc::clone(&shared),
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

/// Plans and runs every mutant of the cells `names` select, `settings.jobs` at once.
pub async fn run(cells: Vec<Loaded>, names: &[String], settings: Settings) -> Result<Report> {
    let planned = plan(&cells, names)?;
    match run_plan_until(cells, planned, settings, pending::<Infallible>()).await? {
        Run::Completed {
            outcomes,
            cleanup_errors,
        } => {
            ensure!(
                cleanup_errors.is_empty(),
                "failed to clean up every bed program:\n{}",
                cleanup_errors.join("\n")
            );
            Ok(outcomes)
        }
        Run::Stopped { signal, .. } => match signal {},
    }
}

/// Runs a planned mutant set, stopping early when `stop` resolves. Every running
/// mutant task is cancelled and joined so its bed kills and reaps its programs
/// before this returns [`Run::Stopped`], carrying any teardown errors alongside.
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
            outcomes: Report {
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
    for case in &plan.cases {
        suite::inside(&case.run_name, &settings.out)
            .with_context(|| format!("the mutant {}", case.run_name))?;
    }
    let mut by_depth: Vec<&str> = plan.cases.iter().map(|c| c.run_name.as_str()).collect();
    by_depth.sort_by_key(|name| Path::new(name).components().count());
    let mut made = Vec::with_capacity(by_depth.len());
    for name in by_depth {
        let dir = settings.out.join(name);
        bed::own_run_folder(&dir).with_context(|| format!("the mutant {name}"))?;
        made.push((name.to_string(), dir));
    }
    suite::unshared(&made)?;
    let settings = Arc::new(settings);
    let ran = suite::run_parallel_until(
        plan.cases,
        settings.jobs,
        stop,
        "a mutant's task ended on its own",
        |case, client, cleanup_errors| {
            let settings = Arc::clone(&settings);
            async move { one(case, &settings, &client, cleanup_errors).await }
        },
    )
    .await?;
    Ok(match ran {
        suite::Run::Completed {
            outcomes,
            cleanup_errors,
        } => Run::Completed {
            outcomes: Report {
                outcomes,
                unmutated: plan.unmutated,
                cells: plan.cells,
            },
            cleanup_errors,
        },
        suite::Run::Stopped {
            signal,
            cleanup_errors,
        } => Run::Stopped {
            signal,
            cleanup_errors,
        },
    })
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
        run_mutant(
            &loaded,
            &case.mutant,
            settings,
            &dir,
            client,
            cleanup_errors,
        ),
    )
    .await
    {
        Ok(Ok(outcome)) => outcome,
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
        outcome: Outcome {
            name: format!("{} [{}]", case.cell_name, case.mutant),
            findings,
            took: start.elapsed(),
            dir,
        },
        cell: case.cell_name,
        mutant: case.mutant,
        killed_by,
    }
}

async fn run_mutant(
    loaded: &Loaded,
    mutant: &str,
    settings: &Settings,
    dir: &Path,
    client: &Client,
    cleanup_errors: Arc<Mutex<Vec<String>>>,
) -> Result<(Vec<String>, Option<String>)> {
    let startup = || format!("the bed did not come up under mutant `{mutant}`");
    bed::own_run_folder(dir)
        .and_then(|()| files::make_way(&dir.join(suite::SEEN_FILE)))
        .with_context(startup)?;
    let mut bed = Bed::start_reporting(loaded, &settings.programs, dir, client, cleanup_errors)
        .await
        .with_context(startup)?;
    let result = eval_mutant_on_bed(loaded, mutant, dir, &mut bed, client).await;
    bed.stop().await;
    result
}

/// Runs the script, expectations, invariants, and decision-origin trace on an
/// already-started mutant bed. Counts a kill only when every send got an answer,
/// at least one expectation fails, and all invariants and trace checks hold.
async fn eval_mutant_on_bed(
    loaded: &Loaded,
    mutant: &str,
    dir: &Path,
    bed: &mut Bed,
    client: &Client,
) -> Result<(Vec<String>, Option<String>)> {
    let (mut seen, ran) = script::run_to_end(&loaded.cell, bed, client).await;
    if let Err(error) = ran {
        let error = error.context(format!(
            "the cell did not run to its end under mutant `{mutant}`"
        ));
        return match suite::write_seen(dir, &seen) {
            Ok(()) => Err(error),
            Err(why) => Err(anyhow!(
                "{error:#}; also failed to write {}: {why:#}",
                suite::SEEN_FILE
            )),
        };
    }
    suite::write_seen(dir, &seen)?;
    for (of, got) in &seen.answers {
        if let Some(answer) = got.iter().find(|answer| !answer.came()) {
            bail!(
                "mutant `{mutant}`: the send `{of}` got no answer: {}",
                answer.in_short()
            );
        }
    }
    let fill = |text: &str| script::fill(text, None, bed);
    let expect_findings = expect::check(&loaded.cell.expect, &seen, &fill);
    let inv_findings =
        suite::check_invariants_and_trace(loaded, &mut seen, bed, dir, client).await?;
    let mut findings = Vec::new();
    match expect_findings.first() {
        None => findings.push(format!("the cell still passed under mutant `{mutant}`")),
        Some(first) if !inv_findings.is_empty() => findings.push(format!(
            "an expectation caught mutant `{mutant}` ({first}), but the findings below keep it \
             from counting as a kill"
        )),
        Some(_) => {}
    }
    findings.extend(inv_findings);
    let killed_by = findings
        .is_empty()
        .then(|| expect_findings.into_iter().next())
        .flatten();
    Ok((findings, killed_by))
}

#[cfg(test)]
#[path = "../tests/unit/mutants/tests.rs"]
mod tests;
