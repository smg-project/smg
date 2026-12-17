//! The command line of `gateway-e2e` on Unix.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

use std::{
    env,
    path::{Path, PathBuf},
    process::ExitCode,
    thread,
};

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use gateway_e2e::{
    bed::{self, Programs},
    cell::{self, Loaded},
    coverage::Coverage,
    documents,
    suite::{self, Outcome, Settings},
};
use tokio::runtime::Builder;

use crate::NO_RUN;

/// The cells that stand in the crate's own folder.
const CELLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cells");

#[derive(Parser, Debug)]
#[command(
    name = "gateway-e2e",
    version,
    about = "End-to-end cells of the policy spec: the real gateway in front of mock workers"
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Run cells, each on a gateway and mock workers of its own
    Run(RunCmd),
    /// Check policy documents, controller refusals, and routing flags
    Documents {
        /// Gateway binary (defaults to `smg` beside this program)
        #[arg(long)]
        gateway_bin: Option<PathBuf>,
        /// Controller binary (defaults to `smg-grand-central` beside this program)
        #[arg(long)]
        controller_bin: Option<PathBuf>,
        /// Mock worker binary (defaults to `mock-worker` beside this program)
        #[arg(long)]
        mock_worker_bin: Option<PathBuf>,
        /// Run folder, new or empty, kept after the run (defaults to a private
        /// temporary folder, removed when every case passed)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Cases to run at once (defaults to half the cores, at most 8)
        #[arg(long)]
        jobs: Option<usize>,
        /// Case names as group/case (runs every case by default)
        names: Vec<String>,
    },
    /// List the cells, each with what it shows
    List(CellsArgs),
    /// Count the cells that use each path and choice of the policy spec
    Coverage(CoverageCmd),
}

#[derive(Args, Debug)]
struct CellsArgs {
    /// The folder of the cells
    #[arg(long, default_value = CELLS)]
    cells: PathBuf,
}

#[derive(Args, Debug)]
struct RunCmd {
    #[command(flatten)]
    cells: CellsArgs,

    /// The gateway binary (default: `smg` beside this program)
    #[arg(long)]
    gateway_bin: Option<PathBuf>,

    /// The mock worker binary (default: `mock-worker` beside this program)
    #[arg(long)]
    mock_worker_bin: Option<PathBuf>,

    /// The controller binary (default: `smg-grand-central` beside this program)
    #[arg(long)]
    controller_bin: Option<PathBuf>,

    /// The run folder, for each cell's logs and what it saw (default: a new
    /// private folder under the system's temporary folder, removed when every
    /// cell passed)
    #[arg(long)]
    out: Option<PathBuf>,

    /// How many cells run at once (default: half the cores, 8 at the most)
    #[arg(long)]
    jobs: Option<usize>,

    /// The cells to run, by name (default: every cell)
    names: Vec<String>,
}

#[derive(Args, Debug)]
struct CoverageCmd {
    #[command(flatten)]
    cells: CellsArgs,

    /// Fail where `coverage-gaps.txt` is not exactly the paths and choices
    /// that no cell uses
    #[arg(long)]
    check: bool,
}

pub(crate) fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("gateway-e2e: {error:#}");
            ExitCode::from(NO_RUN)
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    match cli.command {
        Cmd::List(args) => {
            for cell in load(&args.cells, &[])? {
                println!("{}: {}", cell.name, cell.cell.shows.trim());
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run(args) => run_cells(args),
        Cmd::Coverage(args) => coverage(args),
        Cmd::Documents {
            gateway_bin,
            controller_bin,
            mock_worker_bin,
            out,
            jobs,
            names,
        } => {
            let exe = env::current_exe().context("finding this program's own folder")?;
            let programs = documents::Programs {
                gateway: program(gateway_bin.as_deref(), "smg")?,
                controller: Some(
                    controller_bin.unwrap_or_else(|| exe.with_file_name("smg-grand-central")),
                ),
                mock_worker: Some(
                    mock_worker_bin.unwrap_or_else(|| exe.with_file_name("mock-worker")),
                ),
            };
            let runtime = Builder::new_current_thread().enable_all().build()?;
            let (out, made, outcomes) =
                runtime.block_on(documents::run_with(&programs, &names, out.as_deref(), jobs))?;
            let code = report(&outcomes);
            match suite::close_run_folder(&out, made, &outcomes) {
                Ok(Some(line)) => println!("{line}"),
                Ok(None) => {}
                Err(error) => eprintln!("gateway-e2e: {error:#}"),
            }
            Ok(code)
        }
    }
}

fn coverage(args: CoverageCmd) -> Result<ExitCode> {
    let coverage = Coverage::read(&load(&args.cells.cells, &[])?)?;
    if !args.check {
        print!("{}", coverage.tables());
        println!("{}", coverage.totals());
        return Ok(ExitCode::SUCCESS);
    }
    let findings = coverage.findings();
    for finding in &findings {
        println!("{finding}");
    }
    println!("{}", coverage.totals());
    Ok(if findings.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// The cells of `root`, read and checked: every cell, whichever `names`
/// name. A name that no cell carries is refused.
fn load(root: &Path, names: &[String]) -> Result<Vec<Loaded>> {
    let dirs = cell::find(root)?;
    let mut cells = Vec::with_capacity(dirs.len());
    for dir in &dirs {
        cells.push(cell::load(root, dir)?);
    }
    if cells.is_empty() {
        bail!("no cell under {}", root.display());
    }
    let under = || format!("the cells folder {}", root.display());
    suite::known(&cells, names).with_context(under)?;
    Ok(cells)
}

fn run_cells(args: RunCmd) -> Result<ExitCode> {
    let cells = load(&args.cells.cells, &args.names)?;
    let programs = programs(&args, &cells)?;
    let (out, made) = match args.out {
        Some(out) => (out, None),
        None => {
            let (out, folder) = suite::new_run_folder()?;
            (out, Some(folder))
        }
    };
    // The run folder as the run writes to it. The path given may go through
    // a folder that does not stand: no reader of the first line could follow
    // that path to the cells' logs.
    let out = suite::whole(&out)?;
    suite::apart(&out, &args.cells.cells)?;
    let jobs = args.jobs.unwrap_or_else(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        (cores / 2).clamp(1, 8)
    });
    let named = |cell: &&Loaded| suite::named(cell, &args.names);
    println!(
        "{}, {jobs} at once; the run folder: {}",
        counted(cells.iter().filter(named).count()),
        out.display()
    );
    let settings = Settings {
        programs,
        out: out.clone(),
        jobs,
    };
    let runtime = Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building the async runtime")?;
    let outcomes = runtime.block_on(suite::run(cells, &args.names, settings))?;
    let code = report(&outcomes);
    // A folder that could not be removed leaves the cells' verdict as it is.
    match suite::close_run_folder(&out, made, &outcomes) {
        Ok(Some(line)) => println!("{line}"),
        Ok(None) => {}
        Err(error) => eprintln!("gateway-e2e: {error:#}"),
    }
    Ok(code)
}

/// The programs a run of `cells` starts. A run of no cell under a controller
/// looks for no controller program.
fn programs(args: &RunCmd, cells: &[Loaded]) -> Result<Programs> {
    let controlled =
        (cells.iter()).any(|cell| suite::named(cell, &args.names) && cell.cell.states_controller());
    let controller = || program(args.controller_bin.as_deref(), "smg-grand-central");
    Ok(Programs {
        gateway: program(args.gateway_bin.as_deref(), "smg")?,
        mock_worker: program(args.mock_worker_bin.as_deref(), "mock-worker")?,
        controller: controlled.then(controller).transpose()?,
    })
}

/// A program's path: the one named, or the default beside this program.
/// Either must be a file, and is handed on by its whole path.
fn program(named: Option<&Path>, default: &str) -> Result<PathBuf> {
    let path = match named {
        Some(path) => path.to_path_buf(),
        None => env::current_exe()
            .context("finding this program's own folder")?
            .with_file_name(default),
    };
    bed::program(&path)
}

/// Prints one line a cell and each finding, then the count, and gives the
/// run's exit code.
fn report(outcomes: &[Outcome]) -> ExitCode {
    for outcome in outcomes {
        let word = if outcome.passed() { "ok  " } else { "FAIL" };
        println!(
            "{word} {} ({:.1} s)",
            outcome.name,
            outcome.took.as_secs_f64()
        );
        for finding in &outcome.findings {
            println!("     - {finding}");
        }
        if !outcome.passed() {
            println!("     its logs and what it saw: {}", outcome.dir.display());
        }
    }
    let failed = outcomes.iter().filter(|outcome| !outcome.passed()).count();
    println!(
        "{}: {} passed, {failed} failed",
        counted(outcomes.len()),
        outcomes.len() - failed
    );
    ExitCode::from(suite::exit_code(outcomes))
}

/// A count of cells, in words.
fn counted(cells: usize) -> String {
    if cells == 1 {
        "1 cell".to_string()
    } else {
        format!("{cells} cells")
    }
}

#[cfg(test)]
#[path = "../tests/unit/cli/tests.rs"]
mod tests;
