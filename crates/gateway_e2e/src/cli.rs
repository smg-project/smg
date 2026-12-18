//! The command line of `gateway-e2e` on Unix.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

use std::{
    env,
    io::{self, Write},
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
    mutants::{self, Report},
    suite::{self, Outcome, Run, RunFolder, Settings},
};
use tokio::{
    runtime::Builder,
    signal::unix::{signal, Signal, SignalKind},
};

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
    /// Run each cell under each of its mutants and fail where a cell still passes
    Mutants(MutantsCmd),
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
struct BedArgs {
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
}

#[derive(Args, Debug)]
struct RunCmd {
    #[command(flatten)]
    bed: BedArgs,

    /// The run folder, for each cell's logs and what it saw (default: a new
    /// private folder under the system's temporary folder, removed when every
    /// cell passed and bed cleanup succeeded)
    #[arg(long)]
    out: Option<PathBuf>,

    /// How many cells run at once (default: half the cores, 8 at the most)
    #[arg(long)]
    jobs: Option<usize>,

    /// The cells to run, by name (default: every cell)
    names: Vec<String>,
}

#[derive(Args, Debug)]
struct MutantsCmd {
    #[command(flatten)]
    bed: BedArgs,

    /// The run folder, for each mutant's logs and what it saw (default: a new
    /// private folder under the system's temporary folder, removed when every
    /// mutant was killed and bed cleanup succeeded)
    #[arg(long)]
    out: Option<PathBuf>,

    /// How many mutants run at once (default: half the cores, 8 at the most)
    #[arg(long)]
    jobs: Option<usize>,

    /// The cells whose mutants to run, by name (default: every cell)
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
            let _ = writeln!(io::stderr(), "gateway-e2e: {error:#}");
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
        Cmd::Mutants(args) => run_mutants(args),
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
    let cells = load(&args.bed.cells.cells, &args.names)?;
    let programs = programs(&args, &cells)?;
    let (out, made) = open_run(args.out, &args.bed.cells.cells)?;
    let jobs = default_jobs(args.jobs);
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
    let result = runtime.block_on(run_until_signal(cells, &args.names, settings))?;
    Ok(ExitCode::from(finish_run(
        result,
        &out,
        made,
        &mut io::stdout(),
        &mut io::stderr(),
    )))
}

fn run_mutants(args: MutantsCmd) -> Result<ExitCode> {
    let cells = load(&args.bed.cells.cells, &args.names)?;
    let plan = mutants::plan(&cells, &args.names)?;
    if plan.is_empty() {
        return Ok(report_mutants(&Report {
            outcomes: Vec::new(),
            unmutated: plan.unmutated,
            cells: plan.cells,
        }));
    }
    let programs = programs_for(&args.bed, plan.states_controller())?;
    let (out, made) = open_run(args.out, &args.bed.cells.cells)?;
    let jobs = default_jobs(args.jobs);
    println!(
        "{} across {}, {jobs} at once; the run folder: {}",
        counted_mutants(plan.len()),
        counted(plan.mutated_cells),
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
    let result = runtime.block_on(run_mutants_until_signal(cells, plan, settings))?;
    Ok(ExitCode::from(finish_mutants_run(
        result,
        &out,
        made,
        &mut io::stdout(),
        &mut io::stderr(),
    )))
}

fn open_run(out: Option<PathBuf>, cells: &Path) -> Result<(PathBuf, Option<RunFolder>)> {
    let (out, made) = match out {
        Some(out) => (out, None),
        None => {
            let (out, folder) = suite::new_run_folder()?;
            (out, Some(folder))
        }
    };
    // The run folder as the run writes to it: follow links before printing.
    let out = suite::whole(&out)?;
    suite::apart(&out, cells)?;
    Ok((out, made))
}

// A folder that could not be removed leaves the run's verdict as it is.
fn close_folder(closed: Result<Option<String>>, stdout: &mut impl Write, stderr: &mut impl Write) {
    match closed {
        Ok(Some(line)) => {
            let _ = writeln!(stdout, "{line}");
        }
        Ok(None) => {}
        Err(error) => {
            let _ = writeln!(stderr, "gateway-e2e: {error:#}");
        }
    }
}

fn default_jobs(jobs: Option<usize>) -> usize {
    jobs.unwrap_or_else(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        (cores / 2).clamp(1, 8)
    })
}

fn finish_completed(
    code: u8,
    cleanup_errors: &[String],
    out: &Path,
    close: impl FnOnce() -> Result<Option<String>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    if cleanup_errors.is_empty() {
        close_folder(close(), stdout, stderr);
        code
    } else {
        // Keep the run folder so retained .pid files and logs remain for recovery.
        let _ = writeln!(
            stderr,
            "gateway-e2e: failed to clean up every bed program:\n{}",
            cleanup_errors.join("\n")
        );
        let _ = writeln!(stdout, "the run folder is kept: {}", out.display());
        suite::CLEANUP_FAILED
    }
}

fn finish_stopped(
    signal: StopSignal,
    cleanup_errors: &[String],
    out: &Path,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    // Fallible writes keep a closed pipe (for example from a foreground `tee`
    // stopped by the same signal) from turning exit 130/143 into a panic.
    let _ = writeln!(stderr, "gateway-e2e: interrupted by {}", signal.name());
    if !cleanup_errors.is_empty() {
        let _ = writeln!(
            stderr,
            "gateway-e2e: failed to clean up every bed program:\n{}",
            cleanup_errors.join("\n")
        );
    }
    let _ = writeln!(stdout, "the run folder is kept: {}", out.display());
    signal.exit_code()
}

fn finish_run(
    result: Run<StopSignal>,
    out: &Path,
    made: Option<RunFolder>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    match result {
        Run::Completed {
            outcomes,
            cleanup_errors,
        } => {
            let code = report_to(&outcomes, stdout);
            finish_completed(
                code,
                &cleanup_errors,
                out,
                || suite::close_run_folder(out, made, &outcomes),
                stdout,
                stderr,
            )
        }
        Run::Stopped {
            signal,
            cleanup_errors,
        } => finish_stopped(signal, &cleanup_errors, out, stdout, stderr),
    }
}

fn finish_mutants_run(
    result: mutants::Run<StopSignal>,
    out: &Path,
    made: Option<RunFolder>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    match result {
        mutants::Run::Completed {
            report,
            cleanup_errors,
        } => {
            let code = report_mutants_to(&report, stdout);
            finish_completed(
                code,
                &cleanup_errors,
                out,
                || report.close_run_folder(out, made),
                stdout,
                stderr,
            )
        }
        mutants::Run::Stopped {
            signal,
            cleanup_errors,
        } => finish_stopped(signal, &cleanup_errors, out, stdout, stderr),
    }
}

/// A termination signal that stops a run cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopSignal {
    Interrupt,
    Terminate,
}

impl StopSignal {
    fn name(self) -> &'static str {
        match self {
            Self::Interrupt => "SIGINT",
            Self::Terminate => "SIGTERM",
        }
    }

    fn exit_code(self) -> u8 {
        let number = match self {
            Self::Interrupt => libc::SIGINT,
            Self::Terminate => libc::SIGTERM,
        };
        u8::try_from(number).map_or(NO_RUN, |number| 128_u8.saturating_add(number))
    }
}

/// Installed SIGINT and SIGTERM listeners; created before any cell starts so a
/// signal arriving during setup is not missed.
struct Signals {
    interrupt: Signal,
    terminate: Signal,
}

impl Signals {
    fn install() -> Result<Self> {
        Ok(Self {
            interrupt: signal(SignalKind::interrupt()).context("listening for SIGINT")?,
            terminate: signal(SignalKind::terminate()).context("listening for SIGTERM")?,
        })
    }

    async fn next(&mut self) -> StopSignal {
        tokio::select! {
            _ = self.interrupt.recv() => StopSignal::Interrupt,
            _ = self.terminate.recv() => StopSignal::Terminate,
        }
    }
}

async fn run_until_signal(
    cells: Vec<Loaded>,
    names: &[String],
    settings: Settings,
) -> Result<Run<StopSignal>> {
    let mut signals = Signals::install()?;
    suite::run_until(cells, names, settings, signals.next()).await
}

async fn run_mutants_until_signal(
    cells: Vec<Loaded>,
    plan: mutants::Plan,
    settings: Settings,
) -> Result<mutants::Run<StopSignal>> {
    let mut signals = Signals::install()?;
    mutants::run_plan_until(cells, plan, settings, signals.next()).await
}

/// The programs a run of `cells` starts. A run of no cell under a controller
/// looks for no controller program.
fn programs(args: &RunCmd, cells: &[Loaded]) -> Result<Programs> {
    let controlled =
        (cells.iter()).any(|cell| suite::named(cell, &args.names) && cell.cell.states_controller());
    programs_for(&args.bed, controlled)
}

fn programs_for(args: &BedArgs, controlled: bool) -> Result<Programs> {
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
    ExitCode::from(report_to(outcomes, &mut io::stdout()))
}

fn report_to(outcomes: &[Outcome], out: &mut impl Write) -> u8 {
    for outcome in outcomes {
        let word = if outcome.passed() { "ok  " } else { "FAIL" };
        let _ = writeln!(
            out,
            "{word} {} ({:.1} s)",
            outcome.name,
            outcome.took.as_secs_f64()
        );
        for finding in &outcome.findings {
            let _ = writeln!(out, "     - {finding}");
        }
        if !outcome.passed() {
            let _ = writeln!(
                out,
                "     its logs and what it saw: {}",
                outcome.dir.display()
            );
        }
    }
    let failed = outcomes.iter().filter(|outcome| !outcome.passed()).count();
    let _ = writeln!(
        out,
        "{}: {} passed, {failed} failed",
        counted(outcomes.len()),
        outcomes.len() - failed
    );
    suite::exit_code(outcomes)
}

/// Prints unmutated cells, one line per mutant outcome, and the summary.
fn report_mutants(report: &Report) -> ExitCode {
    ExitCode::from(report_mutants_to(report, &mut io::stdout()))
}

fn report_mutants_to(report: &Report, out: &mut impl Write) -> u8 {
    if !report.unmutated.is_empty() {
        let _ = writeln!(
            out,
            "cells without a mutant ({} of {}):",
            report.unmutated.len(),
            report.cells
        );
        for name in &report.unmutated {
            let _ = writeln!(out, "  {name}");
        }
    }
    for entry in &report.outcomes {
        let outcome = &entry.outcome;
        let word = if outcome.passed() { "ok  " } else { "FAIL" };
        let _ = writeln!(
            out,
            "{word} {} ({:.1} s)",
            outcome.name,
            outcome.took.as_secs_f64()
        );
        if let Some(reason) = &entry.killed_by {
            let line = reason.lines().next().unwrap_or("");
            let _ = writeln!(out, "     killed by: {line}");
        }
        for finding in &outcome.findings {
            let _ = writeln!(out, "     - {finding}");
        }
        if !outcome.passed() {
            let _ = writeln!(
                out,
                "     its logs and what it saw: {}",
                outcome.dir.display()
            );
        }
    }
    let failed = report
        .outcomes
        .iter()
        .filter(|entry| !entry.passed())
        .count();
    let killed = report.outcomes.len() - failed;
    let _ = writeln!(
        out,
        "{}: {killed} killed, {failed} failed; {} of {} without a mutant",
        counted_mutants(report.outcomes.len()),
        report.unmutated.len(),
        counted(report.cells)
    );
    report.exit_code()
}

/// A count of cells, in words.
fn counted(cells: usize) -> String {
    if cells == 1 {
        "1 cell".to_string()
    } else {
        format!("{cells} cells")
    }
}

/// A count of mutants, in words.
fn counted_mutants(mutants: usize) -> String {
    if mutants == 1 {
        "1 mutant".to_string()
    } else {
        format!("{mutants} mutants")
    }
}

#[cfg(test)]
#[path = "../tests/unit/cli/tests.rs"]
mod tests;
