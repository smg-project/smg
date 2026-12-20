//! The command line of `gateway-e2e` on Unix.

use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    thread,
    time::Duration,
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
    runtime::{Builder, Runtime},
    signal::unix::{signal, Signal, SignalKind},
    time::{sleep_until, Instant},
};

use crate::NO_RUN;

/// The cells that stand in the crate's own folder.
const CELLS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/cells");
/// How long a stopped run waits to write its final lines before exiting.
const STOP_REPORT_GRACE: Duration = Duration::from_secs(2);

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
        Cmd::List(args) => list(args, &mut io::stdout()),
        Cmd::Run(args) => run_cells(args),
        Cmd::Mutants(args) => run_mutants(args),
        Cmd::Coverage(args) => coverage(args, &mut io::stdout()),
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
            Ok(ExitCode::from(finish_documents(
                &out,
                made,
                &outcomes,
                &mut io::stdout(),
                &mut io::stderr(),
            )))
        }
    }
}

fn list(args: CellsArgs, out: &mut impl Write) -> Result<ExitCode> {
    let cells = load(&args.cells, &[])?;
    let lines = cells
        .iter()
        .try_for_each(|cell| writeln!(out, "{}: {}", cell.name, cell.cell.shows.trim()));
    ignore_broken_pipe(lines.and_then(|()| out.flush())).context("writing list")?;
    Ok(ExitCode::SUCCESS)
}

fn coverage(args: CoverageCmd, out: &mut impl Write) -> Result<ExitCode> {
    let coverage = Coverage::read(&load(&args.cells.cells, &[])?)?;
    let (findings, body) = if args.check {
        let findings = coverage.findings();
        let body = findings.iter().try_for_each(|line| writeln!(out, "{line}"));
        (findings, body)
    } else {
        (Vec::new(), write!(out, "{}", coverage.tables()))
    };
    let report = body.and_then(|()| writeln!(out, "{}", coverage.totals()));
    ignore_broken_pipe(report.and_then(|()| out.flush())).context("writing coverage")?;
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
    ignore_broken_pipe(writeln!(
        io::stdout(),
        "{}, {jobs} at once; the run folder: {}",
        counted(cells.iter().filter(named).count()),
        out.display()
    ))
    .context("writing run banner")?;
    let settings = Settings {
        programs,
        out: out.clone(),
        jobs,
    };
    let runtime = Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building the async runtime")?;
    let (signals, result) = runtime.block_on(run_until_signal(cells, &args.names, settings))?;
    let report_out = out.clone();
    Ok(finish_interruptibly(
        runtime,
        signals,
        move || match result {
            Ok(result) => finish_run(result, &report_out, &mut io::stdout(), &mut io::stderr()),
            Err(error) => {
                let _ = writeln!(io::stderr(), "gateway-e2e: {error:#}");
                FinishOutcome::Keep(NO_RUN)
            }
        },
        |outcome| close_after_report(outcome, &out, made),
        io::stderr(),
    ))
}

fn run_mutants(args: MutantsCmd) -> Result<ExitCode> {
    let cells = load(&args.bed.cells.cells, &args.names)?;
    let plan = mutants::plan(&cells, &args.names)?;
    if plan.is_empty() {
        let code = report_mutants_to(
            &Report {
                outcomes: Vec::new(),
                unmutated: plan.unmutated,
                cells: plan.cells,
            },
            &mut io::stdout(),
        )
        .context("writing report")?;
        return Ok(ExitCode::from(code));
    }
    let programs = programs_for(&args.bed, plan.states_controller())?;
    let (out, made) = open_run(args.out, &args.bed.cells.cells)?;
    let jobs = default_jobs(args.jobs);
    ignore_broken_pipe(writeln!(
        io::stdout(),
        "{} across {}, {jobs} at once; the run folder: {}",
        counted_mutants(plan.len()),
        counted(plan.mutated_cells),
        out.display()
    ))
    .context("writing run banner")?;
    let settings = Settings {
        programs,
        out: out.clone(),
        jobs,
    };
    let runtime = Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building the async runtime")?;
    let (signals, result) = runtime.block_on(run_mutants_until_signal(cells, plan, settings))?;
    let report_out = out.clone();
    Ok(finish_interruptibly(
        runtime,
        signals,
        move || match result {
            Ok(result) => {
                finish_mutants_run(result, &report_out, &mut io::stdout(), &mut io::stderr())
            }
            Err(error) => {
                let _ = writeln!(io::stderr(), "gateway-e2e: {error:#}");
                FinishOutcome::Keep(NO_RUN)
            }
        },
        |outcome| close_after_report(outcome, &out, made),
        io::stderr(),
    ))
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

fn default_jobs(jobs: Option<usize>) -> usize {
    jobs.unwrap_or_else(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        (cores / 2).clamp(1, 8)
    })
}

fn ignore_broken_pipe(result: io::Result<()>) -> io::Result<()> {
    match result {
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

fn finish_documents(
    out: &Path,
    made: Option<RunFolder>,
    outcomes: &[Outcome],
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    let code = match report_to(outcomes, stdout) {
        Ok(code) => code,
        Err(error) => {
            let _ = writeln!(
                stderr,
                "gateway-e2e: writing report: {error}\nthe run folder is kept: {}",
                out.display()
            );
            return NO_RUN;
        }
    };
    if !close_folder(suite::close_run_folder(out, made, outcomes), stdout, stderr) {
        return NO_RUN;
    }
    code
}

// A folder that could not be removed leaves the run's verdict as it is.
fn close_folder(
    closed: Result<Option<String>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> bool {
    match closed {
        Ok(Some(line)) => {
            if let Err(error) =
                ignore_broken_pipe(writeln!(stdout, "{line}").and_then(|()| stdout.flush()))
            {
                let _ = writeln!(stderr, "gateway-e2e: writing report: {error}\n{line}");
                return false;
            }
            true
        }
        Ok(None) => true,
        Err(error) => {
            let _ = writeln!(stderr, "gateway-e2e: {error:#}");
            true
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FinishOutcome {
    RemoveIfMade,
    Keep(u8),
}

fn close_after_report(
    outcome: FinishOutcome,
    out: &Path,
    made: Option<RunFolder>,
) -> (u8, Option<String>) {
    match outcome {
        FinishOutcome::RemoveIfMade => {
            let error = suite::close_run_folder(out, made, &[]).err();
            (suite::ALL_PASSED, error.map(|error| format!("{error:#}")))
        }
        FinishOutcome::Keep(code) => (code, None),
    }
}

fn finish_interruptibly<T: Send + 'static>(
    runtime: Runtime,
    mut signals: Signals,
    report: impl FnOnce() -> T + Send + 'static,
    after_report: impl FnOnce(T) -> (u8, Option<String>),
    mut stderr: impl Write + Send + 'static,
) -> ExitCode {
    let outcome = runtime.block_on(async {
        let (code, error) = match signals.race(report).await? {
            Ok(value) => after_report(value),
            Err(error) => (NO_RUN, Some(format!("reporting failed: {error}"))),
        };
        if let Some(error) = error {
            let write = move || writeln!(stderr, "gateway-e2e: {error}");
            let _ = signals.race(write).await?;
        }
        Ok::<_, StopSignal>(code)
    });
    match outcome {
        Ok(code) => {
            drop(signals);
            ExitCode::from(code)
        }
        Err(signal) => {
            drop(signals);
            // The report or the error line may still be blocked on an undrained pipe after a
            // signal; exit without waiting for that blocking thread to return.
            runtime.shutdown_background();
            ExitCode::from(signal.exit_code())
        }
    }
}

fn finish_with<T, W1: Write, W2: Write>(
    result: Run<StopSignal, T>,
    out: &Path,
    report: impl FnOnce(&T, &mut W1) -> io::Result<u8>,
    close: impl FnOnce(&T) -> Result<Option<String>>,
    stdout: &mut W1,
    stderr: &mut W2,
) -> FinishOutcome {
    match result {
        Run::Completed {
            outcomes,
            cleanup_errors,
        } => {
            let report_error = match report(&outcomes, stdout) {
                Ok(code) => {
                    if cleanup_errors.is_empty() {
                        if code == suite::ALL_PASSED {
                            return FinishOutcome::RemoveIfMade;
                        }
                        if !close_folder(close(&outcomes), stdout, stderr) {
                            return FinishOutcome::Keep(NO_RUN);
                        }
                        return FinishOutcome::Keep(code);
                    }
                    None
                }
                Err(error) => Some(error),
            };
            if let Some(error) = &report_error {
                let _ = writeln!(stderr, "gateway-e2e: writing report: {error}");
            }
            if !cleanup_errors.is_empty() {
                // Keep the run folder so retained .pid files and logs remain for recovery.
                let _ = writeln!(
                    stderr,
                    "gateway-e2e: failed to clean up every bed program:\n{}",
                    cleanup_errors.join("\n")
                );
                let kept = format!("the run folder is kept: {}", out.display());
                if report_error.is_some() {
                    let _ = writeln!(stderr, "{kept}");
                } else {
                    let _ = close_folder(Ok(Some(kept)), stdout, stderr);
                }
                return FinishOutcome::Keep(suite::CLEANUP_FAILED);
            }
            // Keep the run folder when the report could not be written so logs are not lost.
            let _ = writeln!(stderr, "the run folder is kept: {}", out.display());
            FinishOutcome::Keep(NO_RUN)
        }
        Run::Stopped {
            signal,
            cleanup_errors,
        } => {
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
            FinishOutcome::Keep(signal.exit_code())
        }
    }
}

fn finish_run(
    result: Run<StopSignal>,
    out: &Path,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> FinishOutcome {
    finish_with(
        result,
        out,
        |outcomes, stdout| report_to(outcomes, stdout),
        |outcomes| suite::close_run_folder(out, None, outcomes),
        stdout,
        stderr,
    )
}

fn finish_mutants_run(
    result: mutants::Run<StopSignal>,
    out: &Path,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> FinishOutcome {
    finish_with(
        result,
        out,
        report_mutants_to,
        |report| report.close_run_folder(out, None),
        stdout,
        stderr,
    )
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
    stopped: Option<(StopSignal, Option<Instant>)>,
}

impl Signals {
    fn install() -> Result<Self> {
        Ok(Self {
            interrupt: signal(SignalKind::interrupt()).context("listening for SIGINT")?,
            terminate: signal(SignalKind::terminate()).context("listening for SIGTERM")?,
            stopped: None,
        })
    }

    async fn next(&mut self) -> StopSignal {
        let signal = tokio::select! {
            _ = self.interrupt.recv() => StopSignal::Interrupt,
            _ = self.terminate.recv() => StopSignal::Terminate,
        };
        self.stopped.get_or_insert((signal, None));
        signal
    }

    /// Drops any signal that came during teardown, so it cannot cut the final lines
    /// short, and gives those lines `STOP_REPORT_GRACE` to be written.
    async fn finish_stop(&mut self) {
        let Some((signal, None)) = self.stopped else {
            return;
        };
        tokio::select! {
            biased;
            _ = self.interrupt.recv() => {}
            () = std::future::ready(()) => {}
        }
        tokio::select! {
            biased;
            _ = self.terminate.recv() => {}
            () = std::future::ready(()) => {}
        }
        self.stopped = Some((signal, Some(Instant::now() + STOP_REPORT_GRACE)));
    }

    /// Runs `work` on a blocking thread until it returns, a signal comes, or a stop's
    /// grace expires. Any early return leaves `work` running: call `shutdown_background`.
    async fn race<T: Send + 'static>(
        &mut self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> Result<Result<T, tokio::task::JoinError>, StopSignal> {
        let stopped = self.stopped;
        let grace = async {
            let Some((signal, Some(deadline))) = stopped else {
                return std::future::pending().await;
            };
            sleep_until(deadline).await;
            signal
        };
        tokio::select! {
            biased;
            result = tokio::task::spawn_blocking(work) => Ok(result),
            signal = self.next() => Err(signal),
            signal = grace => Err(signal),
        }
    }
}

async fn run_until_signal(
    cells: Vec<Loaded>,
    names: &[String],
    settings: Settings,
) -> Result<(Signals, Result<Run<StopSignal>>)> {
    let mut signals = Signals::install()?;
    let result = suite::run_until(cells, names, settings, signals.next()).await;
    signals.finish_stop().await;
    Ok((signals, result))
}

async fn run_mutants_until_signal(
    cells: Vec<Loaded>,
    plan: mutants::Plan,
    settings: Settings,
) -> Result<(Signals, Result<mutants::Run<StopSignal>>)> {
    let mut signals = Signals::install()?;
    let result = mutants::run_plan_until(cells, plan, settings, signals.next()).await;
    signals.finish_stop().await;
    Ok((signals, result))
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
fn report_to(outcomes: &[Outcome], out: &mut impl Write) -> io::Result<u8> {
    ignore_broken_pipe(write_report(outcomes, out))?;
    Ok(suite::exit_code(outcomes))
}

fn write_outcome(
    outcome: &Outcome,
    killed_by: Option<&str>,
    out: &mut impl Write,
) -> io::Result<()> {
    let word = if outcome.passed() { "ok  " } else { "FAIL" };
    writeln!(
        out,
        "{word} {} ({:.1} s)",
        outcome.name,
        outcome.took.as_secs_f64()
    )?;
    if let Some(reason) = killed_by {
        let line = reason.lines().next().unwrap_or("");
        writeln!(out, "     killed by: {line}")?;
    }
    for finding in &outcome.findings {
        writeln!(out, "     - {finding}")?;
    }
    if !outcome.passed() {
        writeln!(
            out,
            "     its logs and what it saw: {}",
            outcome.dir.display()
        )?;
    }
    Ok(())
}

fn write_report(outcomes: &[Outcome], out: &mut impl Write) -> io::Result<()> {
    for outcome in outcomes {
        write_outcome(outcome, None, out)?;
    }
    let failed = outcomes.iter().filter(|outcome| !outcome.passed()).count();
    writeln!(
        out,
        "{}: {} passed, {failed} failed",
        counted(outcomes.len()),
        outcomes.len() - failed
    )?;
    out.flush()
}

/// Prints cells without a mutant or `not_under` spec, one line per mutant
/// outcome, and the summary.
fn report_mutants_to(report: &Report, out: &mut impl Write) -> io::Result<u8> {
    ignore_broken_pipe(write_mutants_report(report, out))?;
    Ok(report.exit_code())
}

fn write_mutants_report(report: &Report, out: &mut impl Write) -> io::Result<()> {
    if !report.unmutated.is_empty() {
        writeln!(
            out,
            "cells without a mutant or not_under spec ({} of {}):",
            report.unmutated.len(),
            report.cells
        )?;
        for name in &report.unmutated {
            writeln!(out, "  {name}")?;
        }
    }
    for entry in &report.outcomes {
        write_outcome(&entry.outcome, entry.killed_by.as_deref(), out)?;
    }
    let failed = report
        .outcomes
        .iter()
        .filter(|entry| !entry.passed())
        .count();
    let killed = report.outcomes.len() - failed;
    writeln!(
        out,
        "{}: {killed} killed, {failed} failed; {} of {} without a mutant or not_under spec",
        counted_mutants(report.outcomes.len()),
        report.unmutated.len(),
        counted(report.cells)
    )?;
    out.flush()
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
