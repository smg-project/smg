//! The command line of `gateway-e2e` on Unix.

#![expect(
    clippy::print_stdout,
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
    suite::{self, Outcome, Run, RunFolder, Settings},
};
use tokio::{
    runtime::{Builder, Runtime},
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
                FinishOutcome::keep(NO_RUN)
            }
        },
        |outcome| {
            if outcome.remove_folder {
                let _ = close_folder(
                    suite::close_run_folder(&out, made, &[]),
                    &mut io::stdout(),
                    &mut io::stderr(),
                );
            }
            outcome.code
        },
    ))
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
struct FinishOutcome {
    code: u8,
    remove_folder: bool,
}

impl FinishOutcome {
    const fn keep(code: u8) -> Self {
        Self {
            code,
            remove_folder: false,
        }
    }
}

fn finish_interruptibly<T: Send + 'static>(
    runtime: Runtime,
    mut signals: Signals,
    report: impl FnOnce() -> T + Send + 'static,
    after_report: impl FnOnce(T) -> u8,
) -> ExitCode {
    let outcome = runtime.block_on(async {
        let mut task = tokio::task::spawn_blocking(report);
        tokio::select! {
            result = &mut task => match result {
                Ok(value) => Ok(value),
                Err(error) => {
                    let _ = writeln!(io::stderr(), "gateway-e2e: reporting failed: {error}");
                    Err((NO_RUN, false))
                }
            },
            signal = signals.next() => Err((signal.exit_code(), true)),
        }
    });
    match outcome {
        Ok(value) => {
            let code = after_report(value);
            drop(signals);
            ExitCode::from(code)
        }
        Err((code, stopped)) => {
            drop(signals);
            // Reporting may still be blocked on an undrained pipe after a signal; exit
            // without waiting for that blocking thread to return.
            if stopped {
                runtime.shutdown_background();
            }
            ExitCode::from(code)
        }
    }
}

fn finish_run(
    result: Run<StopSignal>,
    out: &Path,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> FinishOutcome {
    match result {
        Run::Completed {
            outcomes,
            cleanup_errors,
        } => {
            let report_error = match report_to(&outcomes, stdout) {
                Ok(code) => {
                    if cleanup_errors.is_empty() {
                        if code == suite::ALL_PASSED {
                            return FinishOutcome {
                                code,
                                remove_folder: true,
                            };
                        }
                        if !close_folder(
                            suite::close_run_folder(out, None, &outcomes),
                            stdout,
                            stderr,
                        ) {
                            return FinishOutcome::keep(NO_RUN);
                        }
                        return FinishOutcome::keep(code);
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
                return FinishOutcome::keep(suite::CLEANUP_FAILED);
            }
            // Keep the run folder when the report could not be written so logs are not lost.
            let _ = writeln!(stderr, "the run folder is kept: {}", out.display());
            FinishOutcome::keep(NO_RUN)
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
            FinishOutcome::keep(signal.exit_code())
        }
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

    async fn drain(&mut self) {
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
    }
}

async fn run_until_signal(
    cells: Vec<Loaded>,
    names: &[String],
    settings: Settings,
) -> Result<(Signals, Result<Run<StopSignal>>)> {
    let mut signals = Signals::install()?;
    let result = suite::run_until(cells, names, settings, signals.next()).await;
    if matches!(result, Ok(Run::Stopped { .. })) {
        signals.drain().await;
    }
    Ok((signals, result))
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
fn report_to(outcomes: &[Outcome], out: &mut impl Write) -> io::Result<u8> {
    ignore_broken_pipe(write_report(outcomes, out))?;
    Ok(suite::exit_code(outcomes))
}

fn write_report(outcomes: &[Outcome], out: &mut impl Write) -> io::Result<()> {
    for outcome in outcomes {
        let word = if outcome.passed() { "ok  " } else { "FAIL" };
        writeln!(
            out,
            "{word} {} ({:.1} s)",
            outcome.name,
            outcome.took.as_secs_f64()
        )?;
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
