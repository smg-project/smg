//! `grand-central-perf`: Grand Central's cost per decision, base against head, by cells
//! that are each a part of a decision's road (see the crate's README and `lib.rs`).

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use anyhow::{bail, Result};
use clap::{builder::PossibleValuesParser, Args, Parser, Subcommand};
use gateway_perf::{gate::Gates, stamp};
use grand_central_perf::{
    bars::Bars,
    cells::{finished, run_cells_loaded, Settings, CELLS_FILE, RESULT_LINES_FILE},
    programs::{build_base, build_head, Side},
    report::{self, FailingMetrics, METRICS},
    run::{choose, memory_readable, Counters},
    scaling::Growth,
    table::{CellSet, Table},
};

/// The folder the harness keeps its builds and its runs under, in a checkout.
const HOME: &str = "target/grand-central-perf";

/// The five-size fleet preset (8, 16, 64, 256 and 512 workers).
const FULL_SIZES: [u32; 5] = [8, 16, 64, 256, 512];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeArg {
    One(u32),
    Full,
}

fn parse_size_arg(word: &str) -> std::result::Result<SizeArg, String> {
    if word == "full" {
        return Ok(SizeArg::Full);
    }
    let size: u32 = word
        .parse()
        .map_err(|_| format!("expected a pool size over zero or `full`, got `{word}`"))?;
    if size == 0 {
        return Err("pool size must be at least 1".to_string());
    }
    Ok(SizeArg::One(size))
}

fn expand_sizes(given: &[SizeArg]) -> Vec<u32> {
    let mut out = Vec::new();
    for &entry in given {
        match entry {
            SizeArg::One(size) => out.push(size),
            SizeArg::Full => out.extend(FULL_SIZES),
        }
    }
    out
}

#[derive(Parser, Debug)]
#[command(
    name = "grand-central-perf",
    version,
    about = "Grand Central's cost per decision, base against head, by cells that are each a part of a decision's road"
)]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "the command line is parsed once, and a run's switches are its largest variant"
)]
enum Cmd {
    /// The head's bench programs, built from the checkout into a folder with its cell table
    Build(BuildCmd),
    /// A base revision's bench programs, built by the same cargo lines in a detached worktree
    Base(BaseCmd),
    /// Every cell at every pool size, base against head: instructions, allocation calls, memory
    Run(RunCmd),
    /// Print the Numbers tables, the gate's verdicts, the speed bar and the summary of a finished run's folder
    Report(ReportCmd),
    /// Print the cell table: its programs, and each cell, its part and its line
    Cells(CellsCmd),
}

#[derive(Args, Debug)]
struct BuildCmd {
    /// The repository checkout
    #[arg(long, default_value = ".")]
    repo: PathBuf,
    /// The folder the programs are copied to [target/grand-central-perf/head]
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct BaseCmd {
    /// The revision to build (a branch, a tag, a commit)
    rev: String,
    /// The repository checkout
    #[arg(long, default_value = ".")]
    repo: PathBuf,
    /// The folder the programs are copied to [target/grand-central-perf/base]
    #[arg(long)]
    out: Option<PathBuf>,
    /// The build's own target directory [target/grand-central-perf/base-target]
    #[arg(long)]
    target: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct RunCmd {
    /// The repository checkout: the default folders live under it
    #[arg(long, default_value = ".")]
    repo: PathBuf,
    /// The base's folder of programs (`grand-central-perf base` makes one) [target/grand-central-perf/base]
    #[arg(long)]
    base: Option<PathBuf>,
    /// The head's folder of programs (`grand-central-perf build` makes one) [target/grand-central-perf/head]
    #[arg(long)]
    head: Option<PathBuf>,
    /// The run's folder [target/grand-central-perf/<stamp>]
    #[arg(long)]
    out: Option<PathBuf>,
    /// Comma-separated cells [every pull-request cell of the head's table]
    #[arg(long, value_delimiter = ',')]
    cells: Vec<String>,
    /// The cells of one set of the head's table, in the place of `--cells` [pull-request]
    #[arg(long, value_enum, conflicts_with = "cells")]
    set: Option<CellSet>,
    /// Comma-separated pool sizes, or `full` for 8, 16, 64, 256 and 512 [the head's table's]
    #[arg(long, value_delimiter = ',', value_parser = parse_size_arg)]
    sizes: Vec<SizeArg>,
    /// Interleaved repeats per side [the gate file's `repeats`]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    repeats: Option<u64>,
    /// How instructions are counted [auto: by perf stat, where it can count them]
    #[arg(long, value_enum, default_value_t = Counters::Auto)]
    counters: Counters,
    /// Two run lengths, the shorter first, in the place of the table's (a cell's own stand)
    #[arg(long, value_delimiter = ',')]
    counts: Vec<u64>,
    /// Two run lengths for the runs that count instructions alone (a cell's own stand)
    #[arg(long, value_delimiter = ',')]
    counted_counts: Vec<u64>,
    /// Count instructions in this many repeats a side, the first ones [every repeat]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    counted_repeats: Option<u64>,
    /// Re-count failing instruction or growth cells in the next repeat to confirm
    #[arg(long)]
    confirm_counted: bool,
    /// Run this many counted runs at a time beside the plain runs (their counts follow no load; the times do) [each in its turn]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=64))]
    counted_jobs: Option<u64>,
    /// The cpu list every run is pinned to
    #[arg(long)]
    cores: Option<String>,
    /// A gate file in the place of the harness's own (gates.toml)
    #[arg(long)]
    gates: Option<PathBuf>,
    /// A bars file in the place of the harness's own (bars.toml)
    #[arg(long)]
    bars: Option<PathBuf>,
    /// A growth file in the place of the harness's own (growth.toml)
    #[arg(long)]
    growth: Option<PathBuf>,
    /// Comma-separated metrics whose gates fail the run; the verdicts of the others are reported [every gated metric]
    #[arg(long, value_delimiter = ',', value_parser = metric_keys())]
    fail_on: Vec<String>,
}

#[derive(Args, Debug)]
struct ReportCmd {
    /// The run's folder, which holds cells.json and results.json
    #[arg(long)]
    out: PathBuf,
    /// The gate file the run was given, where it was given one
    #[arg(long)]
    gates: Option<PathBuf>,
    /// The bars file the run was given, where it was given one
    #[arg(long)]
    bars: Option<PathBuf>,
    /// The growth file the run was given, where it was given one
    #[arg(long)]
    growth: Option<PathBuf>,
    /// The `--fail-on` list the run was given, where it was given one
    #[arg(long, value_delimiter = ',', value_parser = metric_keys())]
    fail_on: Vec<String>,
}

#[derive(Args, Debug)]
struct CellsCmd {
    /// A side's folder, to print its table [the harness's own]
    #[arg(long)]
    dir: Option<PathBuf>,
}

/// The metrics a run may fail on: those a table is made for.
fn metric_keys() -> PossibleValuesParser {
    PossibleValuesParser::new(METRICS.map(|metric| metric.key))
}

fn absolutize(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    fs::canonicalize(&joined).unwrap_or(joined)
}

/// A folder given on the line, or the harness's own under the checkout.
fn folder(given: Option<&PathBuf>, repo: &Path, name: &str) -> PathBuf {
    given.map_or_else(|| repo.join(HOME).join(name), |path| absolutize(path))
}

/// Two run lengths of a switch, the shorter first, where it names them.
fn lengths(given: &[u64], switch: &str) -> Result<Option<[u64; 2]>> {
    match given[..] {
        [] => Ok(None),
        [short, long] if 0 < short && short < long => Ok(Some([short, long])),
        _ => bail!("{switch}: two run lengths, the shorter first"),
    }
}

fn prepare_run(cmd: &RunCmd) -> Result<(Settings, Gates)> {
    let repo = absolutize(&cmd.repo);
    let counts = lengths(&cmd.counts, "--counts")?;
    let counted_counts = lengths(&cmd.counted_counts, "--counted-counts")?;
    memory_readable(Path::new("/proc/self/status"))?;
    let (counters, counters_note) = choose(cmd.counters, cmd.cores.as_deref())?;
    let gates = report::gates_of(cmd.gates.as_deref())?;
    let repeats = match cmd.repeats {
        Some(repeats) => usize::try_from(repeats).unwrap_or(usize::MAX),
        None => gates.repeats,
    };
    let head = Side::open("pr", &folder(cmd.head.as_ref(), &repo, "head"))?;
    let cells = head.table.asked(cmd.set, &cmd.cells)?;
    let settings = Settings {
        out: folder(cmd.out.as_ref(), &repo, &stamp()),
        base: Side::open("base", &folder(cmd.base.as_ref(), &repo, "base"))?,
        head,
        cells,
        sizes: expand_sizes(&cmd.sizes),
        repeats,
        counters,
        counters_note,
        counts,
        counted_counts,
        counted_repeats: cmd
            .counted_repeats
            .map(|repeats| usize::try_from(repeats).unwrap_or(usize::MAX)),
        confirm_counted: cmd.confirm_counted,
        counted_jobs: cmd
            .counted_jobs
            .map(|jobs| usize::try_from(jobs).unwrap_or(usize::MAX)),
        cores: cmd.cores.clone(),
        failing: FailingMetrics::new(cmd.fail_on.clone()),
    };
    Ok((settings, gates))
}

#[cfg(test)]
fn run_settings(cmd: &RunCmd) -> Result<Settings> {
    prepare_run(cmd).map(|(settings, _)| settings)
}

/// `report`: a finished run's pages again, by its two files, and its result lines written
/// anew. The records say the cells' order and the run's warnings, so the exit code is
/// the run's own under the same gates, bars and failing metrics.
fn run_report(cmd: &ReportCmd) -> Result<i32> {
    let failing = FailingMetrics::new(cmd.fail_on.clone());
    let (pages, warned) = finished(
        &cmd.out,
        cmd.gates.as_deref(),
        cmd.bars.as_deref(),
        cmd.growth.as_deref(),
        &failing,
    )?;
    // The pages are what `report` is for: a folder it cannot write still gets them.
    let lines = cmd.out.join(RESULT_LINES_FILE);
    if let Err(err) = fs::write(&lines, &pages.results) {
        eprintln!("grand-central-perf: writing {}: {err}", lines.display());
    }
    println!("{}", pages.printed());
    if warned > 0 {
        println!("{warned} cells carry a warning ({CELLS_FILE}): the run failed");
        return Ok(2);
    }
    Ok(pages.code)
}

/// `cells`: the table of a side's folder as a run reads it, or the harness's own.
fn run_cells_table(cmd: &CellsCmd) -> Result<i32> {
    let table = match &cmd.dir {
        Some(dir) => Side::open("pr", dir)?.table,
        None => Table::current()?,
    };
    println!("sizes {:?}, run lengths {:?}", table.sizes, table.counts);
    for (name, program) in &table.programs {
        println!("program {name}: {}", program.text());
    }
    for cell in &table.cells {
        let beside = cell
            .control
            .as_ref()
            .map_or_else(String::new, |control| format!(" [beside {control}]"));
        let own = cell
            .counts
            .map_or_else(String::new, |counts| format!(" [run lengths {counts:?}]"));
        let nightly = if cell.set == CellSet::Nightly {
            " [nightly]"
        } else {
            ""
        };
        println!(
            "{}{beside}{own}{nightly}: {}\n    {} {}",
            cell.name, cell.part, cell.program, cell.args
        );
    }
    Ok(0)
}

fn run(cli: Cli) -> Result<i32> {
    match cli.command {
        Cmd::Build(cmd) => {
            let repo = absolutize(&cmd.repo);
            build_head(&repo, &folder(cmd.out.as_ref(), &repo, "head"))?;
            Ok(0)
        }
        Cmd::Base(cmd) => {
            let repo = absolutize(&cmd.repo);
            let out = folder(cmd.out.as_ref(), &repo, "base");
            let target = cmd.target.as_deref().map(absolutize);
            build_base(&repo, &cmd.rev, &out, target.as_deref())?;
            Ok(0)
        }
        Cmd::Run(cmd) => {
            let (settings, gates) = prepare_run(&cmd)?;
            let bars = cmd.bars.as_deref().map_or_else(Bars::builtin, Bars::load)?;
            let growth = cmd
                .growth
                .as_deref()
                .map_or_else(Growth::builtin, Growth::load)?;
            if let Some(path) = cmd.growth.as_deref() {
                growth.check_bounds(path, |c| settings.head.table.cell(c).is_some())?;
            }
            run_cells_loaded(&settings, &gates, &bars, &growth)
        }
        Cmd::Report(cmd) => run_report(&cmd),
        Cmd::Cells(cmd) => run_cells_table(&cmd),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(2)),
        Err(err) => {
            eprintln!("grand-central-perf: {err:#}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/main/tests.rs"]
mod tests;
