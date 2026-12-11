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
use clap::{Args, Parser, Subcommand};
use gateway_perf::stamp;
use grand_central_perf::{
    cells::{finished, run_cells, Settings, CELLS_FILE},
    programs::{build_base, build_head, Side},
    report,
    run::{choose, memory_readable, Counters},
    table::{CellSet, Table},
};

/// The folder the harness keeps its builds and its runs under, in a checkout.
const HOME: &str = "target/grand-central-perf";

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
enum Cmd {
    /// The head's bench programs, built from the checkout into a folder with its cell table
    Build(BuildCmd),
    /// A base revision's bench programs, built by the same cargo lines in a detached worktree
    Base(BaseCmd),
    /// Every cell at every pool size, base against head: instructions, allocation calls, memory
    Run(RunCmd),
    /// Print the Numbers tables, the gate's verdicts and the speed bar of a finished run's folder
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
    /// Comma-separated cells [every cell of the head's table]
    #[arg(long, value_delimiter = ',')]
    cells: Vec<String>,
    /// The cells of one set of the head's table, in the place of `--cells` [every set]
    #[arg(long, value_enum, conflicts_with = "cells")]
    set: Option<CellSet>,
    /// Comma-separated pool sizes [the head's table's]
    #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(u32).range(1..))]
    sizes: Vec<u32>,
    /// Interleaved repeats per side [the gate file's `repeats`]
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    repeats: Option<u64>,
    /// perf stat's count of instructions [auto: where perf can count them]
    #[arg(long, value_enum, default_value_t = Counters::Auto)]
    counters: Counters,
    /// Two run lengths, the shorter first, in the place of the table's (a cell's own stand)
    #[arg(long, value_delimiter = ',')]
    counts: Vec<u64>,
    /// The cpu list every run is pinned to
    #[arg(long)]
    cores: Option<String>,
    /// A gate file in the place of the harness's own (gates.toml)
    #[arg(long)]
    gates: Option<PathBuf>,
    /// A bars file in the place of the harness's own (bars.toml)
    #[arg(long)]
    bars: Option<PathBuf>,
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
}

#[derive(Args, Debug)]
struct CellsCmd {
    /// A side's folder, to print its table [the harness's own]
    #[arg(long)]
    dir: Option<PathBuf>,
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

fn run_settings(cmd: &RunCmd) -> Result<Settings> {
    let repo = absolutize(&cmd.repo);
    let counts = match cmd.counts[..] {
        [] => None,
        [short, long] if 0 < short && short < long => Some([short, long]),
        _ => bail!("--counts: two run lengths, the shorter first"),
    };
    memory_readable(Path::new("/proc/self/status"))?;
    let (counters, counters_note) = choose(cmd.counters, cmd.cores.as_deref())?;
    // A run that names no repeats takes its gate file's.
    let repeats = match cmd.repeats {
        Some(repeats) => usize::try_from(repeats).unwrap_or(usize::MAX),
        None => report::gates_of(cmd.gates.as_deref())?.repeats,
    };
    let head = Side::open("pr", &folder(cmd.head.as_ref(), &repo, "head"))?;
    // A set is its cells by name: a run of one set reads no cell the head's table
    // dropped, as a run of named cells reads none.
    let cells = match cmd.set {
        Some(set) => head.table.of_set(set),
        None => cmd.cells.clone(),
    };
    if cells.is_empty() && cmd.set.is_some() {
        bail!("--set: the head's table holds no cell of that set");
    }
    Ok(Settings {
        out: folder(cmd.out.as_ref(), &repo, &stamp()),
        base: Side::open("base", &folder(cmd.base.as_ref(), &repo, "base"))?,
        head,
        cells,
        sizes: cmd.sizes.clone(),
        repeats,
        counters,
        counters_note,
        counts,
        cores: cmd.cores.clone(),
    })
}

/// `report`: a finished run's pages again, by its two files. The records say the cells'
/// order and the run's warnings, so the exit code is the run's own under the same
/// gates and bars.
fn run_report(cmd: &ReportCmd) -> Result<i32> {
    let (pages, warned) = finished(&cmd.out, cmd.gates.as_deref(), cmd.bars.as_deref())?;
    println!("{}\n{}\n{}", pages.numbers, pages.gate, pages.bars);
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
        None => Table::builtin()?,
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
            let settings = run_settings(&cmd)?;
            run_cells(&settings, cmd.gates.as_deref(), cmd.bars.as_deref())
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
