//! The cell table (`cells.toml`): which bench program runs each part of a decision's
//! road, and by which line.
//!
//! The table travels with the tree: a side's folder of programs holds the table of the
//! tree that built them, and a run reads each side's own. A cell is the same cell on
//! both sides by its name, so a change that turns a switch of a bench turns the cell's
//! line in the same change, and the base still runs by its old line. Programs without a
//! table can only run the commands available before the first table.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

use crate::programs::COMMIT_FILE;

/// The table's file name, in the crate and beside a side's programs.
pub const FILE: &str = "cells.toml";

/// The table's place in a checkout.
pub const IN_TREE: &str = "crates/grand_central_perf/cells.toml";

/// A bench program of the workspace, and the words of its result line.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Program {
    /// The package that holds the bench target.
    pub package: String,
    /// The bench target's name.
    pub bench: String,
    /// The features the target is built with.
    #[serde(default)]
    pub features: Vec<String>,
    /// The word of the result line that says how many decisions the run made: a run
    /// whose word is not the length it was asked is a failed run.
    pub counted: String,
    /// The word that says the allocation calls of one decision, where the program
    /// counts them.
    pub allocations: Option<String>,
    /// The word that says the nanoseconds of one decision, where the program times
    /// them.
    pub nanos: Option<String>,
}

impl Program {
    /// The program in a line: the words cargo builds it by.
    pub fn text(&self) -> String {
        format!(
            "-p {} --bench {} [{}]",
            self.package,
            self.bench,
            self.features.join(",")
        )
    }
}

/// One cell: a part of a decision's road, as a line of a program.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    /// The cell's name: the first part of its ids, and what joins the two sides.
    pub name: String,
    /// What the cell runs, in a sentence.
    pub part: String,
    /// The program's name in the table.
    pub program: String,
    /// The line: `{workers}` is the pool's size, `{count}` the run's length.
    pub args: String,
    /// The cell this one is read beside: what the part adds is this cell less that one.
    pub control: Option<String>,
    /// The cell's own two run lengths, where the table's do not fit it: the lengths a
    /// run is asked take the table's place, and not these.
    pub counts: Option<[u64; 2]>,
    /// The set the cell runs in: the whole run's, or the nightly set's alone.
    #[serde(default)]
    pub set: CellSet,
}

/// The set a cell runs in (`set` in the table, `--set` on a run).
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum CellSet {
    /// Taken by a run that names no cell, as a pull request's run is.
    #[default]
    PullRequest,
    /// Run under `--set nightly` or by name alone: a pull request's run would take too
    /// long with it.
    Nightly,
}

impl Cell {
    /// The cell's line at a pool size and a run length, word by word.
    pub fn line(&self, workers: u32, count: u64) -> Vec<String> {
        self.args
            .split_whitespace()
            .map(|word| {
                word.replace("{workers}", &workers.to_string())
                    .replace("{count}", &count.to_string())
            })
            .collect()
    }
}

/// The whole table.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Table {
    /// The pool sizes every cell runs at.
    pub sizes: Vec<u32>,
    /// The two run lengths of a cell, the shorter first.
    pub counts: [u64; 2],
    #[serde(rename = "program")]
    pub programs: BTreeMap<String, Program>,
    #[serde(rename = "cell")]
    pub cells: Vec<Cell>,
}

/// What a run reads of each side.
#[derive(Debug)]
pub struct Plan<'a> {
    /// The head's cells, read on both sides, in the head's order.
    pub cells: Vec<&'a Cell>,
    /// The base's cells, read on the base alone: their ids are missing on the head.
    pub gone: Vec<&'a Cell>,
}

/// Whether no pool size stands twice: a size is one column of a cell, on both sides.
pub fn distinct(sizes: &[u32]) -> bool {
    let seen: BTreeSet<&u32> = sizes.iter().collect();
    seen.len() == sizes.len()
}

/// Adds to `names` the cell each is read beside by `control`, and that cell's own: the
/// walk ends where a cell names no control, or one it has met.
fn with_controls<'a>(
    names: &mut BTreeSet<&'a str>,
    mut control: impl FnMut(&str) -> Option<&'a str>,
) {
    let mut walk: Vec<&str> = names.iter().copied().collect();
    while let Some(name) = walk.pop() {
        walk.extend(control(name).filter(|&control| names.insert(control)));
    }
}

/// Whether a name is lower-case letters, digits and the marks of `also`.
fn plain(name: &str, also: &str) -> bool {
    let fits = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || also.contains(c);
    !name.is_empty() && name.chars().all(fits)
}

fn ordered(what: &str, counts: [u64; 2]) -> Result<()> {
    if counts[0] == 0 || counts[0] >= counts[1] {
        bail!(
            "{what}: two run lengths, the shorter first, got {} and {}",
            counts[0],
            counts[1]
        );
    }
    Ok(())
}

impl Table {
    /// The table of a text, checked: an unknown key, a pool size that stands twice, a
    /// cell of an unknown program, a line that names a place holder otherwise than once
    /// or a switch twice, or a control that names no other cell is an error, never a
    /// cell skipped.
    pub fn parse(text: &str) -> Result<Self> {
        let table: Self = toml::from_str(text).map_err(|err| anyhow!("not a cell table: {err}"))?;
        table.check()?;
        Ok(table)
    }

    /// The fallback for a folder of programs without its own table.
    pub fn builtin() -> Result<Self> {
        Self::parse(BUILTIN).context("the original cell table")
    }

    /// The table of the checkout that built this harness.
    pub fn current() -> Result<Self> {
        Self::parse(include_str!("../cells.toml")).context("the harness's own cell table")
    }

    /// The table of a file.
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).map_err(|err| anyhow!("{}: {err:#}", path.display()))
    }

    pub fn cell(&self, name: &str) -> Option<&Cell> {
        self.cells.iter().find(|cell| cell.name == name)
    }

    /// The names of the cells of a set, in the table's order.
    pub fn of_set(&self, set: CellSet) -> Vec<String> {
        let cells = self.cells.iter().filter(|cell| cell.set == set);
        cells.map(|cell| cell.name.clone()).collect()
    }

    /// The two run lengths of a cell: its own, else the lengths a run is `asked`, else
    /// the table's. A cell's own are its own because the table's do not fit it, so the
    /// lengths a run is asked take the table's place and no cell's own.
    pub fn counts_of(&self, cell: &Cell, asked: Option<[u64; 2]>) -> [u64; 2] {
        cell.counts.or(asked).unwrap_or(self.counts)
    }

    /// The names a run asks for by `--set` or `--cells`. The pull-request set is the
    /// whole run, which names none (see [`Table::plan`]).
    pub fn asked(&self, set: Option<CellSet>, names: &[String]) -> Result<Vec<String>> {
        match set {
            None => Ok(names.to_vec()),
            Some(CellSet::PullRequest) => Ok(Vec::new()),
            Some(CellSet::Nightly) => {
                let cells = self.of_set(CellSet::Nightly);
                if cells.is_empty() {
                    bail!("--set: the head's table holds no cell of that set");
                }
                Ok(cells)
            }
        }
    }

    /// The cells each side of a run reads, `self` being the head's table. A run reads its
    /// named cells, or in a whole run each pull-request cell of either table, and the
    /// control each is read beside: the head's, else the base's. Both sides read a cell the
    /// head holds. The base alone reads one the head lacks and, in a whole run, each of its
    /// pull-request cells that the head runs neither in that set nor as a control of one.
    pub fn plan<'a>(&'a self, base: &'a Self, names: &[String]) -> Result<Plan<'a>> {
        let head = self;
        let whole = names.is_empty();
        let mut head_run = head.selected(names)?;
        with_controls(&mut head_run, |name| head.cell(name)?.control.as_deref());
        let whole_run_takes = |cell: &Cell| whole && cell.set == CellSet::PullRequest;
        let both_read = |name: &str| {
            head_run.contains(name)
                || (head.cell(name).is_some() && !base.cell(name).is_some_and(whole_run_takes))
        };
        let mut read = head_run.clone();
        read.extend(
            base.cells
                .iter()
                .filter(|&cell| whole_run_takes(cell))
                .map(|cell| cell.name.as_str()),
        );
        with_controls(&mut read, |name| {
            let base_control = || base.cell(name)?.control.as_deref();
            match head.cell(name) {
                Some(cell) if both_read(name) => cell.control.as_deref().or_else(base_control),
                _ => base_control(),
            }
        });
        let is_read = |cell: &&Cell| read.contains(cell.name.as_str());
        Ok(Plan {
            cells: head
                .cells
                .iter()
                .filter(is_read)
                .filter(|cell| both_read(&cell.name))
                .collect(),
            gone: base
                .cells
                .iter()
                .filter(is_read)
                .filter(|cell| !both_read(&cell.name))
                .collect(),
        })
    }

    /// The cells a run names, or every cell of the pull-request set where it names none.
    fn selected(&self, names: &[String]) -> Result<BTreeSet<&str>> {
        if names.is_empty() {
            let whole = self
                .cells
                .iter()
                .filter(|cell| cell.set == CellSet::PullRequest);
            return Ok(whole.map(|cell| cell.name.as_str()).collect());
        }
        let named = |name: &String| match self.cell(name) {
            Some(cell) => Ok(cell.name.as_str()),
            None => {
                let known: Vec<&str> = self.cells.iter().map(|c| c.name.as_str()).collect();
                bail!("no cell {name:?}; the table's cells: {}", known.join(", "))
            }
        };
        names.iter().map(named).collect()
    }

    fn check(&self) -> Result<()> {
        if self.sizes.is_empty() || self.sizes.contains(&0) || !distinct(&self.sizes) {
            bail!("sizes: one pool size or more, each at least 1 and none twice");
        }
        ordered("counts", self.counts)?;
        // A run that names no cell reads the pull-request set: with none it would pass.
        if self.of_set(CellSet::PullRequest).is_empty() {
            bail!("no cell of the pull-request set");
        }
        for name in self.programs.keys() {
            // A side's folder keeps a program under its name, beside its commit's file.
            if !plain(name, "-_") || name == COMMIT_FILE {
                bail!("program {name:?}: a name is lower-case letters, digits, `-` and `_`, and not `{COMMIT_FILE}`");
            }
        }
        let mut seen = BTreeSet::new();
        for cell in &self.cells {
            let name = &cell.name;
            if !plain(name, "-") {
                bail!("cell {name:?}: a name is lower-case letters, digits and hyphens");
            }
            if !seen.insert(name.as_str()) {
                bail!("cell {name:?} stands twice");
            }
            if !self.programs.contains_key(&cell.program) {
                bail!("cell {name:?}: no program {:?} in the table", cell.program);
            }
            for holder in ["{workers}", "{count}"] {
                if cell.args.matches(holder).count() != 1 {
                    bail!("cell {name:?}: its line names {holder} once");
                }
            }
            // A bench takes the last of a switch named twice: the line would not run
            // what it reads as.
            let mut switches = BTreeSet::new();
            let words = cell.args.split_whitespace();
            let mut named = words.filter(|word| word.starts_with("--"));
            if let Some(switch) = named.find(|word| !switches.insert(*word)) {
                bail!("cell {name:?}: its line names {switch} twice");
            }
            if let Some(counts) = cell.counts {
                ordered(&format!("cell {name:?}: counts"), counts)?;
            }
            if let Some(control) = &cell.control {
                if control == name || self.cell(control).is_none() {
                    bail!("cell {name:?}: its control {control:?} is no other cell");
                }
            }
        }
        Ok(())
    }
}

/// The first manifest, frozen for checkouts and binary folders without a table.
/// Changes to a current command must never reach those older programs.
pub const BUILTIN: &str = r#"
sizes = [8, 64, 512]

counts = [20000, 60000]

[program.in_process]
package = "smg-grand-central"
bench = "in_process"
features = ["in-process"]
counted = "decisions"
allocations = "allocations_per_decision"
nanos = "ns_per_decision"

[[cell]]
name = "plain"
part = "A plain decision: a preset's profile, no admission and no limit."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0"

[[cell]]
name = "rate-limit"
part = "A rate limit by tenant in `enforce`: looked at, charged and placed."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --limit tenant --limit-mode enforce"
control = "plain"

[[cell]]
name = "rate-limit-refused"
part = "A rate limit's refusal: a limit holds one request a minute, and every request behind a budget's first is shed."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --limit tenant --limit-mode refused"

[[cell]]
name = "pair"
part = "A pair, a prefill and a decode, under a host that keeps no gate: a pool is that many prefills and as many decodes."
program = "in_process"
args = "--cell pair_round_robin --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0"

[[cell]]
name = "has-capacity"
part = "A pair under a host that keeps its gate on its workers: a prefill is asked `has-capacity` and a decode `has-room`, each by a read of its worker."
program = "in_process"
args = "--cell pair_round_robin --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --live-gates 1"
control = "pair"

[[cell]]
name = "all-overloaded"
part = "A decision over a pool whose every worker is over its overload threshold."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --overloaded 1"
control = "plain"

[[cell]]
name = "admitted"
part = "An admission in `enforce` that holds the request's band, with room: judged, booked and placed at once."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced"
control = "plain"

[[cell]]
name = "ticket"
part = "A ticket under `first-fit`: a request finds its load limit full and takes a ticket, and its host gives the ticket up."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-issue --order first-fit"

[[cell]]
name = "scheduler-pass"
part = "A scheduler's pass: such a ticket, whose give-up wakes the order while the load limit is full, behind 32 tickets that stand and do not fit."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-reach --order first-fit"
control = "ticket"

[[cell]]
name = "turn-fifo"
part = "A queued turn under `fifo`: a request fills the load limit, two take tickets behind it, the last ticket is given up, and the first is placed in its turn."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn"
control = "plain"

[[cell]]
name = "turn-first-fit"
part = "That queued turn under `first-fit`. Its two tickets are equal: the figure is what the order costs to keep, and nothing of what it chooses."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn --order first-fit"
control = "plain"

[[cell]]
name = "turn-best-fit"
part = "That queued turn under `best-fit`, over two equal tickets."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn --order best-fit"
control = "plain"

[[cell]]
name = "turn-smallest-first"
part = "That queued turn under `smallest-first`, over two equal tickets."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn --order smallest-first"
control = "plain"

[[cell]]
name = "turn-tenant-fair"
part = "That queued turn under `tenant-fair`, over two equal tickets of no tenant."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn --order tenant-fair"
control = "plain"

[[cell]]
name = "eviction"
part = "An eviction: a request of the band below fills the load limit, an arrival puts it out and takes a ticket, and the arrival is placed in its turn."
program = "in_process"
args = "--cell power_of_two --workers {workers} --callers 1 --decisions {count} --entry place --upkeep-thread 0 --admission enforced-turn --put-out 4"

[[cell]]
name = "sessions"
part = "A session that comes back: a keyed request of one of 4,096 sessions under a binding's `sessions` rule, placed by its pin."
program = "in_process"
args = "--cell round_robin_sessions --workers {workers} --callers 1 --decisions {count} --entry place_keyed --upkeep-thread 0"
counts = [40000, 80000]

[[cell]]
name = "sessions-first"
part = "A session's first request: each request states a key of its own, and is pinned. At the table's sizes the first 3,840 timed requests state keys of the untimed ones: both runs hold them, so the time does and the differences do not."
program = "in_process"
args = "--cell round_robin_sessions --workers {workers} --callers 1 --decisions {count} --entry place_keyed --upkeep-thread 0 --new-keys 1"
counts = [20000, 60000]
"#;

#[cfg(test)]
#[path = "../tests/unit/table/tests.rs"]
mod tests;
