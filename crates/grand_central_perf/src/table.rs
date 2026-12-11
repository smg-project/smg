//! The cell table (`cells.toml`): which bench program runs each part of a decision's
//! road, and by which line.
//!
//! The table travels with the tree: a side's folder of programs holds the table of the
//! tree that built them, and a run reads each side's own. A cell is the same cell on
//! both sides by its name, so a change that turns a switch of a bench turns the cell's
//! line in the same change, and the base still runs by its old line. A tree from before
//! the table has none: its programs run by the lines of this harness's own.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;

use crate::programs::COMMIT_FILE;

/// The table this build of the harness carries: its own tree's.
pub const BUILTIN: &str = include_str!("../cells.toml");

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
    /// The set the cell runs in: every pull request's, or the nightly run's alone.
    #[serde(default)]
    pub set: CellSet,
}

/// The set a cell runs in (`set` in the table, `--set` on a run).
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum CellSet {
    /// Run for every pull request.
    #[default]
    PullRequest,
    /// Run by the nightly job alone: a pull request's run would take too long with it.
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

/// Whether no pool size stands twice: a size is one column of a cell, on both sides.
pub fn distinct(sizes: &[u32]) -> bool {
    let seen: BTreeSet<&u32> = sizes.iter().collect();
    seen.len() == sizes.len()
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

    /// The table this build carries.
    pub fn builtin() -> Result<Self> {
        Self::parse(BUILTIN).context("the harness's own cell table")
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

    /// The cells a run takes, in the table's order. No name asks for every cell. A
    /// named cell brings the cell it is read beside.
    pub fn selected(&self, names: &[String]) -> Result<Vec<&Cell>> {
        if names.is_empty() {
            return Ok(self.cells.iter().collect());
        }
        let mut wanted: BTreeSet<&str> = BTreeSet::new();
        for name in names {
            let Some(cell) = self.cell(name) else {
                let known: Vec<&str> = self.cells.iter().map(|c| c.name.as_str()).collect();
                bail!("no cell {name:?}; the table's cells: {}", known.join(", "));
            };
            wanted.insert(&cell.name);
            // A control may be read beside a control of its own: the walk ends where a
            // cell names none, or names one it has met.
            let mut beside = cell.control.as_deref();
            while let Some(control) = beside {
                if !wanted.insert(control) {
                    break;
                }
                beside = self.cell(control).and_then(|c| c.control.as_deref());
            }
        }
        Ok(self
            .cells
            .iter()
            .filter(|cell| wanted.contains(cell.name.as_str()))
            .collect())
    }

    fn check(&self) -> Result<()> {
        if self.sizes.is_empty() || self.sizes.contains(&0) || !distinct(&self.sizes) {
            bail!("sizes: one pool size or more, each at least 1 and none twice");
        }
        ordered("counts", self.counts)?;
        if self.cells.is_empty() {
            bail!("no cell");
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

#[cfg(test)]
#[path = "../tests/unit/table/tests.rs"]
mod tests;
