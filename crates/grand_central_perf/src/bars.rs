//! The speed bar (`bars.toml`): bounds on what a part costs, in the figure's own unit.
//!
//! The gate judges the head against the base. A bar judges the head against a number:
//! a part that adds under so many nanoseconds to a decision. It keeps the gate's
//! caution with noise: figures miss a bar only where NO repeat of the head is under it.
//! A middle that is not under it, beside a repeat that is, is suspect, never a failure.
//! A bar whose cell ran a repeat that gave no such figure is missed too.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{anyhow, bail, Context, Result};
use gateway_perf::{
    cells::Results,
    median,
    report::{per_side, thousands},
};
use serde::Deserialize;

use crate::report::parts;

/// The bars this build of the harness carries.
pub const BUILTIN: &str = include_str!("../bars.toml");

/// One bar: a cell's metric, to stay under a number at every pool size.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bar {
    pub cell: String,
    pub metric: String,
    pub under: f64,
    /// Where the bar comes from.
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bars {
    #[serde(default, rename = "bar")]
    pub bars: Vec<Bar>,
}

impl Bars {
    /// The bars of a text: an unknown key, a bar with no bound, or a bound that is no
    /// number over zero is an error.
    pub fn parse(text: &str) -> Result<Self> {
        let bars: Self = toml::from_str(text).map_err(|err| anyhow!("not a bars file: {err}"))?;
        for bar in &bars.bars {
            if !(bar.under.is_finite() && bar.under > 0.0) {
                bail!(
                    "bar {}/{}: `under` is a number over zero, got {}",
                    bar.cell,
                    bar.metric,
                    bar.under
                );
            }
        }
        Ok(bars)
    }

    pub fn builtin() -> Result<Self> {
        Self::parse(BUILTIN).context("the harness's own bars")
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).map_err(|err| anyhow!("{}: {err:#}", path.display()))
    }
}

/// One bar at one pool size, judged.
#[derive(Clone, Debug)]
pub struct Row {
    pub id: String,
    pub bar: Bar,
    pub base: Vec<f64>,
    pub head: Vec<f64>,
    pub verdict: &'static str,
}

impl Row {
    /// A bar is missed where no repeat is under it, and where its cell ran and gave no
    /// figure to read it by.
    pub fn fails(&self) -> bool {
        self.verdict == "over" || self.verdict == "no value"
    }
}

/// The verdict of a bar on the head's repeats: `within` where their middle is under the
/// bar, `over` where no repeat is, suspect between the two.
pub fn judge(bar: &Bar, head: &[f64]) -> &'static str {
    let Some(middle) = median(head) else {
        return "no value";
    };
    if middle < bar.under {
        return "within";
    }
    if head.iter().all(|value| *value >= bar.under) {
        return "over";
    }
    "suspect (a repeat is under the bar)"
}

/// Every bar at every pool size the head ran its cell at, in the file's order and by
/// size. A bar whose cell did not run gives no row. One whose cell ran a repeat that
/// gave no figure of the bar's metric gives a row with no value.
pub fn compare(results: &Results, bars: &Bars) -> Vec<Row> {
    let sides = per_side(results);
    let empty = Default::default();
    let base = sides.get("base").unwrap_or(&empty);
    let head = sides.get("pr").unwrap_or(&empty);
    let mut rows = Vec::new();
    for bar in &bars.bars {
        // The repeats that ran the bar's cell at a pool size: the head's runs that hold
        // a figure of the cell there, whichever figure it is.
        let mut ran: BTreeMap<u32, usize> = BTreeMap::new();
        for run in &results.pr.runs {
            let size_of = |id: &String| {
                let (cell, size, _) = parts(id)?;
                (cell == bar.cell).then_some(size)
            };
            let sizes: BTreeSet<u32> = run.keys().filter_map(size_of).collect();
            for size in sizes {
                *ran.entry(size).or_default() += 1;
            }
        }
        for (size, repeats) in ran {
            let id = format!("{}/{size}/{}", bar.cell, bar.metric);
            let values = head.get(&id).cloned().unwrap_or_default();
            let verdict = if values.len() < repeats {
                "no value"
            } else {
                judge(bar, &values)
            };
            rows.push(Row {
                bar: bar.clone(),
                base: base.get(&id).cloned().unwrap_or_default(),
                verdict,
                head: values,
                id,
            });
        }
    }
    rows
}

fn side_text(values: &[f64]) -> String {
    let Some(middle) = median(values) else {
        return "-".to_string();
    };
    if values.len() == 1 {
        return thousands(middle, 1, false);
    }
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    format!(
        "{} ({} - {})",
        thousands(middle, 1, false),
        thousands(low, 1, false),
        thousands(high, 1, false)
    )
}

/// A bar's number as its file wrote it: whole where it is whole.
fn bound(under: f64) -> String {
    let decimals = if under.fract() == 0.0 { 0 } else { 2 };
    thousands(under, decimals, false)
}

/// The bars' table.
pub fn markdown(rows: &[Row]) -> String {
    let missed = rows.iter().filter(|row| row.fails()).count();
    let suspect = rows
        .iter()
        .filter(|row| row.verdict.starts_with("suspect"))
        .count();
    let verdict = if missed == 0 { "PASS" } else { "FAIL" };
    let mut lines = vec![
        format!("### Speed bar: {verdict}"),
        String::new(),
        "Middles of the repeats, (lowest - highest). A bar is missed where no repeat of the \
         head is under it, or where a repeat of its cell gave no such figure."
            .to_string(),
        String::new(),
        "| bar | base | head | bound | verdict |".to_string(),
        "|---|---|---|---|---|".to_string(),
    ];
    for row in rows {
        let mark = if row.fails() { "FAIL " } else { "" };
        lines.push(format!(
            "| {} | {} | {} | under {} | {mark}{} |",
            row.id,
            side_text(&row.base),
            side_text(&row.head),
            bound(row.bar.under),
            row.verdict
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "{} bars read, {missed} missed, {suspect} suspect (the middle not under the bar, a repeat under it: not failed).",
        rows.len()
    ));
    lines.join("\n") + "\n"
}

/// The bars' table over a run's results, and the exit code the bars give.
pub fn report(results: &Results, bars: &Bars) -> (String, i32) {
    let rows = compare(results, bars);
    let code = i32::from(rows.iter().any(Row::fails));
    (markdown(&rows), code)
}

#[cfg(test)]
#[path = "../tests/unit/bars/tests.rs"]
mod tests;
