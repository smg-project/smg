//! How a decision's cost grows with its pool: for each cell, the instructions a candidate
//! costs at 512 workers over the same at 64. A ratio over 1 is work that grows faster
//! than the pool: a sort, a second pass, a structure that rehashes.
//!
//! A repeat gives one ratio, of its two figures, where both are counts above zero. A
//! cell's ratio is the middle of the head's. Its spread is the largest repeat's ratio
//! less the smallest: the head's repeats, and the base's too where both sides ran the
//! same programs, so that it is the method's own noise.

use std::collections::{BTreeMap, BTreeSet};

use gateway_perf::{
    cells::{Results, SideResults},
    median,
    report::thousands,
};

/// The pool sizes compared, the smaller first.
const SIZES: [u32; 2] = [64, 512];

/// The instruction counts of a cell, the first one a run has: a run counts instructions
/// by one counter at most.
const COUNTED: [&str; 2] = [
    "valgrind_instructions_per_decision",
    "user_instructions_per_decision",
];

/// The name of a ratio in a result line.
const NAME: &str = "instructions_a_candidate_512_over_64";

/// The largest of `values` less the smallest. Fewer than two values have no spread.
pub fn width(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
    Some(largest - smallest)
}

/// A figure as a table prints it: rounded to the table's decimals, a zero with no minus
/// sign.
pub fn shown(value: f64, decimals: usize) -> f64 {
    let scale = 10_f64.powi(i32::try_from(decimals).unwrap_or(0));
    (value * scale).round() / scale + 0.0
}

/// One cell's ratio, and the head's middle instructions a decision at each size.
struct Ratio {
    cell: String,
    small: f64,
    large: f64,
    value: f64,
    spread: Option<f64>,
}

/// The ratio of every cell of the head that has one, and why each other cell has none.
pub struct Scaling {
    ratios: Vec<Ratio>,
    without: Vec<(String, String)>,
    both_sides: bool,
}

impl Scaling {
    pub fn of(results: &Results) -> Self {
        let both_sides = results.base.binary == results.pr.binary;
        let cells: BTreeSet<&str> = results
            .pr
            .runs
            .iter()
            .flat_map(BTreeMap::keys)
            .filter_map(|id| id.split('/').next())
            .collect();
        let mut scaling = Self {
            ratios: Vec::new(),
            without: Vec::new(),
            both_sides,
        };
        for cell in cells {
            match ratio(results, cell, both_sides) {
                Some(ratio) => scaling.ratios.push(ratio),
                None => scaling
                    .without
                    .push((cell.to_string(), why_none(&results.pr, cell))),
            }
        }
        scaling
    }

    fn largest(&self) -> Option<&Ratio> {
        self.ratios
            .iter()
            .max_by(|one, other| one.value.total_cmp(&other.value))
    }

    /// `scaling.md`: a row a cell, the largest ratio first.
    pub fn page(&self) -> String {
        let [small, large] = SIZES;
        let mut lines = vec![
            format!("## Instructions a candidate, {large} workers over {small}"),
            String::new(),
            format!(
                "A repeat's ratio is its instructions a decision at {large} workers over {} times those at {small}. A row is the middle of the head's repeats, its spread the largest less the smallest. A ratio over 1 grows faster than the pool.",
                large / small
            ),
        ];
        if self.both_sides {
            lines.push(
                "Both sides ran the same programs, so a spread takes the base's repeats too."
                    .to_string(),
            );
        }
        let mut rows: Vec<&Ratio> = self.ratios.iter().collect();
        rows.sort_by(|one, other| other.value.total_cmp(&one.value));
        if let Some(largest) = self.largest() {
            lines.push(String::new());
            lines.push(format!(
                "| cell | {small} workers | {large} workers | ratio | spread |"
            ));
            lines.push("|---|---|---|---|---|".to_string());
            for row in rows {
                let spread = row
                    .spread
                    .map_or_else(|| "-".to_string(), |spread| format!("{spread:.4}"));
                lines.push(format!(
                    "| {} | {} | {} | {:.4} | {spread} |",
                    row.cell,
                    thousands(shown(row.small, 1), 1, false),
                    thousands(shown(row.large, 1), 1, false),
                    row.value,
                ));
            }
            lines.push(String::new());
            lines.push(format!(
                "Largest: `{}`, {:.4}.",
                largest.cell, largest.value
            ));
        }
        if !self.without.is_empty() {
            lines.push(String::new());
            lines.push("No ratio:".to_string());
            for (cell, why) in &self.without {
                lines.push(format!("- `{cell}`: {why}."));
            }
        }
        lines.join("\n") + "\n"
    }

    /// The result lines: a cell's ratio each, then the largest, which names its cell.
    pub fn lines(&self) -> Vec<String> {
        let line = |name: String, ratio: &Ratio| {
            let mut line = format!(
                "RESULT metric=gc_perf.{name} value={:.4} unit=ratio",
                ratio.value
            );
            if let Some(spread) = ratio.spread {
                line.push_str(&format!(" spread={spread:.4}"));
            }
            line
        };
        let cells = self
            .ratios
            .iter()
            .map(|ratio| line(format!("{}.{NAME}", ratio.cell), ratio));
        let largest = self.largest().map(|ratio| {
            format!(
                "{} cell={}",
                line(format!("{NAME}_largest"), ratio),
                ratio.cell
            )
        });
        cells.chain(largest).collect()
    }
}

/// Each repeat's two figures of `metric`, where the repeat has both and both are counts
/// above zero: a failed count, of zero or less, would make the ratio infinite or zero.
fn pairs(side: &SideResults, cell: &str, metric: &str) -> Vec<[f64; 2]> {
    let figure = |run: &BTreeMap<String, f64>, size: u32| {
        run.get(&format!("{cell}/{size}/{metric}")).copied()
    };
    let [small, large] = SIZES;
    side.runs
        .iter()
        .filter_map(|run| Some([figure(run, small)?, figure(run, large)?]))
        .filter(|pair| {
            pair.iter()
                .all(|figure| figure.is_finite() && *figure > 0.0)
        })
        .collect()
}

fn per_candidate([small, large]: [f64; 2]) -> f64 {
    (large / f64::from(SIZES[1])) / (small / f64::from(SIZES[0]))
}

fn ratio(results: &Results, cell: &str, both_sides: bool) -> Option<Ratio> {
    let (metric, head) = COUNTED
        .iter()
        .map(|metric| (metric, pairs(&results.pr, cell, metric)))
        .find(|(_, pairs)| !pairs.is_empty())?;
    let ratios: Vec<f64> = head.iter().copied().map(per_candidate).collect();
    let mut spread = ratios.clone();
    if both_sides {
        let base = pairs(&results.base, cell, metric);
        spread.extend(base.into_iter().map(per_candidate));
    }
    let middle = |size: usize| median(&head.iter().map(|pair| pair[size]).collect::<Vec<_>>());
    Some(Ratio {
        cell: cell.to_string(),
        small: middle(0)?,
        large: middle(1)?,
        value: median(&ratios)?,
        spread: width(&spread),
    })
}

/// Why a cell has no ratio: the first size the head did not run it at, else the first
/// it counted no instructions at.
fn why_none(head: &SideResults, cell: &str) -> String {
    let ran = |size: u32| {
        let prefix = format!("{cell}/{size}/");
        let mut ids = head.runs.iter().flat_map(BTreeMap::keys);
        ids.any(|id| id.starts_with(&prefix))
    };
    let counted = |size: u32| {
        COUNTED.iter().any(|metric| {
            let id = format!("{cell}/{size}/{metric}");
            head.runs.iter().any(|run| run.contains_key(&id))
        })
    };
    if let Some(size) = SIZES.into_iter().find(|size| !ran(*size)) {
        return format!("not run at {size} workers");
    }
    if let Some(size) = SIZES.into_iter().find(|size| !counted(*size)) {
        return format!("no instructions counted at {size} workers");
    }
    let [small, large] = SIZES;
    format!("no repeat counted instructions above zero at both {small} and {large} workers")
}

#[cfg(test)]
#[path = "../tests/unit/scaling/tests.rs"]
mod tests;
