//! The pages of a run: the summary, the `## Numbers` tables, the gate's verdicts, the
//! speed bar, and the rows that fail the run.
//!
//! The summary is the page a reviewer reads first: the gated metrics of every cell at
//! every pool size in one table, the rows over a gate first and the rows within every
//! gate folded away.
//!
//! A Numbers table is one metric: a row a cell, a column a pool size, each entry the
//! base's middle, the head's and the change. Under a table stands the largest spread of
//! one side's repeats in it, where a side ran a cell twice or more: a change under it
//! is the method's own noise. The gate does not read that line: it has its thresholds.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{bail, Context, Result};
use gateway_perf::{
    cells::Results,
    gate::{self, Gates, Row},
    median,
    report::{per_side, spread, thousands},
};

use crate::{
    bars::{self, Bars},
    scaling::{growth_markdown, width, Growth, GrowthRow, Scaling},
};

/// The gates this build of the harness carries.
pub const GATES: &str = include_str!("../gates.toml");

/// How a metric's table is titled and printed: its key in an id, its title, the
/// decimals of a value, whether the change prints as a percentage (else as a
/// difference), and the unit of its result line.
pub struct Metric {
    pub key: &'static str,
    pub title: &'static str,
    pub decimals: usize,
    pub relative: bool,
    pub unit: &'static str,
}

/// The metrics a table is made for, in the order of the tables. A metric of a results
/// file that is not here gets a table by its own name behind these.
pub const METRICS: [Metric; 12] = [
    Metric {
        key: "user_instructions_per_decision",
        title: "user instructions per decision",
        decimals: 1,
        relative: true,
        unit: "count",
    },
    Metric {
        key: "user_instructions_added_per_decision",
        title: "user instructions a part adds to its control's decision",
        decimals: 1,
        relative: true,
        unit: "count",
    },
    Metric {
        key: "valgrind_instructions_per_decision",
        title: "instructions per decision, counted under valgrind",
        decimals: 1,
        relative: true,
        unit: "count",
    },
    Metric {
        key: "valgrind_instructions_added_per_decision",
        title: "instructions under valgrind a part adds to its control's decision",
        decimals: 1,
        relative: true,
        unit: "count",
    },
    Metric {
        key: "allocation_calls_per_decision",
        title: "allocation calls per decision",
        decimals: 3,
        relative: false,
        unit: "count",
    },
    Metric {
        key: "allocation_calls_added_per_decision",
        title: "allocation calls a part adds to its control's decision",
        decimals: 3,
        relative: false,
        unit: "count",
    },
    Metric {
        key: "rss_anon_peak_mb",
        title: "anonymous resident memory, MB, the largest read of the long run",
        decimals: 2,
        relative: true,
        unit: "MB",
    },
    Metric {
        key: "rss_anon_kb_per_10k_decisions",
        title: "anonymous resident memory that 10,000 more decisions add, kB",
        decimals: 1,
        relative: false,
        unit: "kB",
    },
    Metric {
        key: "hwm_mb",
        title: "peak resident memory (VmHWM), MB",
        decimals: 2,
        relative: true,
        unit: "MB",
    },
    Metric {
        key: "rss_file_mb",
        title: "file-backed resident memory, MB",
        decimals: 2,
        relative: true,
        unit: "MB",
    },
    Metric {
        key: "ns_per_decision",
        title: "nanoseconds per decision (a time: it follows the machine's load)",
        decimals: 1,
        relative: true,
        unit: "ns",
    },
    Metric {
        key: "ns_added_per_decision",
        title: "nanoseconds a part adds to its control's decision (a time)",
        decimals: 1,
        relative: true,
        unit: "ns",
    },
];

/// The three parts of an id: its cell, its pool size and its metric.
pub fn parts(id: &str) -> Option<(&str, u32, &str)> {
    let mut words = id.splitn(3, '/');
    let (cell, size, metric) = (words.next()?, words.next()?, words.next()?);
    Some((cell, size.parse().ok()?, metric))
}

/// A figure as a table prints it: rounded to the table's decimals, a zero with no minus
/// sign.
fn shown(value: f64, decimals: usize) -> f64 {
    let scale = 10_f64.powi(i32::try_from(decimals).unwrap_or(0));
    (value * scale).round() / scale + 0.0
}

/// One entry of a table: the base's middle, the head's and the change, a percentage
/// where the metric is `relative` and its base is not zero, else a difference.
fn entry(
    decimals: usize,
    relative: bool,
    base: Option<&Vec<f64>>,
    head: Option<&Vec<f64>>,
) -> String {
    let show = |value: f64| thousands(shown(value, decimals), decimals, false);
    let middle = |values: Option<&Vec<f64>>| values.and_then(|values| median(values));
    match (middle(base), middle(head)) {
        (Some(before), Some(after)) => {
            let change = if relative && before != 0.0 {
                let percent = (after - before) / before.abs() * 100.0;
                format!("{:+.1} %", shown(percent, 1))
            } else {
                thousands(shown(after - before, decimals), decimals, true)
            };
            format!("{} -> {} ({change})", show(before), show(after))
        }
        (None, Some(after)) => format!("{} (new)", show(after)),
        (Some(before), None) => format!("{} -> -", show(before)),
        (None, None) => "-".to_string(),
    }
}

/// The Numbers tables of a run's results. `order` is the cells' order in a table: a
/// cell it does not name stands behind the ones it names.
pub fn numbers(results: &Results, order: &[&str]) -> String {
    let paired = paired_for_gate(results);
    numbers_of(&paired, order)
}

fn numbers_of(results: &Results, order: &[&str]) -> String {
    let sides = per_side(results);
    let empty = BTreeMap::new();
    let base = sides.get("base").unwrap_or(&empty);
    let head = sides.get("pr").unwrap_or(&empty);
    // metric -> cell -> pool size -> id
    let mut tables: BTreeMap<&str, BTreeMap<&str, BTreeMap<u32, &String>>> = BTreeMap::new();
    for id in base.keys().chain(head.keys()) {
        if let Some((cell, size, metric)) = parts(id) {
            let rows = tables.entry(metric).or_default();
            rows.entry(cell).or_default().insert(size, id);
        }
    }
    let known = METRICS.iter().map(|metric| metric.key);
    let other = tables
        .keys()
        .copied()
        .filter(|key| METRICS.iter().all(|metric| metric.key != *key));
    let keys: Vec<&str> = known.chain(other).collect();
    let mut pages = Vec::new();
    for key in keys {
        let Some(rows) = tables.get(key) else {
            continue;
        };
        // A word no metric names prints as a figure of one decimal under its own name.
        let named = METRICS.iter().find(|metric| metric.key == key);
        let (title, decimals, relative) = named.map_or((key, 1, true), |metric| {
            (metric.title, metric.decimals, metric.relative)
        });
        let sizes: BTreeSet<u32> = rows
            .values()
            .flat_map(|sized| sized.keys().copied())
            .collect();
        let mut lines = vec![format!("**{title}** (before -> after)"), String::new()];
        let heads: Vec<String> = sizes.iter().map(|size| format!("{size} workers")).collect();
        lines.push(format!("| cell | {} |", heads.join(" | ")));
        lines.push(format!("|---|{}", "---|".repeat(sizes.len())));
        let first = order.iter().copied().filter(|cell| rows.contains_key(cell));
        let rest = rows.keys().copied().filter(|cell| !order.contains(cell));
        let mut widest: Option<f64> = None;
        for cell in first.chain(rest) {
            let sized = &rows[cell];
            let mut row = format!("| {cell} |");
            for size in &sizes {
                let id = sized.get(size);
                let (before, after) = (
                    id.and_then(|id| base.get(*id)),
                    id.and_then(|id| head.get(*id)),
                );
                // One repeat has no spread to say.
                let repeated = |values: &&Vec<f64>| values.len() > 1;
                for values in [before, after].into_iter().flatten().filter(repeated) {
                    widest = spread(values).into_iter().chain(widest).reduce(f64::max);
                }
                row.push_str(&format!(" {} |", entry(decimals, relative, before, after)));
            }
            lines.push(row);
        }
        if let Some(widest) = widest {
            lines.push(String::new());
            lines.push(format!(
                "Largest spread of one side's repeats in this table: {:.2} %.",
                widest * 100.0
            ));
        }
        pages.push(lines.join("\n"));
    }
    let setup = if results.note.is_empty() {
        String::new()
    } else {
        format!("\n\nSetup: {}.", results.note)
    };
    format!("## Numbers\n\n{}{setup}\n", pages.join("\n\n"))
}

/// The result lines of a run, a figure each: every id of the head by its middle and the
/// width of its repeats, rounded as the tables round, then each cell's growth with its
/// pool.
fn result_lines(results: &Results, scaling: &Scaling) -> String {
    let sides = per_side(results);
    let mut lines = Vec::new();
    for (id, values) in sides.get("pr").into_iter().flatten() {
        let (Some((cell, size, key)), Some(middle)) = (parts(id), median(values)) else {
            continue;
        };
        let named = METRICS.iter().find(|metric| metric.key == key);
        let (decimals, unit) = named.map_or((1, "count"), |metric| (metric.decimals, metric.unit));
        let mut line = format!(
            "RESULT metric=gc_perf.{cell}.{size}.{key} value={:.decimals$} unit={unit}",
            shown(middle, decimals)
        );
        if let Some(spread) = width(values) {
            line.push_str(&format!(" spread={:.decimals$}", shown(spread, decimals)));
        }
        lines.push(line);
    }
    lines.extend(scaling.lines());
    lines.join("\n") + "\n"
}

/// The gates of a file, or the harness's own. Its `repeats` is a run's repeats where
/// the run names none. Its `filter` and `bench_args` choose the gateway perf crate's
/// runs: this harness chooses cells, so a file that states either is refused.
pub fn gates_of(path: Option<&Path>) -> Result<Gates> {
    let gates = match path {
        Some(path) => gate::load_gates(path)?,
        None => gate::parse_gates(GATES).context("the harness's own gates")?,
    };
    if gates.filter.is_some() || !gates.bench_args.is_empty() {
        bail!("a gate file's `filter` and `bench_args` are not read here: `--cells` chooses the cells");
    }
    Ok(gates)
}

fn is_instruction_id(id: &str) -> bool {
    parts(id).is_some_and(|(_, _, metric)| metric.contains("_instructions_"))
}

/// Keep only repeats present on both sides for each instruction-derived id measured in at
/// least one shared repeat, so head-only growth confirmation repeats cannot bias
/// base-vs-head comparisons while sparse non-instruction metrics stay intact.
fn paired_for_gate(results: &Results) -> Results {
    let shared = results.base.runs.len().min(results.pr.runs.len());
    let mut paired_ids: BTreeSet<&str> = BTreeSet::new();
    for i in 0..shared {
        for id in results.base.runs[i].keys() {
            if is_instruction_id(id) && results.pr.runs[i].contains_key(id) {
                paired_ids.insert(id.as_str());
            }
        }
    }
    if paired_ids.is_empty() {
        return results.clone();
    }
    let mut out = results.clone();
    for (i, run) in out.base.runs.iter_mut().enumerate() {
        let other = results.pr.runs.get(i);
        run.retain(|id, _| {
            !paired_ids.contains(id.as_str()) || other.is_some_and(|map| map.contains_key(id))
        });
    }
    for (i, run) in out.pr.runs.iter_mut().enumerate() {
        let other = results.base.runs.get(i);
        run.retain(|id, _| {
            !paired_ids.contains(id.as_str()) || other.is_some_and(|map| map.contains_key(id))
        });
    }
    out
}

pub(crate) fn compare_paired(results: &Results, gates: &Gates) -> Result<Vec<Row>> {
    gate::compare(&paired_for_gate(results), gates)
}

/// The gate's verdicts over a run's results, by the gates of a file or the harness's
/// own.
pub fn verdicts(results: &Results, gates: Option<&Path>) -> Result<Vec<Row>> {
    compare_paired(results, &gates_of(gates)?)
}

/// The gate's verdict table over a run's results, by the gates of a file or the
/// harness's own, and the exit code the gate gives.
pub fn gate_page(results: &Results, gates: Option<&Path>) -> Result<(String, i32)> {
    let rows = verdicts(results, gates)?;
    let code = i32::from(rows.iter().any(Row::fails));
    Ok((gate::markdown(results, &rows), code))
}

/// The metrics whose gate fails a run. A run that names none fails on every gated
/// metric; one that names some reports the verdicts of the others and fails on none of
/// them.
#[derive(Clone, Debug, Default)]
pub struct FailingMetrics(Vec<String>);

impl FailingMetrics {
    pub fn new(metrics: Vec<String>) -> Self {
        Self(metrics)
    }

    /// Whether a row fails the run: it regressed or is missing on the head, by the gate
    /// of a metric the run fails on.
    pub fn fails_the_run(&self, row: &Row) -> bool {
        let named = self.0.iter().any(|name| is_of_metric(row, name));
        row.fails() && (self.0.is_empty() || named)
    }

    /// Refuses a named metric that no gate judges against a base in the run's rows: the
    /// run could never fail by it, while naming it keeps the unnamed gates from failing it.
    fn each_judged_in(&self, rows: &[Row]) -> Result<()> {
        let judged = |name: &String| {
            rows.iter()
                .any(|row| row.gate.is_some() && !row.base.is_empty() && is_of_metric(row, name))
        };
        if let Some(name) = self.0.iter().find(|name| !judged(name)) {
            bail!("--fail-on names {name}, which no gate judges against a base in this run: the run cannot fail by it");
        }
        Ok(())
    }

    fn sentence(&self) -> String {
        if self.0.is_empty() {
            return "Every gated metric fails the run.".to_string();
        }
        format!(
            "Of the gates, only those of {} fail the run; the verdicts of the others are reported.",
            self.0.join(", ")
        )
    }
}

fn is_of_metric(row: &Row, metric: &str) -> bool {
    parts(&row.bench_id).is_some_and(|(_, _, key)| key == metric)
}

/// The first columns of the summary: a gated metric each, by its key and its heading. A
/// run counts instructions by one counter at most, so it has one of the first two.
const SUMMED: [(&str, &str); 4] = [
    (
        "user_instructions_per_decision",
        "user instructions / decision (perf stat)",
    ),
    (
        "valgrind_instructions_per_decision",
        "instructions / decision (valgrind)",
    ),
    (
        "allocation_calls_per_decision",
        "allocation calls / decision",
    ),
    ("rss_anon_peak_mb", "anonymous memory, MB"),
];

/// Where a row of the summary stands, the first first: over a gate; beyond a threshold
/// otherwise (better, worse with repeats that overlap) or new; within every gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Standing {
    Over,
    Moved,
    Within,
}

/// Where an entry stands by its verdict, and the words it carries for it.
fn standing(verdict: &str) -> (Standing, &'static str) {
    match verdict {
        "regression" => (Standing::Over, " **over its gate**"),
        "missing" => (Standing::Over, " **missing**"),
        "improvement" => (Standing::Moved, " (better)"),
        "new" => (Standing::Moved, ""),
        suspect if suspect.starts_with("suspect") => (Standing::Moved, " (worse, repeats overlap)"),
        _ => (Standing::Within, ""),
    }
}

/// The summary's column of a metric: `SUMMED`'s in its order, then any other metric a
/// gate judges, under its table's title. A metric of neither has none.
fn column(metric: &str, gated: bool) -> Option<(usize, String)> {
    if let Some(at) = SUMMED.iter().position(|(key, _)| *key == metric) {
        return Some((at, SUMMED[at].1.to_string()));
    }
    let named = METRICS.iter().find(|known| known.key == metric);
    let title = named.map_or(metric, |known| known.title);
    gated.then(|| (SUMMED.len(), title.to_string()))
}

/// A gate's threshold as the summary shows it.
fn threshold_text(threshold: f64) -> String {
    format!("gate {} %", (threshold * 1000.0).round() / 10.0)
}

/// A row's base middle, head middle and change, as its metric's table prints them.
fn row_entry(row: &Row) -> String {
    let metric = parts(&row.bench_id)
        .and_then(|(_, _, key)| METRICS.iter().find(|metric| metric.key == key));
    let (decimals, relative) = metric.map_or((1, true), |m| (m.decimals, m.relative));
    let (base, head) = (&row.base, &row.pr);
    entry(
        decimals,
        relative,
        (!base.is_empty()).then_some(base),
        (!head.is_empty()).then_some(head),
    )
}

/// The summary of a run's verdicts: a row a cell at a pool size, a column a metric of
/// `SUMMED` or one a gate judges, each entry the base's middle, the head's and the
/// change. The rows over a gate stand first, then the rows that moved, in `order` each;
/// the rows within every gate fold under them.
pub fn summary(order: &[&str], rows: &[Row]) -> String {
    let by_id: BTreeMap<&str, &Row> = rows
        .iter()
        .map(|row| (row.bench_id.as_str(), row))
        .collect();
    let mut sizes: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
    // (place, metric) -> heading
    let mut columns: BTreeMap<(usize, &str), String> = BTreeMap::new();
    for (id, row) in &by_id {
        let Some((cell, size, metric)) = parts(id) else {
            continue;
        };
        if let Some((at, heading)) = column(metric, row.gate.is_some()) {
            sizes.entry(cell).or_default().insert(size);
            columns.insert((at, metric), heading);
        }
    }
    // A column's threshold, where every row of its metric is gated by one; a column
    // without names each entry's own.
    let mut thresholds: BTreeMap<&str, BTreeSet<Option<String>>> = BTreeMap::new();
    for row in rows {
        if let Some((_, _, metric)) = parts(&row.bench_id) {
            let threshold = row.gate.as_ref().map(|gate| threshold_text(gate.threshold));
            thresholds.entry(metric).or_default().insert(threshold);
        }
    }
    let shared = |key: &str| match thresholds.get(key) {
        Some(one) if one.len() == 1 => one.first().cloned().flatten(),
        _ => None,
    };
    let first = order
        .iter()
        .copied()
        .filter(|cell| sizes.contains_key(cell));
    let rest = sizes.keys().copied().filter(|cell| !order.contains(cell));
    let mut lines: Vec<(Standing, String)> = Vec::new();
    for cell in first.chain(rest) {
        for size in &sizes[cell] {
            let mut stands = Standing::Within;
            let mut entries = Vec::new();
            for &(_, key) in columns.keys() {
                let Some(row) = by_id.get(format!("{cell}/{size}/{key}").as_str()) else {
                    entries.push("-".to_string());
                    continue;
                };
                let (stand, words) = standing(&row.verdict);
                stands = stands.min(stand);
                let shown = row_entry(row);
                let own = row
                    .gate
                    .as_ref()
                    .filter(|_| shared(key).is_none())
                    .map_or_else(String::new, |gate| {
                        format!(", {}", threshold_text(gate.threshold))
                    });
                entries.push(format!("{shown}{own}{words}"));
            }
            let name = if stands == Standing::Over {
                format!("**{cell}**")
            } else {
                cell.to_string()
            };
            lines.push((
                stands,
                format!("| {name} | {size} | {} |", entries.join(" | ")),
            ));
        }
    }
    lines.sort_by_key(|(stands, _)| *stands);
    let headings: Vec<String> = columns
        .iter()
        .map(|(&(_, key), heading)| {
            shared(key).map_or_else(|| heading.to_string(), |gate| format!("{heading}, {gate}"))
        })
        .collect();
    let head = format!(
        "| cell | workers | {} |\n|---|---|{}",
        headings.join(" | "),
        "---|".repeat(headings.len())
    );
    let over = lines
        .iter()
        .filter(|(stands, _)| *stands == Standing::Over)
        .count();
    let within: Vec<&str> = lines
        .iter()
        .filter(|(stands, _)| *stands == Standing::Within)
        .map(|(_, line)| line.as_str())
        .collect();
    let shown: Vec<&str> = lines
        .iter()
        .filter(|(stands, _)| *stands != Standing::Within)
        .map(|(_, line)| line.as_str())
        .collect();
    let mut page = vec![format!(
        "### Grand Central perf: {over} of {} over their gate",
        lines.len()
    )];
    page.push(String::new());
    page.push(
        "A row is a cell at one pool size; an entry is the base's middle, the head's and the change. \
         An entry is over its gate where its change is worse than the gate and every repeat of the head is worse than every repeat of the base."
            .to_string(),
    );
    if !shown.is_empty() {
        page.extend([String::new(), head.clone(), shown.join("\n")]);
    }
    if !within.is_empty() {
        page.extend([
            String::new(),
            format!(
                "<details><summary>{} within every gate</summary>",
                within.len()
            ),
            String::new(),
            head,
            within.join("\n"),
            String::new(),
            "</details>".to_string(),
        ]);
    }
    page.join("\n") + "\n"
}

#[derive(Default)]
struct SideCounts {
    base: Option<(usize, usize)>,
    pr: Option<(usize, usize)>,
}

fn range_text((min, max): (usize, usize)) -> String {
    if min == max {
        min.to_string()
    } else {
        format!("{min}-{max}")
    }
}

/// The metrics whose rows hold fewer runs on either side than the run's repeats, in a
/// sentence: the gate's page says its medians are of every repeat.
fn fewer_runs(results: &Results, rows: &[Row]) -> String {
    let mut counts: BTreeMap<&str, SideCounts> = BTreeMap::new();
    let add = |slot: &mut Option<(usize, usize)>, len: usize| {
        if len == 0 {
            return;
        }
        *slot = Some(match *slot {
            Some((lo, hi)) => (lo.min(len), hi.max(len)),
            None => (len, len),
        });
    };
    for row in rows {
        let Some((_, _, metric)) = parts(&row.bench_id) else {
            continue;
        };
        let entry = counts.entry(metric).or_default();
        add(&mut entry.base, row.base.len());
        add(&mut entry.pr, row.pr.len());
    }
    let named: Vec<String> = counts
        .into_iter()
        .filter_map(|(metric, sides)| {
            let short =
                |range: Option<(usize, usize)>| range.is_some_and(|(lo, _)| lo < results.repeats);
            if !short(sides.base) && !short(sides.pr) {
                return None;
            }
            let text = match (sides.base, sides.pr) {
                (Some(b), Some(p)) if b != p => {
                    format!("{metric} (base {}, head {})", range_text(b), range_text(p))
                }
                (Some(r), _) | (None, Some(r)) => format!("{metric} {}", range_text(r)),
                (None, None) => return None,
            };
            Some(text)
        })
        .collect();
    if named.is_empty() {
        return String::new();
    }
    format!(
        "\nFewer runs a side than the {} repeats: {}. Their medians and spreads are of those runs, and one run has no spread.\n",
        results.repeats,
        named.join(", ")
    )
}

/// What fails the run: a line for each row, with the id (its cell, pool size and metric),
/// the base's middle, the head's, the change and the gate; any growth bound over its limit;
/// and a missed speed bar.
fn failures(
    rows: &[Row],
    failing: &FailingMetrics,
    bar_missed: bool,
    growth: &[GrowthRow],
) -> String {
    let lines: Vec<String> = rows
        .iter()
        .filter(|row| failing.fails_the_run(row))
        .map(|row| {
            let gate = threshold_text(row.gate.as_ref().map_or(0.0, |gate| gate.threshold));
            let (_, words) = standing(&row.verdict);
            format!("- `{}`: {}, {gate}{words}", row.bench_id, row_entry(row))
        })
        .collect();
    let grown: Vec<String> = growth
        .iter()
        .filter(|row| row.fails())
        .map(GrowthRow::failure_line)
        .collect();
    let mut page = vec![
        format!(
            "### Grand Central perf: {} over a gate that fails the run",
            lines.len() + grown.len()
        ),
        String::new(),
        failing.sentence(),
    ];
    if !lines.is_empty() {
        page.push(String::new());
        page.extend(lines);
    }
    if !grown.is_empty() {
        page.push(String::new());
        page.push(format!(
            "Growth gate ({} over bound; fails the run regardless of --fail-on):",
            grown.len()
        ));
        page.extend(grown);
    }
    if bar_missed {
        page.push(String::new());
        page.push(
            "A speed bar is missed, which fails the run too: the speed bar's table names it."
                .to_string(),
        );
    }
    page.join("\n") + "\n"
}

/// The pages of a run, and its exit code by their verdicts.
pub struct Pages {
    pub summary: String,
    pub numbers: String,
    pub scaling: String,
    pub gate: String,
    pub bars: String,
    pub failures: String,
    /// The result lines, for `results.txt`.
    pub results: String,
    /// 1 where a row fails the run, a growth bound fails or a bar is missed, else 0.
    pub code: i32,
}

impl Pages {
    /// The pages as a run and `report` print them: the result lines first, so the
    /// print ends on what fails the run.
    pub fn printed(&self) -> String {
        [
            &self.results,
            &self.numbers,
            &self.scaling,
            &self.gate,
            &self.bars,
            &self.summary,
            &self.failures,
        ]
        .map(String::as_str)
        .join("\n")
    }
}

/// The pages of a run's results using already-loaded gates, bars and growth bounds.
pub fn pages_with(
    results: &Results,
    order: &[&str],
    differing: &[String],
    gates: &Gates,
    bars: &Bars,
    growth: &Growth,
    failing: &FailingMetrics,
) -> Result<Pages> {
    let paired = paired_for_gate(results);
    let rows = gate::compare(&paired, gates)?;
    failing.each_judged_in(&rows)?;
    let gate_code = i32::from(rows.iter().any(|row| failing.fails_the_run(row)));
    let gate = gate::markdown(&paired, &rows);
    let (bars, bars_code) = bars::report(results, bars);
    let turned = if differing.is_empty() {
        String::new()
    } else {
        format!(
            "\nRan by a different line or program on the two sides: {}. The change of such a cell is its run's as well as the code's.\n",
            differing.join(", ")
        )
    };
    let setup = if results.note.is_empty() {
        String::new()
    } else {
        format!("\nSetup: {}.\n", results.note)
    };
    let scaling = Scaling::of(results);
    let growth_rows = scaling.judge(growth);
    let growth_code = i32::from(growth_rows.iter().any(GrowthRow::fails));
    let scaling_page = if growth.is_enabled() {
        format!("{}\n{}", scaling.page(), growth_markdown(&growth_rows))
    } else {
        scaling.page()
    };
    Ok(Pages {
        summary: summary(order, &rows) + &setup + &turned,
        numbers: numbers_of(&paired, order) + &turned,
        scaling: scaling_page,
        gate: format!(
            "{gate}{}{turned}\n{}\n",
            fewer_runs(&paired, &rows),
            failing.sentence()
        ),
        bars,
        failures: failures(&rows, failing, bars_code == 1, &growth_rows),
        results: result_lines(results, &scaling),
        code: gate_code.max(bars_code).max(growth_code),
    })
}

/// The pages of a run's results: `gates`, `bars` and `growth` name files in the place of the
/// harness's own. `differing` names the cells that ran by a different line or program
/// on the two sides: the Numbers and the gate's page end with them.
pub fn pages(
    results: &Results,
    order: &[&str],
    differing: &[String],
    gates: Option<&Path>,
    bars: Option<&Path>,
    growth: Option<&Path>,
    failing: &FailingMetrics,
) -> Result<Pages> {
    let gates = gates_of(gates)?;
    let bars = match bars {
        Some(path) => Bars::load(path)?,
        None => Bars::builtin()?,
    };
    let growth = match growth {
        Some(path) => Growth::load(path)?,
        None => Growth::builtin()?,
    };
    pages_with(results, order, differing, &gates, &bars, &growth, failing)
}

#[cfg(test)]
#[path = "../tests/unit/report/tests.rs"]
pub(crate) mod tests;
