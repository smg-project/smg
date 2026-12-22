use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use anyhow::{anyhow, bail, Context, Result};
use gateway_perf::{
    cells::{Results, SideResults},
    median,
    report::thousands,
};
use serde::Deserialize;

pub(crate) const SIZES: [u32; 2] = [64, 512];

const COUNTED: [&str; 2] = [
    "valgrind_instructions_per_decision",
    "user_instructions_per_decision",
];

const NAME: &str = "instructions_a_candidate_512_over_64";

pub const BUILTIN_GROWTH: &str = include_str!("../growth.toml");

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CellBound {
    pub cell: String,
    pub under: f64,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Allow {
    pub cell: String,
    pub issue: String,
    pub metric: Option<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Growth {
    pub flat_under: Option<f64>,
    pub per_candidate_under: Option<f64>,
    #[serde(default)]
    pub full_pass: Vec<String>,
    #[serde(default)]
    pub bound: Vec<CellBound>,
    #[serde(default)]
    pub allow: Vec<Allow>,
}

fn is_cell_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn is_issue_tag(tag: &str) -> bool {
    tag.strip_prefix('#').is_some_and(|digits| {
        !digits.is_empty() && !digits.starts_with('0') && digits.bytes().all(|b| b.is_ascii_digit())
    })
}

fn check_bound(name: &str, bound: Option<f64>) -> Result<()> {
    if let Some(value) = bound.filter(|v| !(v.is_finite() && *v > 0.0)) {
        bail!("{name}: expected a number over zero, got {value}");
    }
    Ok(())
}

impl Growth {
    pub fn parse(text: &str) -> Result<Self> {
        let growth: Self =
            toml::from_str(text).map_err(|err| anyhow!("not a growth file: {err}"))?;
        check_bound("flat_under", growth.flat_under)?;
        check_bound("per_candidate_under", growth.per_candidate_under)?;
        let mut seen_full = BTreeSet::new();
        for cell in &growth.full_pass {
            if !is_cell_name(cell) {
                bail!("full_pass: invalid cell name {cell:?}");
            }
            if !seen_full.insert(cell.as_str()) {
                bail!("full_pass: cell {cell:?} stands twice");
            }
        }
        let mut seen_bound = BTreeSet::new();
        for entry in &growth.bound {
            if !is_cell_name(&entry.cell) {
                bail!("bound: invalid cell name {:?}", entry.cell);
            }
            check_bound(&format!("bound {}", entry.cell), Some(entry.under))?;
            if !seen_bound.insert(entry.cell.as_str()) {
                bail!("bound: cell {:?} stands twice", entry.cell);
            }
        }
        let mut seen_allow: BTreeMap<&str, Vec<Option<&str>>> = BTreeMap::new();
        for entry in &growth.allow {
            if !is_cell_name(&entry.cell) {
                bail!("allow: invalid cell name {:?}", entry.cell);
            }
            if seen_bound.contains(entry.cell.as_str()) {
                bail!("allow {}: cell also stands in `bound`", entry.cell);
            }
            if !is_issue_tag(&entry.issue) {
                bail!(
                    "allow {}: `issue` must be `#<digits>`, got {:?}",
                    entry.cell,
                    entry.issue
                );
            }
            if let Some(metric) = entry.metric.as_deref().filter(|m| !COUNTED.contains(m)) {
                bail!(
                    "allow {}: unknown instruction metric {metric:?}",
                    entry.cell
                );
            }
            let metrics = seen_allow.entry(entry.cell.as_str()).or_default();
            let metric = entry.metric.as_deref();
            if metrics.contains(&metric)
                || metrics.contains(&None)
                || (metric.is_none() && !metrics.is_empty())
            {
                bail!("allow {}: overlapping allowance entry", entry.cell);
            }
            metrics.push(metric);
        }
        if growth.per_candidate_under.is_some() && growth.full_pass.is_empty() {
            bail!("per_candidate_under needs at least one cell in `full_pass`");
        }
        if !growth.full_pass.is_empty() && growth.per_candidate_under.is_none() {
            bail!("full_pass needs `per_candidate_under`");
        }
        if !growth.allow.is_empty() && growth.flat_under.or(growth.per_candidate_under).is_none() {
            bail!("allow needs `flat_under` or `per_candidate_under`");
        }
        Ok(growth)
    }

    pub fn builtin() -> Result<Self> {
        Self::parse(BUILTIN_GROWTH).context("the harness's own growth bounds")
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).map_err(|err| anyhow!("{}: {err:#}", path.display()))
    }

    pub fn load_for_run(path: Option<&Path>, head: &crate::table::Table) -> Result<Self> {
        path.map_or_else(Self::builtin, |p| {
            Self::load_checked(p, |c| head.cell(c).is_some())
        })
    }

    fn check_bounds(&self, path: &Path, mut has: impl FnMut(&str) -> bool) -> Result<()> {
        if let Some(entry) = self.bound.iter().find(|e| !has(&e.cell)) {
            bail!("{}: bound: unknown cell {:?}", path.display(), entry.cell);
        }
        Ok(())
    }

    pub(crate) fn load_checked(path: &Path, mut has: impl FnMut(&str) -> bool) -> Result<Self> {
        let growth = Self::load(path)?;
        growth.check_bounds(path, &mut has)?;
        if let Some(cell) = growth.full_pass.iter().find(|c| !has(c)) {
            bail!("{}: full_pass: unknown cell {cell:?}", path.display());
        }
        Ok(growth)
    }

    pub(crate) fn load_for_report(path: &Path, order: &[&str], run: &Results) -> Result<Self> {
        let table = crate::table::Table::current()?;
        let has = |c: &str| {
            let seen = |r: &BTreeMap<String, f64>| r.keys().any(|k| k.split('/').next() == Some(c));
            table.cell(c).is_some() || order.contains(&c) || run.pr.runs.iter().any(seen)
        };
        let growth = Self::load(path)?;
        growth.check_bounds(path, has)?;
        Ok(growth)
    }

    pub fn is_enabled(&self) -> bool {
        self.flat_under.is_some() || self.per_candidate_under.is_some() || !self.bound.is_empty()
    }

    fn bound_for(&self, cell: &str) -> Option<&CellBound> {
        self.bound.iter().find(|entry| entry.cell == cell)
    }

    fn allow_for(&self, cell: &str, metric: &str) -> Option<&Allow> {
        self.allow
            .iter()
            .find(|entry| entry.cell == cell && entry.metric.as_deref().is_none_or(|m| m == metric))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthKind {
    Flat,
    PerCandidate,
}

impl GrowthKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::PerCandidate => "per-candidate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GrowthVerdict {
    Over,
    Suspect,
    Allowed,
    Within,
}

#[derive(Clone, Debug)]
pub struct GrowthRow {
    pub cell: String,
    pub kind: GrowthKind,
    pub small: f64,
    pub large: f64,
    pub ratio: f64,
    pub spread: Option<f64>,
    pub under: f64,
    pub allowed: Option<String>,
    pub verdict: GrowthVerdict,
}

fn bound_text(under: f64) -> String {
    if ((under * 100.0).round() - under * 100.0).abs() < 1e-9 {
        format!("{under:.2}")
    } else {
        format!("{under:.4}")
    }
}

impl GrowthRow {
    pub fn fails(&self) -> bool {
        self.verdict == GrowthVerdict::Over
    }

    pub fn verdict_text(&self) -> String {
        match self.verdict {
            GrowthVerdict::Within => "within".to_string(),
            GrowthVerdict::Over => "FAIL over".to_string(),
            GrowthVerdict::Suspect => "suspect (a repeat is within the bound)".to_string(),
            GrowthVerdict::Allowed => {
                format!("allowed ({})", self.allowed.as_deref().unwrap_or(""))
            }
        }
    }

    pub fn failure_line(&self) -> String {
        format!(
            "- `{}` ({}, {}/{}): {} workers {}, {} workers {}, ratio {:.4} over bound {}",
            self.cell,
            self.kind.label(),
            SIZES[1],
            SIZES[0],
            SIZES[0],
            thousands(self.small, 1, false),
            SIZES[1],
            thousands(self.large, 1, false),
            self.ratio,
            bound_text(self.under),
        )
    }
}

// Tolerates a few ULPs of IEEE-754 roundoff on exact decimal bounds without masking one extra instruction.
const BOUND_EPS: f64 = 8.0 * f64::EPSILON;

fn within_bound(ratio: f64, under: f64) -> bool {
    ratio <= under * (1.0 + BOUND_EPS)
}

fn judge_ratios(ratios: &[f64], under: f64, allowed: Option<&str>) -> GrowthVerdict {
    let Some(middle) = median(ratios) else {
        return GrowthVerdict::Within;
    };
    if within_bound(middle, under) {
        GrowthVerdict::Within
    } else if ratios.iter().any(|ratio| within_bound(*ratio, under)) {
        GrowthVerdict::Suspect
    } else if allowed.is_some() {
        GrowthVerdict::Allowed
    } else {
        GrowthVerdict::Over
    }
}

pub fn growth_markdown(rows: &[GrowthRow]) -> String {
    let count = |verdict: GrowthVerdict| rows.iter().filter(|r| r.verdict == verdict).count();
    let (over, allowed, suspect) = (
        count(GrowthVerdict::Over),
        count(GrowthVerdict::Allowed),
        count(GrowthVerdict::Suspect),
    );
    let state = if over == 0 { "PASS" } else { "FAIL" };
    let [small, large] = SIZES;
    let mut lines = vec![
        format!("### Growth gate: {state}"),
        String::new(),
        format!(
            "{large} workers against {small}: flat cells stay at most their flat bound; full-pass cells stay at most their per-candidate bound (`[[bound]]` replaces the default of its kind). A cell fails only where no repeat of the head is within its bound."
        ),
    ];
    if !rows.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "| cell | kind | {small} workers | {large} workers | ratio | spread | bound | verdict |"
        ));
        lines.push("|---|---|---|---|---|---|---|---|".to_string());
        for row in rows {
            let spread = row
                .spread
                .map_or_else(|| "-".to_string(), |s| format!("{s:.4}"));
            lines.push(format!(
                "| {} | {} | {} | {} | {:.4} | {spread} | <= {} | {} |",
                row.cell,
                row.kind.label(),
                thousands(row.small, 1, false),
                thousands(row.large, 1, false),
                row.ratio,
                bound_text(row.under),
                row.verdict_text(),
            ));
        }
    }
    lines.push(String::new());
    lines.push(format!(
        "{} cells judged, {over} over, {allowed} allowed, {suspect} suspect.",
        rows.len()
    ));
    lines.join("\n") + "\n"
}

pub fn width(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let smallest = values.iter().copied().fold(f64::INFINITY, f64::min);
    Some(largest - smallest)
}

struct Ratio {
    cell: String,
    metric: &'static str,
    small: f64,
    large: f64,
    value: f64,
    spread: Option<f64>,
    repeats: Vec<f64>,
}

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
                    thousands(row.small, 1, false),
                    thousands(row.large, 1, false),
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

    pub fn judge(&self, growth: &Growth) -> Vec<GrowthRow> {
        let factor = f64::from(SIZES[1]) / f64::from(SIZES[0]);
        let mut rows = Vec::new();
        for ratio in &self.ratios {
            let full = growth.full_pass.iter().any(|name| name == &ratio.cell);
            let custom = growth.bound_for(&ratio.cell).map(|entry| entry.under);
            let (kind, under, scale) = if full {
                let Some(under) = custom.or(growth.per_candidate_under) else {
                    continue;
                };
                (GrowthKind::PerCandidate, under, 1.0)
            } else {
                let Some(under) = custom.or(growth.flat_under) else {
                    continue;
                };
                (GrowthKind::Flat, under, factor)
            };
            let scaled: Vec<f64> = ratio.repeats.iter().map(|r| r * scale).collect();
            let allowed = growth
                .allow_for(&ratio.cell, ratio.metric)
                .map(|entry| entry.issue.clone());
            let verdict = judge_ratios(&scaled, under, allowed.as_deref());
            rows.push(GrowthRow {
                cell: ratio.cell.clone(),
                kind,
                small: ratio.small,
                large: ratio.large,
                ratio: ratio.value * scale,
                spread: ratio.spread.map(|s| s * scale),
                under,
                allowed,
                verdict,
            });
        }
        rows.sort_by(|a, b| {
            a.verdict
                .cmp(&b.verdict)
                .then_with(|| b.ratio.total_cmp(&a.ratio))
                .then_with(|| a.cell.cmp(&b.cell))
        });
        rows
    }
}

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
        .map(|metric| (*metric, pairs(&results.pr, cell, metric)))
        .find(|(_, pairs)| !pairs.is_empty())?;
    let repeats: Vec<f64> = head.iter().copied().map(per_candidate).collect();
    let mut spread = repeats.clone();
    if both_sides {
        let base = pairs(&results.base, cell, metric);
        spread.extend(base.into_iter().map(per_candidate));
    }
    let middle = |size: usize| median(&head.iter().map(|pair| pair[size]).collect::<Vec<_>>());
    Some(Ratio {
        cell: cell.to_string(),
        metric,
        small: middle(0)?,
        large: middle(1)?,
        value: median(&repeats)?,
        spread: width(&spread),
        repeats,
    })
}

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
