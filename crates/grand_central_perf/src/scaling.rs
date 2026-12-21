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

const SIZES: [u32; 2] = [64, 512];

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

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GrowthRule {
    pub cell: String,
    pub metric: String,
    pub from: u32,
    pub to: u32,
    pub under: f64,
    #[serde(default)]
    pub kind: GrowthKind,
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
    #[serde(default)]
    pub growth: Vec<GrowthRule>,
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
        let mut seen_growth = BTreeSet::new();
        for entry in &growth.growth {
            let (cell, metric, from, to) = (
                entry.cell.as_str(),
                entry.metric.as_str(),
                entry.from,
                entry.to,
            );
            if !is_cell_name(cell) {
                bail!("growth: invalid cell name {cell:?}");
            }
            if !COUNTED.contains(&metric) {
                bail!("growth {cell}: unknown instruction metric {metric:?}");
            }
            if from == 0 {
                bail!("growth {cell}: `from` must be over zero");
            }
            if to <= from {
                bail!("growth {cell}: `to` ({to}) must be over `from` ({from})");
            }
            check_bound(&format!("growth {cell}"), Some(entry.under))?;
            if !seen_growth.insert((cell, metric, from, to)) {
                bail!("growth {cell}: entry for {metric} ({to}/{from}) stands twice");
            }
            if [from, to] == SIZES && seen_bound.contains(cell) {
                bail!("growth {cell}: cell also stands in `bound` for {to}/{from}");
            }
            if [from, to] == SIZES && growth.allow_for(cell, metric).is_some() {
                bail!("growth {cell}: cell also stands in `allow` for {to}/{from}");
            }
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
        let Some(path) = path else {
            return Self::builtin();
        };
        let growth = Self::load_checked(path, |c| head.cell(c).is_some())?;
        for entry in &growth.growth {
            if let Some(cell) = head.cell(&entry.cell) {
                cell.runs_at(&[entry.from, entry.to])
                    .map_err(|err| anyhow!("{}: growth {}: {err}", path.display(), entry.cell))?;
            }
        }
        Ok(growth)
    }

    fn check_cells(&self, path: &Path, mut has: impl FnMut(&str) -> bool) -> Result<()> {
        if let Some(entry) = self.bound.iter().find(|e| !has(&e.cell)) {
            bail!("{}: bound: unknown cell {:?}", path.display(), entry.cell);
        }
        if let Some(entry) = self.growth.iter().find(|e| !has(&e.cell)) {
            bail!("{}: growth: unknown cell {:?}", path.display(), entry.cell);
        }
        Ok(())
    }

    pub(crate) fn load_checked(path: &Path, mut has: impl FnMut(&str) -> bool) -> Result<Self> {
        let growth = Self::load(path)?;
        growth.check_cells(path, &mut has)?;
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
        growth.check_cells(path, has)?;
        Ok(growth)
    }

    pub fn is_enabled(&self) -> bool {
        self.flat_under.is_some()
            || self.per_candidate_under.is_some()
            || !self.bound.is_empty()
            || !self.growth.is_empty()
    }

    fn bound_for(&self, cell: &str) -> Option<&CellBound> {
        self.bound.iter().find(|entry| entry.cell == cell)
    }

    fn allow_for(&self, cell: &str, metric: &str) -> Option<&Allow> {
        self.allow
            .iter()
            .find(|entry| entry.cell == cell && entry.metric.as_deref().is_none_or(|m| m == metric))
    }

    fn has_explicit(&self, cell: &str, metric: &str, sizes: [u32; 2]) -> bool {
        self.growth
            .iter()
            .any(|rule| rule.cell == cell && rule.metric == metric && [rule.from, rule.to] == sizes)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum GrowthKind {
    #[default]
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
    pub metric: String,
    pub from: u32,
    pub to: u32,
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
            "- `{}` ({}, {}/{}): {} workers {}, {} workers {}, ratio {:.4} over bound {} ({})",
            self.cell,
            self.kind.label(),
            self.to,
            self.from,
            self.from,
            thousands(self.small, 1, false),
            self.to,
            thousands(self.large, 1, false),
            self.ratio,
            bound_text(self.under),
            self.metric,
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
    let metrics: BTreeSet<&str> = rows.iter().map(|r| r.metric.as_str()).collect();
    let default_layout = rows.iter().all(|r| [r.from, r.to] == SIZES) && metrics.len() <= 1;
    let lead = if default_layout {
        format!("{large} workers against {small}")
    } else {
        "Cross-size growth bounds".to_string()
    };
    let mut lines = vec![
        format!("### Growth gate: {state}"),
        String::new(),
        format!(
            "{lead}: flat cells stay at most their flat bound; full-pass cells stay at most their per-candidate bound (`[[bound]]` replaces the default of its kind; `[[growth]]` adds explicit size-pair bounds). A cell fails only where no repeat of the head is within its bound."
        ),
    ];
    if !rows.is_empty() {
        lines.push(String::new());
        let (head, rule) = if default_layout {
            (
                format!("| cell | kind | {small} workers | {large} workers | ratio | spread | bound | verdict |"),
                "|---|---|---|---|---|---|---|---|",
            )
        } else {
            (
                "| cell | metric | sizes | kind | from | to | ratio | spread | bound | verdict |"
                    .to_string(),
                "|---|---|---|---|---|---|---|---|---|---|",
            )
        };
        lines.extend([head, rule.to_string()]);
        for row in rows {
            let spread = row
                .spread
                .map_or_else(|| "-".to_string(), |s| format!("{s:.4}"));
            let prefix = if default_layout {
                row.cell.clone()
            } else {
                format!("{} | {} | {}/{}", row.cell, row.metric, row.to, row.from)
            };
            lines.push(format!(
                "| {prefix} | {} | {} | {} | {:.4} | {spread} | <= {} | {} |",
                row.kind.label(),
                thousands(row.small, 1, false),
                thousands(row.large, 1, false),
                row.ratio,
                bound_text(row.under),
                row.verdict_text(),
            ));
        }
    }
    let cells: BTreeSet<&str> = rows.iter().map(|r| r.cell.as_str()).collect();
    let scope = if cells.len() == rows.len() {
        format!("{} cells judged", rows.len())
    } else {
        format!("{} checks across {} cells judged", rows.len(), cells.len())
    };
    lines.push(String::new());
    lines.push(format!(
        "{scope}, {over} over, {allowed} allowed, {suspect} suspect."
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
    head_counted: Vec<BTreeMap<String, f64>>,
    base_counted: Vec<BTreeMap<String, f64>>,
}

fn counted_runs(side: &SideResults) -> Vec<BTreeMap<String, f64>> {
    side.runs
        .iter()
        .map(|run| {
            run.iter()
                .filter(|(id, _)| {
                    id.rsplit_once('/')
                        .is_some_and(|(_, metric)| COUNTED.contains(&metric))
                })
                .map(|(id, value)| (id.clone(), *value))
                .collect()
        })
        .collect()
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
            head_counted: counted_runs(&results.pr),
            base_counted: if both_sides {
                counted_runs(&results.base)
            } else {
                Vec::new()
            },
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
            if growth.has_explicit(&ratio.cell, ratio.metric, SIZES) {
                continue;
            }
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
                metric: ratio.metric.to_string(),
                from: SIZES[0],
                to: SIZES[1],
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
        for rule in &growth.growth {
            if let Some(row) = self.judge_rule(rule) {
                rows.push(row);
            }
        }
        rows.sort_by(|a, b| {
            a.verdict
                .cmp(&b.verdict)
                .then_with(|| b.ratio.total_cmp(&a.ratio))
                .then_with(|| a.cell.cmp(&b.cell))
                .then_with(|| b.to.cmp(&a.to))
                .then_with(|| b.from.cmp(&a.from))
                .then_with(|| a.metric.cmp(&b.metric))
        });
        rows
    }

    fn judge_rule(&self, rule: &GrowthRule) -> Option<GrowthRow> {
        let head = pairs_for(
            &self.head_counted,
            &rule.cell,
            &rule.metric,
            [rule.from, rule.to],
        );
        if head.is_empty() {
            return None;
        }
        let calc = |pair: [f64; 2]| ratio_of(pair, rule.from, rule.to, rule.kind);
        let repeats: Vec<f64> = head.iter().copied().map(calc).collect();
        let mut spread = repeats.clone();
        if self.both_sides {
            let base = pairs_for(
                &self.base_counted,
                &rule.cell,
                &rule.metric,
                [rule.from, rule.to],
            );
            spread.extend(base.into_iter().map(calc));
        }
        let middle =
            |index: usize| median(&head.iter().map(|pair| pair[index]).collect::<Vec<_>>());
        Some(GrowthRow {
            cell: rule.cell.clone(),
            metric: rule.metric.clone(),
            from: rule.from,
            to: rule.to,
            kind: rule.kind,
            small: middle(0)?,
            large: middle(1)?,
            ratio: median(&repeats)?,
            spread: width(&spread),
            under: rule.under,
            allowed: None,
            verdict: judge_ratios(&repeats, rule.under, None),
        })
    }
}

fn pairs_for(
    runs: &[BTreeMap<String, f64>],
    cell: &str,
    metric: &str,
    [small, large]: [u32; 2],
) -> Vec<[f64; 2]> {
    let figure = |run: &BTreeMap<String, f64>, size: u32| {
        run.get(&format!("{cell}/{size}/{metric}")).copied()
    };
    runs.iter()
        .filter_map(|run| Some([figure(run, small)?, figure(run, large)?]))
        .filter(|pair| {
            pair.iter()
                .all(|figure| figure.is_finite() && *figure > 0.0)
        })
        .collect()
}

fn ratio_of([small, large]: [f64; 2], from: u32, to: u32, kind: GrowthKind) -> f64 {
    match kind {
        GrowthKind::Flat => large / small,
        GrowthKind::PerCandidate => (large / f64::from(to)) / (small / f64::from(from)),
    }
}

fn per_candidate(pair: [f64; 2]) -> f64 {
    ratio_of(pair, SIZES[0], SIZES[1], GrowthKind::PerCandidate)
}

fn ratio(results: &Results, cell: &str, both_sides: bool) -> Option<Ratio> {
    let (metric, head) = COUNTED
        .iter()
        .map(|metric| (*metric, pairs_for(&results.pr.runs, cell, metric, SIZES)))
        .find(|(_, pairs)| !pairs.is_empty())?;
    let repeats: Vec<f64> = head.iter().copied().map(per_candidate).collect();
    let mut spread = repeats.clone();
    if both_sides {
        let base = pairs_for(&results.base.runs, cell, metric, SIZES);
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
