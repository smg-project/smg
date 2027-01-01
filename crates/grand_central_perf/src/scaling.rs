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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGrowthRule {
    cell: String,
    metric: String,
    from: u32,
    to: u32,
    under: f64,
    #[serde(default)]
    kind: Option<GrowthKind>,
    #[serde(default)]
    note: String,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawGrowth {
    flat_under: Option<f64>,
    per_candidate_under: Option<f64>,
    full_pass: Vec<String>,
    bound: Vec<CellBound>,
    allow: Vec<Allow>,
    growth: Vec<RawGrowthRule>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(try_from = "RawGrowth")]
pub struct Growth {
    pub flat_under: Option<f64>,
    pub per_candidate_under: Option<f64>,
    pub full_pass: Vec<String>,
    pub bound: Vec<CellBound>,
    pub allow: Vec<Allow>,
    pub growth: Vec<GrowthRule>,
    builtin: bool,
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

impl TryFrom<RawGrowth> for Growth {
    type Error = anyhow::Error;

    fn try_from(growth: RawGrowth) -> Result<Self> {
        Self::from_raw(growth)
    }
}

impl Growth {
    pub fn parse(text: &str) -> Result<Self> {
        let raw: RawGrowth =
            toml::from_str(text).map_err(|err| anyhow!("not a growth file: {err}"))?;
        Self::from_raw(raw)
    }

    fn from_raw(growth: RawGrowth) -> Result<Self> {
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
        let strict = !seen_full.is_empty() || growth.flat_under.is_some();
        let mut rules = Vec::with_capacity(growth.growth.len());
        let mut seen_growth = BTreeSet::new();
        for entry in growth.growth {
            let (cell, metric) = (entry.cell.as_str(), entry.metric.as_str());
            let (from, to) = (entry.from, entry.to);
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
            if !seen_growth.insert((entry.cell.clone(), entry.metric.clone(), from, to)) {
                bail!("growth {cell}: entry for {metric} ({to}/{from}) stands twice");
            }
            if [from, to] == SIZES && seen_bound.contains(cell) {
                bail!("growth {cell}: cell also stands in `bound` for {to}/{from}");
            }
            let allowed = seen_allow
                .get(cell)
                .is_some_and(|m| m.contains(&None) || m.contains(&Some(metric)));
            if [from, to] == SIZES && allowed {
                bail!("growth {cell}: cell also stands in `allow` for {to}/{from}");
            }
            let in_full = seen_full.contains(cell);
            let kind = match entry.kind {
                Some(GrowthKind::Flat) if in_full => {
                    bail!("growth {cell}: stands in `full_pass`, cannot use `kind = \"flat\"`")
                }
                Some(GrowthKind::PerCandidate) if !in_full && strict => {
                    bail!("growth {cell}: `kind = \"per-candidate\"` requires `full_pass`")
                }
                Some(kind) => kind,
                None if in_full => GrowthKind::PerCandidate,
                None => GrowthKind::Flat,
            };
            rules.push(GrowthRule {
                cell: entry.cell,
                metric: entry.metric,
                from,
                to,
                under: entry.under,
                kind,
                note: entry.note,
            });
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
        Ok(Self {
            flat_under: growth.flat_under,
            per_candidate_under: growth.per_candidate_under,
            full_pass: growth.full_pass,
            bound: growth.bound,
            allow: growth.allow,
            growth: rules,
            builtin: false,
        })
    }

    pub fn builtin() -> Result<Self> {
        let mut growth = Self::parse(BUILTIN_GROWTH).context("the harness's own growth bounds")?;
        growth.builtin = true;
        Ok(growth)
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

    fn check_bounds(&self, path: &Path, mut has: impl FnMut(&str) -> bool) -> Result<()> {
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
        let rules = !self.bound.is_empty() || !self.growth.is_empty();
        self.flat_under.is_some() || self.per_candidate_under.is_some() || rules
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

    pub(crate) fn check_run(
        &self,
        ran: &[&str],
        sizes: &[u32],
        got: Option<&str>,
        counters_note: &str,
    ) -> Result<()> {
        if self.builtin {
            return Ok(());
        }
        for r in &self.growth {
            let (cell, metric) = (&r.cell, &r.metric);
            if !ran.contains(&cell.as_str()) {
                continue;
            }
            if let Some(s) = [r.from, r.to].into_iter().find(|s| !sizes.contains(s)) {
                bail!("growth {cell}: size {s} is not in the run's pool sizes {sizes:?}");
            }
            if got != Some(metric.as_str()) {
                if got.is_some_and(|m| self.has_explicit(cell, m, [r.from, r.to])) {
                    continue;
                }
                let note = match got {
                    Some(m) => format!("counting {m}"),
                    None if counters_note.is_empty() => "no counter available".to_string(),
                    None => counters_note.to_string(),
                };
                bail!("growth {cell}: metric {metric} is not counted by this run ({note})");
            }
        }
        Ok(())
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
    Missing,
    Suspect,
    Allowed,
    Within,
    NotJudged,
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
    pub reason: Option<String>,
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
        matches!(self.verdict, GrowthVerdict::Over | GrowthVerdict::Missing)
    }

    pub fn is_judged(&self) -> bool {
        self.reason.is_none()
    }

    pub fn verdict_text(&self) -> String {
        match self.verdict {
            GrowthVerdict::Within => "within".to_string(),
            GrowthVerdict::Over => "FAIL over".to_string(),
            GrowthVerdict::Missing => "FAIL missing".to_string(),
            GrowthVerdict::Suspect => "suspect (a repeat is within the bound)".to_string(),
            GrowthVerdict::Allowed => {
                format!("allowed ({})", self.allowed.as_deref().unwrap_or(""))
            }
            GrowthVerdict::NotJudged => "not judged".to_string(),
        }
    }

    pub fn failure_line(&self) -> String {
        if self.verdict == GrowthVerdict::Missing {
            let why = self.reason.as_deref().unwrap_or("");
            let (c, m, f, t) = (&self.cell, &self.metric, self.from, self.to);
            return format!("- `{c}` ({t}/{f}, {m}): not judged ({why})");
        }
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

pub(crate) fn failure_label(rows: &[GrowthRow]) -> String {
    let n = |v| rows.iter().filter(|r| r.verdict == v).count();
    match (n(GrowthVerdict::Over), n(GrowthVerdict::Missing)) {
        (over, 0) => format!("{over} over bound"),
        (0, miss) => format!("{miss} missing"),
        (over, miss) => format!("{over} over bound, {miss} missing"),
    }
}

pub fn growth_markdown(rows: &[GrowthRow]) -> String {
    let (judged, unjudged): (Vec<&GrowthRow>, Vec<&GrowthRow>) =
        rows.iter().partition(|r| r.is_judged());
    let count = |verdict: GrowthVerdict| rows.iter().filter(|r| r.verdict == verdict).count();
    let (over, missing, allowed, suspect) = (
        count(GrowthVerdict::Over),
        count(GrowthVerdict::Missing),
        count(GrowthVerdict::Allowed),
        count(GrowthVerdict::Suspect),
    );
    let state = if over + missing == 0 { "PASS" } else { "FAIL" };
    let [small, large] = SIZES;
    let metrics: BTreeSet<&str> = judged.iter().map(|r| r.metric.as_str()).collect();
    let show_metric = metrics.len() > 1;
    let default_layout = judged.iter().all(|r| [r.from, r.to] == SIZES) && !show_metric;
    let mh = if show_metric { " metric |" } else { "" };
    let mr = if show_metric { "---|" } else { "" };
    let lead = if default_layout && unjudged.iter().all(|u| [u.from, u.to] == SIZES) {
        format!("{large} workers against {small}")
    } else {
        "Cross-size growth bounds".to_string()
    };
    let mut lines = vec![
        format!("### Growth gate: {state}"),
        String::new(),
        format!(
            "{lead}: flat cells stay at most their flat bound; full-pass cells stay at most their per-candidate bound (`[[bound]]` replaces the default of its kind; `[[growth]]` adds explicit size-pair bounds and replaces the 512/64 default for its metric when `from = 64` and `to = 512`). A cell fails only where no repeat of the head is within its bound."
        ),
    ];
    if !judged.is_empty() {
        lines.push(String::new());
        let (head, rule) = if default_layout {
            (
                format!("| cell | kind | {small} workers | {large} workers | ratio | spread | bound | verdict |"),
                "|---|---|---|---|---|---|---|---|".to_string(),
            )
        } else {
            (
                format!("| cell |{mh} sizes | kind | instructions at from | instructions at to | ratio | spread | bound | verdict |"),
                format!("|---|{mr}---|---|---|---|---|---|---|---|"),
            )
        };
        lines.extend([head, rule]);
        for row in &judged {
            let spread = row
                .spread
                .map_or_else(|| "-".to_string(), |s| format!("{s:.4}"));
            let c = &row.cell;
            let prefix = if default_layout {
                c.clone()
            } else if show_metric {
                format!("{c} | {} | {}/{}", row.metric, row.to, row.from)
            } else {
                format!("{c} | {}/{}", row.to, row.from)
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
    let cells: BTreeSet<&str> = judged.iter().map(|r| r.cell.as_str()).collect();
    let (n, c) = (judged.len(), cells.len());
    let scope = if c == n {
        format!("{n} cells judged")
    } else {
        format!("{n} checks across {c} cells judged")
    };
    let mut summary = format!("{scope}, {over} over, {allowed} allowed, {suspect} suspect");
    if missing > 0 {
        summary.push_str(&format!(", {missing} missing"));
    }
    lines.extend([String::new(), format!("{summary}.")]);
    if !unjudged.is_empty() {
        lines.extend([String::new(), "Not judged:".to_string()]);
        for r in unjudged {
            let mark = if r.fails() { " (FAIL missing)" } else { "" };
            let why = r.reason.as_deref().unwrap_or("");
            let (cell, m, f, t) = (&r.cell, &r.metric, r.from, r.to);
            lines.push(format!("- `{cell}` ({t}/{f}, {m}): {why}{mark}."));
        }
    }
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
    head_runs: Vec<BTreeMap<String, f64>>,
    base_runs: Option<Vec<BTreeMap<String, f64>>>,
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
            head_runs: results.pr.runs.clone(),
            base_runs: both_sides.then(|| results.base.runs.clone()),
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
                reason: None,
                verdict,
            });
        }
        for rule in &growth.growth {
            rows.extend(self.judge_rule(rule, growth));
        }
        rows.sort_by(|a, b| {
            a.verdict
                .cmp(&b.verdict)
                .then_with(|| b.ratio.total_cmp(&a.ratio))
                .then_with(|| {
                    (&a.cell, b.to, b.from, &a.metric).cmp(&(&b.cell, a.to, a.from, &b.metric))
                })
        });
        rows
    }

    fn why_unjudged(&self, rule: &GrowthRule, growth: &Growth) -> Option<(String, GrowthVerdict)> {
        let (cell, metric, [from, to]) = (&rule.cell, &rule.metric, [rule.from, rule.to]);
        let keys = || self.head_runs.iter().flat_map(BTreeMap::keys);
        if !keys().any(|id| id.starts_with(&format!("{cell}/"))) {
            return None;
        }
        let ran = |s: u32| keys().any(|id| id.starts_with(&format!("{cell}/{s}/")));
        let has = |s: u32, m: &str| keys().any(|id| id == &format!("{cell}/{s}/{m}"));
        let counted = |m: &str| keys().any(|id| id.ends_with(&format!("/{m}")));
        let reason = if let Some(s) = [from, to].into_iter().find(|&s| !ran(s)) {
            format!("not run at {s} workers")
        } else if let Some(s) = [from, to].into_iter().find(|&s| !has(s, metric)) {
            let other = COUNTED.iter().find(|&&m| m != metric && has(s, m));
            other.map_or_else(
                || format!("no {metric} counted at {s} workers"),
                |o| format!("no {metric} counted at {s} workers (counted {o})"),
            )
        } else {
            format!("no repeat counted {metric} above zero at both {from} and {to} workers")
        };
        let covered = !counted(metric)
            && COUNTED
                .iter()
                .any(|&m| m != metric && counted(m) && growth.has_explicit(cell, m, [from, to]));
        let fails = (!growth.builtin && !covered) || (ran(from) && ran(to) && counted(metric));
        use GrowthVerdict::{Missing, NotJudged};
        Some((reason, if fails { Missing } else { NotJudged }))
    }

    fn judge_rule(&self, rule: &GrowthRule, growth: &Growth) -> Option<GrowthRow> {
        let pairs = |runs| pairs_for(runs, &rule.cell, &rule.metric, [rule.from, rule.to]);
        let head = pairs(&self.head_runs);
        let (small, large, ratio, spread, reason, verdict) = if head.is_empty() {
            let (reason, verdict) = self.why_unjudged(rule, growth)?;
            (0.0, 0.0, 0.0, None, Some(reason), verdict)
        } else {
            let calc = |pair: [f64; 2]| ratio_of(pair, rule.from, rule.to, rule.kind);
            let repeats: Vec<f64> = head.iter().copied().map(calc).collect();
            let mut spread = repeats.clone();
            if let Some(base) = &self.base_runs {
                spread.extend(pairs(base).into_iter().map(calc));
            }
            let mid = |i: usize| median(&head.iter().map(|pair| pair[i]).collect::<Vec<_>>());
            let v = judge_ratios(&repeats, rule.under, None);
            (mid(0)?, mid(1)?, median(&repeats)?, width(&spread), None, v)
        };
        Some(GrowthRow {
            cell: rule.cell.clone(),
            metric: rule.metric.clone(),
            from: rule.from,
            to: rule.to,
            kind: rule.kind,
            small,
            large,
            ratio,
            spread,
            under: rule.under,
            allowed: None,
            reason,
            verdict,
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
