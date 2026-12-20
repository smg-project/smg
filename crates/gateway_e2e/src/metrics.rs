//! The gateway's metrics page, read as samples.

use std::{collections::BTreeMap, convert::identity, fmt};

use anyhow::{ensure, Result};
use serde::{de, Deserialize, Deserializer};

use crate::written::{each_key_once, key_written, Written};

/// The `metric.of` word that reads every gateway's metrics page alone.
pub const EACH_GATEWAY: &str = "each";

/// The refusal of a `metric.of` written as `null`.
pub(crate) fn null_of() -> String {
    format!("`metric.of` is null: name a program or `{EACH_GATEWAY}`, or leave the key out")
}

/// An expectation on a sum of matching samples or a difference of sums from one scrape.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    /// In a difference such as `a{kind="x"} - b`, `labels` selects the last term.
    pub name: String,
    /// Labels a sample must carry. A value may hold a placeholder.
    #[serde(default, deserialize_with = "label_texts")]
    pub labels: BTreeMap<String, String>,
    /// The value itself.
    pub is: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// The program whose page is read, or `each` gateway alone.
    #[serde(default, deserialize_with = "key_written")]
    pub of: Written<String>,
    /// The mark the rise is read from.
    #[serde(default, deserialize_with = "key_written")]
    pub since: Written<String>,
    /// The mark the value, or the rise, is read at.
    #[serde(default, deserialize_with = "key_written")]
    pub until: Written<String>,
    /// How much the value rose between the two marks.
    #[serde(default, deserialize_with = "key_written")]
    pub rose: Written<Rise>,
}

/// A label's value: the text the file holds, a number's as it is written.
struct LabelText(String);

impl<'de> Deserialize<'de> for LabelText {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Text;
        impl de::Visitor<'_> for Text {
            type Value = LabelText;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a label's value as text: the map `{ not: x }` is not supported yet")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<LabelText, E> {
                Ok(LabelText(text.to_string()))
            }
        }
        from.deserialize_str(Text)
    }
}

/// Reads a series' labels: each name once, each value as text.
fn label_texts<'de, D: Deserializer<'de>>(from: D) -> Result<BTreeMap<String, String>, D::Error> {
    let labels: BTreeMap<String, LabelText> = each_key_once(from, identity)?;
    Ok(labels
        .into_iter()
        .map(|(name, LabelText(text))| (name, text))
        .collect())
}

/// A rise of a series: one value, or a range of `min` and `max`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "a value, or a map of `min` and `max`"
)]
pub enum Rise {
    Exactly(f64),
    Between { min: Option<f64>, max: Option<f64> },
}

impl Metric {
    /// The first word of the series that the harness does not run.
    pub(crate) fn unsupported(&self) -> Option<&'static str> {
        [
            (self.since.is_some(), "`metric.since`"),
            (self.until.is_some(), "`metric.until`"),
            (self.rose.is_some(), "`metric.rose`"),
        ]
        .into_iter()
        .find_map(|(written, word)| written.then_some(word))
    }

    pub(crate) fn marks(&self) -> [Option<&str>; 2] {
        [
            self.since.as_ref().and_then(Option::as_deref),
            self.until.as_ref().and_then(Option::as_deref),
        ]
    }

    fn rose_bounds(&self) -> Option<[Option<f64>; 3]> {
        match self.rose.as_ref().and_then(Option::as_ref)? {
            Rise::Exactly(v) => Some([Some(*v), None, None]),
            Rise::Between { min, max } => Some([None, *min, *max]),
        }
    }

    /// The series held against the cell's names.
    pub(crate) fn check(
        &self,
        filled: &impl Fn(&str, bool) -> Result<()>,
        known_page: &impl Fn(&str) -> Result<()>,
    ) -> Result<()> {
        ensure!(self.of != Some(None), "{}", null_of());
        if let Some(of) = self.of.as_ref().and_then(Option::as_deref) {
            known_page(of)?;
        }
        for (null, k, what) in [
            (self.since == Some(None), "since", "name a mark"),
            (self.until == Some(None), "until", "name a mark"),
            (self.rose == Some(None), "rose", "name a value or range"),
        ] {
            ensure!(!null, "`metric.{k}` is null: {what}, or leave the key out");
        }
        let name = &self.name;
        let rose = self.rose_bounds();
        let val = [self.is, self.min, self.max];
        let has_since = self.marks()[0].is_some();
        let empty_r = rose.is_some_and(|b| b.iter().all(Option::is_none));
        let no_b = val.iter().all(Option::is_none) && rose.is_none();
        let has_nan = val
            .into_iter()
            .chain(rose.unwrap_or_default())
            .flatten()
            .any(f64::is_nan);
        // No value compares with NaN, so no sample could break it.
        for (bad, msg) in [
            (empty_r, "has `rose` with neither `min` nor `max`"),
            (no_b, "has none of `is`, `min`, `max` and `rose`"),
            (has_since && rose.is_none(), "names `since` without `rose`"),
            (rose.is_some() && !has_since, "names `rose` without `since`"),
            (has_nan, "expects a value that is no number"),
        ] {
            ensure!(!bad, "the metric `{name}` {msg}");
        }
        for (_, filters) in terms(name, self.labels.clone(), None)? {
            for value in filters.values() {
                filled(value, false)?;
            }
        }
        Ok(())
    }
}

/// The counters that a request's decision moves, and nothing later does:
/// behind a held send `expect` reads these alone. A gauge moves with time.
pub const COUNTED_AT_DECISION: [&str; 2] = [
    "smg_policy_admission_requests_total",
    "smg_policy_admission_rate_limit_requests_total",
];

/// How far a metric's value may stand from the value a cell names and
/// still be that value.
const SAME: f64 = 1e-9;

/// One sample of a metrics page: a series' name, its labels and its value.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub name: String,
    pub labels: BTreeMap<String, String>,
    pub value: f64,
}

/// Every sample of a metrics page in the Prometheus text format. A line that
/// is no sample (a comment, a blank line, a line this reader cannot split)
/// is passed over.
pub fn parse(page: &str) -> Vec<Sample> {
    page.lines().filter_map(sample).collect()
}

type Labels = BTreeMap<String, String>;

// A quoted label value may itself contain `} - `.
fn terms<'a>(
    mut name: &'a str,
    last_labels: Labels,
    fill_inline: Option<&dyn Fn(&str) -> String>,
) -> Result<Vec<(&'a str, Labels)>> {
    let mut terms = Vec::new();
    while let Some((series, selector)) = name.split_once('{') {
        let Some((mut filters, rest)) = labels(selector) else {
            anyhow::bail!("the metric `{series}` has invalid or duplicate labels");
        };
        let Some(next) = rest.strip_prefix(" - ") else {
            anyhow::bail!("expected ` - ` after the labels of `{series}`");
        };
        if let Some(fill) = fill_inline {
            for value in filters.values_mut() {
                *value = fill(value);
            }
        }
        terms.push((series, filters));
        name = next;
    }
    terms.push((name, last_labels));
    Ok(terms)
}

/// The sum of each term's matching samples, subtracted in order. Every term needs a sample.
pub fn sum(samples: &[Sample], name: &str, labels: &BTreeMap<String, String>) -> Option<f64> {
    if !name.contains('{') {
        return matching_sum(samples, name, labels);
    }
    difference(samples, &terms(name, labels.clone(), None).ok()?)
}

fn difference(samples: &[Sample], terms: &[(&str, Labels)]) -> Option<f64> {
    let mut values = terms
        .iter()
        .map(|(name, labels)| matching_sum(samples, name, labels));
    let first = values.next()??;
    values.try_fold(first, |left, right| Some(left - right?))
}

fn matching_sum(samples: &[Sample], name: &str, labels: &Labels) -> Option<f64> {
    let mut matching = samples
        .iter()
        .filter(|sample| {
            sample.name == name
                && labels
                    .iter()
                    .all(|(key, value)| sample.labels.get(key) == Some(value))
        })
        .map(|sample| sample.value)
        .peekable();
    matching.peek()?;
    Some(matching.sum())
}

/// The finding for this metric, or `None` where the expectation holds.
pub fn series(want: &Metric, page: &[Sample], fill: &dyn Fn(&str) -> String) -> Option<String> {
    if let Some(m) = want.marks()[1] {
        return Some(format!("no metrics page was read at mark `{m}`"));
    }
    series_between(want, None, page, fill)
}

/// The finding for this metric against `page`, and `baseline` at `since` when checking `rose`.
pub fn series_between(
    want: &Metric,
    baseline: Option<&[Sample]>,
    page: &[Sample],
    fill: &dyn Fn(&str) -> String,
) -> Option<String> {
    if let Err(error) = want.check(&|_, _| Ok(()), &|_| Ok(())) {
        return Some(error.to_string());
    }
    let labels: BTreeMap<String, String> = want
        .labels
        .iter()
        .map(|(name, value)| (name.clone(), fill(value)))
        .collect();
    let terms = match terms(&want.name, labels, Some(fill)) {
        Ok(terms) => terms,
        Err(error) => return Some(error.to_string()),
    };
    let mut names = Vec::new();
    for (name, labels) in &terms {
        let labels: Vec<String> = labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        names.push(format!("{name}{{{}}}", labels.join(",")));
    }
    let series = names.join(" - ");
    let [since, until] = want.marks();
    let at = until.map_or(String::new(), |m| format!(" at `{m}`"));
    let mut parts = Vec::new();
    let val = [want.is, want.min, want.max];
    if val.iter().any(Option::is_some) {
        parts.extend(match difference(page, &terms) {
            None => Some(format!("the metrics page{at} has no sample of {series}")),
            Some(v) if v.is_nan() => Some(format!("{series}{at} reads NaN, which is no value")),
            Some(v) => out_of_bounds(v, val)
                .map(|e| format!("{series}{at} reads {v}, where the cell expects {e}")),
        });
    }
    if let (Some(s), Some(rb)) = (since, want.rose_bounds()) {
        parts.extend(match baseline.map(|b| rise_delta(b, page, &terms)) {
            None => Some(format!("no metrics page was read at mark `{s}`")),
            Some(Err(None)) => Some(format!("the metrics page{at} has no sample of {series}")),
            Some(Err(Some(at_s))) => {
                let w = if at_s { format!(" at `{s}`") } else { at };
                Some(format!("{series}{w} reads NaN, which is no value"))
            }
            Some(Ok(d)) => out_of_bounds(d, rb).map(|e| {
                let span = until.map_or_else(
                    || format!("since `{s}`"),
                    |u| format!("from `{s}` to `{u}`"),
                );
                format!("{series} rose by {d} {span}, where the cell expects {e}")
            }),
        });
    }
    (!parts.is_empty()).then(|| parts.join("; "))
}

fn out_of_bounds(value: f64, [is, min, max]: [Option<f64>; 3]) -> Option<String> {
    let mut expected = Vec::new();
    if let Some(is) = is.filter(|is| (value - is).abs() > SAME) {
        expected.push(format!("{is}"));
    }
    if let Some(min) = min.filter(|min| value < *min) {
        expected.push(format!("at least {min}"));
    }
    if let Some(max) = max.filter(|max| value > *max) {
        expected.push(format!("at most {max}"));
    }
    (!expected.is_empty()).then(|| expected.join(" and "))
}

fn rise_delta(a: &[Sample], b: &[Sample], t: &[(&str, Labels)]) -> Result<f64, Option<bool>> {
    let mut d = None;
    for (n, l) in t {
        let s = match (matching_sum(a, n, l), matching_sum(b, n, l)) {
            (Some(x), _) if x.is_nan() => return Err(Some(true)),
            (_, Some(y)) if y.is_nan() => return Err(Some(false)),
            (Some(x), Some(y)) => y - x,
            (None, Some(y)) => y,
            (None, None) => 0.0,
            (Some(_), None) => return Err(None),
        };
        d = Some(d.map_or(s, |p: f64| p - s));
    }
    let d = d.unwrap_or(0.0);
    (!d.is_nan()).then_some(d + 0.0).ok_or(Some(false))
}

/// One line as a sample: `name{label="value",...} value`, or `name value`.
fn sample(line: &str) -> Option<Sample> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let (name, rest) = line.split_at(line.find(['{', ' ', '\t'])?);
    let (labels, rest) = match rest.strip_prefix('{') {
        Some(inner) => labels(inner)?,
        None => (BTreeMap::new(), rest),
    };
    let value = rest.split_whitespace().next()?.parse().ok()?;
    Some(Sample {
        name: name.to_string(),
        labels,
        value,
    })
}

/// The labels of a sample, from behind the opening brace, and the text
/// behind the closing one.
fn labels(text: &str) -> Option<(Labels, &str)> {
    let mut labels = BTreeMap::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches([',', ' ']);
        if let Some(behind) = rest.strip_prefix('}') {
            return Some((labels, behind));
        }
        let (key, quoted) = rest.split_once("=\"")?;
        let (value, behind) = label_value(quoted)?;
        if labels.insert(key.trim().to_string(), value).is_some() {
            return None;
        }
        rest = behind;
    }
}

/// A label's value, from behind its opening quote, with its escapes read,
/// and the text behind its closing quote.
fn label_value(text: &str) -> Option<(String, &str)> {
    let mut value = String::new();
    let mut chars = text.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '"' => return Some((value, text.get(at + 1..)?)),
            '\\' => match chars.next()?.1 {
                'n' => value.push('\n'),
                escaped => value.push(escaped),
            },
            plain => value.push(plain),
        }
    }
    None
}

#[cfg(test)]
#[path = "../tests/unit/metrics/tests.rs"]
mod tests;
