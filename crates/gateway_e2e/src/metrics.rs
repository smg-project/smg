//! The gateway's metrics page, read as samples.

use std::{collections::BTreeMap, convert::identity, fmt};

use anyhow::{ensure, Result};
use serde::{de, Deserialize, Deserializer};

use crate::written::{each_key_once, key_written, Written};

/// A series of the gateway's metrics page and the value it must read: the
/// sum of the samples that carry every label named.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    /// The series' name.
    pub name: String,
    /// Labels a sample must carry. A value may hold a placeholder.
    #[serde(default, deserialize_with = "label_texts")]
    pub labels: BTreeMap<String, String>,
    /// The value itself.
    pub is: Option<f64>,
    /// The least value.
    pub min: Option<f64>,
    /// The greatest value.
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
            (self.of.is_some(), "`metric.of`"),
            (self.since.is_some(), "`metric.since`"),
            (self.until.is_some(), "`metric.until`"),
            (self.rose.is_some(), "`metric.rose`"),
        ]
        .into_iter()
        .find_map(|(written, word)| written.then_some(word))
    }

    /// The series held against the cell's names.
    pub(crate) fn check(&self, filled: &impl Fn(&str, bool) -> Result<()>) -> Result<()> {
        let name = &self.name;
        ensure!(
            self.is.is_some() || self.min.is_some() || self.max.is_some(),
            "the metric `{name}` has none of `is`, `min` and `max`"
        );
        // No value compares with NaN, so no sample could break it.
        let values = [self.is, self.min, self.max];
        ensure!(
            values.iter().flatten().all(|value| !value.is_nan()),
            "the metric `{name}` expects a value that is no number"
        );
        for value in self.labels.values() {
            filled(value, false)?;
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

/// The sum of the samples of `name` that carry every label of `labels`, or
/// `None` where no sample does.
pub fn sum(samples: &[Sample], name: &str, labels: &BTreeMap<String, String>) -> Option<f64> {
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

/// One series of the metrics page against the cell's value: what breaks it,
/// or `None` where it holds.
pub fn series(want: &Metric, page: &[Sample], fill: &dyn Fn(&str) -> String) -> Option<String> {
    if let Some(word) = want.unsupported() {
        return Some(format!("{word} is not supported yet"));
    }
    let labels: BTreeMap<String, String> = want
        .labels
        .iter()
        .map(|(name, value)| (name.clone(), fill(value)))
        .collect();
    let series = {
        let labels: Vec<String> = labels
            .iter()
            .map(|(name, value)| format!("{name}=\"{value}\""))
            .collect();
        format!("{}{{{}}}", want.name, labels.join(","))
    };
    let Some(value) = sum(page, &want.name, &labels) else {
        return Some(format!("the metrics page has no sample of {series}"));
    };
    if value.is_nan() {
        // No comparison below would name it: NaN is on neither side of a
        // number.
        return Some(format!("{series} reads NaN, which is no value"));
    }
    let mut expected = Vec::new();
    if let Some(is) = want.is.filter(|is| (value - is).abs() > SAME) {
        expected.push(format!("{is}"));
    }
    if let Some(min) = want.min.filter(|min| value < *min) {
        expected.push(format!("at least {min}"));
    }
    if let Some(max) = want.max.filter(|max| value > *max) {
        expected.push(format!("at most {max}"));
    }
    if expected.is_empty() {
        return None;
    }
    Some(format!(
        "{series} reads {value}, where the cell expects {}",
        expected.join(" and ")
    ))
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
fn labels(text: &str) -> Option<(BTreeMap<String, String>, &str)> {
    let mut labels = BTreeMap::new();
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches([',', ' ']);
        if let Some(behind) = rest.strip_prefix('}') {
            return Some((labels, behind));
        }
        let (key, quoted) = rest.split_once("=\"")?;
        let (value, behind) = label_value(quoted)?;
        labels.insert(key.trim().to_string(), value);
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
