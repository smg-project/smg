//! The entries of a cell's expected answers, as the file writes them.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};

use super::{first_written, kind, only_one, AxisValues, Bound, Statuses};
use crate::{
    metrics::Metric,
    written::{each_key_once, key_written, Written},
};

/// One entry of the expected answers, and the cases that read it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "EntryFile")]
pub struct Entry {
    pub expectation: Expectation,
    /// The cases that read the entry. Unwritten, every case.
    pub under: Written<AxisValues>,
    /// Why the entry is read in those cases alone.
    pub why: Written<String>,
}

impl Entry {
    /// The entry's key in the file.
    pub(crate) fn word(&self) -> &'static str {
        match &self.expectation {
            Expectation::Answers(_) => "answers",
            Expectation::Received(_) => "received",
            Expectation::Peak(_) => "peak",
            Expectation::Metric(_) => "metric",
        }
    }

    /// The first word the entry writes, in its kind or beside it, that the
    /// harness does not run. The kind `peak` is refused by its readers.
    pub(crate) fn unsupported(&self) -> Option<&'static str> {
        let beside = first_written([
            (self.under.is_some(), "`under`"),
            (self.why.is_some(), "`why`"),
        ]);
        beside.or_else(|| match &self.expectation {
            Expectation::Answers(answers) => answers.unsupported(),
            Expectation::Received(counts) => counts.unsupported(),
            Expectation::Metric(metric) => metric.unsupported(),
            Expectation::Peak(_) => None,
        })
    }
}

/// What one entry expects.
#[derive(Debug, Clone, PartialEq)]
pub enum Expectation {
    Answers(Answers),
    Received(WorkerCounts),
    /// The most requests each worker held at once, from its own receipts.
    Peak(WorkerCounts),
    Metric(Metric),
}

/// An entry as the file writes it: a map of exactly one of the kinds, and
/// the cases that read it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryFile {
    #[serde(default, deserialize_with = "key_written")]
    answers: Written<Answers>,
    #[serde(default, deserialize_with = "key_written")]
    received: Written<WorkerCounts>,
    #[serde(default, deserialize_with = "key_written")]
    peak: Written<WorkerCounts>,
    #[serde(default, deserialize_with = "key_written")]
    metric: Written<Metric>,
    #[serde(default, deserialize_with = "key_written")]
    under: Written<AxisValues>,
    #[serde(default, deserialize_with = "key_written")]
    why: Written<String>,
}

impl TryFrom<EntryFile> for Entry {
    type Error = String;

    fn try_from(file: EntryFile) -> Result<Self, String> {
        let EntryFile {
            answers,
            received,
            peak,
            metric,
            under,
            why,
        } = file;
        let expectation = only_one(
            [
                kind(answers, Expectation::Answers),
                kind(received, Expectation::Received),
                kind(metric, Expectation::Metric),
            ],
            [("peak", kind(peak, Expectation::Peak))],
            "an expectation is one of `answers`, `received`, `peak` and `metric`",
        )?;
        Ok(Self {
            expectation,
            under,
            why,
        })
    }
}

/// Counts by worker, read between two marks of the script.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WorkerCounts {
    /// The mark the counts are read from. Unwritten, the script's start.
    #[serde(default, deserialize_with = "key_written")]
    pub since: Written<String>,
    /// The mark the counts are read to. Unwritten, the script's end.
    #[serde(default, deserialize_with = "key_written")]
    pub until: Written<String>,
    // Keep `each` and `fleet` out of the worker bounds so even a null is refused by name.
    #[serde(default, deserialize_with = "key_written")]
    pub each: Written<Bound>,
    #[serde(default, deserialize_with = "key_written")]
    pub fleet: Written<Bound>,
    /// The remaining keys name workers, whose bounds cannot be null.
    #[serde(flatten)]
    pub counts: BTreeMap<String, Bound>,
}

impl WorkerCounts {
    /// The first word of the counts that the harness does not run.
    fn unsupported(&self) -> Option<&'static str> {
        first_written([
            (self.since.is_some(), "`received.since`"),
            (self.until.is_some(), "`received.until`"),
            (self.each.is_some(), "`received.each`"),
            (self.fleet.is_some(), "`received.fleet`"),
        ])
    }
}

/// The words a map of counts by worker holds beside the workers' names.
pub(super) const COUNT_WORDS: [&str; 4] = ["since", "until", "each", "fleet"];

/// What the answers to one send must be.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answers {
    /// The send whose answers these are, by its `as` name.
    pub of: String,
    /// The status: one number for every answer, or a map of a status to how
    /// many answers carry it. Every entry states it, so that no other rule
    /// passes answers whose status the cell did not name.
    pub status: Statuses,
    /// The code in the body of every answer.
    pub code: Option<String>,
    /// Headers of every answer, by name.
    #[serde(default, deserialize_with = "header_rules")]
    pub headers: BTreeMap<String, HeaderRule>,
    /// How many of the answers each worker served, by the worker's name.
    #[serde(default)]
    pub worker: BTreeMap<String, Bound>,
    /// Whether one worker served every answer.
    #[serde(default)]
    pub one_worker: bool,
    /// `true`: the workers served the answers in turn, in the order the
    /// requests were sent, each worker once a round, and that round again.
    /// `false`: every answer names a worker, and the answers break that order.
    #[serde(default, deserialize_with = "key_written")]
    pub in_turn: Written<bool>,
    /// How long each answer took, in milliseconds.
    pub took_ms: Option<Bound>,
    /// How many worker receipts each request left, by its request ID.
    pub attempts: Option<Bound>,
    /// The one status whose answers the entry reads: every other rule of
    /// the entry holds of those answers alone.
    pub only: Option<u16>,
    /// What the client read of each streamed answer.
    #[serde(default, deserialize_with = "key_written")]
    pub stream: Written<StreamRead>,
    /// Every answer ended before the first answer of that send ended.
    #[serde(default, deserialize_with = "key_written")]
    pub ended_before: Written<EndOrder>,
    /// Every answer ended after the last answer of that send ended.
    #[serde(default, deserialize_with = "key_written")]
    pub ended_after: Written<EndOrder>,
    /// How many requests of an open send stand open at the script's end.
    #[serde(default, deserialize_with = "key_written")]
    pub still_open: Written<u64>,
}

fn header_rules<'de, D: Deserializer<'de>>(
    from: D,
) -> Result<BTreeMap<String, HeaderRule>, D::Error> {
    each_key_once(from, |mut name| {
        name.make_ascii_lowercase();
        name
    })
}

impl Answers {
    /// The first word of the entry that the harness does not run.
    fn unsupported(&self) -> Option<&'static str> {
        first_written([
            (self.stream.is_some(), "`answers.stream`"),
            (self.still_open.is_some(), "`answers.still_open`"),
        ])
    }
}

/// What a client read of a streamed answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamRead {
    /// How many events with data.
    pub events: Option<Bound>,
    /// Whether the route's last event came.
    pub done: Option<bool>,
    /// Whether an event stated an error.
    pub error: Option<bool>,
}

/// The send whose answers' ends another send's are ordered against.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "a send's name, or a map of `of` and `status`"
)]
pub enum EndOrder {
    Send(String),
    /// The answers of that send that carry the status.
    OfStatus {
        of: String,
        status: u16,
    },
}

impl EndOrder {
    /// The send this order names.
    pub fn send(&self) -> &str {
        match self {
            Self::Send(of) | Self::OfStatus { of, .. } => of,
        }
    }

    /// The status this order reads alone, if any.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Send(_) => None,
            Self::OfStatus { status, .. } => Some(*status),
        }
    }
}

/// What one header of an answer must be.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "a header's value in quotes, or a map of `present`, `min` and `max`"
)]
pub enum HeaderRule {
    /// The header's value, as text.
    Is(String),
    /// A looser rule.
    Loose(LooseHeader),
}

/// A header that must be present or absent, or whose value is a number
/// inside a range.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LooseHeader {
    /// Whether the answer carries the header at all.
    pub present: Option<bool>,
    /// The least value, read as a number.
    pub min: Option<f64>,
    /// The greatest value, read as a number.
    pub max: Option<f64>,
    /// A mark: `min` is lowered by the whole seconds since it.
    #[serde(default, deserialize_with = "key_written")]
    pub less_seconds_since: Written<String>,
}
