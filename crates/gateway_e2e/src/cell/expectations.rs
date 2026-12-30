use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};

use super::{first_written, kind, only_one, AxisValues, Bound, Statuses};
use crate::{
    metrics::Metric,
    written::{each_key_once, key_written, Written},
};

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "EntryFile")]
pub struct Entry {
    pub expectation: Expectation,
    pub under: Written<AxisValues>,
    pub why: Written<String>,
}

impl Entry {
    pub(crate) fn word(&self) -> &'static str {
        match &self.expectation {
            Expectation::Answers(_) => "answers",
            Expectation::Received(_) => "received",
            Expectation::Calls(_) => "calls",
            Expectation::Peak(_) => "peak",
            Expectation::Metric(_) => "metric",
        }
    }

    pub(crate) fn unsupported(&self) -> Option<&'static str> {
        let beside = first_written([
            (self.under.is_some(), "`under`"),
            (self.why.is_some(), "`why`"),
        ]);
        beside.or_else(|| match &self.expectation {
            Expectation::Answers(answers) => answers.unsupported(),
            Expectation::Received(counts) => counts.unsupported(),
            Expectation::Calls(_) | Expectation::Metric(_) | Expectation::Peak(_) => None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expectation {
    Answers(Answers),
    Received(WorkerCounts),
    Calls(CallCounts),
    Peak(WorkerCounts),
    Metric(Metric),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryFile {
    #[serde(default, deserialize_with = "key_written")]
    answers: Written<Answers>,
    #[serde(default, deserialize_with = "key_written")]
    received: Written<WorkerCounts>,
    #[serde(default, deserialize_with = "key_written")]
    calls: Written<CallCounts>,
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
            calls,
            peak,
            metric,
            under,
            why,
        } = file;
        let expectation = only_one(
            [
                kind(answers, Expectation::Answers),
                kind(received, Expectation::Received),
                kind(calls, Expectation::Calls),
                kind(metric, Expectation::Metric),
            ],
            [("peak", kind(peak, Expectation::Peak))],
            "an expectation is one of `answers`, `received`, `calls`, `peak` and `metric`",
        )?;
        Ok(Self {
            expectation,
            under,
            why,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallMethod {
    GetLoads,
    GetTokenizer,
    GetModelInfo,
    GetServerInfo,
    Health,
    SubscribeKvEvents,
    HttpHealth,
    HttpLoad,
    HttpServerInfo,
    HttpModelInfo,
}

impl CallMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GetLoads => "get_loads",
            Self::GetTokenizer => "get_tokenizer",
            Self::GetModelInfo => "get_model_info",
            Self::GetServerInfo => "get_server_info",
            Self::Health => "health",
            Self::SubscribeKvEvents => "subscribe_kv_events",
            Self::HttpHealth => "http_health",
            Self::HttpLoad => "http_load",
            Self::HttpServerInfo => "http_server_info",
            Self::HttpModelInfo => "http_model_info",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CallCounts {
    pub method: CallMethod,
    pub worker: BTreeMap<String, Bound>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct WorkerCounts {
    #[serde(default, deserialize_with = "key_written")]
    pub since: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub until: Written<String>,
    // Keep `each` and `fleet` out of the worker bounds so even a null is refused by name.
    #[serde(default, deserialize_with = "key_written")]
    pub each: Written<Bound>,
    #[serde(default, deserialize_with = "key_written")]
    pub fleet: Written<Bound>,
    #[serde(flatten)]
    pub counts: BTreeMap<String, Bound>,
}

impl WorkerCounts {
    fn unsupported(&self) -> Option<&'static str> {
        first_written([
            (self.since.is_some(), "`received.since`"),
            (self.until.is_some(), "`received.until`"),
            (self.each.is_some(), "`received.each`"),
            (self.fleet.is_some(), "`received.fleet`"),
        ])
    }
}

pub(super) const COUNT_WORDS: [&str; 4] = ["since", "until", "each", "fleet"];

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answers {
    pub of: String,
    /// One status for every answer, or a map of a status to how many answers carry it. Every
    /// entry states it, so no other rule passes answers whose status the cell did not name.
    pub status: Statuses,
    pub code: Option<String>,
    #[serde(default, deserialize_with = "non_null_param")]
    pub param: Option<String>,
    #[serde(default, deserialize_with = "non_null_message")]
    pub message: Option<String>,
    #[serde(default, deserialize_with = "header_rules")]
    pub headers: BTreeMap<String, HeaderRule>,
    #[serde(default)]
    pub worker: BTreeMap<String, Bound>,
    #[serde(default)]
    pub one_worker: bool,
    #[serde(default, deserialize_with = "key_written")]
    pub in_turn: Written<bool>,
    pub took_ms: Option<Bound>,
    pub attempts: Option<Bound>,
    pub only: Option<u16>,
    #[serde(default, deserialize_with = "key_written")]
    pub stream: Written<StreamRead>,
    #[serde(default, deserialize_with = "key_written")]
    pub ended_before: Written<EndOrder>,
    #[serde(default, deserialize_with = "key_written")]
    pub ended_after: Written<EndOrder>,
    #[serde(default, deserialize_with = "key_written")]
    pub still_open: Written<u64>,
}

fn non_null_str<'de, D: Deserializer<'de>>(
    from: D,
    msg: &'static str,
) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(from)?
        .ok_or_else(|| serde::de::Error::custom(msg))
        .map(Some)
}

fn non_null_param<'de, D: Deserializer<'de>>(from: D) -> Result<Option<String>, D::Error> {
    non_null_str(
        from,
        "`answers.param` is null: name a parameter, or leave the key out",
    )
}

fn non_null_message<'de, D: Deserializer<'de>>(from: D) -> Result<Option<String>, D::Error> {
    non_null_str(
        from,
        "`answers.message` is null: write a message, or leave the key out",
    )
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
    fn unsupported(&self) -> Option<&'static str> {
        first_written([(self.still_open.is_some(), "`answers.still_open`")])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamRead {
    pub events: Option<Bound>,
    pub done: Option<bool>,
    pub usage: Option<bool>,
    pub error: Option<bool>,
}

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
    pub fn send(&self) -> &str {
        match self {
            Self::Send(of) | Self::OfStatus { of, .. } => of,
        }
    }

    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Send(_) => None,
            Self::OfStatus { status, .. } => Some(*status),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "a header's value in quotes, or a map of `present`, `min` and `max`"
)]
pub enum HeaderRule {
    Is(String),
    Loose(LooseHeader),
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LooseHeader {
    pub present: Option<bool>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    #[serde(default, deserialize_with = "key_written")]
    pub less_seconds_since: Written<String>,
}
