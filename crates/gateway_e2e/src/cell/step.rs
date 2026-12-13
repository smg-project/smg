//! The steps of a cell's traffic script: each kind's words, read from the
//! cell file and checked against the cell's names.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use reqwest::header::{HeaderName, HeaderValue};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::{each_text, kind_written, only_one, Bound};
use crate::metrics::Metric;

/// One step of the traffic script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "StepFile")]
pub enum Step {
    Send(SendStep),
    Wait(Wait),
    Until(Until),
    StateLoad(StateLoad),
}

/// A step as the file writes it: a map of exactly one of the kinds.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepFile {
    #[serde(default, deserialize_with = "kind_written")]
    send: Option<Option<SendStep>>,
    #[serde(default, deserialize_with = "kind_written")]
    wait: Option<Option<Wait>>,
    #[serde(default, deserialize_with = "kind_written")]
    until: Option<Option<Until>>,
    #[serde(default, deserialize_with = "kind_written")]
    state_load: Option<Option<StateLoad>>,
}

impl TryFrom<StepFile> for Step {
    type Error = String;

    fn try_from(file: StepFile) -> Result<Self, String> {
        let StepFile {
            send,
            wait,
            until,
            state_load,
        } = file;
        let kinds = [
            send.map(|kind| kind.map(Step::Send)),
            wait.map(|kind| kind.map(Step::Wait)),
            until.map(|kind| kind.map(Step::Until)),
            state_load.map(|kind| kind.map(Step::StateLoad)),
        ];
        only_one(
            kinds,
            "a step is one of `send`, `wait`, `until` and `state_load`",
        )
    }
}

/// Requests of the harness.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendStep {
    /// The name the expected answers call these requests by.
    #[serde(rename = "as")]
    pub name: String,
    /// Where the requests go: unwritten, to the gateway. A worker's name
    /// sends them to that worker itself, past the gateway.
    pub to: Option<String>,
    /// How many requests.
    #[serde(default = "one")]
    pub count: u32,
    /// Whether the requests leave together. Unwritten, each leaves when the
    /// one before it was answered.
    #[serde(default)]
    pub at_once: bool,
    /// Whether the requests stay open: no answer of them is read, and the
    /// script goes on when the workers have counted them. They end with the
    /// cell.
    #[serde(default)]
    pub open: bool,
    /// Whether the gateway holds the open requests: the script goes on when
    /// the gateway has counted them held, and no worker counts them.
    #[serde(default)]
    pub held: bool,
    /// The route. Unwritten, the chat route.
    pub path: Option<String>,
    /// Headers of each request. A value may hold a placeholder.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// The size of the prompt, in tokens, of the chat the harness writes
    /// where the send states no `body`.
    pub prompt_tokens: Option<u32>,
    /// The body of each request. Unwritten, a short chat. A text of it may
    /// hold a placeholder. A `null` that is written is sent as `null`.
    #[serde(default, deserialize_with = "written")]
    pub body: Option<Value>,
}

fn one() -> u32 {
    1
}

/// A value that the file writes, a `null` among them: only a word that is
/// not written reads as none.
fn written<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(from).map(Some)
}

/// A pause of the script.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wait {
    /// How long, in milliseconds.
    pub ms: u64,
}

/// A load that a mock worker states in its reports, in the place of its own
/// counts, from the step on: the body of its admin API's
/// `POST /admin/load/{name}`, `{name}` the worker's name in its process.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateLoad {
    /// The worker, by the cell's name.
    pub worker: String,
    /// The fields stated, as `num_waiting_reqs: 8`.
    pub load: serde_json::Map<String, Value>,
}

/// The fields a mock worker's `POST /admin/load/{name}` takes.
const LOAD_FIELDS: [&str; 11] = [
    "num_running_reqs",
    "num_waiting_reqs",
    "num_waiting_uncached_tokens",
    "num_used_tokens",
    "max_total_num_tokens",
    "max_running_requests",
    "token_usage",
    "active_token_usage",
    "num_resident_tokens",
    "values",
    "ranks",
];

impl StateLoad {
    /// The step held against the cell's names and the fields a worker takes.
    pub(super) fn check(&self, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(&self.worker)?;
        ensure!(!self.load.is_empty(), "`state_load` states no field");
        if let Some(field) = self
            .load
            .keys()
            .find(|field| !LOAD_FIELDS.contains(&field.as_str()))
        {
            bail!("`state_load` states `{field}`, which a mock worker's load does not have");
        }
        Ok(())
    }
}

/// A pause of the script that ends when a condition holds, and fails the
/// cell when it does not hold in time.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "UntilFile")]
pub struct Until {
    /// What the script waits for.
    pub condition: Condition,
    /// How long the script waits for it, in milliseconds.
    pub within_ms: u64,
}

/// What an `until` waits for.
#[derive(Debug, Clone, PartialEq)]
pub enum Condition {
    /// What the gateway last read of a worker's load report.
    GatewayReads(LoadRead),
    /// A series of the gateway's metrics page.
    Metric(Metric),
}

/// An `until` as the file writes it: one condition and its time.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UntilFile {
    #[serde(default, deserialize_with = "kind_written")]
    gateway_reads: Option<Option<LoadRead>>,
    #[serde(default, deserialize_with = "kind_written")]
    metric: Option<Option<Metric>>,
    #[serde(default = "ten_seconds")]
    within_ms: u64,
}

impl TryFrom<UntilFile> for Until {
    type Error = String;

    fn try_from(file: UntilFile) -> Result<Self, String> {
        let kinds = [
            file.gateway_reads
                .map(|kind| kind.map(Condition::GatewayReads)),
            file.metric.map(|kind| kind.map(Condition::Metric)),
        ];
        let condition = only_one(
            kinds,
            "`until` waits for one of `gateway_reads` and `metric`",
        )?;
        Ok(Self {
            condition,
            within_ms: file.within_ms,
        })
    }
}

fn ten_seconds() -> u64 {
    10_000
}

/// What the gateway last read of a worker's load report.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRead {
    /// The worker whose report it is.
    pub worker: String,
    /// The requests the report counts as running.
    pub running: Option<Bound>,
    /// The requests the report counts as waiting in the worker's own queue.
    pub waiting: Option<Bound>,
}

impl SendStep {
    /// The send held against the cell's names.
    pub(super) fn check(
        &self,
        known: &impl Fn(&str) -> Result<()>,
        filled: &impl Fn(&str, bool) -> Result<()>,
    ) -> Result<()> {
        ensure!(self.count >= 1, "a send of no request");
        if let Some(worker) = &self.to {
            known(worker)?;
        }
        // Only the gateway holds a request, and only one that stays open.
        ensure!(
            !self.held || (self.open && self.to.is_none()),
            "a send `held` is open and goes to the gateway"
        );
        ensure!(
            self.body.is_none() || self.prompt_tokens.is_none(),
            "a send states `body` or `prompt_tokens`, not both"
        );
        ensure!(
            self.prompt_tokens != Some(0),
            "a prompt of no token is no prompt"
        );
        if let Some(path) = &self.path {
            // What follows the address is the route alone: a text that
            // begins otherwise could name another host or port.
            ensure!(
                path.starts_with('/'),
                "the path `{path}` does not begin with `/`"
            );
        }
        for (name, value) in &self.headers {
            // A request with a header that is none would never leave. What
            // fills a placeholder is an address or a number, so the text
            // as written tells. The refusal names the header and leaves
            // its value out: a value may be a credential.
            ensure!(
                HeaderName::from_bytes(name.as_bytes()).is_ok(),
                "`{name}` is no name a header can carry"
            );
            ensure!(
                HeaderValue::from_bytes(value.as_bytes()).is_ok(),
                "the value of the header `{name}` is none a request can carry"
            );
            filled(value, true)?;
        }
        if let Some(body) = &self.body {
            each_text(body, &mut |text| filled(text, true))?;
        }
        Ok(())
    }
}

impl LoadRead {
    /// The condition held against the cell's names.
    pub(super) fn check(&self, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(&self.worker)?;
        ensure!(
            self.running.is_some() || self.waiting.is_some(),
            "`gateway_reads` has neither `running` nor `waiting`"
        );
        Ok(())
    }
}
