//! The steps of a cell's script, as the file writes them.

use std::{collections::BTreeMap, fmt};

use anyhow::{bail, ensure, Result};
use reqwest::header::{HeaderName, HeaderValue};
use serde::{de, Deserialize, Deserializer};
use serde_json::Value;

use super::{each_text, kind, not_supported_yet, only_one, spec_change::SpecChange, Bound};
use crate::{
    metrics::Metric,
    written::{key_written, Written},
};

/// One step of the traffic script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "StepFile")]
pub enum Step {
    Send(SendStep),
    Wait(Wait),
    Until(Until),
    StateLoad(StateLoad),
    /// A named point of the script that expectations read from or to.
    Mark(String),
    /// A worker started and registered, one the cell declares to join later.
    Join(String),
    /// A worker taken off the gateway's list. Its process keeps running.
    Leave(String),
    /// A process ended and started again on the same ports.
    Restart(String),
    /// A worker removed, restarted on the same ports, and registered anew.
    Replace(String),
    /// A process frozen, by name: it keeps its state and answers nothing.
    Pause(String),
    /// A frozen process that goes on.
    Resume(String),
    Kill(Kill),
    Health(Health),
    Reports(Reports),
    Spec(SpecChange),
    Load(LoadStep),
    LoadRate(LoadRate),
    /// The load of that name stops, and its requests are answered.
    EndLoad(String),
    /// Sends that start at the same instant.
    Together(Vec<TogetherSend>),
}

impl Step {
    /// The step's key in the file.
    pub fn word(&self) -> &'static str {
        match self {
            Self::Send(_) => "send",
            Self::Wait(_) => "wait",
            Self::Until(_) => "until",
            Self::StateLoad(_) => "state_load",
            Self::Mark(_) => "mark",
            Self::Join(_) => "join",
            Self::Leave(_) => "leave",
            Self::Restart(_) => "restart",
            Self::Replace(_) => "replace",
            Self::Pause(_) => "pause",
            Self::Resume(_) => "resume",
            Self::Kill(_) => "kill",
            Self::Health(_) => "health",
            Self::Reports(_) => "reports",
            Self::Spec(_) => "spec",
            Self::Load(_) => "load",
            Self::LoadRate(_) => "load_rate",
            Self::EndLoad(_) => "end_load",
            Self::Together(_) => "together",
        }
    }
}

/// A step as the file writes it: a map of exactly one of the kinds.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepFile {
    #[serde(default, deserialize_with = "key_written")]
    send: Written<SendStep>,
    #[serde(default, deserialize_with = "key_written")]
    wait: Written<Wait>,
    #[serde(default, deserialize_with = "key_written")]
    until: Written<Until>,
    #[serde(default, deserialize_with = "key_written")]
    state_load: Written<StateLoad>,
    #[serde(default, deserialize_with = "key_written")]
    mark: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    join: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    leave: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    restart: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    replace: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    pause: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    resume: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    kill: Written<Kill>,
    #[serde(default, deserialize_with = "key_written")]
    health: Written<Health>,
    #[serde(default, deserialize_with = "key_written")]
    reports: Written<Reports>,
    #[serde(default, deserialize_with = "key_written")]
    spec: Written<SpecChange>,
    #[serde(default, deserialize_with = "key_written")]
    load: Written<LoadStep>,
    #[serde(default, deserialize_with = "key_written")]
    load_rate: Written<LoadRate>,
    #[serde(default, deserialize_with = "key_written")]
    end_load: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    together: Written<Vec<TogetherSend>>,
}

impl TryFrom<StepFile> for Step {
    type Error = String;

    fn try_from(file: StepFile) -> Result<Self, String> {
        let StepFile {
            send,
            wait,
            until,
            state_load,
            mark,
            join,
            leave,
            restart,
            replace,
            pause,
            resume,
            kill,
            health,
            reports,
            spec,
            load,
            load_rate,
            end_load,
            together,
        } = file;
        only_one(
            [
                kind(send, Step::Send),
                kind(wait, Step::Wait),
                kind(until, Step::Until),
                kind(state_load, Step::StateLoad),
                kind(mark, Step::Mark),
                kind(join, Step::Join),
                kind(leave, Step::Leave),
                kind(restart, Step::Restart),
                kind(replace, Step::Replace),
                kind(pause, Step::Pause),
                kind(resume, Step::Resume),
                kind(kill, Step::Kill),
                kind(spec, Step::Spec),
            ],
            [
                ("health", kind(health, Step::Health)),
                ("reports", kind(reports, Step::Reports)),
                ("load", kind(load, Step::Load)),
                ("load_rate", kind(load_rate, Step::LoadRate)),
                ("end_load", kind(end_load, Step::EndLoad)),
                ("together", kind(together, Step::Together)),
            ],
            "a step is one of `send`, `wait`, `until`, `state_load`, `mark`, `join`, `leave`, \
             `restart`, `replace`, `pause`, `resume`, `kill`, `health`, `reports`, `spec`, \
             `load`, `load_rate`, `end_load` and `together`",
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
    #[serde(default, deserialize_with = "non_null_to")]
    pub to: Option<String>,
    /// How many requests.
    #[serde(default = "one")]
    pub count: u32,
    /// Whether the requests leave together. Unwritten, each leaves when the
    /// one before it was answered.
    #[serde(default)]
    pub at_once: AtOnce,
    /// Whether the requests stay open: no answer of them is read, and the
    /// script goes on when the workers have counted them. They end with the
    /// cell at the latest, or earlier via `cancel` or an outcome in `ends`.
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
    /// The gateway the requests go to, by name.
    #[serde(default, deserialize_with = "key_written")]
    pub via: Written<String>,
    /// When the client drops each request.
    #[serde(default, deserialize_with = "key_written")]
    pub cancel: Written<Cancel>,
    /// The outcomes with which an open request may end by itself.
    #[serde(default, deserialize_with = "key_written")]
    pub ends: Written<Vec<Ending>>,
}

fn one() -> u32 {
    1
}

/// How many requests of a send are in flight at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "`true`, `false` or the most requests in flight at once"
)]
pub enum AtOnce {
    /// `true`: every request leaves at once.
    Together(bool),
    /// The most requests in flight at once.
    AtMost(u32),
}

impl Default for AtOnce {
    fn default() -> Self {
        Self::Together(false)
    }
}

impl AtOnce {
    /// Whether the requests leave together, not each when the one before it
    /// was answered.
    pub fn together(self) -> bool {
        self != Self::Together(false)
    }
}

/// When the client drops each request of a send.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cancel {
    /// Milliseconds after the request left.
    pub after_ms: Option<u64>,
    /// After this many events of its stream.
    pub after_events: Option<u64>,
}

/// An outcome with which an open request may end by itself.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ending {
    pub status: u16,
    /// The code in the body: `error.code`.
    pub code: Option<String>,
}

/// A value that the file writes, a `null` among them: only a word that is
/// not written reads as none.
fn written<'de, D: Deserializer<'de>>(from: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(from).map(Some)
}

/// Rejects an explicit `null` on `send.to` so it cannot silently combine with `via`.
fn non_null_to<'de, D: Deserializer<'de>>(from: D) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(from)?
        .ok_or_else(|| de::Error::custom("`send.to` is null: name a worker, or leave the key out"))
        .map(Some)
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
    /// The rank whose load it is, of a worker with data-parallel ranks.
    #[serde(default, deserialize_with = "key_written")]
    pub rank: Written<u32>,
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
        if self.rank.is_some() {
            return Err(not_supported_yet("`state_load.rank`"));
        }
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
    ReportRead(ReportRead),
    /// How many workers are held overloaded.
    Overloaded(u64),
    /// The controller replica that leads.
    Leader(String),
    /// How many requests of a load have their answer.
    Answered(UntilCount),
    /// How many requests of an open send have ended by themselves.
    Ended(UntilCount),
    /// A series of a program's metrics page.
    Metric(Metric),
    /// The gateway of that name, or `each` gateway, answers ready.
    Ready(String),
}

impl Condition {
    /// The condition's key in the file.
    pub fn word(&self) -> &'static str {
        match self {
            Self::ReportRead(_) => "report_read",
            Self::Overloaded(_) => "overloaded",
            Self::Leader(_) => "leader",
            Self::Answered(_) => "answered",
            Self::Ended(_) => "ended",
            Self::Metric(_) => "metric",
            Self::Ready(_) => "ready",
        }
    }
}

/// An `until` as the file writes it: one condition and its time.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UntilFile {
    #[serde(default, deserialize_with = "key_written", alias = "gateway_reads")]
    report_read: Written<ReportRead>,
    #[serde(default, deserialize_with = "key_written")]
    overloaded: Written<u64>,
    #[serde(default, deserialize_with = "key_written")]
    leader: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    answered: Written<UntilCount>,
    #[serde(default, deserialize_with = "key_written")]
    ended: Written<UntilCount>,
    #[serde(default, deserialize_with = "key_written")]
    metric: Written<Metric>,
    #[serde(default, deserialize_with = "key_written")]
    ready: Written<String>,
    #[serde(default = "ten_seconds")]
    within_ms: u64,
}

impl TryFrom<UntilFile> for Until {
    type Error = String;

    fn try_from(file: UntilFile) -> Result<Self, String> {
        let condition = only_one(
            [
                kind(file.report_read, Condition::ReportRead),
                kind(file.metric, Condition::Metric),
                kind(file.ready, Condition::Ready),
            ],
            [
                ("overloaded", kind(file.overloaded, Condition::Overloaded)),
                ("leader", kind(file.leader, Condition::Leader)),
                ("answered", kind(file.answered, Condition::Answered)),
                ("ended", kind(file.ended, Condition::Ended)),
            ],
            "`until` waits for one of `report_read`, `overloaded`, `leader`, `answered`, `ended`, \
             `metric` and `ready`",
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

/// The load reports an `until` waits for: one worker's, or `every` listed
/// worker's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReportRead {
    Worker(LoadRead),
    Every,
}

impl<'de> Deserialize<'de> for ReportRead {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        from.deserialize_any(ReportReadVisitor)
    }
}

struct ReportReadVisitor;

impl<'de> de::Visitor<'de> for ReportReadVisitor {
    type Value = ReportRead;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("`every`, or a map of `worker`, `running` and `waiting`")
    }

    fn visit_str<E: de::Error>(self, word: &str) -> Result<ReportRead, E> {
        match word {
            "every" => Ok(ReportRead::Every),
            _ => Err(E::invalid_value(de::Unexpected::Str(word), &self)),
        }
    }

    // Read as a map of its own, so a misspelt word is named.
    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<ReportRead, A::Error> {
        LoadRead::deserialize(de::value::MapAccessDeserializer::new(map)).map(ReportRead::Worker)
    }
}

/// A count of the requests of a load or of a send.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UntilCount {
    /// The load or the send, by its `as` name.
    pub of: String,
    pub count: u64,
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
        if matches!(self.at_once, AtOnce::AtMost(_)) {
            return Err(not_supported_yet("`send.at_once` as a number"));
        }
        ensure!(
            self.via != Some(None),
            "`send.via` is null: name a gateway, or leave the key out"
        );
        ensure!(
            self.to.is_none() || self.via.is_none(),
            "a send states `to` or `via`, not both"
        );
        ensure!(self.count >= 1, "a send of no request");
        if let Some(worker) = &self.to {
            known(worker)?;
        }
        // Only the gateway holds a request, and only one that stays open.
        ensure!(
            !self.held || (self.open && self.to.is_none()),
            "a send `held` is open and goes to the gateway"
        );
        self.check_cancel()?;
        self.check_ends()?;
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

    fn check_cancel(&self) -> Result<()> {
        let Some(cancel) = self.cancel else {
            return Ok(());
        };
        let Some(cancel) = cancel else {
            bail!("`send.cancel` is null: name `after_ms` or `after_events`, or leave the key out");
        };
        ensure!(
            self.open && self.to.is_none(),
            "a send with `cancel` is open and goes to the gateway"
        );
        match (cancel.after_ms, cancel.after_events) {
            (Some(0), None) => bail!("`send.cancel.after_ms` is 0: wait at least 1 ms"),
            (None, Some(0)) => bail!("`send.cancel.after_events` is 0: read at least 1 event"),
            (Some(_), None) => Ok(()),
            (None, Some(_)) => {
                ensure!(
                    self.body
                        .as_ref()
                        .is_some_and(|body| body["stream"] == true),
                    "`send.cancel.after_events` asks for a stream (`body.stream: true`)"
                );
                Ok(())
            }
            (None, None) => bail!("`send.cancel` states neither `after_ms` nor `after_events`"),
            (Some(_), Some(_)) => bail!("`send.cancel` states both `after_ms` and `after_events`"),
        }
    }

    fn check_ends(&self) -> Result<()> {
        let Some(ends) = &self.ends else {
            return Ok(());
        };
        let Some(ends) = ends else {
            bail!("`send.ends` is null: name one or more outcomes, or leave the key out");
        };
        ensure!(self.open, "a send with `ends` is open");
        ensure!(!ends.is_empty(), "`send.ends` names no outcome");
        for ending in ends {
            ensure!(
                (100..600).contains(&ending.status),
                "`send.ends` names status {}, which is no HTTP status",
                ending.status
            );
            ensure!(
                !(200..300).contains(&ending.status),
                "`send.ends` names success status {}: a whole 2xx answer already ends cleanly",
                ending.status
            );
            ensure!(
                ending
                    .code
                    .as_deref()
                    .is_none_or(|code| !code.trim().is_empty()),
                "`send.ends` names an empty `code`"
            );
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
            "`report_read` has neither `running` nor `waiting`"
        );
        Ok(())
    }
}

/// A process killed: by name, or a controller replica at a point of its
/// lease.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "a process's name, or a map of `process` and `at`"
)]
pub enum Kill {
    Process(String),
    AtLease(KillAtLease),
}

/// A controller replica killed at a point of its lease.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KillAtLease {
    pub process: String,
    pub at: Renewal,
}

/// A point of a lease, by its renewal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Renewal {
    #[serde(rename = "after-renewal")]
    After,
    #[serde(rename = "before-renewal")]
    Before,
}

/// A worker's health, as its health route answers it from the step on.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Health {
    pub worker: String,
    pub serving: bool,
}

/// Whether a worker sends load reports from the step on.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reports {
    pub worker: String,
    pub muted: bool,
}

/// Requests started at a rate, in the background, until an `end_load`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadStep {
    /// The name the expected answers and later steps call the load by.
    #[serde(rename = "as")]
    pub name: String,
    /// Requests a second.
    pub rate: u32,
    /// As a send's.
    pub via: Option<String>,
    pub path: Option<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    pub prompt_tokens: Option<u32>,
    #[serde(default, deserialize_with = "written")]
    pub body: Option<Value>,
}

/// A load's new rate.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRate {
    /// The load, by its `as` name.
    pub of: String,
    /// Requests a second.
    pub rate: u32,
}

/// One send of a `together` step.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TogetherSend {
    pub send: SendStep,
}

#[cfg(test)]
#[path = "../../tests/unit/cell/step/tests.rs"]
mod tests;
