use std::{collections::BTreeMap, fmt};

use anyhow::{bail, ensure, Result};
use reqwest::header::{HeaderName, HeaderValue};
use serde::{de, Deserialize, Deserializer};
use serde_json::Value;

use super::{each_text, kind, not_supported_yet, only_one, spec_change::SpecChange, Bound, Role};
use crate::{
    metrics::Metric,
    written::{key_written, Written},
};

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "StepFile")]
pub enum Step {
    Send(SendStep),
    Wait(Wait),
    Until(Until),
    StateLoad(StateLoad),
    Mark(String),
    Join(String),
    Leave(String),
    Restart(String),
    Replace(String),
    Pause(String),
    Resume(String),
    Kill(Kill),
    Health(Health),
    Fault(FaultStep),
    Reports(Reports),
    Spec(SpecChange),
    Load(LoadStep),
    LoadRate(LoadRate),
    EndLoad(String),
    Together(Vec<TogetherSend>),
}

impl Step {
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
            Self::Fault(_) => "fault",
            Self::Reports(_) => "reports",
            Self::Spec(_) => "spec",
            Self::Load(_) => "load",
            Self::LoadRate(_) => "load_rate",
            Self::EndLoad(_) => "end_load",
            Self::Together(_) => "together",
        }
    }
}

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
    fault: Written<FaultStep>,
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
            fault,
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
                kind(health, Step::Health),
                kind(fault, Step::Fault),
                kind(spec, Step::Spec),
            ],
            [
                ("reports", kind(reports, Step::Reports)),
                ("load", kind(load, Step::Load)),
                ("load_rate", kind(load_rate, Step::LoadRate)),
                ("end_load", kind(end_load, Step::EndLoad)),
                ("together", kind(together, Step::Together)),
            ],
            "a step is one of `send`, `wait`, `until`, `state_load`, `mark`, `join`, `leave`, \
             `restart`, `replace`, `pause`, `resume`, `kill`, `health`, `fault`, `reports`, \
             `spec`, `load`, `load_rate`, `end_load` and `together`",
        )
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SendStep {
    #[serde(rename = "as")]
    pub name: String,
    #[serde(default, deserialize_with = "non_null_to")]
    pub to: Option<String>,
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default)]
    pub at_once: AtOnce,
    #[serde(default)]
    pub open: bool,
    #[serde(default)]
    pub held: bool,
    pub path: Option<String>,
    #[serde(default)]
    pub method: SendMethod,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    pub prompt_tokens: Option<u32>,
    #[serde(default, deserialize_with = "written")]
    pub body: Option<Value>,
    #[serde(default, deserialize_with = "key_written")]
    pub via: Written<String>,
    #[serde(default, deserialize_with = "key_written")]
    pub cancel: Written<Cancel>,
    #[serde(default, deserialize_with = "key_written")]
    pub ends: Written<Vec<Ending>>,
}

fn one() -> u32 {
    1
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum SendMethod {
    #[default]
    Post,
    Get,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "`true`, `false` or the most requests in flight at once"
)]
pub enum AtOnce {
    Together(bool),
    AtMost(u32),
}

impl Default for AtOnce {
    fn default() -> Self {
        Self::Together(false)
    }
}

impl AtOnce {
    pub fn together(self) -> bool {
        self != Self::Together(false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cancel {
    pub after_ms: Option<u64>,
    pub after_events: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ending {
    pub status: u16,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wait {
    pub ms: u64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateLoad {
    pub worker: String,
    pub load: serde_json::Map<String, Value>,
    #[serde(default, deserialize_with = "key_written")]
    pub rank: Written<u32>,
}

const LOAD_FIELDS: [&str; 12] = [
    "num_running_reqs",
    "num_waiting_reqs",
    "num_waiting_uncached_tokens",
    "num_used_tokens",
    "max_total_num_tokens",
    "max_running_requests",
    "token_usage",
    "active_token_usage",
    "estimated_running_prefill_tokens",
    "num_resident_tokens",
    "values",
    "ranks",
];

impl StateLoad {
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

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "UntilFile")]
pub struct Until {
    pub condition: Condition,
    pub within_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Condition {
    ReportRead(ReportRead),
    Overloaded(u64),
    Leader(String),
    Answered(UntilCount),
    Ended(UntilCount),
    Metric(Metric),
    Ready(String),
    Aborts(WorkerCount),
}

impl Condition {
    pub fn word(&self) -> &'static str {
        match self {
            Self::ReportRead(_) => "report_read",
            Self::Overloaded(_) => "overloaded",
            Self::Leader(_) => "leader",
            Self::Answered(_) => "answered",
            Self::Ended(_) => "ended",
            Self::Metric(_) => "metric",
            Self::Ready(_) => "ready",
            Self::Aborts(_) => "aborts",
        }
    }
}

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
    #[serde(default, deserialize_with = "key_written")]
    aborts: Written<WorkerCount>,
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
                kind(file.aborts, Condition::Aborts),
            ],
            [
                ("overloaded", kind(file.overloaded, Condition::Overloaded)),
                ("leader", kind(file.leader, Condition::Leader)),
                ("answered", kind(file.answered, Condition::Answered)),
                ("ended", kind(file.ended, Condition::Ended)),
            ],
            "`until` waits for one of `report_read`, `overloaded`, `leader`, `answered`, `ended`, \
             `metric`, `ready` and `aborts`",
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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UntilCount {
    pub of: String,
    pub count: u64,
}

/// Worker abort count awaited by an `until.aborts` step.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerCount {
    pub worker: String,
    pub count: Bound,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRead {
    pub worker: String,
    pub running: Option<Bound>,
    pub waiting: Option<Bound>,
}

impl SendStep {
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
            self.method != SendMethod::Get || (self.body.is_none() && self.prompt_tokens.is_none()),
            "a GET send takes neither `body` nor `prompt_tokens`"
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
            // A header that is none would never leave; the refusal names the header and leaves its
            // value out, as a value may be a credential.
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
        let cancel = match self.cancel {
            None => return Ok(()),
            Some(None) => bail!(
                "`send.cancel` is null: name `after_ms` or `after_events`, or leave the key out"
            ),
            Some(Some(cancel)) => cancel,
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
        let ends = match &self.ends {
            None => return Ok(()),
            Some(None) => {
                bail!("`send.ends` is null: name one or more outcomes, or leave the key out")
            }
            Some(Some(ends)) => ends,
        };
        ensure!(self.open, "a send with `ends` is open");
        ensure!(!ends.is_empty(), "`send.ends` names no outcome");
        for ending in ends {
            let status = ending.status;
            ensure!(
                (100..600).contains(&status),
                "`send.ends` names status {status}, which is no HTTP status"
            );
            ensure!(
                !(200..300).contains(&status),
                "`send.ends` names success status {status}: a whole 2xx answer already ends cleanly"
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
    pub(super) fn check(&self, known: &impl Fn(&str) -> Result<()>) -> Result<()> {
        known(&self.worker)?;
        ensure!(
            self.running.is_some() || self.waiting.is_some(),
            "`report_read` has neither `running` nor `waiting`"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "a process's name, or a map of `process` and `at`"
)]
pub enum Kill {
    Process(String),
    AtLease(KillAtLease),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KillAtLease {
    pub process: String,
    pub at: Renewal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Renewal {
    #[serde(rename = "after-renewal")]
    After,
    #[serde(rename = "before-renewal")]
    Before,
}

/// Whether a mock worker's health check answers as serving from the step
/// on, set through its admin API's `POST /admin/serving/{port}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Health {
    pub worker: String,
    pub serving: bool,
}

/// Request fault armed on a realistic mock worker via `POST /admin/fault/{worker}/fail`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaultStep {
    pub worker: String,
    pub status: Option<u16>,
    pub count: Option<u32>,
    pub after_tokens: Option<u32>,
    pub finish: Option<String>,
    pub stall_ms: Option<u64>,
}

impl FaultStep {
    pub(crate) fn check(
        &self,
        known: &impl Fn(&str) -> Result<()>,
        realistic: bool,
        role: Role,
    ) -> Result<()> {
        known(&self.worker)?;
        let (st, stall, fin) = (
            self.status.unwrap_or(0),
            self.stall_ms.unwrap_or(0),
            self.finish.as_deref(),
        );
        let clr = st == 0 && stall == 0 && fin.is_none();
        ensure!(realistic, "`fault` requires `--engine realistic`");
        ensure!(
            st == 0 || (400..=599).contains(&st),
            "`fault.status` must be 0 or 400..=599"
        );
        ensure!(self.count != Some(0), "`fault.count` must be at least 1");
        ensure!(
            fin.is_none_or(|f| f == "error"),
            "`fault.finish` must be `error`"
        );
        let ok_after = self.after_tokens.is_none() || st != 0 || fin.is_some();
        ensure!(ok_after, "`fault.after_tokens` needs `status` or `finish`");
        ensure!(
            !(self.after_tokens.is_some_and(|n| n > 0)
                && matches!(role, Role::Encode | Role::Prefill)),
            "`fault.after_tokens` cannot be positive on `{}` workers",
            role.as_str()
        );
        let any = self.status.is_some() || stall > 0 || fin.is_some();
        ensure!(any, "`fault` sets no action");
        let ok_clr = !clr
            || (self.count.is_none() && self.after_tokens.is_none() && self.stall_ms.is_none());
        ensure!(
            ok_clr,
            "`fault` clear takes no `count`, `after_tokens`, or `stall_ms`"
        );
        Ok(())
    }

    pub(crate) fn query(&self) -> String {
        let p = [
            self.status.map(|v| format!("status={v}")),
            self.count.map(|v| format!("count={v}")),
            self.after_tokens.map(|v| format!("after_tokens={v}")),
            self.finish.as_ref().map(|v| format!("finish={v}")),
            self.stall_ms.map(|v| format!("stall_ms={v}")),
        ];
        p.into_iter().flatten().collect::<Vec<_>>().join("&")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reports {
    pub worker: String,
    pub muted: bool,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadStep {
    #[serde(rename = "as")]
    pub name: String,
    pub rate: u32,
    pub via: Option<String>,
    pub path: Option<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    pub prompt_tokens: Option<u32>,
    #[serde(default, deserialize_with = "written")]
    pub body: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadRate {
    pub of: String,
    pub rate: u32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TogetherSend {
    pub send: SendStep,
}

#[cfg(test)]
#[path = "../../tests/unit/cell/step/tests.rs"]
mod tests;
