use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{header::CONTENT_TYPE, Body, Client, Request, RequestBuilder, Response};
use serde_json::Value;
use tokio::{task::JoinSet, time::timeout};

use super::{OpenEchoed, CHAT, ROUTED_WORKER};
use crate::{
    cell::{Cancel, Ending},
    receipts::{is_acceptable_inbound_id, REQUEST_ID_HEADER},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ListedEnding {
    pub(super) pre_admission: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Outcome {
    Completed,
    Listed(ListedEnding),
}

enum BodyCode {
    Present(String),
    Omitted,
    Invalid,
}

/// Error codes the gateway emits ahead of `ConcurrencyLimitLayer`, so `smg_http_rate_limit_total`
/// records no `allowed` increment for them.
fn is_pre_admission(code: &str) -> bool {
    matches!(
        code,
        "admission_queue_full"
            | "admission_queue_timeout"
            | "invalid_api_key"
            | "invalid_tenant_header"
            | "method_not_allowed"
            | "request_body_too_large"
            | "scheduler_queue_full"
            | "scheduler_queue_timeout"
            | "unknown_url"
            | "websocket_tenant_changed"
    )
}

fn event_error_code(event: &Value) -> Option<&str> {
    if let Some(error) = event.get("error").and_then(Value::as_object) {
        return error
            .get("code")
            .and_then(Value::as_str)
            .or_else(|| error.get("details")?.get("error_code")?.as_str());
    }
    (event["type"] == "error")
        .then(|| event.get("code")?.as_str())
        .flatten()
}

fn body_error_code(body: &[u8]) -> BodyCode {
    let Ok(parsed) = serde_json::from_slice::<Value>(body) else {
        return BodyCode::Invalid;
    };
    match parsed.get("error").and_then(Value::as_object) {
        Some(error) => match error.get("code") {
            Some(Value::String(code)) => BodyCode::Present(code.clone()),
            Some(_) => BodyCode::Invalid,
            None => BodyCode::Omitted,
        },
        None => BodyCode::Invalid,
    }
}

const EVENT_KEPT: usize = 64 * 1024;
const EVENT_OVER: &str = "an event over 64 KiB";
/// One byte longer than `data`, so a longer name cut to it is not taken for `data`.
const FIELD_KEPT: usize = 5;
const ANSWER_KEPT: usize = 4 * 1024 * 1024;
const FAILED_REASONS: [&str; 3] = ["abort", "error", "failed"];
pub(crate) const LAST_EVENTS: [(&str, Last); 4] = [
    (CHAT, Last::Done),
    ("/v1/completions", Last::Done),
    ("/generate", Last::Done),
    ("/v1/messages", Last::OfType("message_stop")),
];
pub(crate) const DONE: &str = "[DONE]";
const BOM: &[u8] = b"\xEF\xBB\xBF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Last {
    Done,
    OfType(&'static str),
}
const END_GRACE: Duration = Duration::from_millis(250);

pub(super) async fn held_open(
    name: String,
    number: usize,
    request: RequestBuilder,
    cancel: Option<Cancel>,
    ends: Vec<Ending>,
    echoed: Option<OpenEchoed>,
) -> Result<Outcome> {
    let ended = |how: &str| format!("`{name}`: open request {} ended with {how}", number + 1);
    let (client, request) = request.build_split();
    let request = request.with_context(|| ended("no answer"))?;
    let streamed = asks_stream(&request);
    let after_events = cancel.and_then(|c| c.after_events);
    let read = read_open(
        &name,
        number,
        client,
        request,
        streamed,
        after_events,
        &ends,
        echoed.as_ref(),
    );
    match cancel.and_then(|c| c.after_ms) {
        Some(ms) => timeout(Duration::from_millis(ms), read)
            .await
            .unwrap_or(Ok(Outcome::Completed)),
        None => read.await,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "open request context built ahead of the cancel timeout"
)]
async fn read_open(
    name: &str,
    number: usize,
    client: Client,
    request: Request,
    streamed: bool,
    after_events: Option<u64>,
    ends: &[Ending],
    echoed: Option<&OpenEchoed>,
) -> Result<Outcome> {
    let ended = |how: &str| format!("`{name}`: open request {} ended with {how}", number + 1);
    let fail_short = |seen: u64| -> Result<()> {
        if let Some(want) = after_events {
            bail!(ended(&format!(
                "only {seen} event(s), short of `cancel.after_events` {want}"
            )));
        }
        Ok(())
    };
    let mut response = client
        .execute(request)
        .await
        .with_context(|| ended("no answer"))?;
    if let (Some(slot), Some(id)) = (
        echoed,
        response
            .headers()
            .get(REQUEST_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .filter(|id| is_acceptable_inbound_id(id)),
    ) {
        slot.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((name.to_string(), number as u32, id.to_string()));
    }
    let status = response.status();
    let cut = || ended("its answer cut");
    if !status.is_success() {
        let candidates = || ends.iter().filter(|e| e.status == status.as_u16());
        ensure!(
            candidates().next().is_some(),
            ended(&format!("status {status}"))
        );
        let header_code = response
            .headers()
            .get("x-smg-error-code")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let no_worker = !response.headers().contains_key(ROUTED_WORKER)
            && !response.headers().contains_key("x-smg-preempted");
        let body = read_body(&mut response, &ended, &cut).await?;
        let body_code = body_error_code(&body);
        let (present, match_code) = match &body_code {
            BodyCode::Present(code) => (Some(code.as_str()), Some(code.as_str())),
            BodyCode::Omitted => (None, header_code.as_deref()),
            BodyCode::Invalid => (None, None),
        };
        if candidates().any(|e| e.code.as_deref().is_none_or(|w| match_code == Some(w))) {
            if !no_worker {
                return Ok(Outcome::Completed);
            }
            let gw = header_code.as_deref().or(present);
            return Ok(Outcome::Listed(ListedEnding {
                pre_admission: gw.is_some_and(is_pre_admission),
            }));
        }
        bail!(ended(&match match_code {
            Some(code) => format!("status {status} (code `{code}`)"),
            None => format!("status {status} (no `error.code`)"),
        }));
    }
    ensure!(
        !(streamed || after_events.is_some()) || is_of_type(&response, "text/event-stream"),
        ended("an answer that is no event stream")
    );
    let path = response.url().path();
    let last = LAST_EVENTS.iter().find(|(route, _)| *route == path);
    let last = last.map(|(_, last)| *last);
    if is_of_type(&response, "application/json") {
        let body = read_body(&mut response, &ended, &cut).await?;
        let answer: Value =
            serde_json::from_slice(&body).with_context(|| ended("an answer that is no JSON"))?;
        ensure!(!fails(&answer), ended("an error answer"));
        return Ok(Outcome::Completed);
    }
    let (mut events, mut reached, mut seen_events) = (Events::default(), false, 0_u64);
    let mut matched_error = false;
    while let Some(part) = response.chunk().await.with_context(cut)? {
        for byte in part {
            let whole = events.read(byte).map_err(|how| anyhow!(ended(how)))?;
            let Some(data) = whole else { continue };
            if data == DONE.as_bytes() {
                ensure!(
                    !matched_error,
                    ended(&format!("a `{DONE}` event after an error event"))
                );
                if last == Some(Last::Done) {
                    reached = true;
                    fail_short(seen_events)?;
                }
                continue;
            }
            let event: Value = serde_json::from_slice(&data)
                .map_err(|_| anyhow!(ended("an event that is no JSON")))?;
            if fails(&event) {
                let code = event_error_code(&event);
                let allowed = ends.iter().any(|e| {
                    e.status == status.as_u16()
                        && e.code.as_deref().is_some_and(|want| code == Some(want))
                });
                ensure!(allowed, ended("an error event"));
                ensure!(!reached, ended("an error event after the stream's end"));
                ensure!(!matched_error, ended("more than one error event"));
                matched_error = true;
                continue;
            }
            ensure!(!matched_error, ended("an event after an error event"));
            if matches!(last, Some(Last::OfType(kind)) if event["type"] == kind) {
                reached = true;
                fail_short(seen_events)?;
                continue;
            }
            seen_events += 1;
            if after_events == Some(seen_events) {
                return Ok(Outcome::Completed);
            }
        }
    }
    ensure!(!events.begun(), cut());
    if matched_error {
        fail_short(seen_events)?;
        return Ok(Outcome::Completed);
    }
    match last {
        Some(Last::Done) => ensure!(reached, ended(&format!("no `{DONE}` event"))),
        Some(Last::OfType(kind)) => ensure!(reached, ended(&format!("no `{kind}` event"))),
        None => {}
    }
    fail_short(seen_events)?;
    Ok(Outcome::Completed)
}

async fn read_body(
    response: &mut Response,
    ended: &impl Fn(&str) -> String,
    cut: &impl Fn() -> String,
) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    while let Some(part) = response.chunk().await.with_context(cut)? {
        ensure!(
            body.len() + part.len() <= ANSWER_KEPT,
            ended("an answer over 4 MiB")
        );
        body.extend_from_slice(&part);
    }
    Ok(body)
}

#[derive(Debug, Default)]
pub(crate) struct Events {
    bom: usize,
    past_bom: bool,
    field: Vec<u8>,
    line: Line,
    begun: bool,
    data: Option<Vec<u8>>,
    after_cr: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
enum Line {
    #[default]
    Empty,
    Name,
    Colon,
    Value,
}

impl Events {
    pub(crate) fn read(&mut self, byte: u8) -> Result<Option<Vec<u8>>, &'static str> {
        if !self.past_bom {
            if BOM.get(self.bom) == Some(&byte) {
                self.bom += 1;
                self.past_bom = self.bom == BOM.len();
                return Ok(None);
            }
            self.past_bom = true;
            // The bytes of a mark cut short are the name's; none ends a line.
            for held in &BOM[..self.bom] {
                self.read_after_bom(*held)?;
            }
        }
        self.read_after_bom(byte)
    }

    fn read_after_bom(&mut self, byte: u8) -> Result<Option<Vec<u8>>, &'static str> {
        let after_cr = std::mem::take(&mut self.after_cr);
        match byte {
            b'\n' if after_cr => return Ok(None),
            b'\r' | b'\n' => {
                self.after_cr = byte == b'\r';
                return self.end_line();
            }
            _ => {}
        }
        match self.line {
            Line::Empty | Line::Name if byte == b':' => {
                self.line = Line::Colon;
                if self.field == b"data" {
                    self.open_data()?;
                }
            }
            Line::Empty | Line::Name => {
                self.line = Line::Name;
                if self.field.len() < FIELD_KEPT {
                    self.field.push(byte);
                }
            }
            Line::Colon if byte == b' ' => self.line = Line::Value,
            Line::Colon | Line::Value => {
                self.line = Line::Value;
                if self.field == b"data" {
                    let data = self.data.get_or_insert_with(Vec::new);
                    if data.len() >= EVENT_KEPT {
                        return Err(EVENT_OVER);
                    }
                    data.push(byte);
                }
            }
        }
        Ok(None)
    }

    fn end_line(&mut self) -> Result<Option<Vec<u8>>, &'static str> {
        if self.line == Line::Name && self.field == b"data" {
            self.open_data()?;
        }
        let line = std::mem::take(&mut self.line);
        let field = std::mem::take(&mut self.field);
        if line == Line::Empty {
            self.begun = false;
            return Ok(self.data.take());
        }
        self.begun |= !field.is_empty();
        Ok(None)
    }

    fn open_data(&mut self) -> Result<(), &'static str> {
        match &mut self.data {
            Some(data) if data.len() >= EVENT_KEPT => return Err(EVENT_OVER),
            Some(data) => data.push(b'\n'),
            None => self.data = Some(Vec::new()),
        }
        Ok(())
    }

    pub(crate) fn begun(&self) -> bool {
        self.begun || !self.field.is_empty() || (!self.past_bom && self.bom > 0)
    }
}

pub(crate) fn fails(answer: &Value) -> bool {
    let failed = |choice: &Value| {
        let reason = choice["finish_reason"].as_str();
        reason.is_some_and(|reason| FAILED_REASONS.contains(&reason))
    };
    let choices = answer["choices"].as_array();
    answer["type"] == "error"
        || !answer["error"].is_null()
        || choices.is_some_and(|choices| choices.iter().any(failed))
}

fn asks_stream(request: &Request) -> bool {
    let body = request.body().and_then(Body::as_bytes);
    let body = body.and_then(|body| serde_json::from_slice::<Value>(body).ok());
    body.is_some_and(|body| body["stream"] == true)
}

fn is_of_type(response: &Response, kind: &str) -> bool {
    let value = response.headers().get(CONTENT_TYPE);
    value
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim_start().to_ascii_lowercase().starts_with(kind))
}

pub(super) async fn end_open(open: &mut JoinSet<Result<()>>) -> Result<()> {
    let mut first = Ok(());
    let _ = timeout(END_GRACE, async {
        while let Some(ended) = open.join_next().await {
            if first.is_ok() {
                first = ended.map_err(anyhow::Error::from).and_then(|ended| ended);
            }
        }
    })
    .await;
    open.abort_all();
    while let Some(ended) = open.join_next().await {
        let ended = match ended {
            Ok(ended) => ended,
            Err(stopped) if stopped.is_cancelled() => continue,
            Err(failed) => Err(failed.into()),
        };
        first = first.and(ended);
    }
    first
}

#[cfg(test)]
#[path = "../../tests/unit/script/open/tests.rs"]
mod tests;
