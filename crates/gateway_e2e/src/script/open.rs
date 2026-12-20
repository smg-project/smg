use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{header::CONTENT_TYPE, Body, Client, Request, RequestBuilder, Response, StatusCode};
use serde_json::Value;
use tokio::{task::JoinSet, time::timeout};

use super::{error_code, CHAT, ROUTED_WORKER};
use crate::cell::{Cancel, Ending};

const ERROR_CODE_HEADER: &str = "x-smg-error-code";
const PREEMPTED: &str = "x-smg-preempted";
const PRE_ADMISSION_CODES: [&str; 10] = [
    "admission_queue_full",
    "admission_queue_timeout",
    "invalid_api_key",
    "invalid_tenant_header",
    "method_not_allowed",
    "request_body_too_large",
    "scheduler_queue_full",
    "scheduler_queue_timeout",
    "unknown_url",
    "websocket_tenant_changed",
];
const PRE_DISPATCH_5XX_CODES: [&str; 13] = [
    "grand_central_decision_failed",
    "model_inventory_unavailable",
    "no_available_workers",
    "no_compatible_pd_pair",
    "no_healthy_worker_pair",
    "no_media_ref_capable_worker",
    "no_policy_plan_for_model",
    "no_prefill_servers",
    "no_routers",
    "no_workers",
    "selection_queue_timeout",
    "tenant_rate_limit_exceeded",
    "worker_overload_protection_shed",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    Completed,
    PreDispatchAdmitted,
    PreAdmission,
}

fn is_post_dispatch_4xx(code: &str) -> bool {
    code.starts_with("call_upstream_")
        || code.starts_with("prefill_")
        || code.starts_with("decode_")
        || code.starts_with("media_")
        || matches!(
            code,
            "constraint_failed"
                | "ec_encode_failed"
                | "encode_dispatch_failed"
                | "generation_failed"
                | "invalid_multimodal_request"
                | "invalid_request"
                | "pd_rendezvous_failed"
                | "prepared_input"
                | "request_body_stalled"
                | "request_body_timeout"
                | "sglang_epd_capability"
                | "start_embedding_failed"
                | "start_generation_failed"
                | "unsupported_constraint"
                | "worker_stream_failed"
        )
}

fn is_pre_dispatch_5xx(code: &str) -> bool {
    PRE_DISPATCH_5XX_CODES.contains(&code)
        || code.ends_with("_not_implemented")
        || code.ends_with("_not_supported")
}

/// Only codes the gateway emits before any worker receives the request return a pre-dispatch
/// outcome; a post-dispatch code here would end `until_counted` while another request is in flight.
fn classify_ended(status: StatusCode, no_worker: bool, gateway_code: Option<&str>) -> Outcome {
    let Some(code) = gateway_code.filter(|_| no_worker) else {
        return Outcome::Completed;
    };
    if PRE_ADMISSION_CODES.contains(&code) {
        return Outcome::PreAdmission;
    }
    let admitted_pre_dispatch = matches!(
        code,
        "policy_hold_full" | "policy_hold_timeout" | "policy_rate_limit_exceeded"
    ) || match status.as_u16() {
        400..500 if !matches!(status.as_u16(), 408 | 499) => !is_post_dispatch_4xx(code),
        500..600 => is_pre_dispatch_5xx(code),
        _ => false,
    };
    if admitted_pre_dispatch {
        Outcome::PreDispatchAdmitted
    } else {
        Outcome::Completed
    }
}

const EVENT_KEPT: usize = 64 * 1024;
const EVENT_OVER: &str = "an event over 64 KiB";
/// One byte longer than `data`, so a longer name cut to it is not taken for `data`.
const FIELD_KEPT: usize = 5;
const ANSWER_KEPT: usize = 4 * 1024 * 1024;
const FAILED_REASONS: [&str; 3] = ["abort", "error", "failed"];
const LAST_EVENTS: [(&str, Last); 4] = [
    (CHAT, Last::Done),
    ("/v1/completions", Last::Done),
    ("/generate", Last::Done),
    ("/v1/messages", Last::OfType("message_stop")),
];
const DONE: &str = "[DONE]";
const BOM: &[u8] = b"\xEF\xBB\xBF";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Last {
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
) -> Result<Outcome> {
    let ended = |how: &str| format!("`{name}`: open request {} ended with {how}", number + 1);
    let (client, request) = request.build_split();
    let request = request.with_context(|| ended("no answer"))?;
    let streamed = asks_stream(&request);
    match cancel.and_then(|cancel| cancel.after_ms) {
        Some(after_ms) => {
            let read = read_open(&name, number, client, request, streamed, None, &ends);
            match timeout(Duration::from_millis(after_ms), read).await {
                Ok(result) => result,
                Err(_) => Ok(Outcome::Completed),
            }
        }
        None => {
            let after_events = cancel.and_then(|cancel| cancel.after_events);
            read_open(
                &name,
                number,
                client,
                request,
                streamed,
                after_events,
                &ends,
            )
            .await
        }
    }
}

async fn read_open(
    name: &str,
    number: usize,
    client: Client,
    request: Request,
    streamed: bool,
    after_events: Option<u64>,
    ends: &[Ending],
) -> Result<Outcome> {
    let ended = |how: &str| format!("`{name}`: open request {} ended with {how}", number + 1);
    let short = |seen: u64, want: u64| {
        ended(&format!(
            "only {seen} event(s), short of `cancel.after_events` {want}"
        ))
    };
    let mut response = client
        .execute(request)
        .await
        .with_context(|| ended("no answer"))?;
    let status = response.status();
    let cut = || ended("its answer cut");
    if !status.is_success() {
        let candidates = || {
            ends.iter()
                .filter(|ending| ending.status == status.as_u16())
        };
        ensure!(
            candidates().next().is_some(),
            ended(&format!("status {status}"))
        );
        let header_code = response
            .headers()
            .get(ERROR_CODE_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let no_worker = !response.headers().contains_key(ROUTED_WORKER)
            && !response.headers().contains_key(PREEMPTED);
        let body = read_body(&mut response, &ended, &cut).await?;
        let code = std::str::from_utf8(&body).ok().and_then(error_code);
        let match_code = code.as_deref().or(header_code.as_deref());
        let matched = candidates().any(|ending| {
            ending
                .code
                .as_deref()
                .is_none_or(|want| match_code == Some(want))
        });
        if matched {
            let gateway_code = header_code.as_deref().or(code.as_deref());
            return Ok(classify_ended(status, no_worker, gateway_code));
        }
        let detail = match match_code {
            Some(code) => format!("status {status} (code `{code}`)"),
            None => format!("status {status} (no `error.code`)"),
        };
        bail!(ended(&detail));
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
    while let Some(part) = response.chunk().await.with_context(cut)? {
        for byte in part {
            let whole = events.read(byte).map_err(|how| anyhow!(ended(how)))?;
            let Some(data) = whole else { continue };
            if data == DONE.as_bytes() {
                if last == Some(Last::Done) {
                    reached = true;
                    if let Some(want) = after_events {
                        bail!(short(seen_events, want));
                    }
                }
                continue;
            }
            let event: Value = serde_json::from_slice(&data)
                .map_err(|_| anyhow!(ended("an event that is no JSON")))?;
            ensure!(!fails(&event), ended("an error event"));
            let is_last = matches!(last, Some(Last::OfType(kind)) if event["type"] == kind);
            reached |= is_last;
            if is_last {
                if let Some(want) = after_events {
                    bail!(short(seen_events, want));
                }
                continue;
            }
            seen_events += 1;
            if after_events == Some(seen_events) {
                return Ok(Outcome::Completed);
            }
        }
    }
    ensure!(!events.begun(), cut());
    match last {
        Some(Last::Done) => ensure!(reached, ended(&format!("no `{DONE}` event"))),
        Some(Last::OfType(kind)) => ensure!(reached, ended(&format!("no `{kind}` event"))),
        None => {}
    }
    if let Some(want) = after_events {
        bail!(short(seen_events, want));
    }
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
struct Events {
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
    fn read(&mut self, byte: u8) -> Result<Option<Vec<u8>>, &'static str> {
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

    fn begun(&self) -> bool {
        self.begun || !self.field.is_empty() || (!self.past_bom && self.bom > 0)
    }
}

fn fails(answer: &Value) -> bool {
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
