//! The requests of a script that stay open: each read to its end beside
//! the script, and all of them ended with it.

use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{header::CONTENT_TYPE, Body, Client, Request, RequestBuilder, Response};
use serde_json::Value;
use tokio::{task::JoinSet, time::timeout};

use super::{error_code, CHAT, ROUTED_WORKER};
use crate::cell::{Cancel, Ending};

const PREEMPTED: &str = "x-smg-preempted";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    Completed,
    PreDispatch,
}

/// The most of one event's data that is kept. An event of a stream the
/// harness asks for is far shorter.
const EVENT_KEPT: usize = 64 * 1024;
const EVENT_OVER: &str = "an event over 64 KiB";
/// The most of a field's name that is kept: enough to tell `data` apart.
const FIELD_KEPT: usize = 5;
/// The most of an open request's whole JSON answer that is read. It holds every choice at once,
/// so it may be far longer than an event.
const ANSWER_KEPT: usize = 4 * 1024 * 1024;
/// The finish reasons of a choice that say its generation failed: the
/// engines' own words, which the gateway passes on to its callers.
const FAILED_REASONS: [&str; 3] = ["abort", "error", "failed"];
/// The routes whose stream ends with a known last event, or was cut.
const LAST_EVENTS: [(&str, Last); 4] = [
    (CHAT, Last::Done),
    ("/v1/completions", Last::Done),
    ("/generate", Last::Done),
    ("/v1/messages", Last::OfType("message_stop")),
];
/// The data of the last event of an OpenAI stream.
const DONE: &str = "[DONE]";
/// The byte order mark that may open a stream, and is dropped there.
const BOM: &[u8] = b"\xEF\xBB\xBF";

/// The last event of a route's stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Last {
    /// One whose data is `DONE` itself.
    Done,
    /// One whose data is JSON of this type.
    OfType(&'static str),
}
/// How long the open requests may end by themselves before they are ended.
const END_GRACE: Duration = Duration::from_millis(250);

/// Sends an open request and validates its answer to the end unless `cancel` drops it earlier
/// or a non-success response matches `ends`. Returns [`Outcome::PreDispatch`] when a listed
/// non-success response carries neither `x-smg-routed-worker-id` nor `x-smg-preempted`.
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
        let pre_dispatch = !response.headers().contains_key(ROUTED_WORKER)
            && !response.headers().contains_key(PREEMPTED);
        let body = read_body(&mut response, &ended, &cut).await?;
        let code = std::str::from_utf8(&body).ok().and_then(error_code);
        let matched = candidates().any(|ending| {
            ending
                .code
                .as_deref()
                .is_none_or(|want| code.as_deref() == Some(want))
        });
        if matched {
            return Ok(if pre_dispatch {
                Outcome::PreDispatch
            } else {
                Outcome::Completed
            });
        }
        let detail = match code {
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

/// The events of a streamed answer, read by the rules of the event-stream
/// format (`the_reader_follows_each_rule_of_the_event_stream_format` lists
/// them). Of a field other than `data` only the first bytes of its name
/// are kept, and of the data `EVENT_KEPT` bytes.
#[derive(Debug, Default)]
struct Events {
    /// How many bytes of `BOM` open the stream so far, until a byte that is
    /// not the next one, or the whole mark, ends the look.
    bom: usize,
    past_bom: bool,
    /// The name of the line's field, until its colon.
    field: Vec<u8>,
    line: Line,
    /// Whether the event being read holds a field.
    begun: bool,
    data: Option<Vec<u8>>,
    /// Whether the byte before ended a line at a CR: a LF after it ends none.
    after_cr: bool,
}

/// Where the line being read is.
#[derive(Debug, Default, PartialEq, Eq)]
enum Line {
    #[default]
    Empty,
    Name,
    /// The colon was read: a space ahead of the value is dropped.
    Colon,
    Value,
}

impl Events {
    /// Reads one byte: the data of the event it makes whole, if any.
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

    /// Ends a line: a field's line opens an event, a line of no text ends
    /// one, and a comment, whose name is empty, does neither.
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

    /// Opens a `data` field's value: one more line of the event's data.
    fn open_data(&mut self) -> Result<(), &'static str> {
        match &mut self.data {
            Some(data) if data.len() >= EVENT_KEPT => return Err(EVENT_OVER),
            Some(data) => data.push(b'\n'),
            None => self.data = Some(Vec::new()),
        }
        Ok(())
    }

    /// Whether an event has begun and not ended.
    fn begun(&self) -> bool {
        self.begun || !self.field.is_empty() || (!self.past_bom && self.bom > 0)
    }
}

/// Whether an event, or a whole answer, states an error: it is of the type
/// `error`, holds an `error` that is not null, or holds a choice whose
/// finish reason is one of `FAILED_REASONS`.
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

/// Whether a request's body is JSON whose `stream` is true.
fn asks_stream(request: &Request) -> bool {
    let body = request.body().and_then(Body::as_bytes);
    let body = body.and_then(|body| serde_json::from_slice::<Value>(body).ok());
    body.is_some_and(|body| body["stream"] == true)
}

/// Whether an answer's content type is `kind`, whatever its parameters.
fn is_of_type(response: &Response, kind: &str) -> bool {
    let value = response.headers().get(CONTENT_TYPE);
    value
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim_start().to_ascii_lowercase().starts_with(kind))
}

/// Ends the requests that are still open, and fails for one that had ended by itself with no
/// answer, with a refusal or with its answer cut: it did not stand open, as its cell counts on.
/// A request that was answered to its end is none. Every request is read here, so none ends
/// unseen behind the check. An answer that came within `END_GRACE` is read first.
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
            // A request that was still open: it was ended just above.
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
