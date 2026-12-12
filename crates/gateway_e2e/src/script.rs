//! The traffic script of a cell, run step by step against its bed, and what
//! the run saw: every answer, each worker's own count of the requests the
//! gateway sent it, and the gateway's metrics page once the script has ended.

use std::{
    collections::BTreeMap,
    future::Future,
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder, Response};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::{
    select,
    task::JoinSet,
    time::{sleep, timeout},
};

use crate::{
    bed::{Bed, Load},
    cell::{Cell, Condition, LoadRead, SendStep, Step, REQUEST_NUMBER},
    http,
    metrics::{self, Metric, Sample},
};

/// The route of a send that names none.
const CHAT: &str = "/v1/chat/completions";
/// The model every mock worker serves.
const MODEL: &str = "mock-model";
/// The header in which the gateway names the worker it sent a request to.
const ROUTED_WORKER: &str = "x-smg-routed-worker-id";
/// One token of a prompt the harness writes: a mock HTTP worker counts one
/// token for each word, and the word with its space is four bytes.
const PROMPT_TOKEN: &str = "tok ";
/// How long an answer may take. A request with no answer by then is one
/// the cell did not expect to wait.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);
/// The pause between two looks at a condition the script waits for.
const POLL: Duration = Duration::from_millis(50);
/// How long the workers may take to count the open requests of a step. A
/// worker counts a request when the request arrives.
const COUNT_TIMEOUT: Duration = Duration::from_secs(10);
/// The most of one event's data that is kept. An event of a stream the
/// harness asks for is far shorter.
const EVENT_KEPT: usize = 64 * 1024;
const EVENT_OVER: &str = "an event over 64 KiB";
/// The most of a field's name that is kept: enough to tell `data` apart.
const FIELD_KEPT: usize = 5;
/// The most of an open request's whole JSON answer that is read. A whole
/// answer holds every choice at once, so it may be far longer than an event.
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

/// One answer to a request of the harness.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Answer {
    /// The status, or 0 where no answer came: `body` then says why.
    pub status: u16,
    /// The headers, by their names in small letters.
    pub headers: BTreeMap<String, String>,
    /// The body.
    pub body: String,
    /// The cell's name of the worker that served the request: the worker
    /// the gateway names in the answer, or the worker a send went to itself.
    pub worker: Option<String>,
    /// From the request's start to the end of the answer's body.
    pub took_ms: u64,
}

impl Answer {
    /// The answer of a request that got none.
    fn none(why: String) -> Self {
        Self {
            body: why,
            ..Self::default()
        }
    }

    /// Whether an answer came at all.
    pub fn came(&self) -> bool {
        self.status != 0
    }

    /// The code in the body: `error.code` of an error's envelope.
    pub fn code(&self) -> Option<String> {
        let body: Value = serde_json::from_str(&self.body).ok()?;
        body["error"]["code"].as_str().map(str::to_string)
    }

    /// The answer in a few words, for a finding.
    pub fn in_short(&self) -> String {
        const WIDTH: usize = 160;
        let body: String = self.body.chars().take(WIDTH).collect();
        if self.status == 0 {
            format!("no answer ({body})")
        } else {
            format!("status {} ({body})", self.status)
        }
    }
}

/// What a cell's run saw.
#[derive(Debug, Default, Serialize)]
pub struct Seen {
    /// The answers to each send whose answers are read, by the send's name,
    /// in the order of its requests.
    pub answers: BTreeMap<String, Vec<Answer>>,
    /// How many requests of the gateway each worker says it received, by
    /// the worker's name. The harness's own requests to a worker are left
    /// out.
    pub received: BTreeMap<String, u64>,
    /// The gateway's metrics page once the script has ended.
    #[serde(skip)]
    pub metrics: Vec<Sample>,
}

/// Runs the cell's script against its bed.
pub async fn run(cell: &Cell, bed: &mut Bed, client: &Client) -> Result<Seen> {
    // The requests that stay open, and how many requests the script sent
    // each worker itself, each of them counted by that worker.
    let mut open = JoinSet::new();
    let mut own: BTreeMap<&str, u64> = BTreeMap::new();
    let mut seen = Seen::default();
    // The count of requests held before a held send, and the requests the
    // send holds: the `until` behind it waits for that count to rise.
    let mut held: Option<(f64, u64)> = None;
    for (index, step) in cell.script.iter().enumerate() {
        let at = || format!("step {} of the script", index + 1);
        match step {
            Step::Send(send) => {
                let requests = requests(send, bed, client).with_context(at)?;
                // What the workers this send's requests go to have counted
                // so far: the worker a send names, or all of them together.
                // A read send to the gateway is held against no count, and
                // reads none.
                let to = send.to.as_deref();
                let before = match (to, send.open && !send.held) {
                    (None, false) => 0,
                    _ => counted(bed, client, to).await.with_context(at)?,
                };
                let sent = u64::from(send.count);
                if send.held {
                    let page = page_beside(&mut open, client, bed).await.with_context(at)?;
                    held = Some((held_so_far(&page), sent));
                }
                if send.open {
                    for (number, request) in requests.into_iter().enumerate() {
                        open.spawn(held_open(send.name.clone(), number, request));
                    }
                    // The requests are on their way: each is counted when it
                    // arrives, and the step ends when all are. So nothing of
                    // this script is on its way behind a step: a worker's
                    // count that is read later holds every request sent
                    // before it, and one that rises over a later step rises
                    // by that step's own requests alone. Held requests reach
                    // a worker when the gateway lets them, so the cell reads
                    // no worker's count behind them; the `until` behind their
                    // step waits for the count of held requests to rise by
                    // their number.
                    if !send.held {
                        until_counted(bed, client, &mut open, to, before + sent, sent)
                            .await
                            .with_context(at)?;
                    }
                } else {
                    let mut answers = if send.at_once {
                        together(requests).await
                    } else {
                        in_turn(requests).await
                    };
                    for answer in &mut answers {
                        answer.worker = served_by(answer, send, bed);
                    }
                    seen.answers.insert(send.name.clone(), answers);
                }
                if let Some(worker) = to {
                    // The script's own share of that worker's count: what
                    // the count rose by over the step. Every answer of a
                    // read send is in, so the worker has counted what it
                    // counts of the requests. One it refused ahead of its
                    // generation route, as a body over its size limit, is
                    // none of them, and its answer is still read against
                    // the cell.
                    let now = counted(bed, client, to).await.with_context(at)?;
                    let rise = own_rise(worker, before, now, sent).with_context(at)?;
                    *own.entry(worker).or_default() += rise;
                }
            }
            Step::Wait(wait) => sleep(Duration::from_millis(wait.ms)).await,
            Step::StateLoad(state) => {
                let worker = bed.worker(&state.worker).with_context(at)?;
                let load = Value::Object(state.load.clone());
                bed.state_load(client, worker, &load)
                    .await
                    .with_context(at)?;
            }
            Step::Until(until) => match &until.condition {
                Condition::GatewayReads(want) => {
                    until_reads(want, until.within_ms, bed, client, &mut open)
                        .await
                        .with_context(at)?;
                }
                Condition::Metric(want) => {
                    let rise = held.take();
                    until_metric(want, until.within_ms, rise, bed, client, &mut open)
                        .await
                        .with_context(at)?;
                }
            },
        }
        bed.all_alive().with_context(at)?;
    }
    for worker in &bed.workers {
        let all = bed.received(client, worker).await?;
        let own = own.get(worker.name.as_str()).copied().unwrap_or(0);
        seen.received
            .insert(worker.name.clone(), gateways_share(&worker.name, all, own)?);
    }
    seen.metrics = page_beside(&mut open, client, bed).await?;
    end_open(&mut open).await?;
    Ok(seen)
}

/// Sends a request that stays open. Its answer is read to the end, a whole
/// event at a time, so that a streamed answer is not cut at its first
/// bytes. The request ends with the cell at the latest. One that ends by
/// itself with no answer, with a status that is no success, with its answer
/// cut, inside an event or short of its route's last event, or with an
/// event that is no JSON, states an error or is longer than is kept, is an
/// error that names it: a request that was
/// refused or that failed did not stand open, and no entry reads its
/// answer. An answer whose body is JSON is one whole answer, not a stream:
/// it is read up to `ANSWER_KEPT` bytes and held to the same error fields
/// as an event.
async fn held_open(name: String, number: usize, request: RequestBuilder) -> Result<()> {
    let ended = |how: &str| format!("`{name}`: open request {} ended with {how}", number + 1);
    let mut response = request.send().await.with_context(|| ended("no answer"))?;
    let status = response.status();
    ensure!(status.is_success(), ended(&format!("status {status}")));
    let cut = || ended("its answer cut");
    let path = response.url().path();
    let last = LAST_EVENTS.iter().find(|(route, _)| *route == path);
    let last = last.map(|(_, last)| *last);
    if is_json(&response) {
        let mut body = Vec::new();
        while let Some(part) = response.chunk().await.with_context(cut)? {
            ensure!(
                body.len() + part.len() <= ANSWER_KEPT,
                ended("an answer over 4 MiB")
            );
            body.extend_from_slice(&part);
        }
        let answer: Value =
            serde_json::from_slice(&body).with_context(|| ended("an answer that is no JSON"))?;
        ensure!(!fails(&answer), ended("an error answer"));
        return Ok(());
    }
    let (mut events, mut reached) = (Events::default(), false);
    while let Some(part) = response.chunk().await.with_context(cut)? {
        for byte in part {
            let whole = events.read(byte).map_err(|how| anyhow!(ended(how)))?;
            let Some(data) = whole else { continue };
            if data == DONE.as_bytes() {
                reached |= last == Some(Last::Done);
                continue;
            }
            let event: Value = serde_json::from_slice(&data)
                .map_err(|_| anyhow!(ended("an event that is no JSON")))?;
            ensure!(!fails(&event), ended("an error event"));
            reached |= matches!(last, Some(Last::OfType(kind)) if event["type"] == kind);
        }
    }
    ensure!(!events.begun(), cut());
    match last {
        Some(Last::Done) => ensure!(reached, ended(&format!("no `{DONE}` event"))),
        Some(Last::OfType(kind)) => ensure!(reached, ended(&format!("no `{kind}` event"))),
        None => {}
    }
    Ok(())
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
    /// No byte of it yet.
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

/// Whether an answer's body is JSON, by its content type.
fn is_json(response: &Response) -> bool {
    let kind = response.headers().get(CONTENT_TYPE);
    kind.and_then(|kind| kind.to_str().ok())
        .is_some_and(|kind| {
            kind.trim_start()
                .to_ascii_lowercase()
                .starts_with("application/json")
        })
}

/// Ends the requests that are still open, and fails for one that had ended
/// by itself with no answer, with a refusal or with its answer cut: it did
/// not stand open, as its cell counts on. A request that was answered to
/// its end is none. Every request is read here, so none ends unseen behind
/// the check. An answer that came within `END_GRACE` is read first.
async fn end_open(open: &mut JoinSet<Result<()>>) -> Result<()> {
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

/// What the workers have counted: the worker `to` names, or all of them
/// together.
async fn counted(bed: &Bed, client: &Client, to: Option<&str>) -> Result<u64> {
    let mut all = 0;
    for worker in &bed.workers {
        if to.is_none_or(|name| name == worker.name) {
            all += bed.received(client, worker).await?;
        }
    }
    Ok(all)
}

/// Waits until the workers have counted the open requests of a step: the
/// worker the send names, or, for a send to the gateway, the workers
/// together. A worker counts a generation request when it arrives, and a
/// request on another route never. An open request that has failed fails
/// the step at once: one that was refused reaches no worker. A request that
/// the gateway holds back reaches none either, and fails the step when the
/// time is up.
///
/// For a send to the gateway the sum counts on each request reaching one
/// worker, once. A request that the gateway tried again at a second worker
/// would be counted twice, and the wait could end with another request of
/// the step still on its way: so the bed holds the gateway of a cell with
/// such a send to one attempt a request. A request to a pair would be
/// counted twice as well, and no cell has a pair yet.
async fn until_counted(
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
    to: Option<&str>,
    at_least: u64,
    sent: u64,
) -> Result<()> {
    let deadline = Instant::now() + COUNT_TIMEOUT;
    let arrived = async {
        loop {
            // A failure read with the count fails the step, though the count was reached.
            let count = beside_open(open, counted(bed, client, to)).await??;
            while let Some(ended) = open.try_join_next() {
                ended??;
            }
            // A count read after the step's time does not end the wait.
            if count >= at_least && Instant::now() < deadline {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(COUNT_TIMEOUT, arrived).await {
        Ok(arrived) => arrived,
        Err(_) => bail!(
            "within {} s {} did not count the {sent} open requests of the step: a worker counts \
             generation requests alone, and one that the gateway holds back reaches none",
            COUNT_TIMEOUT.as_secs(),
            to.map_or_else(|| "the workers".to_string(), |name| format!("`{name}`"))
        ),
    }
}

/// What a send to a worker itself added to that worker's count: the rise
/// of the count over the step. No request of the gateway is on its way
/// then, so a count that fell, or that rose by more than the step sent,
/// holds a request of some other sender, and fails the run.
fn own_rise(worker: &str, before: u64, now: u64, sent: u64) -> Result<u64> {
    let rise = now.checked_sub(before).filter(|rise| *rise <= sent);
    rise.with_context(|| {
        format!(
            "`{worker}` counted {before} requests before a step that sent it {sent} itself, \
             and {now} after it"
        )
    })
}

/// The gateway's share of the requests a worker counted: all of them less
/// the script's own, each of which the worker had counted when its step
/// ended. A count below the script's own would hide requests of the
/// gateway, so it fails the run.
fn gateways_share(worker: &str, all: u64, own: u64) -> Result<u64> {
    all.checked_sub(own).with_context(|| {
        format!(
            "`{worker}` counts {all} requests, fewer than the {own} the script sent to it itself"
        )
    })
}

/// The requests of one send, ready to leave.
fn requests(send: &SendStep, bed: &Bed, client: &Client) -> Result<Vec<RequestBuilder>> {
    let target = match &send.to {
        Some(worker) => bed.worker(worker)?.url.as_str(),
        None => bed.gateway.as_str(),
    };
    let url = format!("{target}{}", send.path.as_deref().unwrap_or(CHAT));
    // A send that names its own content type sends that one alone: the
    // gateway reads the first value of a header that is written twice.
    let typed = send
        .headers
        .keys()
        .any(|name| name.eq_ignore_ascii_case(CONTENT_TYPE.as_str()));
    let requests = (0..send.count)
        .map(|number| {
            let body = match &send.body {
                Some(body) => filled(body, number, bed),
                None => chat(send.prompt_tokens),
            };
            let request = if typed {
                client.post(&url).body(body.to_string())
            } else {
                http::with_json(client.post(&url), &body)
            };
            send.headers.iter().fold(request, |request, (name, value)| {
                request.header(name, fill(value, Some(number), bed))
            })
        })
        .collect();
    Ok(requests)
}

/// The chat the harness writes for a send that states no body: a prompt of
/// `prompt_tokens` tokens, or of one word, and a short answer asked.
fn chat(prompt_tokens: Option<u32>) -> Value {
    let prompt = match prompt_tokens {
        Some(tokens) => PROMPT_TOKEN.repeat(tokens as usize),
        None => "hello".to_string(),
    };
    json!({
        "model": MODEL,
        "max_tokens": 4,
        "messages": [{ "role": "user", "content": prompt }],
    })
}

/// `text` with its placeholders filled: `${n}` with the request's number,
/// where the text is a request's own, and `${<worker>}` with the address
/// the gateway knows that worker by. A placeholder that names neither stays
/// as written.
pub fn fill(text: &str, number: Option<u32>, bed: &Bed) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("${") {
        let Some((name, behind)) = after.split_once('}') else {
            break;
        };
        out.push_str(before);
        match (number, bed.worker(name)) {
            (Some(number), _) if name == REQUEST_NUMBER => out.push_str(&number.to_string()),
            (_, Ok(worker)) => out.push_str(&worker.url),
            (_, Err(_)) => out.push_str(&format!("${{{name}}}")),
        }
        rest = behind;
    }
    out.push_str(rest);
    out
}

/// A body with the placeholders of its texts filled.
fn filled(body: &Value, number: u32, bed: &Bed) -> Value {
    match body {
        Value::String(text) => Value::String(fill(text, Some(number), bed)),
        Value::Array(items) => items.iter().map(|item| filled(item, number, bed)).collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(key, item)| (key.clone(), filled(item, number, bed)))
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) => body.clone(),
    }
}

/// Sends the requests one after another, each when the one before it was
/// answered.
async fn in_turn(requests: Vec<RequestBuilder>) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(requests.len());
    for request in requests {
        answers.push(answer(request).await);
    }
    answers
}

/// Sends the requests together. The answers stand in the requests' order.
async fn together(requests: Vec<RequestBuilder>) -> Vec<Answer> {
    let mut answers = vec![Answer::none("the request was not sent".to_string()); requests.len()];
    let mut sent = JoinSet::new();
    for (index, request) in requests.into_iter().enumerate() {
        sent.spawn(async move { (index, answer(request).await) });
    }
    while let Some(joined) = sent.join_next().await {
        if let Ok((index, answer)) = joined {
            if let Some(slot) = answers.get_mut(index) {
                *slot = answer;
            }
        }
    }
    answers
}

/// Sends one request and reads its answer to the end.
async fn answer(request: RequestBuilder) -> Answer {
    let start = Instant::now();
    let read = async {
        let response = request.timeout(ANSWER_TIMEOUT).send().await?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .map(|(name, value)| {
                let value = String::from_utf8_lossy(value.as_bytes()).into_owned();
                (name.as_str().to_string(), value)
            })
            .collect();
        let body = response.text().await?;
        Ok::<_, reqwest::Error>((status, headers, body))
    };
    let mut answer = match read.await {
        Ok((status, headers, body)) => Answer {
            status,
            headers,
            body,
            ..Answer::default()
        },
        Err(error) => Answer::none(format!("{:#}", anyhow::Error::from(error))),
    };
    answer.took_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    answer
}

/// The cell's name of the worker that served an answer.
fn served_by(answer: &Answer, send: &SendStep, bed: &Bed) -> Option<String> {
    match &send.to {
        Some(worker) => Some(worker.clone()),
        None => answer
            .headers
            .get(ROUTED_WORKER)
            .and_then(|routed| bed.name_of(routed))
            .map(str::to_string),
    }
}

/// Waits until the gateway's last read of a worker's load report is the
/// one the step names.
async fn until_reads(
    want: &LoadRead,
    within_ms: u64,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let worker = bed.worker(&want.worker)?.clone();
    let mut last = None;
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    // The step's time bounds every read and every pause: a report read
    // after it does not end the wait.
    let reads = async {
        loop {
            last = beside_open(open, bed.load_read(client, &worker)).await??;
            if last.is_some_and(|load| holds(want, load)) && Instant::now() < deadline {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => {
            let last = last.map_or_else(
                || "no report".to_string(),
                |load| format!("{} running and {} waiting", load.running, load.waiting),
            );
            bail!(
                "within {} ms the gateway did not read the report the step names of `{}`: it last read {last}",
                within_ms,
                want.worker
            )
        }
    }
}

/// The count of requests ever held, over every admission and band: it
/// rises once for each request at its hold, and never falls.
const EVER_HELD: &str = "smg_policy_admission_requests_total";

/// What [`EVER_HELD`] reads on a page, with no sample read as none held.
fn held_so_far(page: &[Sample]) -> f64 {
    let held = BTreeMap::from([("result".to_string(), "held".to_string())]);
    metrics::sum(page, EVER_HELD, &held).unwrap_or(0.0)
}

/// Drives `work` to its end while the open requests end beside it: one
/// that failed ends the wait with its error, and one that ended well
/// neither stops nor restarts `work`.
async fn beside_open<T>(
    open: &mut JoinSet<Result<()>>,
    work: impl Future<Output = T>,
) -> Result<T> {
    tokio::pin!(work);
    loop {
        select! {
            biased;
            Some(ended) = open.join_next() => ended??,
            done = &mut work => return Ok(done),
        }
    }
}

/// The gateway's metrics page, read beside the open requests.
async fn page_beside(
    open: &mut JoinSet<Result<()>>,
    client: &Client,
    bed: &Bed,
) -> Result<Vec<Sample>> {
    let page = beside_open(open, http::get_text(client, &bed.metrics)).await??;
    Ok(metrics::parse(&page))
}

/// Waits until a series of the gateway's metrics page holds the value the
/// step names. Behind a held send it first waits for [`EVER_HELD`] to rise
/// by the send's requests from what it read before them (`rise`), and reads
/// the series on later pages alone. An open request that has failed fails
/// the step at once.
async fn until_metric(
    want: &Metric,
    within_ms: u64,
    mut rise: Option<(f64, u64)>,
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
) -> Result<()> {
    let within = Duration::from_millis(within_ms);
    let deadline = Instant::now() + within;
    let mut last = None;
    let reads = async {
        loop {
            let page = page_beside(open, client, bed).await?;
            // A page renders the held gauge before the counts, so the page
            // that first counts the requests held may show them in no queue
            // yet: the condition is read on later pages alone.
            if let Some((before, held)) = rise {
                let now = held_so_far(&page);
                if now >= before + held as f64 {
                    rise = None;
                    last = None;
                    continue;
                }
                last = Some(format!(
                    "{EVER_HELD}{{result=\"held\"}} read {before} before the {held} held \
                     requests of the step before, and {now} now"
                ));
            } else {
                last = metrics::series(want, &page, &|text| fill(text, None, bed));
                if last.is_none() && Instant::now() < deadline {
                    return Ok::<(), anyhow::Error>(());
                }
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(within, reads).await {
        Ok(read) => read,
        Err(_) => bail!(
            "within {within_ms} ms {}",
            last.unwrap_or_else(|| "the series did not hold".to_string())
        ),
    }
}

/// Whether a load is the one a step waits for.
fn holds(want: &LoadRead, load: Load) -> bool {
    want.running.is_none_or(|bound| bound.holds(load.running))
        && want.waiting.is_none_or(|bound| bound.holds(load.waiting))
}

#[cfg(test)]
#[path = "../tests/unit/script/tests.rs"]
mod tests;
