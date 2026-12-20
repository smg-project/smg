//! The `send` step: its requests built and sent, then read whole or left
//! open, and counted by the workers they reach.

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use serde_json::{json, Value};
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{
    beside_open, fill, held_so_far,
    open::{held_open, Outcome},
    page_beside, Answer, OpenEnded, Seen, CHAT, POLL,
};
use crate::{
    bed::Bed,
    cell::{Role, SendStep},
    http,
    receipts::{Receipts, REQUEST_ID_HEADER},
};

/// The model every mock worker serves.
pub(crate) const MODEL: &str = "mock-model";
/// The header in which the gateway names the worker it sent a request to.
pub(crate) const ROUTED_WORKER: &str = "x-smg-routed-worker-id";
/// One token of a prompt the harness writes: a mock HTTP worker counts one
/// token for each word, and the word with its space is four bytes.
const PROMPT_TOKEN: &str = "tok ";
/// How long an answer may take. A request with no answer by then is one
/// the cell did not expect to wait.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);
/// How long the workers may take to count the open requests of a step. A
/// worker counts a request when the request arrives.
const COUNT_TIMEOUT: Duration = Duration::from_secs(10);

pub(super) struct State<'a, 'b> {
    pub(super) started: Instant,
    pub(super) open: &'b mut JoinSet<Result<()>>,
    pub(super) open_ended: &'b OpenEnded,
    pub(super) own: &'b mut BTreeMap<&'a str, u64>,
    pub(super) held: &'b mut Option<(f64, u64)>,
    pub(super) seen: &'b mut Seen,
    pub(super) id_headers: &'b [String],
}

/// Sends a step's requests: read whole into `seen`, or left open in `open`
/// until the workers have counted them. A held send waits for no count: it
/// leaves in `held` the count of requests held before it, and how many it sends.
pub(super) async fn run<'a>(
    send: &'a SendStep,
    bed: &mut Bed,
    client: &Client,
    state: &mut State<'a, '_>,
) -> Result<()> {
    // The count so far of the workers this send reaches: the worker it names, or all together.
    // A read send to the gateway is held against no count, and reads none.
    let to = send.to.as_deref();
    let target = CountTarget::of(to, bed);
    let before = match (to, send.open && !send.held) {
        (None, false) => (0, 0),
        _ => counted(bed, client, target).await?,
    };
    let sent = u64::from(send.count);
    if send.held {
        let via = send.via.as_ref().and_then(Option::as_deref);
        let page = page_beside(state.open, client, bed, via).await?;
        *state.held = Some((held_so_far(&page), sent));
    }
    let requests = requests(
        send,
        state.id_headers,
        bed,
        client,
        &mut state.seen.receipts,
    )?;
    if send.open {
        state
            .open_ended
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(send.name.clone(), vec![None; send.count as usize]);
        let started = state.started;
        let cancel = send.cancel.flatten();
        let ends = send.ends.as_ref().and_then(Option::as_deref).unwrap_or(&[]);
        let pre_dispatch = Arc::new(AtomicU64::new(0));
        let to_gateway = send.to.is_none();
        for (number, (_, request)) in requests.into_iter().enumerate() {
            let name = send.name.clone();
            let ended = Arc::clone(state.open_ended);
            let pre_dispatch = Arc::clone(&pre_dispatch);
            let ends = ends.to_vec();
            state.open.spawn(async move {
                let outcome = held_open(name.clone(), number, request, cancel, ends).await?;
                if to_gateway && outcome == Outcome::PreDispatch {
                    pre_dispatch.fetch_add(1, Ordering::Release);
                }
                let at = started.elapsed();
                if let Some(slot) = ended
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_mut(&name)
                    .and_then(|slots| slots.get_mut(number))
                {
                    *slot = Some(at);
                }
                Ok(())
            });
        }
        // Each request is counted when it arrives, and the step ends when all are: so nothing of
        // this script is on its way behind a step. A worker's count read later holds every
        // request sent before it, and one that rises over a later step rises by that step's own
        // requests alone. Held requests reach a worker when the gateway lets them, so the cell
        // reads no worker's count behind them; the `until` behind their step waits for the
        // count of held requests to rise by their number.
        if !send.held {
            until_counted(bed, client, state.open, target, before, sent, &pre_dispatch).await?;
        }
    } else {
        let mut answers = if send.at_once.together() {
            together(requests, state.started).await
        } else {
            in_turn(requests, state.started).await
        };
        for (number, answer) in answers.iter_mut().enumerate() {
            if send.to.is_none() && answer.came() {
                if let Some(echoed) = answer.headers.get(REQUEST_ID_HEADER) {
                    if let Ok(number) = u32::try_from(number) {
                        state.seen.receipts.rebind(&send.name, number, echoed);
                    }
                }
            }
            answer.worker = served_by(answer, send, bed);
        }
        state.seen.answers.insert(send.name.clone(), answers);
    }
    if let Some(worker) = to {
        // The script's own share of that worker's count: its rise over the step. Every answer of
        // a read send is in, so the worker has counted what it counts of the requests. One it
        // refused ahead of its generation route, as a body over its size limit, is none of
        // them, and its answer is still read against the cell.
        let now = counted(bed, client, target).await?;
        let rise = own_rise(worker, before.0, now.0, sent)?;
        *state.own.entry(worker).or_default() += rise;
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum CountTarget<'a> {
    Worker(&'a str),
    SingleFleet,
    PairFleet,
}

impl<'a> CountTarget<'a> {
    fn of(to: Option<&'a str>, bed: &Bed) -> Self {
        match to {
            Some(worker) => Self::Worker(worker),
            None if bed
                .workers
                .iter()
                .any(|worker| worker.role() != Role::Single) =>
            {
                Self::PairFleet
            }
            None => Self::SingleFleet,
        }
    }

    fn reached(self, before: (u64, u64), now: (u64, u64), sent: u64) -> bool {
        match self {
            Self::Worker(_) | Self::SingleFleet => now.0 >= before.0 + sent,
            Self::PairFleet => now.0 >= before.0 + sent && now.1 >= before.1 + sent,
        }
    }

    fn describe(self) -> String {
        match self {
            Self::Worker(name) => format!("`{name}`"),
            Self::SingleFleet => "the workers".to_string(),
            Self::PairFleet => "the prefill and decode workers".to_string(),
        }
    }
}

/// What the workers have counted: the worker `target` names, every worker
/// together on a single bed, or the prefill and decode totals apart on a
/// disaggregated bed.
async fn counted(bed: &Bed, client: &Client, target: CountTarget<'_>) -> Result<(u64, u64)> {
    let mut primary = 0;
    let mut secondary = 0;
    for worker in &bed.workers {
        match target {
            CountTarget::Worker(name) if name == worker.name => {
                primary += bed.received(client, worker).await?;
            }
            CountTarget::SingleFleet => {
                primary += bed.received(client, worker).await?;
            }
            CountTarget::PairFleet => match worker.role() {
                Role::Prefill => primary += bed.received(client, worker).await?,
                Role::Decode => secondary += bed.received(client, worker).await?,
                Role::Single | Role::Encode => {}
            },
            CountTarget::Worker(_) => {}
        }
    }
    Ok((primary, secondary))
}

/// Waits until the workers have counted the open requests of a step: the worker the send names,
/// all workers on a regular bed, or both sides on a disaggregated bed. A worker counts a
/// generation request when it arrives, and a request on another route never. An open request
/// that has failed fails the step at once: one that was refused reaches no worker. A request
/// that the gateway holds back reaches none either, and fails the step when the time is up.
///
/// For a send to the gateway the count assumes each request reaches one worker per side, once:
/// so the bed holds the gateway of a cell with such a send to one attempt a request.
async fn until_counted(
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
    target: CountTarget<'_>,
    before: (u64, u64),
    sent: u64,
    pre_dispatch: &AtomicU64,
) -> Result<()> {
    let deadline = Instant::now() + COUNT_TIMEOUT;
    let arrived = async {
        loop {
            // A failure read with the count fails the step, though the count was reached.
            let count = beside_open(open, counted(bed, client, target)).await??;
            while let Some(ended) = open.try_join_next() {
                ended??;
            }
            let needed = sent.saturating_sub(pre_dispatch.load(Ordering::Acquire));
            // A count read after the step's time does not end the wait.
            if target.reached(before, count, needed) && Instant::now() < deadline {
                return Ok::<(), anyhow::Error>(());
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(COUNT_TIMEOUT, arrived).await {
        Ok(arrived) => arrived,
        Err(_) => {
            let needed = sent.saturating_sub(pre_dispatch.load(Ordering::Acquire));
            bail!(
                "within {} s {} did not count the {needed} open requests of the step: a worker counts \
                 generation requests alone, and one that the gateway holds back reaches none",
                COUNT_TIMEOUT.as_secs(),
                target.describe()
            )
        }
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

/// The requests of one send, each paired with its request ID, ready to leave.
fn requests(
    send: &SendStep,
    id_headers: &[String],
    bed: &Bed,
    client: &Client,
    receipts: &mut Receipts,
) -> Result<Vec<(String, RequestBuilder)>> {
    let (target, via) = match &send.to {
        Some(worker) => (bed.worker(worker)?.url.as_str(), None),
        None => {
            let requested = send.via.as_ref().and_then(Option::as_deref);
            let url = bed.gateway(requested)?;
            let name = requested
                .map(str::to_string)
                .or_else(|| bed.gateway_names().into_iter().next());
            (url, name)
        }
    };
    let url = format!("{target}{}", send.path.as_deref().unwrap_or(CHAT));
    // A send that names its own content type sends that one alone: the
    // gateway reads the first value of a header that is written twice.
    let typed = send
        .headers
        .keys()
        .any(|name| name.eq_ignore_ascii_case(CONTENT_TYPE.as_str()));
    let explicit_id = send
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(REQUEST_ID_HEADER))
        .map(|(_, value)| value.as_str());
    let selected_id = send
        .to
        .is_none()
        .then(|| crate::cell::selected_request_id_header(send, id_headers))
        .flatten();
    let requests = (0..send.count)
        .map(|number| {
            let body = request_body(send, number, &|text, n| fill(text, Some(n), bed));
            let rid = body.get("rid").and_then(Value::as_str);
            let filled_id = explicit_id.map(|value| fill(value, Some(number), bed));
            let id = receipts.issue(
                &send.name,
                number,
                send.to.as_deref(),
                send.open,
                filled_id.as_deref(),
                rid,
            );
            if let Some(via) = via.as_deref() {
                receipts.set_via(&send.name, number, Some(via));
            }
            let selected = match selected_id {
                Some(crate::cell::SelectedRequestId::Known { name, value })
                    if !name.eq_ignore_ascii_case(REQUEST_ID_HEADER) =>
                {
                    Some(fill(value, Some(number), bed))
                }
                Some(crate::cell::SelectedRequestId::Transport(name)) => {
                    transport_header_value(name, &url, &body)
                }
                _ => None,
            };
            if let Some(selected) = selected {
                if crate::receipts::is_acceptable_inbound_id(&selected) {
                    receipts.rebind(&send.name, number, &selected);
                }
            }
            let request = if typed {
                client.post(&url).body(body.to_string())
            } else {
                http::with_json(client.post(&url), &body)
            };
            let request = send.headers.iter().fold(request, |request, (name, value)| {
                request.header(name, fill(value, Some(number), bed))
            });
            let request = if filled_id.is_none() {
                request.header(REQUEST_ID_HEADER, &id)
            } else {
                request
            };
            (id, request)
        })
        .collect();
    Ok(requests)
}

/// The HTTP/1.1 transport header value reqwest writes on the wire for `name`.
fn transport_header_value(name: &str, url: &str, body: &Value) -> Option<String> {
    if name.eq_ignore_ascii_case("content-length") {
        return Some(body.to_string().len().to_string());
    }
    if name.eq_ignore_ascii_case("host") {
        let parsed = reqwest::Url::parse(url).ok()?;
        let host = parsed.host_str()?;
        return Some(match parsed.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_string(),
        });
    }
    None
}

/// The JSON body of request `number` of `send`, ready to serialize.
pub(crate) fn request_body(
    send: &SendStep,
    number: u32,
    fill: &dyn Fn(&str, u32) -> String,
) -> Value {
    match &send.body {
        Some(body) => filled_with(body, number, fill),
        None => chat(send.prompt_tokens),
    }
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

#[cfg(test)]
fn filled(body: &Value, number: u32, bed: &Bed) -> Value {
    filled_with(body, number, &|text, n| fill(text, Some(n), bed))
}

fn filled_with(body: &Value, number: u32, fill: &dyn Fn(&str, u32) -> String) -> Value {
    match body {
        Value::String(text) => Value::String(fill(text, number)),
        Value::Array(items) => items
            .iter()
            .map(|item| filled_with(item, number, fill))
            .collect(),
        Value::Object(fields) => fields
            .iter()
            .map(|(key, item)| (key.clone(), filled_with(item, number, fill)))
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) => body.clone(),
    }
}

/// Sends the requests one after another, each when the one before it was answered.
async fn in_turn(requests: Vec<(String, RequestBuilder)>, started: Instant) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(requests.len());
    for (id, request) in requests {
        answers.push(answer(id, request, started).await);
    }
    answers
}

/// Sends the requests together. The answers stand in the requests' order.
async fn together(requests: Vec<(String, RequestBuilder)>, started: Instant) -> Vec<Answer> {
    let mut answers = vec![Answer::none("the request was not sent".to_string()); requests.len()];
    let mut sent = JoinSet::new();
    for (index, (id, request)) in requests.into_iter().enumerate() {
        sent.spawn(async move { (index, answer(id, request, started).await) });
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
async fn answer(id: String, request: RequestBuilder, started: Instant) -> Answer {
    let start = Instant::now();
    let sent_at = start.saturating_duration_since(started);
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
            id,
            status,
            headers,
            body,
            ..Answer::default()
        },
        Err(error) => Answer {
            id,
            ..Answer::none(format!("{:#}", anyhow::Error::from(error)))
        },
    };
    let now = Instant::now();
    answer.took_ms =
        u64::try_from(now.saturating_duration_since(start).as_millis()).unwrap_or(u64::MAX);
    answer.sent_at = sent_at;
    answer.ended_at = now.saturating_duration_since(started);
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

#[cfg(test)]
#[path = "../../tests/unit/script/send/tests.rs"]
mod tests;
