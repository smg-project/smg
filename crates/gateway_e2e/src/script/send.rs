//! The `send` step: its requests built and sent, then read whole or left
//! open, and counted by the workers they reach.

use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use serde_json::{json, Value};
use tokio::{task::JoinSet, time::sleep};

use super::{
    beside_open, fill, held_so_far, merge_failure, observe, open::held_open, page_beside, Answer,
    Failure, OpenEnded, Seen, CHAT, POLL,
};
use crate::{bed::Bed, cell::SendStep, http};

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

/// Sends a step's requests: read whole into `seen`, or left open in `open`
/// until the workers have counted them. A held send waits for no count: it
/// leaves in `held` the count of requests held before it, and how many it sends.
#[expect(
    clippy::too_many_arguments,
    reason = "the step mutates the script's open set, direct counts, held mark and seen answers"
)]
pub(super) async fn run<'a>(
    send: &'a SendStep,
    bed: &mut Bed,
    client: &Client,
    started: Instant,
    open: &mut JoinSet<Result<(), Failure>>,
    open_ended: &OpenEnded,
    own: &mut BTreeMap<&'a str, u64>,
    held: &mut Option<(f64, u64)>,
    seen: &mut Seen,
) -> Result<(), Failure> {
    let requests = requests(send, bed, client).map_err(Failure::Harness)?;
    // What the workers this send's requests go to have counted
    // so far: the worker a send names, or all of them together.
    // A read send to the gateway is held against no count, and
    // reads none.
    let to = send.to.as_deref();
    let before = match (to, send.open && !send.held) {
        (None, false) => 0,
        _ => counted(bed, client, to).await.map_err(Failure::Harness)?,
    };
    let sent = u64::from(send.count);
    if send.held {
        let via = send.via.as_ref().and_then(Option::as_deref);
        let page = page_beside(open, client, bed, via).await?;
        *held = Some((held_so_far(&page), sent));
    }
    if send.open {
        let to_gateway = to.is_none();
        open_ended
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(send.name.clone(), vec![None; send.count as usize]);
        for (number, request) in requests.into_iter().enumerate() {
            let name = send.name.clone();
            let ended = Arc::clone(open_ended);
            open.spawn(async move {
                held_open(name.clone(), number, request)
                    .await
                    .map_err(|error| {
                        if to_gateway {
                            Failure::Behavior(error)
                        } else {
                            Failure::Harness(error)
                        }
                    })?;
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
            until_counted(bed, client, open, to, before + sent, sent).await?;
        }
    } else {
        let mut answers = if send.at_once.together() {
            together(requests, started).await
        } else {
            in_turn(requests, started).await
        };
        if let Some(worker) = to {
            if let Some((index, failed)) = answers
                .iter()
                .enumerate()
                .find(|(_, answer)| !answer.came())
            {
                return Err(Failure::Harness(anyhow!(
                    "`{}`: request {} to `{worker}` got {}",
                    send.name,
                    index + 1,
                    failed.in_short()
                )));
            }
        }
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
        let now = counted(bed, client, to).await.map_err(Failure::Harness)?;
        let rise = own_rise(worker, before, now, sent).map_err(Failure::Harness)?;
        *own.entry(worker).or_default() += rise;
    }
    Ok(())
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
    open: &mut JoinSet<Result<(), Failure>>,
    to: Option<&str>,
    at_least: u64,
    sent: u64,
) -> Result<(), Failure> {
    until_counted_within(bed, client, open, to, at_least, sent, COUNT_TIMEOUT).await
}

async fn until_counted_within(
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<(), Failure>>,
    to: Option<&str>,
    at_least: u64,
    sent: u64,
    within: Duration,
) -> Result<(), Failure> {
    let deadline = tokio::time::Instant::now() + within;
    let mut observed = false;
    loop {
        // A failure read with the count fails the step, though the count was reached.
        let count = observe(
            open,
            (!observed).then_some(deadline),
            "reading worker counts",
            counted(bed, client, to),
        )
        .await?;
        let in_time = tokio::time::Instant::now() < deadline;
        let mut failed = Ok(());
        while let Some(ended) = open.try_join_next() {
            let ended = ended
                .map_err(|error| Failure::Harness(error.into()))
                .and_then(|ended| ended);
            merge_failure(&mut failed, ended);
        }
        if !in_time && !observed && matches!(failed, Err(Failure::Behavior(_))) {
            return Err(Failure::Harness(anyhow!(
                "no worker count read finished within {within:?}"
            )));
        }
        failed?;
        if count >= at_least {
            if in_time {
                return Ok(());
            }
            return Err(Failure::Harness(anyhow!(
                "worker counts reached {count} only on a read that ended after {within:?}"
            )));
        }
        bed.all_alive().map_err(Failure::Harness)?;
        if !in_time {
            if observed {
                break;
            }
            return Err(Failure::Harness(anyhow!(
                "no worker count read finished within {within:?}"
            )));
        }
        observed = true;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        beside_open(open, sleep(POLL.min(remaining))).await?;
        if tokio::time::Instant::now() >= deadline {
            break;
        }
    }
    let error = anyhow!(
        "within {} s {} did not count the {sent} open requests of the step: a worker counts \
         generation requests alone, and one that the gateway holds back reaches none",
        within.as_secs(),
        to.map_or_else(|| "the workers".to_string(), |name| format!("`{name}`"))
    );
    if to.is_none() {
        Err(Failure::Behavior(error))
    } else {
        Err(Failure::Harness(error))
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

/// The requests of one send, ready to leave.
fn requests(send: &SendStep, bed: &Bed, client: &Client) -> Result<Vec<RequestBuilder>> {
    let target = match &send.to {
        Some(worker) => bed.worker(worker)?.url.as_str(),
        None => bed.gateway(send.via.clone().flatten().as_deref())?,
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
            let body = request_body(send, number, &|text, n| fill(text, Some(n), bed));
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

/// A body with the placeholders of its texts filled.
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

/// Sends the requests one after another, each when the one before it was
/// answered.
async fn in_turn(requests: Vec<RequestBuilder>, started: Instant) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(requests.len());
    for request in requests {
        answers.push(answer(request, started).await);
    }
    answers
}

/// Sends the requests together. The answers stand in the requests' order.
async fn together(requests: Vec<RequestBuilder>, started: Instant) -> Vec<Answer> {
    let mut answers = vec![Answer::none("the request was not sent".to_string()); requests.len()];
    let mut sent = JoinSet::new();
    for (index, request) in requests.into_iter().enumerate() {
        sent.spawn(async move { (index, answer(request, started).await) });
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
async fn answer(request: RequestBuilder, started: Instant) -> Answer {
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
            status,
            headers,
            body,
            ..Answer::default()
        },
        Err(error) => Answer::none(format!("{:#}", anyhow::Error::from(error))),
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
