//! The `send` step: requests of the harness, each read to its answer, or left
//! open until the workers have counted them.

use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use serde_json::{json, Value};
use tokio::{
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{beside_open, counted, fill, Answer, POLL};
use crate::{bed::Bed, cell::SendStep, http};

/// The route of a send that names none.
pub(super) const CHAT: &str = "/v1/chat/completions";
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
/// How long the workers may take to count the open requests of a step. A
/// worker counts a request when the request arrives.
const COUNT_TIMEOUT: Duration = Duration::from_secs(10);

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
pub(super) async fn until_counted(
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
pub(super) fn own_rise(worker: &str, before: u64, now: u64, sent: u64) -> Result<u64> {
    let rise = now.checked_sub(before).filter(|rise| *rise <= sent);
    rise.with_context(|| {
        format!(
            "`{worker}` counted {before} requests before a step that sent it {sent} itself, \
             and {now} after it"
        )
    })
}

/// The requests of one send, ready to leave.
pub(super) fn requests(send: &SendStep, bed: &Bed, client: &Client) -> Result<Vec<RequestBuilder>> {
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
pub(super) async fn in_turn(requests: Vec<RequestBuilder>) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(requests.len());
    for request in requests {
        answers.push(answer(request).await);
    }
    answers
}

/// Sends the requests together. The answers stand in the requests' order.
pub(super) async fn together(requests: Vec<RequestBuilder>) -> Vec<Answer> {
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
pub(super) fn served_by(answer: &Answer, send: &SendStep, bed: &Bed) -> Option<String> {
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
