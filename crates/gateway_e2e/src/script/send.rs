use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::{header::CONTENT_TYPE, Client, RequestBuilder};
use serde_json::{json, Value};
use tokio::{
    select,
    sync::watch,
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{
    beside_open, fill, held_so_far, is_cut,
    open::{held_open, ListedEnding, Outcome},
    page_beside, rebind_open_echoed, Answer, OpenEchoed, OpenEnded, OpenListed, Seen, CHAT, POLL,
};
use crate::{
    bed::Bed,
    cell::{Role, SendStep},
    http,
    receipts::{is_acceptable_inbound_id, Receipts, REQUEST_ID_HEADER},
};

struct OpenCorrelation<'a> {
    send_name: &'a str,
    receipts: &'a mut Receipts,
    open_echoed: &'a OpenEchoed,
    listed: &'a Mutex<Vec<(u32, ListedEnding)>>,
}

pub(crate) const MODEL: &str = "mock-model";
pub(crate) const ROUTED_WORKER: &str = "x-smg-routed-worker-id";
/// A mock HTTP worker counts one token for each word, and the word with its space is four bytes.
const PROMPT_TOKEN: &str = "tok ";
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);
const COUNT_TIMEOUT: Duration = Duration::from_secs(10);

pub(super) struct State<'a, 'b> {
    pub(super) started: Instant,
    pub(super) open: &'b mut JoinSet<Result<()>>,
    pub(super) open_ended: &'b OpenEnded,
    pub(super) open_echoed: &'b OpenEchoed,
    pub(super) open_listed: &'b OpenListed,
    pub(super) own: &'b mut BTreeMap<&'a str, u64>,
    pub(super) held: &'b mut Option<(f64, u64)>,
    pub(super) seen: &'b mut Seen,
    pub(super) id_headers: &'b [String],
    pub(super) kill: Option<(Arc<AtomicBool>, watch::Receiver<bool>)>,
}

pub(super) async fn until_killed<T>(
    work: impl Future<Output = Result<T>>,
    killing: Arc<AtomicBool>,
    mut reaped: watch::Receiver<bool>,
) -> Result<Option<T>> {
    select! {
        biased;
        res = work => match res {
            Ok(val) => Ok(Some(val)),
            Err(err) if is_cut(&err) && killing.load(Ordering::Acquire) => Ok(None),
            Err(err) => Err(err),
        },
        Ok(_) = reaped.wait_for(|&done| done) => Ok(None),
    }
}

pub(super) async fn run<'a>(
    send: &'a SendStep,
    bed: &mut Bed,
    client: &Client,
    state: &mut State<'a, '_>,
) -> Result<()> {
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
    if !send.open
        && !send.at_once.together()
        && send.to.is_none()
        && bed.workers.iter().any(|w| w.role() == Role::Encode)
    {
        return run_in_turn_encodes(send, bed, client, state).await;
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
        let listed = Arc::new(Mutex::new(Vec::<(u32, ListedEnding)>::new()));
        let to_gateway = send.to.is_none();
        for (number, (_, request)) in requests.into_iter().enumerate() {
            let (name, ended, listed, ends) = (
                send.name.clone(),
                Arc::clone(state.open_ended),
                Arc::clone(&listed),
                ends.to_vec(),
            );
            let echoed = to_gateway.then(|| Arc::clone(state.open_echoed));
            let track_listed = (to_gateway && !send.held).then(|| Arc::clone(state.open_listed));
            let kill = state.kill.clone();
            state.open.spawn(async move {
                let outcome = match kill {
                    Some((killing, reaped)) => {
                        until_killed(
                            held_open(name.clone(), number, request, cancel, ends, echoed),
                            killing,
                            reaped,
                        )
                        .await
                    }
                    None => held_open(name.clone(), number, request, cancel, ends, echoed)
                        .await
                        .map(Some),
                }?;
                if let Some(outcome) = outcome {
                    if let (true, Outcome::Listed(ending)) = (to_gateway, outcome) {
                        listed
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push((number as u32, ending));
                        if let Some(all) = track_listed {
                            all.lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .push((name.clone(), number as u32));
                        }
                    }
                    let at = started.elapsed();
                    if let Some(slot) = ended
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .get_mut(&name)
                        .and_then(|slots| slots.get_mut(number))
                    {
                        *slot = Some(slot.map_or(at, |prev| prev.min(at)));
                    }
                }
                Ok(())
            });
        }
        // Each request is counted when it arrives, and the step ends when all are; held requests
        // reach a worker when the gateway lets them, so no worker count is read behind them.
        if !send.held {
            let mut corr = OpenCorrelation {
                send_name: &send.name,
                receipts: &mut state.seen.receipts,
                open_echoed: state.open_echoed,
                listed: &listed,
            };
            let snap =
                until_counted(bed, client, state.open, target, before, sent, &mut corr).await?;
            if to_gateway {
                let r = &state.seen.receipts;
                let pre = snap
                    .iter()
                    .filter(|(n, e)| {
                        e.pre_admission
                            && r.correlation_of(&send.name, *n).is_ok_and(<[_]>::is_empty)
                    })
                    .count() as u64;
                state
                    .seen
                    .open_admitted
                    .insert(send.name.clone(), sent.saturating_sub(pre));
            }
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

    #[cfg(test)]
    fn reached(self, before: (u64, u64), now: (u64, u64), sent: u64) -> bool {
        self.reached_sides(before, now, (sent, sent))
    }

    fn reached_sides(self, before: (u64, u64), now: (u64, u64), needed: (u64, u64)) -> bool {
        match self {
            Self::Worker(_) | Self::SingleFleet => now.0 >= before.0 + needed.0,
            Self::PairFleet => now.0 >= before.0 + needed.0 && now.1 >= before.1 + needed.1,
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

fn timeout_target(target: CountTarget<'_>, needed: (u64, u64)) -> String {
    match target {
        CountTarget::PairFleet => {
            format!("{} prefill and {} decode open requests", needed.0, needed.1)
        }
        CountTarget::Worker(_) | CountTarget::SingleFleet => {
            format!("the {} open requests", needed.0)
        }
    }
}

fn needed_after_ended(
    bed: &Bed,
    send_name: &str,
    target: CountTarget<'_>,
    sent: u64,
    ended: &[(u32, ListedEnding)],
    receipts: &Receipts,
) -> Result<(u64, u64)> {
    let (mut p_skip, mut s_skip) = (0_u64, 0_u64);
    for (n, _) in ended {
        let got = receipts.correlation_of(send_name, *n).map_err(|why| {
            anyhow!(
                "`{send_name}`: cannot match ended open request {} to worker receipts: {why}",
                n + 1
            )
        })?;
        let on = |role| {
            got.iter().any(|r| {
                bed.workers
                    .iter()
                    .any(|w| w.name == r.worker && w.role() == role)
            })
        };
        match target {
            CountTarget::SingleFleet if got.is_empty() => p_skip += 1,
            CountTarget::PairFleet => {
                p_skip += u64::from(!on(Role::Prefill));
                s_skip += u64::from(!on(Role::Decode));
            }
            CountTarget::Worker(_) | CountTarget::SingleFleet => {}
        }
    }
    Ok((sent.saturating_sub(p_skip), sent.saturating_sub(s_skip)))
}

/// For a send to the gateway the count assumes each request reaches one worker per side, once, so
/// the bed holds the gateway of such a cell to one attempt a request.
async fn until_counted(
    bed: &mut Bed,
    client: &Client,
    open: &mut JoinSet<Result<()>>,
    target: CountTarget<'_>,
    before: (u64, u64),
    sent: u64,
    corr: &mut OpenCorrelation<'_>,
) -> Result<Vec<(u32, ListedEnding)>> {
    let deadline = Instant::now() + COUNT_TIMEOUT;
    let mut last_needed = (sent, sent);
    let arrived = async {
        loop {
            // A failure read with the count fails the step, though the count was reached.
            let count = beside_open(open, counted(bed, client, target)).await??;
            while let Some(ended) = open.try_join_next() {
                ended??;
            }
            let snap = corr
                .listed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let needed = if snap.is_empty() {
                (sent, sent)
            } else {
                rebind_open_echoed(corr.open_echoed, corr.receipts);
                let (records, collected) = beside_open(open, bed.collect_receipts(client)).await?;
                collected?;
                corr.receipts.ingest(records);
                needed_after_ended(bed, corr.send_name, target, sent, &snap, corr.receipts)?
            };
            last_needed = needed;
            // A count read after the step's time does not end the wait.
            if target.reached_sides(before, count, needed) && Instant::now() < deadline {
                return Ok::<Vec<(u32, ListedEnding)>, anyhow::Error>(snap);
            }
            bed.all_alive()?;
            beside_open(open, sleep(POLL)).await?;
        }
    };
    match timeout(COUNT_TIMEOUT, arrived).await {
        Ok(arrived) => arrived,
        Err(_) => bail!(
            "within {} s {} did not count {} of the step: a worker counts \
             generation requests alone, and one that the gateway holds back reaches none",
            COUNT_TIMEOUT.as_secs(),
            target.describe(),
            timeout_target(target, last_needed)
        ),
    }
}

fn own_rise(worker: &str, before: u64, now: u64, sent: u64) -> Result<u64> {
    let rise = now.checked_sub(before).filter(|rise| *rise <= sent);
    rise.with_context(|| {
        format!(
            "`{worker}` counted {before} requests before a step that sent it {sent} itself, \
             and {now} after it"
        )
    })
}

fn requests(
    send: &SendStep,
    id_headers: &[String],
    bed: &Bed,
    client: &Client,
    receipts: &mut Receipts,
) -> Result<Vec<(String, RequestBuilder)>> {
    requests_in(send, 0..send.count, id_headers, bed, client, receipts)
}

fn requests_in(
    send: &SendStep,
    range: std::ops::Range<u32>,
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
    let selects_x_request_id =
        send.to.is_none() && crate::cell::selects_request_id_header(send, id_headers);
    let requests = range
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
            if !selects_x_request_id {
                receipts.set_x_request_id_selected(&send.name, number, false);
            }
            if let Some(via) = via.as_deref() {
                receipts.set_via(&send.name, number, Some(via));
            }
            let selected = match selected_id {
                Some(crate::cell::SelectedRequestId::Known { value, .. }) => {
                    Some(fill(value, Some(number), bed))
                }
                Some(crate::cell::SelectedRequestId::Transport(name)) => {
                    transport_header_value(name, &url, &body)
                }
                _ => None,
            };
            if let Some(selected) = selected {
                let selected = selected.trim_matches([' ', '\t']);
                if is_acceptable_inbound_id(selected) {
                    receipts.rebind(&send.name, number, selected);
                }
            }
            let request = if send.path.as_deref() == Some("/health_generate") {
                client.get(&url)
            } else if typed {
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

async fn in_turn(requests: Vec<(String, RequestBuilder)>, started: Instant) -> Vec<Answer> {
    let mut answers = Vec::with_capacity(requests.len());
    for (id, request) in requests {
        answers.push(answer(id, request, started).await);
    }
    answers
}

async fn run_in_turn_encodes(
    send: &SendStep,
    bed: &Bed,
    client: &Client,
    state: &mut State<'_, '_>,
) -> Result<()> {
    let encoders: Vec<_> = bed
        .workers
        .iter()
        .filter(|w| w.role() == Role::Encode)
        .collect();
    let mut prev = Vec::with_capacity(encoders.len());
    for w in &encoders {
        prev.push(bed.received(client, w).await?);
    }
    for n in 0..send.count {
        for (id, req) in requests_in(
            send,
            n..n + 1,
            state.id_headers,
            bed,
            client,
            &mut state.seen.receipts,
        )? {
            let mut got = answer(id, req, state.started).await;
            if got.came() {
                if let Some(echoed) = got.headers.get(REQUEST_ID_HEADER) {
                    state.seen.receipts.rebind(&send.name, n, echoed);
                }
            }
            got.worker = served_by(&got, send, bed);
            got.encodes_incomplete = true;
            let list = state.seen.answers.entry(send.name.clone()).or_default();
            let idx = list.len();
            list.push(got);
            let saved = &mut list[idx];
            for (w, before) in encoders.iter().zip(&mut prev) {
                let now = bed.received(client, w).await?;
                let delta = now.checked_sub(*before).context("encode count fell")?;
                *before = now;
                saved.encodes.extend((0..delta).map(|_| w.name.clone()));
            }
            saved.encodes_incomplete = false;
        }
    }
    Ok(())
}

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
