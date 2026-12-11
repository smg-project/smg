//! The traffic script of a cell, run step by step against its bed, and what
//! the run saw: every answer, each worker's own count of the requests the
//! gateway sent it, and the gateway's metrics page once the script has ended.

mod send;
mod stream;
mod until;

use std::{collections::BTreeMap, future::Future, time::Duration};

use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use tokio::{select, task::JoinSet, time::sleep};

use self::{
    send::{in_turn, own_rise, requests, served_by, together, until_counted},
    stream::{end_open, held_open},
    until::{held_so_far, until_metric, until_reads},
};
use crate::{
    bed::Bed,
    cell::{Cell, Condition, ReportRead, Step, REQUEST_NUMBER},
    http,
    metrics::{self, Sample},
};

/// The pause between two looks at a condition the script waits for.
const POLL: Duration = Duration::from_millis(50);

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
                    let mut answers = if send.at_once.together() {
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
                Condition::ReportRead(ReportRead::Worker(want)) => {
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
                unbuilt => bail!("{}: `{}` is not supported yet", at(), unbuilt.word()),
            },
            unbuilt => bail!("{}: `{}` is not supported yet", at(), unbuilt.word()),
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
    let page = beside_open(open, http::get_text(client, bed.metrics_page(None)?)).await??;
    Ok(metrics::parse(&page))
}

#[cfg(test)]
#[path = "../tests/unit/script/tests.rs"]
pub(crate) mod tests;
