//! The traffic script of a cell, run step by step against its bed, and what
//! the run saw: every answer, each worker's own count of the requests the
//! gateway sent it, and the gateway's metrics page once the script has ended.

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::Client;
use serde::{Serialize, Serializer};
use serde_json::Value;
use tokio::{select, sync::watch, task::JoinSet, time::sleep};

use crate::{
    bed::Bed,
    cell::{placeholders, Cell, Kill, Step, REQUEST_NUMBER},
    http,
    metrics::{self, Sample},
    receipts::{Receipts, REQUEST_ID_HEADER},
    trace::Trace,
};

mod membership;
mod open;
pub(crate) mod send;
mod spec_change;
mod state_load;
mod until;

pub(crate) use self::send::{MODEL, ROUTED_WORKER};

/// The route of a send that names none.
pub(crate) const CHAT: &str = "/v1/chat/completions";
/// The pause between two looks at a condition the script waits for.
const POLL: Duration = Duration::from_millis(50);

/// When each request of each open send ended, from the script's start.
pub(super) type OpenEnded = Arc<Mutex<BTreeMap<String, Vec<Option<Duration>>>>>;
/// Per-gateway signals that hold open tasks across `SIGKILL` (`1`) and discard them once reaped (`2`).
pub(super) type GatewayOpen = BTreeMap<String, Vec<watch::Sender<u8>>>;

fn ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn duration_ms<S: Serializer>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_u64(ms(*duration))
}

fn marks_ms<S: Serializer>(
    marks: &BTreeMap<String, Duration>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_map(marks.iter().map(|(name, at)| (name, ms(*at))))
}

fn open_ended_ms<S: Serializer>(
    open_ended: &BTreeMap<String, Vec<Option<Duration>>>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let entries: BTreeMap<&str, Vec<Option<u64>>> = open_ended
        .iter()
        .map(|(name, ends)| (name.as_str(), ends.iter().map(|end| end.map(ms)).collect()))
        .collect();
    entries.serialize(serializer)
}

/// One answer to a request of the harness.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Answer {
    /// The request's harness-assigned or explicit ID.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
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
    /// Monotonic offset from the script's start when the request left.
    #[serde(skip)]
    pub sent_at: Duration,
    /// From the script's start to the end of the answer's body.
    #[serde(rename = "ended_ms", serialize_with = "duration_ms")]
    pub ended_at: Duration,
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
        error_code(&self.body)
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

/// The code in an error response body: `error.code` of the envelope.
pub(crate) fn error_code(body: &str) -> Option<String> {
    let body: Value = serde_json::from_str(body).ok()?;
    body["error"]["code"].as_str().map(str::to_string)
}

/// Gateway metrics snapshots captured around an accepted `spec` step.
#[derive(Debug, Clone)]
pub struct SpecEdit {
    /// Index of the accepted `Step::Spec` in `cell.script`.
    pub step_index: usize,
    /// Gateway metrics scraped just before replacing the spec file.
    pub before_page: Vec<Sample>,
    /// Monotonic offset from the script's start after `before_page` was scraped.
    pub before_at: Duration,
    /// Gateway metrics scraped once the new spec took effect.
    pub after_page: Vec<Sample>,
    /// Monotonic offset from the script's start before `after_page` was scraped.
    pub after_at: Duration,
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
    /// How many of the script's own requests each worker counted, by the
    /// worker's name: `received` leaves these out.
    pub own: BTreeMap<String, u64>,
    /// Script-own requests a worker counted before its last `replace`.
    #[serde(skip)]
    pub own_before_replace: BTreeMap<String, u64>,
    /// Every request the script sent and every worker receipt indexed by request ID.
    #[serde(default)]
    pub receipts: Receipts,
    /// Decision origin summary when under a controller or with `explain.sample`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<Trace>,
    /// The first gateway's metrics page once the script has ended.
    #[serde(skip)]
    pub metrics: Vec<Sample>,
    /// Every other program's metrics page once the script has ended, by name.
    #[serde(skip)]
    pub metrics_of: BTreeMap<String, Vec<Sample>>,
    /// The gateways' names, in the cell's order.
    #[serde(skip)]
    pub gateways: Vec<String>,
    /// When each `mark` step ran, from the script's start.
    #[serde(
        rename = "marks_ms",
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "marks_ms"
    )]
    pub marks: BTreeMap<String, Duration>,
    /// When each request of each open send ended, from the script's start, or
    /// `None` where it stood open until the script ended.
    #[serde(
        rename = "open_ended_ms",
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "open_ended_ms"
    )]
    pub open_ended: BTreeMap<String, Vec<Option<Duration>>>,
    /// Elapsed monotonic time from the script's start through the metrics scrapes.
    #[serde(skip)]
    pub duration: Duration,
    /// Snapshots captured around each accepted `spec` step, in script order.
    #[serde(skip)]
    pub spec_edits: Vec<SpecEdit>,
}

impl Seen {
    /// The metrics page of `name`.
    pub fn page(&self, name: &str) -> Option<&[Sample]> {
        if self.gateways.first().map(String::as_str) == Some(name) {
            Some(&self.metrics)
        } else {
            self.metrics_of.get(name).map(Vec::as_slice)
        }
    }
}

/// Runs the cell's script against its bed, draining open requests on any exit.
pub async fn run(cell: &Cell, bed: &mut Bed, client: &Client) -> Result<Seen> {
    let (seen, ran) = run_to_end(cell, bed, client).await;
    ran.map(|()| seen)
}

/// Runs the cell's script, always draining open requests and keeping what was seen.
pub async fn run_to_end(cell: &Cell, bed: &mut Bed, client: &Client) -> (Seen, Result<()>) {
    // The requests that stay open, and how many requests the script sent
    // each worker itself, each of them counted by that worker.
    let started = Instant::now();
    // Keep `gw_open` alive across `end_open` so normal runs never trip watcher signals early.
    let mut gw_open = GatewayOpen::new();
    let mut open = JoinSet::new();
    let open_ended: OpenEnded = Arc::new(Mutex::new(BTreeMap::new()));
    let mut own: BTreeMap<&str, u64> = BTreeMap::new();
    let mut seen = Seen::default();
    reserve_explicit_ids(cell, bed, &mut seen.receipts);
    let step_result = run_steps(
        cell,
        bed,
        client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &mut own,
        &mut seen,
    )
    .await;
    let outcome = match step_result {
        Ok(()) => {
            let finished = finish_seen(bed, client, started, &mut open, &own, &mut seen).await;
            let drained = open::end_open(&mut open).await;
            seen.open_ended = std::mem::take(
                &mut *open_ended
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            let (records, collected) = bed.collect_receipts(client).await;
            seen.receipts.ingest(records);
            match (finished.and(drained), collected) {
                (Ok(()), collected) => collected,
                (Err(error), Ok(())) => Err(error),
                (Err(error), Err(why)) => Err(anyhow!(
                    "{error:#}; also failed to collect receipts: {why:#}"
                )),
            }
        }
        Err(error) => {
            let _ = open::end_open(&mut open).await;
            seen.open_ended = std::mem::take(
                &mut *open_ended
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            let (records, collected) = bed.collect_receipts(client).await;
            seen.receipts.ingest(records);
            let error = match collected {
                Ok(()) => error,
                Err(why) => anyhow!("{error:#}; also failed to collect receipts: {why:#}"),
            };
            Err(error)
        }
    };
    (seen, outcome)
}

fn reserve_explicit_ids(cell: &Cell, bed: &Bed, receipts: &mut Receipts) {
    let id_headers = cell.request_id_headers();
    for step in &cell.script {
        let Step::Send(send) = step else {
            continue;
        };
        let header_ids = send
            .headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(REQUEST_ID_HEADER))
            .map(|(_, value)| value.as_str());
        let selected_custom = send
            .to
            .is_none()
            .then(|| crate::cell::selected_request_id_header(send, &id_headers))
            .flatten()
            .and_then(|selected| match selected {
                crate::cell::SelectedRequestId::Known { name, value }
                    if !name.eq_ignore_ascii_case(REQUEST_ID_HEADER) =>
                {
                    Some(value)
                }
                _ => None,
            });
        let body_rid = send
            .body
            .as_ref()
            .and_then(|body| body.get("rid"))
            .and_then(Value::as_str);
        for template in header_ids.chain(selected_custom).chain(body_rid) {
            if placeholders(template).contains(&REQUEST_NUMBER) {
                for number in 0..send.count {
                    receipts.reserve(fill(template, Some(number), bed));
                }
            } else {
                receipts.reserve(fill(template, None, bed));
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "threads script state across steps"
)]
async fn run_steps<'a>(
    cell: &'a Cell,
    bed: &mut Bed,
    client: &Client,
    started: Instant,
    open: &mut JoinSet<Result<()>>,
    gw_open: &mut GatewayOpen,
    open_ended: &OpenEnded,
    own: &mut BTreeMap<&'a str, u64>,
    seen: &mut Seen,
) -> Result<()> {
    // The count of requests held before a held send, and the requests the
    // send holds: the `until` behind it waits for that count to rise.
    let mut held: Option<(f64, u64)> = None;
    let id_headers = cell.request_id_headers();
    for (index, step) in cell.script.iter().enumerate() {
        let at = || format!("step {} of the script", index + 1);
        match step {
            Step::Send(send) => {
                let mut step_open = JoinSet::new();
                let mut state = send::State {
                    started,
                    open: &mut step_open,
                    open_ended,
                    own,
                    held: &mut held,
                    seen,
                    id_headers: &id_headers,
                };
                beside_open(open, send::run(send, bed, client, &mut state))
                    .await
                    .and_then(|ran| ran)
                    .with_context(at)?;
                if !step_open.is_empty() {
                    let via = send.via.as_ref().and_then(Option::as_deref);
                    let gw = if send.to.is_some() {
                        String::new()
                    } else {
                        via.map_or_else(|| bed.gateway_names().remove(0), str::to_string)
                    };
                    watch_open(gw, step_open, open, gw_open);
                }
            }
            Step::Wait(wait) => sleep(Duration::from_millis(wait.ms)).await,
            Step::Mark(name) => {
                seen.marks.insert(name.clone(), started.elapsed());
            }
            Step::StateLoad(state) => state_load::run(state, bed, client).await.with_context(at)?,
            Step::Spec(spec) => {
                if let Some(edit) = spec_change::run(spec, index, started, bed, client, open)
                    .await
                    .with_context(at)?
                {
                    seen.spec_edits.push(edit);
                }
            }
            Step::Until(until) => {
                until::run(until, &mut held, bed, client, open)
                    .await
                    .with_context(at)?;
            }
            Step::Join(worker) => membership::join(worker, bed, open).await.with_context(at)?,
            Step::Leave(worker) => membership::leave(worker, bed, open)
                .await
                .with_context(at)?,
            Step::Kill(Kill::Process(name)) | Step::Restart(name) | Step::Replace(name)
                if bed.gateway_alive(name).is_some() =>
            {
                let start = match step {
                    Step::Restart(_) => Some(false),
                    Step::Replace(_) => Some(true),
                    _ => None,
                };
                gateway_step(name, start, bed, open, gw_open, (own, seen))
                    .await
                    .with_context(at)?;
            }
            Step::Restart(worker) => membership::restart(worker, bed, open)
                .await
                .with_context(at)?,
            Step::Replace(worker) => {
                membership::replace(worker, bed, open)
                    .await
                    .with_context(at)?;
                let prior_own = own.get(worker.as_str()).copied().unwrap_or(0);
                seen.own_before_replace.insert(worker.clone(), prior_own);
            }
            Step::Kill(Kill::Process(worker)) => {
                membership::kill(worker, bed, open).await.with_context(at)?;
            }
            Step::Pause(_) => bed.pause_controller().await.with_context(at)?,
            Step::Resume(_) => membership::resume(bed, open).await.with_context(at)?,
            unbuilt => bail!("{}: `{}` is not supported yet", at(), unbuilt.word()),
        }
        bed.all_alive().with_context(at)?;
    }
    Ok(())
}

fn watch_open(
    gw: String,
    mut set: JoinSet<Result<()>>,
    open: &mut JoinSet<Result<()>>,
    gw_open: &mut GatewayOpen,
) {
    let (tx, mut rx) = watch::channel(0u8);
    gw_open.entry(gw).or_default().push(tx);
    open.spawn(async move {
        loop {
            select! {
                biased;
                _ = rx.changed() => {
                    let _ = rx.wait_for(|&s| s == 2).await;
                    set.abort_all();
                    while set.join_next().await.is_some() {}
                    return Ok(());
                }
                done = set.join_next() => match done {
                    Some(ended) => ended??,
                    None => return Ok(()),
                },
            }
        }
    });
}

async fn gateway_step(
    name: &str,
    start: Option<bool>,
    bed: &mut Bed,
    open: &mut JoinSet<Result<()>>,
    gw_open: &mut GatewayOpen,
    (own, seen): (&BTreeMap<&str, u64>, &mut Seen),
) -> Result<()> {
    if start.is_none() || bed.gateway_alive(name) == Some(true) {
        tokio::task::yield_now().await;
        while let Some(done) = open.try_join_next() {
            done??;
        }
        let txs = gw_open.remove(name).unwrap_or_default();
        let notify = |v| {
            for tx in &txs {
                let _ = tx.send(v);
            }
        };
        notify(1);
        let killed = beside_open(open, bed.kill_gateway(name)).await;
        notify(2);
        killed??;
        for w in &bed.workers {
            let n = own.get(w.name.as_str()).copied().unwrap_or(0);
            seen.own_before_replace.insert(w.name.clone(), n);
        }
    }
    match start {
        Some(new_ports) => beside_open(open, bed.start_gateway(name, new_ports)).await?,
        None => Ok(()),
    }
}

async fn finish_seen(
    bed: &Bed,
    client: &Client,
    started: Instant,
    open: &mut JoinSet<Result<()>>,
    own: &BTreeMap<&str, u64>,
    seen: &mut Seen,
) -> Result<()> {
    for worker in &bed.workers {
        let all = bed.received(client, worker).await?;
        let own = own.get(worker.name.as_str()).copied().unwrap_or(0);
        seen.received
            .insert(worker.name.clone(), gateways_share(&worker.name, all, own)?);
        seen.own.insert(worker.name.clone(), own);
    }
    let gateways = bed.gateway_names();
    if gateways.is_empty() {
        bail!("the bed has no gateway");
    }
    seen.gateways.clone_from(&gateways);
    for (index, name) in gateways.iter().enumerate() {
        let page = page_beside(open, client, bed, Some(name)).await?;
        if index == 0 {
            seen.metrics = page;
        } else {
            seen.metrics_of.insert(name.clone(), page);
        }
    }
    if let Some(controller) = bed.controller_name().map(str::to_string) {
        let page = page_beside(open, client, bed, Some(&controller)).await?;
        seen.metrics_of.insert(controller, page);
    }
    seen.duration = started.elapsed();
    Ok(())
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

/// The metrics page of `of`, or of the first gateway where none is named,
/// read beside the open requests.
async fn page_beside(
    open: &mut JoinSet<Result<()>>,
    client: &Client,
    bed: &Bed,
    of: Option<&str>,
) -> Result<Vec<Sample>> {
    let page = beside_open(open, http::get_text(client, bed.metrics_page(of)?)).await??;
    Ok(metrics::parse(&page))
}

#[cfg(test)]
#[path = "../tests/unit/script/tests.rs"]
mod tests;
