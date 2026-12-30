use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    sync::{atomic::AtomicBool, Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::Client;
use serde::{Serialize, Serializer};
use serde_json::Value;
use tokio::{select, sync::watch, task::JoinSet, time::sleep};

use crate::{
    bed::Bed,
    cell::{placeholders, Cell, Expectation, Kill, Step, REQUEST_NUMBER},
    http,
    metrics::{self, Sample},
    receipts::{Receipts, REQUEST_ID_HEADER},
    trace::Trace,
};

mod fault;
mod health;
mod membership;
pub(crate) mod open;
pub(crate) mod send;
mod spec_change;
mod state_load;
mod until;

pub(crate) use self::send::{MODEL, ROUTED_WORKER};

pub(crate) const CHAT: &str = "/v1/chat/completions";
const POLL: Duration = Duration::from_millis(50);

const SPEC_GENERATION: &str = "smg_policy_spec_generation";

pub(super) type OpenEnded = Arc<Mutex<BTreeMap<String, Vec<Option<Duration>>>>>;
pub(super) type OpenEchoed = Arc<Mutex<Vec<(String, u32, String)>>>;
pub(super) type OpenListed = Arc<Mutex<Vec<(String, u32)>>>;

pub(super) fn rebind_open_echoed(open_echoed: &OpenEchoed, receipts: &mut Receipts) {
    let entries = std::mem::take(
        &mut *open_echoed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (send, number, echoed) in entries {
        receipts.rebind(&send, number, &echoed);
    }
}

fn check_open_listed(open_listed: &OpenListed, receipts: &Receipts) -> Result<()> {
    let entries = std::mem::take(
        &mut *open_listed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (send, number) in entries {
        receipts.correlation_of(&send, number).map_err(|why| {
            anyhow!(
                "`{send}`: cannot match ended open request {} to worker receipts: {why}",
                number + 1
            )
        })?;
    }
    Ok(())
}

pub(super) struct GatewayOpenState {
    pub(super) killing: Arc<AtomicBool>,
    pub(super) reaped: watch::Sender<bool>,
    pub(super) sends: Vec<String>,
}
pub(super) type GatewayOpen = BTreeMap<String, GatewayOpenState>;

#[derive(Debug, Clone, Default)]
pub struct StoppedGateway {
    pub name: String,
    pub step: usize,
    pub sent_end: usize,
    pub scraped_at: Duration,
    pub page: Vec<Sample>,
    pub explained: crate::trace::Explained,
    pub local_hits: Vec<(String, String)>,
}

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

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Answer {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    /// The status, or 0 where no answer came: `body` then says why.
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: String,
    pub worker: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encodes: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub encodes_incomplete: bool,
    pub took_ms: u64,
    #[serde(skip)]
    pub sent_at: Duration,
    #[serde(rename = "ended_ms", serialize_with = "duration_ms")]
    pub ended_at: Duration,
}

impl Answer {
    fn none(why: String) -> Self {
        Self {
            body: why,
            ..Self::default()
        }
    }

    pub fn came(&self) -> bool {
        self.status != 0
    }

    pub fn code(&self) -> Option<String> {
        error_code(&self.body)
    }

    pub fn param(&self) -> Option<String> {
        error_param(&self.body)
    }

    pub fn message(&self) -> Option<String> {
        error_message(&self.body)
    }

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

pub(crate) fn error_code(body: &str) -> Option<String> {
    let body: Value = serde_json::from_str(body).ok()?;
    body["error"]["code"].as_str().map(str::to_string)
}

pub(crate) fn error_param(body: &str) -> Option<String> {
    let body: Value = serde_json::from_str(body).ok()?;
    body["error"]["param"].as_str().map(str::to_string)
}

pub(crate) fn error_message(body: &str) -> Option<String> {
    let body: Value = serde_json::from_str(body).ok()?;
    body["error"]["message"].as_str().map(str::to_string)
}

#[derive(Debug, Clone)]
pub struct SpecEdit {
    pub step_index: usize,
    pub before_page: Vec<Sample>,
    pub before_at: Duration,
    pub after_page: Vec<Sample>,
    pub after_at: Duration,
}

#[derive(Debug, Default, Serialize)]
pub struct Seen {
    pub answers: BTreeMap<String, Vec<Answer>>,
    pub received: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub calls: BTreeMap<String, BTreeMap<String, u64>>,
    pub own: BTreeMap<String, u64>,
    #[serde(skip)]
    pub own_before_replace: BTreeMap<String, u64>,
    #[serde(default)]
    pub receipts: Receipts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<Trace>,
    #[serde(skip)]
    pub metrics: Vec<Sample>,
    #[serde(skip)]
    pub metrics_of: BTreeMap<String, Vec<Sample>>,
    #[serde(skip)]
    pub gateways: Vec<String>,
    #[serde(
        rename = "marks_ms",
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "marks_ms"
    )]
    pub marks: BTreeMap<String, Duration>,
    #[serde(skip)]
    pub mark_metrics: BTreeMap<String, BTreeMap<String, Vec<Sample>>>,
    #[serde(
        rename = "open_ended_ms",
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "open_ended_ms"
    )]
    pub open_ended: BTreeMap<String, Vec<Option<Duration>>>,
    #[serde(skip)]
    pub open_admitted: BTreeMap<String, u64>,
    #[serde(skip)]
    pub duration: Duration,
    #[serde(skip)]
    pub spec_edits: Vec<SpecEdit>,
    #[serde(skip)]
    pub stopped_gateways: Vec<StoppedGateway>,
    #[serde(skip)]
    pub gateway_started_at: BTreeMap<String, Vec<(usize, Duration)>>,
    #[serde(skip)]
    pub replaced_at: BTreeMap<String, (usize, Duration)>,
}

impl Seen {
    pub fn page(&self, name: &str) -> Option<&[Sample]> {
        if self.gateways.first().map(String::as_str) == Some(name) {
            Some(&self.metrics)
        } else {
            self.metrics_of.get(name).map(Vec::as_slice)
        }
    }

    /// Returns the page of `name` (or the first gateway) at `mark`, or at script end.
    pub fn page_at(&self, mark: Option<&str>, name: Option<&str>) -> Option<&[Sample]> {
        let Some(m) = mark else {
            return name.map_or(Some(&self.metrics), |n| self.page(n));
        };
        let gw = self.gateways.first().map_or("gateway", String::as_str);
        let pages = self.mark_metrics.get(m)?;
        pages.get(name.unwrap_or(gw)).map(Vec::as_slice)
    }
}

pub async fn run(cell: &Cell, bed: &mut Bed, client: &Client) -> Result<Seen> {
    let (seen, ran) = run_to_end(cell, bed, client).await;
    ran.map(|()| seen)
}

pub async fn run_to_end(cell: &Cell, bed: &mut Bed, client: &Client) -> (Seen, Result<()>) {
    let started = Instant::now();
    let mut gw_open = GatewayOpen::new();
    let mut open = JoinSet::new();
    let open_ended: OpenEnded = Arc::new(Mutex::new(BTreeMap::new()));
    let open_echoed: OpenEchoed = Arc::new(Mutex::new(Vec::new()));
    let open_listed: OpenListed = Arc::new(Mutex::new(Vec::new()));
    let mut own: BTreeMap<&str, u64> = BTreeMap::new();
    let mut seen = Seen::default();
    // One wire per run: load refuses workers of two wires (`unsupported_over_grpc`).
    seen.receipts.grpc = cell.workers.iter().any(crate::cell::Worker::speaks_grpc);
    reserve_explicit_ids(cell, bed, &mut seen.receipts);
    let step_result = run_steps(
        cell,
        bed,
        client,
        started,
        &mut open,
        &mut gw_open,
        &open_ended,
        &open_echoed,
        &open_listed,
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
            rebind_open_echoed(&open_echoed, &mut seen.receipts);
            let (records, collected) = bed.collect_receipts(client).await;
            seen.receipts.ingest(records);
            let correlated = check_open_listed(&open_listed, &seen.receipts);
            match (finished.and(drained).and(correlated), collected) {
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
            rebind_open_echoed(&open_echoed, &mut seen.receipts);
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
        let mut reserve = |template: &str, trim_ows: bool| {
            let mut add = |val: String| {
                if trim_ows {
                    let trimmed = val.trim_matches([' ', '\t']);
                    if trimmed != val && crate::receipts::is_acceptable_inbound_id(trimmed) {
                        receipts.reserve(trimmed);
                    }
                }
                receipts.reserve(val);
            };
            if placeholders(template).contains(&REQUEST_NUMBER) {
                for number in 0..send.count {
                    add(fill(template, Some(number), bed));
                }
            } else {
                add(fill(template, None, bed));
            }
        };
        for template in header_ids.chain(selected_custom) {
            reserve(template, true);
        }
        if let Some(template) = body_rid {
            reserve(template, false);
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
    open_echoed: &OpenEchoed,
    open_listed: &OpenListed,
    own: &mut BTreeMap<&'a str, u64>,
    seen: &mut Seen,
) -> Result<()> {
    let mut held: Option<(f64, u64)> = None;
    let id_headers = cell.request_id_headers();
    let targets_by_mark = mark_targets(cell, bed);
    for (index, step) in cell.script.iter().enumerate() {
        let at = || format!("step {} of the script", index + 1);
        match step {
            Step::Send(send) => {
                let kill = (send.open && send.to.is_none()).then(|| {
                    let via = send.via.as_ref().and_then(Option::as_deref);
                    let gw = via.map_or_else(|| bed.gateway_names().remove(0), str::to_string);
                    let entry = gw_open.entry(gw).or_insert_with(|| GatewayOpenState {
                        killing: Arc::new(AtomicBool::new(false)),
                        reaped: watch::channel(false).0,
                        sends: Vec::new(),
                    });
                    entry.sends.push(send.name.clone());
                    (Arc::clone(&entry.killing), entry.reaped.subscribe())
                });
                let mut state = send::State {
                    started,
                    open,
                    open_ended,
                    open_echoed,
                    open_listed,
                    own,
                    held: &mut held,
                    seen,
                    id_headers: &id_headers,
                    kill,
                };
                send::run(send, bed, client, &mut state)
                    .await
                    .with_context(at)?;
            }
            Step::Wait(wait) => sleep(Duration::from_millis(wait.ms)).await,
            Step::Mark(name) => {
                let at_mark = started.elapsed();
                if let Some(targets) = targets_by_mark.get(name.as_str()) {
                    let mut pages = BTreeMap::new();
                    for p in targets {
                        let page = page_beside(open, client, bed, Some(p))
                            .await
                            .with_context(at)?;
                        if cell.states_controller() && bed.gateway_alive(p).is_some() {
                            ensure!(
                                page.iter().any(|s| s.name == SPEC_GENERATION),
                                "{}: the gateway `{p}` metrics page at mark `{name}` lacks `{SPEC_GENERATION}`",
                                at()
                            );
                        }
                        pages.insert(p.clone(), page);
                    }
                    seen.mark_metrics.insert(name.clone(), pages);
                }
                seen.marks.insert(name.clone(), at_mark);
            }
            Step::StateLoad(state) => state_load::run(state, bed, client).await.with_context(at)?,
            Step::Health(health) => health::run(health, bed, client).await.with_context(at)?,
            Step::Fault(fault) => fault::run(fault, bed, client).await.with_context(at)?,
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
            Step::Kill(Kill::Process(n)) | Step::Restart(n) | Step::Replace(n)
                if bed.gateway_alive(n).is_some() =>
            {
                let start = match step {
                    Step::Restart(_) => Some(false),
                    Step::Replace(_) => Some(true),
                    _ => None,
                };
                let ctx = (&mut *gw_open, open_ended, open_echoed, &mut *seen);
                gateway_step((n, index, start), bed, client, started, open, ctx)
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
                let replaced_at = bed.worker(worker)?.replaced_at().map_or_else(
                    || started.elapsed(),
                    |t| t.saturating_duration_since(started),
                );
                let prior_own = own.get(worker.as_str()).copied().unwrap_or(0);
                seen.own_before_replace.insert(worker.clone(), prior_own);
                seen.replaced_at
                    .insert(worker.clone(), (seen.receipts.sent.len(), replaced_at));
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

pub(super) fn is_cut(err: &anyhow::Error) -> bool {
    let text = format!("{err:#}");
    text.contains("ended with no answer") || text.contains("ended with its answer cut")
}

async fn gateway_step(
    (name, step, start): (&str, usize, Option<bool>),
    bed: &mut Bed,
    client: &Client,
    started: Instant,
    open: &mut JoinSet<Result<()>>,
    (gw_open, open_ended, open_echoed, seen): (
        &mut GatewayOpen,
        &OpenEnded,
        &OpenEchoed,
        &mut Seen,
    ),
) -> Result<()> {
    if start.is_none() || bed.gateway_alive(name) == Some(true) {
        let page = page_beside(open, client, bed, Some(name)).await?;
        let scraped_at = started.elapsed();
        ensure!(
            page.iter().any(|s| s.name == SPEC_GENERATION),
            "the gateway `{name}` metrics page before kill lacks `{SPEC_GENERATION}`"
        );
        rebind_open_echoed(open_echoed, &mut seen.receipts);
        let (explained, local_hits) = if bed.explain_sample {
            let first = bed.gateway_names().first().map(String::as_str) == Some(name);
            let url = bed.gateway(Some(name))?;
            let fut = crate::trace::explain_requests_via(url, name, first, client, &seen.receipts);
            beside_open(open, fut).await??
        } else {
            Default::default()
        };
        while let Some(done) = open.try_join_next() {
            done??;
        }
        let state = gw_open.remove(name);
        let flag = state.as_ref().map(|s| s.killing.as_ref());
        let killed = beside_open(open, bed.kill_gateway_flag(name, flag)).await;
        let at = started.elapsed();
        if let Some(state) = state {
            if killed.as_ref().is_ok_and(Result::is_ok) {
                let _ = state.reaped.send(true);
                let mut ends = open_ended
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for send in state.sends {
                    for s in ends.get_mut(&send).into_iter().flatten() {
                        *s = Some(s.map_or(at, |prev| prev.min(at)));
                    }
                }
            }
        }
        killed??;
        seen.stopped_gateways.push(StoppedGateway {
            name: name.to_string(),
            step,
            sent_end: seen.receipts.sent.len(),
            scraped_at,
            page,
            explained,
            local_hits,
        });
    }
    if let Some(new_ports) = start {
        seen.gateway_started_at
            .entry(name.to_string())
            .or_default()
            .push((step, started.elapsed()));
        beside_open(open, bed.start_gateway(name, new_ports)).await??;
    }
    Ok(())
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
        let (all, calls) = bed.ops_counts(client, worker).await?;
        let own = own.get(worker.name.as_str()).copied().unwrap_or(0);
        seen.received
            .insert(worker.name.clone(), gateways_share(&worker.name, all, own)?);
        if !calls.is_empty() {
            seen.calls.insert(worker.name.clone(), calls);
        }
        seen.own.insert(worker.name.clone(), own);
    }
    let gateways = bed.gateway_names();
    if gateways.is_empty() && bed.controller_name().is_none() {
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

/// A count below the script's own would hide requests of the gateway, so it fails the run.
fn gateways_share(worker: &str, all: u64, own: u64) -> Result<u64> {
    all.checked_sub(own).with_context(|| {
        format!(
            "`{worker}` counts {all} requests, fewer than the {own} the script sent to it itself"
        )
    })
}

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

const EVER_HELD: &str = "smg_policy_admission_requests_total";

fn held_so_far(page: &[Sample]) -> f64 {
    let held = BTreeMap::from([("result".to_string(), "held".to_string())]);
    metrics::sum(page, EVER_HELD, &held).unwrap_or(0.0)
}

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

fn mark_targets<'a>(cell: &'a Cell, bed: &Bed) -> BTreeMap<&'a str, BTreeSet<String>> {
    let gws = bed.gateway_names();
    let mut out: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for entry in &cell.expect {
        let Expectation::Metric(m) = &entry.expectation else {
            continue;
        };
        let of = m.of.as_ref().and_then(Option::as_deref);
        for mk in m.marks().into_iter().flatten() {
            let set = out.entry(mk).or_default();
            match of {
                None => set.extend(gws.first().cloned()),
                Some(n) if n == metrics::EACH_GATEWAY => set.extend(gws.iter().cloned()),
                Some(n) => set.extend([n.to_string()]),
            }
        }
    }
    out
}

async fn page_beside(
    open: &mut JoinSet<Result<()>>,
    client: &Client,
    bed: &Bed,
    of: Option<&str>,
) -> Result<Vec<Sample>> {
    let url = bed.metrics_page(of)?;
    let page = beside_open(open, http::get_text(client, url)).await??;
    metrics::parse_strict(&page).with_context(|| format!("GET {url}"))
}

#[cfg(test)]
#[path = "../tests/unit/script/tests.rs"]
mod tests;
