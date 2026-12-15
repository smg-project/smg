//! The rules every cell's run keeps, whatever the cell expects. Each is read
//! once the script has ended and the gateway has come to rest, from the mock
//! workers' own counts and the gateway's metrics page. Each finding names its
//! rule and its numbers. A rule that cannot be read is a finding too.

use std::{collections::BTreeMap, future::Future, time::Duration};

use anyhow::Result;
use reqwest::Client;
use serde_json::Value;
use tokio::{select, time::sleep};

use crate::{
    bed::{Bed, Worker},
    cell::{Cell, Loaded, Step},
    http,
    metrics::{self, Sample},
    script::Seen,
};

/// The requests the gateway placed on a worker that have not ended, by
/// worker.
const BOOKED: &str = "smg_worker_requests_active";
/// The tickets an admission holds now.
const HELD: &str = "smg_policy_admission_held";
/// The gateway's answers by route and status, each counted once it has gone
/// out in full.
const ANSWERED: &str = "smg_http_responses_total";
/// The route of a send that names none.
const CHAT: &str = "/v1/chat/completions";
/// The gateway's routes the harness reads itself, whose answers are not the
/// script's.
const HARNESS_ROUTES: [&str; 2] = ["/workers", "/readiness"];
/// The load limit metric that counts the gateway's own requests in flight on
/// a worker, from placement until the request ends.
const IN_FLIGHT: &str = "sent.in_flight";
/// How long the gateway may take to come to rest once the script has ended:
/// a request the script cut ends at the gateway a moment after the cut, and
/// is answered and let go of only then.
const REST_WITHIN: Duration = Duration::from_secs(5);
/// The pause between two reads of the page.
const POLL: Duration = Duration::from_millis(50);

/// The findings of the rules on a cell's run whose script has ended, its
/// open requests with it.
pub async fn check(cell: &Loaded, seen: &Seen, bed: &Bed, client: &Client) -> Vec<String> {
    let spec = match serde_yaml::from_slice::<Value>(&cell.spec_text) {
        Ok(spec) => spec,
        Err(error) => return vec![format!("the rules could not read the cell's spec: {error}")],
    };
    let shown: Vec<Series> = booked(seen, bed).chain(holding(&spec)).collect();
    let sent = sent_to_gateway(&cell.cell);
    let mut findings = settle(
        sleep(REST_WITHIN),
        || page(bed, client),
        |page| {
            let mut findings = nothing_held(page, &shown);
            findings.extend(metrics_add_up(sent, page));
            findings
        },
    )
    .await;
    if let Some(limit) = peak_cap(&cell.cell, &spec) {
        findings.extend(peaks(&cell.cell, limit, bed, client).await);
    }
    findings
}

/// The findings of `rules` on the first page that breaks none, or on the
/// last page read before `deadline`, the reads included.
async fn settle<F: Future<Output = Result<Vec<Sample>>>>(
    deadline: impl Future<Output = ()>,
    mut read: impl FnMut() -> F,
    rules: impl Fn(&[Sample]) -> Vec<String>,
) -> Vec<String> {
    let mut last = None;
    let reads = async {
        loop {
            let findings = match read().await {
                Ok(page) => rules(&page),
                Err(error) => {
                    return vec![format!(
                        "the rules could not read the gateway's metrics page: {error:#}"
                    )]
                }
            };
            if findings.is_empty() {
                return findings;
            }
            last = Some(findings);
            sleep(POLL).await;
        }
    };
    let settled = select! {
        biased;
        () = deadline => None,
        findings = reads => Some(findings),
    };
    settled.unwrap_or_else(|| {
        last.unwrap_or_else(|| {
            vec![format!(
                "the rules read no metrics page within {REST_WITHIN:?}"
            )]
        })
    })
}

async fn page(bed: &Bed, client: &Client) -> Result<Vec<Sample>> {
    let page = http::get_text(client, bed.metrics_page(None)?).await?;
    Ok(metrics::parse(&page))
}

/// A row the page must show: the row of `gauge` whose `label` reads `value`.
#[derive(Debug, PartialEq)]
pub struct Series {
    pub gauge: &'static str,
    pub label: &'static str,
    pub value: String,
}

impl Series {
    fn is(&self, sample: &Sample) -> bool {
        sample.name == self.gauge
            && sample
                .labels
                .get(self.label)
                .is_some_and(|value| value.trim_end_matches('/') == self.value)
    }
}

/// The bookings the page must show: one for each worker that counted a
/// request of the gateway.
fn booked<'a>(seen: &'a Seen, bed: &'a Bed) -> impl Iterator<Item = Series> + 'a {
    let placed = |worker: &&Worker| {
        seen.received
            .get(&worker.name)
            .is_some_and(|count| *count > 0)
    };
    bed.workers.iter().filter(placed).map(|worker| Series {
        gauge: BOOKED,
        label: "worker",
        value: worker.url.clone(),
    })
}

/// The holds the page must show: one for each bound enforcing admission.
fn holding(spec: &Value) -> impl Iterator<Item = Series> + '_ {
    let on = bound_admissions(spec).into_iter();
    on.filter(|(_, admission)| enforces(admission))
        .map(|(name, _)| Series {
            gauge: HELD,
            label: "admission",
            value: name.to_string(),
        })
}

/// Rule "nothing held at rest": once every request has ended, the gateway
/// books no request on a worker and holds no ticket. The page shows each
/// row of `shown`.
pub fn nothing_held(page: &[Sample], shown: &[Series]) -> Vec<String> {
    let missing = shown
        .iter()
        .filter(|row| !page.iter().any(|sample| row.is(sample)));
    let mut findings: Vec<String> = missing
        .map(|row| {
            format!(
                "nothing held at rest: the gateway's page shows no `{}` of {} `{}`",
                row.gauge, row.label, row.value
            )
        })
        .collect();
    let gauges = page
        .iter()
        .filter(|sample| [BOOKED, HELD].contains(&sample.name.as_str()));
    for row in gauges.filter(|row| row.value != 0.0) {
        findings.push(format!(
            "nothing held at rest: `{}` {:?} reads {} once every request ended",
            row.name, row.labels, row.value
        ));
    }
    findings
}

/// Rule "metrics add up": the gateway's answers, of every route and status
/// apart from the harness's own reads, number the requests the script sent
/// it there. `sent` is that number.
pub fn metrics_add_up(sent: u64, page: &[Sample]) -> Option<String> {
    if sent == 0 {
        return None;
    }
    let mut by_status = BTreeMap::<&str, f64>::new();
    let answers = page.iter().filter(|sample| sample.name == ANSWERED);
    for answer in
        answers.filter(|answer| answer.labels.get("path").is_some_and(|path| counted(path)))
    {
        let status = answer.labels.get("status_code").map_or("", String::as_str);
        *by_status.entry(status).or_default() += answer.value;
    }
    let answered: f64 = by_status.values().sum();
    if by_status.is_empty() {
        Some(format!(
            "metrics add up: the gateway's page shows no `{ANSWERED}`, where the script sent \
             {sent} requests"
        ))
    } else if answered != sent as f64 {
        Some(format!(
            "metrics add up: `{ANSWERED}` counts {answered} answers (by status {by_status:?}), \
             where the script sent {sent} requests"
        ))
    } else {
        None
    }
}

/// Whether the rule counts a request on `path`: the gateway labels it by
/// the route it matched, or `other`, and the harness's own reads are left
/// out.
fn counted(path: &str) -> bool {
    let route = path.split_once('?').map_or(path, |(route, _)| route);
    !HARNESS_ROUTES.contains(&route)
}

/// The script's requests to the gateway that the rule counts: a send that
/// names a worker goes past the gateway.
fn sent_to_gateway(cell: &Cell) -> u64 {
    let sends = cell.script.iter().filter_map(|step| match step {
        Step::Send(send) if send.to.is_none() => Some(send),
        _ => None,
    });
    sends
        .filter(|send| counted(send.path.as_deref().unwrap_or(CHAT)))
        .map(|send| u64::from(send.count))
        .sum()
}

/// The findings of rule "peak under the limit" on each HTTP worker that no
/// send reaches past the gateway. A gRPC listener counts no peak.
async fn peaks(cell: &Cell, limit: f64, bed: &Bed, client: &Client) -> Vec<String> {
    let past: Vec<&str> = cell
        .script
        .iter()
        .filter_map(|step| match step {
            Step::Send(send) => send.to.as_deref(),
            _ => None,
        })
        .collect();
    let mut findings = Vec::new();
    for worker in &bed.workers {
        if worker.url.starts_with("http:") && !past.contains(&worker.name.as_str()) {
            let peak = bed.peak_in_flight(client, worker).await;
            findings.extend(peak_under_limit(&worker.name, peak, limit));
        }
    }
    findings
}

/// Rule "peak under the limit": the most requests a worker ran at once, as
/// the mock worker counts them, stays within the cap every request to it
/// passes.
pub fn peak_under_limit(worker: &str, peak: Result<u64>, limit: f64) -> Option<String> {
    match peak {
        Err(error) => Some(format!(
            "peak under the limit: `{worker}` states no peak in flight, under a limit of {limit}: \
             {error:#}"
        )),
        Ok(peak) if peak as f64 > limit => Some(format!(
            "peak under the limit: `{worker}` ran {peak} requests at once, over its limit of {limit}"
        )),
        Ok(_) => None,
    }
}

/// The cap of rule "peak under the limit", `None` for a cell that leaves
/// requests open: the gateway frees a cut request's place before its worker
/// sees the cut, and may place a held request beside it.
fn peak_cap(cell: &Cell, spec: &Value) -> Option<f64> {
    if cell.opens_to_gateway() {
        return None;
    }
    worker_limit(spec)
}

/// The cap every request to a worker passes: where a binding takes every
/// request and each binding names an admission with a cap, the largest of
/// those caps. `None` where a request can reach a worker past one.
fn worker_limit(spec: &Value) -> Option<f64> {
    let bindings = spec["bindings"].as_array()?;
    let spared = |binding: &Value| binding["admission"].is_null();
    if !bindings.iter().any(takes_every_request) || bindings.iter().any(spared) {
        return None;
    }
    let mut largest = None::<f64>;
    for admission in bound_admissions(spec).into_values() {
        let cap = cap(admission)?;
        largest = Some(largest.map_or(cap, |largest| largest.max(cap)));
    }
    largest
}

/// The fewest requests an admission's `single` limits let a worker run at
/// once, where it holds every request and puts none out: the scheduler
/// enforces, a top queue, one with no `priority`, makes the queues take
/// every band, and no queue preempts, as a put-out request's place is let go
/// before its worker sees the cut. A limit counts requests where its one
/// metric is the gateway's requests in flight, each request weighing the
/// metric's multiplier. A worker takes a request while under its limit, so
/// the cap is rounded up.
fn cap(admission: &Value) -> Option<f64> {
    let queues = admission["scheduler"]["queues"].as_array()?;
    let every_band = queues.iter().any(|queue| queue.get("priority").is_none());
    let puts_out = queues.iter().any(|queue| queue["can_preempt"] == true);
    if !enforces(admission) || !every_band || puts_out {
        return None;
    }
    let in_requests = |single: &Value| match single["metrics"].as_array()?.as_slice() {
        [metric] if metric["name"] == IN_FLIGHT => {
            let weight = metric["multiplier"].as_f64().unwrap_or(1.0);
            Some((single["limit"].as_f64()? / weight).ceil())
        }
        _ => None,
    };
    let singles = admission["load_limits"]["single"].as_array()?;
    singles.iter().filter_map(in_requests).reduce(f64::min)
}

/// Whether a binding takes every request: its `match` sets nothing but a
/// `model` of `*`. A request that no binding takes passes no admission.
fn takes_every_request(binding: &Value) -> bool {
    let fields = binding["match"].as_object();
    fields.is_some_and(|fields| {
        fields
            .iter()
            .all(|(field, value)| field == "model" && value == "*")
    })
}

/// The admissions a binding names, by name: the gateway turns on only these,
/// and writes no series of another.
fn bound_admissions(spec: &Value) -> BTreeMap<&str, &Value> {
    let bindings = spec["bindings"].as_array().into_iter().flatten();
    bindings
        .filter_map(|binding| binding["admission"].as_str())
        .map(|name| (name, &spec["admissions"][name]))
        .collect()
}

fn enforces(admission: &Value) -> bool {
    admission["scheduler"]["mode"] == "enforce"
}

#[cfg(test)]
#[path = "../tests/unit/invariants/tests.rs"]
mod tests;
