//! The rules every cell's run keeps, whatever the cell expects. Each is read
//! once the script has ended and the gateway has come to rest, from the mock
//! workers' own counts and the gateway's metrics page, and each broken rule
//! gives one finding that names the rule and its numbers. A rule that cannot
//! be read is a finding too.

use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use anyhow::Result;
use reqwest::Client;
use serde_json::Value;
use tokio::time::sleep;

use crate::{
    bed::Bed,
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
/// How long the gateway may take to come to rest once the script has ended:
/// a request the script cut ends at the gateway a moment after the cut, and
/// is answered and let go of only then.
const REST_WITHIN: Duration = Duration::from_secs(5);
/// The pause between two reads of the page while the gateway comes to rest.
const POLL: Duration = Duration::from_millis(50);

/// The findings of the rules on a cell's run whose script has ended, its
/// open requests with it: those of the first page that breaks none, or of
/// the last page read within `REST_WITHIN`.
pub async fn check(cell: &Loaded, seen: &Seen, bed: &Bed, client: &Client) -> Vec<String> {
    let spec = match serde_yaml::from_slice::<Value>(&cell.spec_text) {
        Ok(spec) => spec,
        Err(error) => return vec![format!("the rules could not read the cell's spec: {error}")],
    };
    let placed = seen.received.values().sum::<u64>() > 0;
    let (holds, sent) = (holds_requests(&spec), sent_to_gateway(&cell.cell));
    let deadline = Instant::now() + REST_WITHIN;
    loop {
        let page = match page(bed, client).await {
            Ok(page) => page,
            Err(error) => {
                return vec![format!(
                    "the rules could not read the gateway's metrics page: {error:#}"
                )]
            }
        };
        let mut findings = nothing_held(&page, placed, holds);
        findings.extend(metrics_add_up(&sent, &page));
        if findings.is_empty() || Instant::now() >= deadline {
            return findings;
        }
        sleep(POLL).await;
    }
}

async fn page(bed: &Bed, client: &Client) -> Result<Vec<Sample>> {
    let page = http::get_text(client, bed.metrics_page(None)?).await?;
    Ok(metrics::parse(&page))
}

/// Rule "nothing held at rest": once every request has ended, the gateway
/// books no request on a worker and holds no ticket. A gateway that placed a
/// request shows its bookings, and one whose spec holds requests its holds.
pub fn nothing_held(page: &[Sample], placed: bool, holds: bool) -> Vec<String> {
    let mut findings = Vec::new();
    for (gauge, shown) in [(BOOKED, placed), (HELD, holds)] {
        let mut rows = page.iter().filter(|sample| sample.name == gauge).peekable();
        if shown && rows.peek().is_none() {
            findings.push(format!(
                "nothing held at rest: the gateway's page shows no `{gauge}`"
            ));
        }
        for row in rows.filter(|row| row.value != 0.0) {
            findings.push(format!(
                "nothing held at rest: `{gauge}` {:?} reads {} once every request ended",
                row.labels, row.value
            ));
        }
    }
    findings
}

/// Whether the spec holds requests: an admission's scheduler enforces.
fn holds_requests(spec: &Value) -> bool {
    admissions(spec).any(enforces)
}

/// Rule "metrics add up": the gateway's answers on the routes the script
/// sent it requests on, of every status, number the requests it sent there.
/// `sent` holds the script's requests to the gateway by route.
pub fn metrics_add_up(sent: &BTreeMap<String, u64>, page: &[Sample]) -> Option<String> {
    let total: u64 = sent.values().sum();
    if total == 0 {
        return None;
    }
    let mut by_status = BTreeMap::<&str, f64>::new();
    let answers = page.iter().filter(|sample| sample.name == ANSWERED);
    for answer in answers.filter(|answer| {
        answer
            .labels
            .get("path")
            .is_some_and(|path| sent.contains_key(path))
    }) {
        let status = answer.labels.get("status_code").map_or("", String::as_str);
        *by_status.entry(status).or_default() += answer.value;
    }
    let answered: f64 = by_status.values().sum();
    if by_status.is_empty() {
        Some(format!(
            "metrics add up: the gateway's page shows no `{ANSWERED}` on {:?}, where the script \
             sent {total} requests",
            sent.keys()
        ))
    } else if answered != total as f64 {
        Some(format!(
            "metrics add up: `{ANSWERED}` counts {answered} answers on {:?} (by status {by_status:?}), \
             where the script sent {total} requests",
            sent.keys()
        ))
    } else {
        None
    }
}

/// The script's requests to the gateway, by route: a send that names a
/// worker goes past the gateway.
fn sent_to_gateway(cell: &Cell) -> BTreeMap<String, u64> {
    let mut sent = BTreeMap::new();
    for step in &cell.script {
        if let Step::Send(send) = step {
            if send.to.is_none() {
                let route = send.path.as_deref().unwrap_or(CHAT).to_string();
                *sent.entry(route).or_default() += u64::from(send.count);
            }
        }
    }
    sent
}

/// Rule "peak under the limit": the most requests a worker ran at once, as
/// the mock worker counts them, stays within the load limit every request to
/// it passes. `peak` is `None` where the worker states no peak.
pub fn peak_under_limit(worker: &str, peak: Option<u64>, limit: f64) -> Option<String> {
    match peak {
        None => Some(format!(
            "peak under the limit: `{worker}` states no peak in flight, under a limit of {limit}"
        )),
        Some(peak) if peak as f64 > limit => Some(format!(
            "peak under the limit: `{worker}` ran {peak} requests at once, over its limit of {limit}"
        )),
        Some(_) => None,
    }
}

/// The load limit of one worker that every request to a worker passes:
/// where each binding of the spec names an admission whose scheduler
/// enforces limits of a single worker, the largest of those admissions'
/// smallest limits. `None` where a request can reach a worker past them.
pub fn worker_limit(spec: &Value) -> Option<f64> {
    let bindings = spec["bindings"].as_array()?;
    let mut limit = None::<f64>;
    for binding in bindings {
        let admission = &spec["admissions"][binding["admission"].as_str()?];
        if !enforces(admission) {
            return None;
        }
        let singles = admission["load_limits"]["single"].as_array()?;
        let smallest = singles
            .iter()
            .filter_map(|single| single["limit"].as_f64())
            .reduce(f64::min)?;
        limit = Some(limit.map_or(smallest, |limit| limit.max(smallest)));
    }
    limit
}

fn admissions(spec: &Value) -> impl Iterator<Item = &Value> {
    spec["admissions"]
        .as_object()
        .into_iter()
        .flat_map(|admissions| admissions.values())
}

fn enforces(admission: &Value) -> bool {
    admission["scheduler"]["mode"] == "enforce"
}

#[cfg(test)]
#[path = "../tests/unit/invariants/tests.rs"]
mod tests;
