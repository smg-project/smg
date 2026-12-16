//! The rules every cell's run keeps, whatever the cell expects. Each is read
//! once the script has ended and the gateway has come to rest, from the mock
//! workers' own counts and the gateway's metrics page. Each finding names its
//! rule and its numbers. A rule that cannot be read is a finding too.

use std::{collections::BTreeMap, future::Future, time::Duration};

use anyhow::{anyhow, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{select, time::sleep};

use crate::{
    bed::Bed,
    cell::{Cell, Loaded, Step},
    http,
    metrics::{self, Sample},
    script::Seen,
    yaml,
};

/// The requests the gateway placed on a worker that have not ended, by
/// worker.
const BOOKED: &str = "smg_worker_requests_active";
/// The tickets an admission holds now.
const HELD: &str = "smg_policy_admission_held";
/// The gateway's answers by route and status, each counted once it has gone
/// out in full, or as 499 once the client cut it.
const ANSWERED: &str = "smg_http_responses_total";
/// The route of a send that names none.
const CHAT: &str = "/v1/chat/completions";
/// The gateway's routes the harness reads itself, whose answers are not the
/// script's.
const HARNESS_ROUTES: [&str; 2] = ["/workers", "/readiness"];
/// How long the gateway may take to come to rest once the script has ended:
/// a request the script cut ends at the gateway a moment after the cut, and
/// is answered and let go of only then.
const REST_WITHIN: Duration = Duration::from_secs(5);
/// The pause between two reads of the page.
const POLL: Duration = Duration::from_millis(50);

/// The findings of the rules on a cell's run whose script has ended, its
/// open requests with it.
pub async fn check(cell: &Loaded, seen: &Seen, bed: &Bed, client: &Client) -> Vec<String> {
    match evaluate(cell, seen, bed, client).await {
        Ok(findings) => findings,
        Err(error) => vec![format!("{error:#}")],
    }
}

/// Evaluates the rules on a cell's run, returning `Err` when the harness could
/// not read the spec, a worker's count, or the gateway's metrics page at rest.
pub(crate) async fn evaluate(
    cell: &Loaded,
    seen: &Seen,
    bed: &Bed,
    client: &Client,
) -> Result<Vec<String>> {
    let spec = yaml::read_spec(&cell.spec_text)
        .map_err(|error| anyhow!("the rules could not read the cell's spec: {error}"))?;
    let holds: Vec<Series> = holding(&spec).collect();
    let sent = sent_to_gateway(&cell.cell);
    settle(
        sleep(REST_WITHIN),
        || at_rest(seen, bed, client),
        |(booked, page): &(Vec<Series>, Vec<Sample>)| {
            let shown = [booked.as_slice(), holds.as_slice()].concat();
            let mut findings = nothing_held(page, &shown);
            findings.extend(metrics_add_up(sent, page));
            findings
        },
    )
    .await
}

/// The findings of `rules` on the first reading that breaks none, or on the
/// last one read before `deadline`. A failed read or a deadline reached before
/// any reading completed returns `Err`.
async fn settle<T, F: Future<Output = Result<T>>>(
    deadline: impl Future<Output = ()>,
    mut read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<Vec<String>> {
    let mut last = None;
    let reads = async {
        loop {
            let page = read().await.map_err(|error| {
                anyhow!("the rules could not read the gateway at rest: {error:#}")
            })?;
            let findings = rules(&page);
            if findings.is_empty() {
                return Ok(findings);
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
    match settled {
        Some(result) => result,
        None => last.ok_or_else(|| {
            anyhow!(
                "the rules finished no reading at rest within {REST_WITHIN:?}: a worker's \
                 count or the metrics page did not answer"
            )
        }),
    }
}

/// One reading at rest: the bookings the page must show, then the page. Each
/// worker's count is read first, so a request it counted was booked at the
/// gateway before the page is read.
async fn at_rest(seen: &Seen, bed: &Bed, client: &Client) -> Result<(Vec<Series>, Vec<Sample>)> {
    let mut booked = Vec::new();
    for worker in &bed.workers {
        if placed(seen, &worker.name, bed.received(client, worker).await?) {
            booked.push(Series {
                gauge: BOOKED,
                label: "worker",
                value: worker.url.clone(),
            });
        }
    }
    let page = http::get_text(client, bed.metrics_page(None)?).await?;
    Ok((booked, metrics::parse(&page)))
}

/// A row the page must show: the row of `gauge` whose `label` reads `value`.
#[derive(Debug, Clone, PartialEq)]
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

/// Whether the gateway placed a request on `worker`, which counts `counted`
/// requests at rest: its count passes the script's own requests it counted.
fn placed(seen: &Seen, worker: &str, counted: u64) -> bool {
    counted > seen.own.get(worker).copied().unwrap_or(0)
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
    let mut by_status = BTreeMap::<&str, f64>::new();
    let answers = page.iter().filter(|sample| sample.name == ANSWERED);
    for answer in
        answers.filter(|answer| answer.labels.get("path").is_some_and(|path| counted(path)))
    {
        let status = answer.labels.get("status_code").map_or("", String::as_str);
        *by_status.entry(status).or_default() += answer.value;
    }
    let answered: f64 = by_status.values().sum();
    // The page writes no row of a family that has counted nothing.
    if by_status.is_empty() && sent > 0 {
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
