//! The rules every cell's run keeps, whatever the cell expects. Each is read
//! once the script has ended and the gateway has come to rest, from the mock
//! workers' own counts and the gateway's metrics page. Each finding names its
//! rule and its numbers. An unreadable rule returns an error so callers can
//! keep harness failures apart from behavioral findings.

use std::{
    collections::BTreeMap,
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use anyhow::{anyhow, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{
    select,
    time::{sleep, sleep_until, timeout, timeout_at, Instant},
};

use crate::{
    bed::Bed,
    cell::{read_spec, Cell, Loaded, Step},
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
/// out in full, or as 499 once the client cut it.
const ANSWERED: &str = "smg_http_responses_total";
/// The route of a send that names none.
const CHAT: &str = "/v1/chat/completions";
/// The gateway's routes the harness reads or writes itself, whose answers are
/// not the script's.
const HARNESS_ROUTES: [&str; 3] = ["/workers", "/workers/{worker_id}", "/readiness"];
/// How long the gateway may take to come to rest once the script has ended:
/// a request the script cut ends at the gateway a moment after the cut, and
/// is answered and let go of only then.
const REST_WITHIN: Duration = Duration::from_secs(5);
/// How long one at-rest poll of the bed may take before it is treated as a
/// stalled observation rather than waiting out the rest of `REST_WITHIN`.
const READ_TIMEOUT: Duration = Duration::from_secs(2);
/// Short grace given to an in-flight read when `REST_WITHIN` runs out after an
/// earlier reading broke a rule, so a normal-speed read returns its findings
/// instead of a harness error while a stalled read still stops promptly.
const IN_FLIGHT_GRACE: Duration = Duration::from_millis(250);
/// The pause between two reads of the page.
const POLL: Duration = Duration::from_millis(50);

/// One reading at rest across every gateway and the controller, where one runs.
struct AtRest {
    booked: Vec<Series>,
    gateways: Vec<(String, Vec<Sample>)>,
    controller: Option<(String, Vec<Sample>)>,
}

/// Evaluates the rules on a cell's run, returning `Err` when the harness could
/// not read the spec, a worker's count, or the gateway's metrics page at rest.
pub(crate) async fn evaluate(
    cell: &Loaded,
    seen: &Seen,
    bed: &Bed,
    client: &Client,
) -> Result<Vec<String>> {
    let spec_bytes = cell.final_spec().ok_or_else(|| {
        anyhow!("the rules could not read the cell's spec: its final spec file was not loaded")
    })?;
    let spec = read_spec(spec_bytes)
        .map_err(|error| anyhow!("the rules could not read the cell's spec: {error}"))?;
    let holds: Vec<Series> = holding(&spec).collect();
    let sent = sent_by_gateway(&cell.cell);
    settle_within(
        REST_WITHIN,
        READ_TIMEOUT,
        IN_FLIGHT_GRACE,
        || at_rest(seen, bed, client),
        |read: &AtRest| rules_at_rest(read, &holds, &sent),
    )
    .await
}

/// Applies every at-rest rule across the bed's gateways and controller.
fn rules_at_rest(read: &AtRest, holds: &[Series], sent: &BTreeMap<String, u64>) -> Vec<String> {
    let many = read.gateways.len() > 1;
    let label = |name: &str, finding: String| {
        if many {
            format!("`{name}`: {finding}")
        } else {
            finding
        }
    };
    let mut findings = Vec::new();
    if many {
        for row in &read.booked {
            let shown = read
                .gateways
                .iter()
                .any(|(_, page)| page.iter().any(|sample| row.is(sample)));
            if !shown {
                findings.push(format!(
                    "nothing held at rest: no gateway's page shows `{}` of {} `{}`",
                    row.gauge, row.label, row.value
                ));
            }
        }
    }
    for (name, page) in &read.gateways {
        let shown = if many {
            holds.to_vec()
        } else {
            [read.booked.as_slice(), holds].concat()
        };
        for finding in nothing_held(page, &shown) {
            findings.push(label(name, finding));
        }
        let sent_here = sent.get(name).copied().unwrap_or(0);
        if let Some(finding) = metrics_add_up(sent_here, page) {
            findings.push(label(name, finding));
        }
    }
    if let Some((name, page)) = &read.controller {
        for finding in nothing_held(page, holds) {
            findings.push(format!("`{name}`: {finding}"));
        }
    }
    findings
}

/// The findings of `rules` on the first reading that breaks none, or on the
/// last breaking reading when the deadline fires between polls or during an
/// in-flight read that still breaks a rule before `deadline + in_flight_grace`.
/// A failed or stalled read, a reading completing at or after the absolute
/// grace cutoff, a late clean read after the deadline, or a deadline reached
/// before any reading completed returns `Err`.
async fn settle_within<T, F: Future<Output = Result<T>>>(
    within: Duration,
    read_timeout: Duration,
    in_flight_grace: Duration,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<Vec<String>> {
    let deadline_at = Instant::now() + within;
    settle_with(
        sleep_until(deadline_at),
        Some(deadline_at),
        read_timeout,
        in_flight_grace,
        read,
        rules,
    )
    .await
}

#[cfg(test)]
async fn settle<T, F: Future<Output = Result<T>>>(
    deadline: impl Future<Output = ()>,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<Vec<String>> {
    settle_with(deadline, None, READ_TIMEOUT, IN_FLIGHT_GRACE, read, rules).await
}

async fn settle_with<T, F: Future<Output = Result<T>>>(
    deadline: impl Future<Output = ()>,
    deadline_at: Option<Instant>,
    read_timeout: Duration,
    in_flight_grace: Duration,
    mut read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<Vec<String>> {
    tokio::pin!(deadline);
    let grace_cutoff = deadline_at.map(|at| at + in_flight_grace);
    let mut last: Option<Vec<String>> = None;
    loop {
        let started = AtomicBool::new(false);
        let timed = timeout(read_timeout, async {
            started.store(true, Ordering::Relaxed);
            read().await
        });
        tokio::pin!(timed);
        let page = select! {
            biased;
            () = &mut deadline => {
                let Some(previous) = last else {
                    return Err(anyhow!(
                        "the rules finished no reading at rest within {REST_WITHIN:?}: a worker's \
                         count or the metrics page did not answer"
                    ));
                };
                if !started.load(Ordering::Relaxed) {
                    return Ok(previous);
                }
                let cutoff = grace_cutoff.unwrap_or_else(|| Instant::now() + in_flight_grace);
                if Instant::now() >= cutoff {
                    return Err(anyhow!(
                        "the rules could not read the bed at rest: an at-rest read did not \
                         finish within {in_flight_grace:?} after {REST_WITHIN:?}"
                    ));
                }
                return match timeout_at(cutoff, &mut timed).await {
                    Ok(Ok(Ok(page))) => {
                        if Instant::now() >= cutoff {
                            return Err(anyhow!(
                                "the rules could not read the bed at rest: an at-rest read did \
                                 not finish within {in_flight_grace:?} after {REST_WITHIN:?}"
                            ));
                        }
                        let findings = rules(&page);
                        if findings.is_empty() {
                            Err(anyhow!(
                                "the rules could not confirm the bed came to rest within \
                                 {REST_WITHIN:?}: a read still in flight answered clean after \
                                 the deadline"
                            ))
                        } else {
                            Ok(findings)
                        }
                    }
                    Ok(Ok(Err(error))) => Err(anyhow!(
                        "the rules could not read the bed at rest: {error:#}"
                    )),
                    Ok(Err(_)) | Err(_) => Err(anyhow!(
                        "the rules could not read the bed at rest: an at-rest read did not \
                         finish within {in_flight_grace:?} after {REST_WITHIN:?}"
                    )),
                };
            }
            page = &mut timed => match page {
                Ok(result) => result.map_err(|error| {
                    anyhow!("the rules could not read the bed at rest: {error:#}")
                })?,
                Err(_) => {
                    return Err(anyhow!(
                        "the rules could not read the bed at rest: at-rest read did not answer \
                         within {read_timeout:?}"
                    ));
                }
            }
        };
        if let Some(deadline_at) = deadline_at {
            let now = Instant::now();
            if now >= deadline_at {
                if last.is_none() {
                    return Err(anyhow!(
                        "the rules finished no reading at rest within {REST_WITHIN:?}: a worker's \
                         count or the metrics page did not answer"
                    ));
                }
                if now >= deadline_at + in_flight_grace {
                    return Err(anyhow!(
                        "the rules could not read the bed at rest: an at-rest read did not \
                         finish within {in_flight_grace:?} after {REST_WITHIN:?}"
                    ));
                }
                let findings = rules(&page);
                return if findings.is_empty() {
                    Err(anyhow!(
                        "the rules could not confirm the bed came to rest within \
                         {REST_WITHIN:?}: a read still in flight answered clean after \
                         the deadline"
                    ))
                } else {
                    Ok(findings)
                };
            }
        }
        let findings = rules(&page);
        if findings.is_empty() {
            return Ok(findings);
        }
        last = Some(findings);
        select! {
            biased;
            () = &mut deadline => return Ok(last.unwrap_or_default()),
            () = sleep(POLL) => {}
        }
    }
}

/// One reading at rest: the bookings the pages must show, then every
/// gateway's page and the controller's. Each worker's count is read first, so
/// a request it counted was booked at its gateway before the pages are read.
async fn at_rest(seen: &Seen, bed: &Bed, client: &Client) -> Result<AtRest> {
    let mut booked = Vec::new();
    for worker in &bed.workers {
        // The gateway retires a removed worker's series on removal.
        if worker.is_listed() && placed(seen, &worker.name, bed.received(client, worker).await?) {
            booked.push(Series {
                gauge: BOOKED,
                label: "worker",
                value: worker.url.clone(),
            });
        }
    }
    let mut gateways = Vec::new();
    for name in bed.gateway_names() {
        let page = http::get_text(client, bed.metrics_page(Some(&name))?).await?;
        gateways.push((name, metrics::parse(&page)));
    }
    let controller = match bed.controller_name() {
        Some(name) => {
            let page = http::get_text(client, bed.metrics_page(Some(name))?).await?;
            Some((name.to_string(), metrics::parse(&page)))
        }
        None => None,
    };
    Ok(AtRest {
        booked,
        gateways,
        controller,
    })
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
                "nothing held at rest: the page shows no `{}` of {} `{}`",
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
/// the route it matched, or `other`, and the harness's own calls are left
/// out.
fn counted(path: &str) -> bool {
    let route = path.split_once('?').map_or(path, |(route, _)| route);
    let worker_id = route
        .strip_prefix("/workers/")
        .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'));
    !HARNESS_ROUTES.contains(&route) && !worker_id
}

/// The script's requests to each gateway that the rule counts: a send that
/// names a worker goes past every gateway.
fn sent_by_gateway(cell: &Cell) -> BTreeMap<String, u64> {
    let gateways = cell.gateway_names();
    let mut counts: BTreeMap<String, u64> = gateways.iter().map(|name| (name.clone(), 0)).collect();
    let default = gateways.first().map(String::as_str);
    for step in &cell.script {
        let Step::Send(send) = step else { continue };
        if send.to.is_some() || !counted(send.path.as_deref().unwrap_or(CHAT)) {
            continue;
        }
        let via = send.via.as_ref().and_then(Option::as_deref).or(default);
        if let Some(via) = via {
            *counts.entry(via.to_string()).or_default() += u64::from(send.count);
        }
    }
    counts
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
