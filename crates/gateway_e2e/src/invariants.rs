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

use anyhow::{anyhow, Context, Result};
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
    script::{self, Seen},
    suite::Checks,
};

pub(crate) mod rate_limit;

/// The requests the gateway placed on a worker that have not ended, by
/// worker.
const BOOKED: &str = "smg_worker_requests_active";
/// The tickets an admission holds now.
const HELD: &str = "smg_policy_admission_held";
/// Every live booking and hold gauge that must read zero once every request ended.
const ZERO_AT_REST: [&str; 6] = [
    BOOKED,
    HELD,
    "smg_admission_inflight",
    "smg_admission_queue_depth",
    "smg_pd_prefill_admission_inflight",
    "smg_pd_prefill_admission_queued",
];
/// Priority-scheduler gauges refreshed on a 5 s sampler tick rather than live.
const SAMPLED_ZERO_AT_REST: [&str; 2] = ["smg_scheduler_inflight", "smg_scheduler_queue_depth"];
/// Priority-scheduler classes emitted by `sample_metrics` on every tick
/// (`Class::ALL` in `model_gateway/src/middleware/scheduler/class.rs`).
const SCHEDULER_CLASSES: [&str; 4] = ["bulk", "default", "interactive", "system"];
/// Load-limit use ratio: reads zero at rest for pure `sent.*` dispatch-credit limits.
const LOAD_LIMIT_USE: &str = "smg_policy_admission_load_limit_use_ratio";
/// Workers counted by a load limit: zero means stale reports, where use ratio reads 1.
const LOAD_LIMIT_WORKERS: &str = "smg_policy_admission_load_limit_workers";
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
/// Wait past one tick of the gateway's scheduler sampler (`SAMPLER_INTERVAL`, 5 s, in
/// `model_gateway/src/middleware/scheduler/state.rs`) after live drain before reading
/// `SAMPLED_ZERO_AT_REST`, so neither a stale zero nor a stale busy sample decides the rule.
/// Keep it above that interval.
const SCHEDULER_SAMPLE_WAIT: Duration = Duration::from_secs(6);
/// The pause between two reads of the page.
const POLL: Duration = Duration::from_millis(50);

/// One reading at rest across every gateway and the controller, where one runs.
struct AtRest {
    booked: Vec<Series>,
    gateways: Vec<(String, Vec<Sample>)>,
    controller: Option<(String, Vec<Sample>)>,
}

/// A pure `sent.*` load limit whose dispatch credit must return to zero at rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreditLimit {
    pub admission: String,
    pub role: String,
    pub load_limit: String,
}

/// Invariant findings gathered so far alongside the settled gateway metrics
/// pages and any observation error that interrupted a later stage.
pub(crate) struct Evaluation {
    pub findings: Vec<String>,
    pub gateways: Option<Vec<(String, Vec<Sample>)>>,
    pub error: Option<anyhow::Error>,
}

/// The findings of the rules on a cell's run whose script has ended, its
/// open requests with it.
pub async fn check(cell: &Loaded, seen: &Seen, bed: &Bed, client: &Client) -> Vec<String> {
    let mut evaluation = evaluate(cell, seen, bed, client, Checks::All).await;
    if let Some(error) = evaluation.error {
        evaluation.findings.push(format!("{error:#}"));
    }
    evaluation.findings
}

/// Evaluates the rules on a cell's run. Under [`Checks::UntilBroken`], stops as
/// soon as a stage records a behavioral finding so a later read error cannot
/// mask it. Under [`Checks::All`], keeps every finding gathered before any
/// observation error.
pub(crate) async fn evaluate(
    cell: &Loaded,
    seen: &Seen,
    bed: &Bed,
    client: &Client,
    checks: Checks,
) -> Evaluation {
    evaluate_with(
        cell,
        seen,
        bed,
        client,
        checks,
        REST_WITHIN,
        SCHEDULER_SAMPLE_WAIT,
    )
    .await
}

async fn evaluate_with(
    cell: &Loaded,
    seen: &Seen,
    bed: &Bed,
    client: &Client,
    checks: Checks,
    rest_within: Duration,
    scheduler_wait: Duration,
) -> Evaluation {
    let mut findings = Vec::new();
    let Some(spec_bytes) = cell.final_spec() else {
        return Evaluation {
            findings,
            gateways: None,
            error: Some(anyhow!(
                "the rules could not read the cell's spec: its final spec file was not loaded"
            )),
        };
    };
    let spec = match read_spec(spec_bytes) {
        Ok(spec) => spec,
        Err(error) => {
            return Evaluation {
                findings,
                gateways: None,
                error: Some(anyhow!("the rules could not read the cell's spec: {error}")),
            };
        }
    };
    let gateway_names = bed.gateway_names();
    let gateways: Vec<(&str, &[Sample])> = gateway_names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let page = seen
                .page(name)
                .or_else(|| (index == 0).then_some(seen.metrics.as_slice()))
                .unwrap_or(&[]);
            (name.as_str(), page)
        })
        .collect();
    let controller = bed
        .controller_name()
        .map(|name| (name, seen.page(name).unwrap_or(&[])));
    let fill = |text: &str, number: u32| script::fill(text, Some(number), bed);
    findings.extend(rate_limit::check_loaded(
        cell,
        seen,
        &gateways,
        seen.duration,
        controller,
        &fill,
    ));
    if checks == Checks::UntilBroken && !findings.is_empty() {
        return Evaluation {
            findings,
            gateways: None,
            error: None,
        };
    }
    let holds: Vec<Series> = holding(&spec).collect();
    let credits = credit_limits(&spec);
    let sent = sent_by_gateway(&cell.cell);
    let gateways = match settle_within(
        rest_within,
        READ_TIMEOUT,
        IN_FLIGHT_GRACE,
        || at_rest(seen, bed, client),
        |read: &AtRest| rules_at_rest(read, &holds, &credits, &sent),
    )
    .await
    {
        Ok((rest_findings, read)) => {
            findings.extend(rest_findings);
            Some(read.gateways)
        }
        Err(error) => {
            return Evaluation {
                findings,
                gateways: None,
                error: Some(error),
            };
        }
    };
    if checks == Checks::UntilBroken && !findings.is_empty() {
        return Evaluation {
            findings,
            gateways,
            error: None,
        };
    }
    if priority_scheduler_enabled(&cell.cell.gateway.args) {
        match settle_after_within(
            sleep(scheduler_wait),
            rest_within,
            READ_TIMEOUT,
            IN_FLIGHT_GRACE,
            || gateway_pages(bed, client),
            |pages| scheduler_rules_at_rest(pages),
        )
        .await
        {
            Ok((sched_findings, _)) => findings.extend(sched_findings),
            Err(error) => {
                return Evaluation {
                    findings,
                    gateways,
                    error: Some(error),
                };
            }
        }
    }
    Evaluation {
        findings,
        gateways,
        error: None,
    }
}

/// Applies every at-rest rule across the bed's gateways and controller.
fn rules_at_rest(
    read: &AtRest,
    holds: &[Series],
    credits: &[CreditLimit],
    sent: &BTreeMap<String, u64>,
) -> Vec<String> {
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
        for finding in credits_at_rest(credits, page) {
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
        for finding in credits_at_rest(credits, page) {
            findings.push(format!("`{name}`: {finding}"));
        }
    }
    findings
}

/// The findings of `rules` on the first reading that breaks none, or on the
/// last breaking reading when the deadline fires between polls or during an
/// in-flight read that still breaks a rule before `deadline + in_flight_grace`,
/// alongside that reading. A failed or stalled read, a reading completing at
/// or after the absolute grace cutoff, a late clean read after the deadline,
/// or a deadline reached before any reading completed returns `Err`.
async fn settle_within<T, F: Future<Output = Result<T>>>(
    within: Duration,
    read_timeout: Duration,
    in_flight_grace: Duration,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<(Vec<String>, T)> {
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
    settle_with(deadline, None, READ_TIMEOUT, IN_FLIGHT_GRACE, read, rules)
        .await
        .map(|(findings, _)| findings)
}

async fn settle_with<T, F: Future<Output = Result<T>>>(
    deadline: impl Future<Output = ()>,
    deadline_at: Option<Instant>,
    read_timeout: Duration,
    in_flight_grace: Duration,
    mut read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<(Vec<String>, T)> {
    tokio::pin!(deadline);
    let grace_cutoff = deadline_at.map(|at| at + in_flight_grace);
    let mut last: Option<(Vec<String>, T)> = None;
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
                            Ok((findings, page))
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
                    Ok((findings, page))
                };
            }
        }
        let findings = rules(&page);
        if findings.is_empty() {
            return Ok((findings, page));
        }
        select! {
            biased;
            () = &mut deadline => return Ok((findings, page)),
            () = sleep(POLL) => last = Some((findings, page)),
        }
    }
}

/// Waits for `ready` before polling `read` until `rules` breaks none or
/// `within` runs out.
async fn settle_after_within<T, F: Future<Output = Result<T>>>(
    ready: impl Future<Output = ()>,
    within: Duration,
    read_timeout: Duration,
    in_flight_grace: Duration,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<(Vec<String>, T)> {
    ready.await;
    settle_within(within, read_timeout, in_flight_grace, read, rules).await
}

/// Waits for `ready` before polling `read` until `rules` breaks none or
/// `deadline` runs out.
#[cfg(test)]
async fn settle_after<T, F: Future<Output = Result<T>>, D: Future<Output = ()>>(
    ready: impl Future<Output = ()>,
    deadline: impl FnOnce() -> D,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Result<Vec<String>> {
    ready.await;
    settle(deadline(), read, rules).await
}

fn priority_scheduler_enabled(args: &[String]) -> bool {
    args.iter().any(|arg| arg == "--priority-scheduler-enabled")
}

async fn gateway_pages(bed: &Bed, client: &Client) -> Result<Vec<(String, Vec<Sample>)>> {
    let mut gateways = Vec::new();
    for name in bed.gateway_names() {
        let url = bed
            .metrics_page(Some(&name))
            .with_context(|| format!("gateway `{name}`'s metrics page"))?;
        let page = http::get_text(client, url)
            .await
            .with_context(|| format!("gateway `{name}`'s metrics page"))?;
        gateways.push((name, metrics::parse(&page)));
    }
    Ok(gateways)
}

fn scheduler_rules_at_rest(gateways: &[(String, Vec<Sample>)]) -> Vec<String> {
    let many = gateways.len() > 1;
    let mut findings = Vec::new();
    for (name, page) in gateways {
        for finding in scheduler_nothing_held(page) {
            if many {
                findings.push(format!("`{name}`: {finding}"));
            } else {
                findings.push(finding);
            }
        }
    }
    findings
}

/// Rule "nothing held at rest" for priority-scheduler gauges, sampled every 5 s.
pub fn scheduler_nothing_held(page: &[Sample]) -> Vec<String> {
    let mut findings = Vec::new();
    for gauge in SAMPLED_ZERO_AT_REST {
        for class in SCHEDULER_CLASSES {
            let shown = page.iter().any(|sample| {
                sample.name == gauge
                    && sample.labels.get("class").map(String::as_str) == Some(class)
            });
            if !shown {
                findings.push(format!(
                    "nothing held at rest: the page shows no `{gauge}` of class `{class}`"
                ));
            }
        }
    }
    for row in page
        .iter()
        .filter(|sample| SAMPLED_ZERO_AT_REST.contains(&sample.name.as_str()))
        .filter(|row| row.value != 0.0)
    {
        findings.push(format!(
            "nothing held at rest: `{}` {:?} reads {} once every request ended",
            row.name, row.labels, row.value
        ));
    }
    findings
}

/// One reading at rest: the bookings the pages must show, then every
/// gateway's page and the controller's. Each worker's count is read first, so
/// a request it counted was booked at its gateway before the pages are read.
async fn at_rest(seen: &Seen, bed: &Bed, client: &Client) -> Result<AtRest> {
    let mut booked = Vec::new();
    for worker in &bed.workers {
        // The gateway retires a removed worker's series on removal.
        if !worker.is_listed() {
            continue;
        }
        let count = bed
            .received(client, worker)
            .await
            .with_context(|| format!("worker `{}`'s count", worker.name))?;
        if placed(seen, &worker.name, count) {
            booked.push(Series {
                gauge: BOOKED,
                label: "worker",
                value: worker.url.clone(),
            });
        }
    }
    let gateways = gateway_pages(bed, client).await?;
    let controller = match bed.controller_name() {
        Some(name) => {
            let url = bed
                .metrics_page(Some(name))
                .with_context(|| format!("controller `{name}`'s metrics page"))?;
            let page = http::get_text(client, url)
                .await
                .with_context(|| format!("controller `{name}`'s metrics page"))?;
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

/// Rule "nothing held at rest": once every request has ended, every booking
/// and hold gauge reads zero. The page shows each row of `shown`.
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
        .filter(|sample| ZERO_AT_REST.contains(&sample.name.as_str()));
    for row in gauges.filter(|row| row.value != 0.0) {
        findings.push(format!(
            "nothing held at rest: `{}` {:?} reads {} once every request ended",
            row.name, row.labels, row.value
        ));
    }
    findings
}

/// Pure `sent.*` load limits whose dispatch credit clears at rest: either
/// `sent.in_flight` alone, or `sent.*` whose first binding's primary profile
/// for that role sets neither `sent_report_delay_ms` nor `sent_ttl_ms`.
pub fn credit_limits(spec: &Value) -> Vec<CreditLimit> {
    let mut out = Vec::new();
    for (name, admission) in bound_admissions(spec) {
        let roles = admission["load_limits"].as_object().into_iter().flatten();
        for (role, rules) in roles {
            let retained = retains_sent_after_end(spec, name, role);
            let rules = rules.as_array().into_iter().flatten();
            for (index, rule) in rules.enumerate() {
                let Some(metrics) = rule["metrics"].as_array().filter(|m| !m.is_empty()) else {
                    continue;
                };
                let all_sent = metrics
                    .iter()
                    .all(|m| m["name"].as_str().is_some_and(|n| n.starts_with("sent.")));
                let only_in_flight = metrics
                    .iter()
                    .all(|m| m["name"].as_str() == Some("sent.in_flight"));
                if all_sent && (only_in_flight || !retained) {
                    out.push(CreditLimit {
                        admission: name.to_string(),
                        role: role.clone(),
                        load_limit: index.to_string(),
                    });
                }
            }
        }
    }
    out
}

/// Rule "nothing held at rest" for dispatch credits: every pure `sent.*` load
/// limit row whose worker count is positive reads 0 at rest.
pub fn credits_at_rest(credits: &[CreditLimit], page: &[Sample]) -> Vec<String> {
    if credits.is_empty() {
        return Vec::new();
    }
    let mut findings = Vec::new();
    for row in page.iter().filter(|sample| sample.name == LOAD_LIMIT_USE) {
        let matches = credits.iter().any(|credit| {
            row.labels.get("admission").map(String::as_str) == Some(credit.admission.as_str())
                && row.labels.get("role").map(String::as_str) == Some(credit.role.as_str())
                && row.labels.get("load_limit").map(String::as_str)
                    == Some(credit.load_limit.as_str())
        });
        if !matches {
            continue;
        }
        let workers = page
            .iter()
            .find(|sample| sample.name == LOAD_LIMIT_WORKERS && sample.labels == row.labels);
        match workers {
            None => findings.push(format!(
                "nothing held at rest: the page shows no `{LOAD_LIMIT_WORKERS}` for {:?}",
                row.labels
            )),
            // With zero counted workers (stale reports), Grand Central writes use_ratio = 1.
            Some(workers) if workers.value == 0.0 => {}
            Some(_) if row.value != 0.0 => findings.push(format!(
                "nothing held at rest: `{LOAD_LIMIT_USE}` {:?} reads {} once every request ended",
                row.labels, row.value
            )),
            Some(_) => {}
        }
    }
    findings
}

fn retains_sent_after_end(spec: &Value, admission: &str, role: &str) -> bool {
    let Some(first) = spec["bindings"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|binding| binding["admission"].as_str() == Some(admission))
    else {
        return false;
    };
    let Some(profile_name) = primary_profile_for_role(&first["profile"], role) else {
        return false;
    };
    let profile = &spec["profiles"][profile_name];
    !profile["sent_report_delay_ms"].is_null() || !profile["sent_ttl_ms"].is_null()
}

fn primary_profile_for_role<'a>(slot: &'a Value, role: &str) -> Option<&'a str> {
    if let Some(name) = slot.as_str() {
        (role == "single").then_some(name)
    } else {
        slot.as_object()?.get(role)?.as_str()
    }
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
pub(crate) fn bound_admissions(spec: &Value) -> BTreeMap<&str, &Value> {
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
