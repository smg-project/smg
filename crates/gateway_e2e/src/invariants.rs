use std::{collections::BTreeMap, future::Future, time::Duration};

use anyhow::{Context, Result};
use reqwest::Client;
use serde_json::Value;
use tokio::{select, time::sleep};

use crate::{
    bed::{Bed, Worker},
    cell::{Cell, Loaded, Step},
    http,
    metrics::{self, Sample},
    script::{self, Seen},
};

pub(crate) mod rate_limit;

const BOOKED: &str = "smg_worker_requests_active";
const HELD: &str = "smg_policy_admission_held";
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
/// Equals `Class::ALL` in `model_gateway/src/middleware/scheduler/class.rs`.
const SCHEDULER_CLASSES: [&str; 4] = ["bulk", "default", "interactive", "system"];
const LOAD_LIMIT_USE: &str = "smg_policy_admission_load_limit_use_ratio";
/// Workers counted by a load limit: where it counts none, the use ratio reads 1.
const LOAD_LIMIT_WORKERS: &str = "smg_policy_admission_load_limit_workers";
const ANSWERED: &str = "smg_http_responses_total";
const CHAT: &str = "/v1/chat/completions";
const HARNESS_ROUTES: [&str; 3] = ["/workers", "/workers/{worker_id}", "/readiness"];
const REST_WITHIN: Duration = Duration::from_secs(5);
/// Wait past one tick of the gateway's scheduler sampler (`SAMPLER_INTERVAL`, 5 s) after live drain
/// before reading `SAMPLED_ZERO_AT_REST`; keep it above that interval.
const SCHEDULER_SAMPLE_WAIT: Duration = Duration::from_secs(6);
const POLL: Duration = Duration::from_millis(50);

struct AtRest {
    booked: Vec<Series>,
    gateways: Vec<(String, Vec<Sample>)>,
    controller: Option<(String, Vec<Sample>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreditLimit {
    pub admission: String,
    pub role: String,
    pub load_limit: String,
}

pub async fn check(cell: &Loaded, seen: &Seen, bed: &Bed, client: &Client) -> Vec<String> {
    check_with_page(cell, seen, bed, client).await.0
}

pub(crate) async fn check_with_page(
    cell: &Loaded,
    seen: &Seen,
    bed: &Bed,
    client: &Client,
) -> (Vec<String>, Option<Vec<(String, Vec<Sample>)>>) {
    let Some(spec_bytes) = cell.final_spec() else {
        return (
            vec![
                "the rules could not read the cell's spec: its final spec file was not loaded"
                    .to_string(),
            ],
            None,
        );
    };
    let spec = match serde_yaml::from_slice::<Value>(spec_bytes) {
        Ok(spec) => spec,
        Err(error) => {
            return (
                vec![format!("the rules could not read the cell's spec: {error}")],
                None,
            )
        }
    };
    let mut findings = Vec::new();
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
    let holds: Vec<Series> = holding(&spec).collect();
    let credits = credit_limits(&spec);
    let sent = sent_by_gateway(&cell.cell);
    let (at_rest_findings, last) = settle(
        sleep(REST_WITHIN),
        || at_rest(seen, bed, client),
        |read: &AtRest| rules_at_rest(read, &holds, &credits, &sent),
    )
    .await;
    findings.extend(at_rest_findings);
    if priority_scheduler_enabled(&cell.cell.gateway.args) {
        findings.extend(
            settle_after(
                sleep(SCHEDULER_SAMPLE_WAIT),
                || sleep(REST_WITHIN),
                || gateway_pages(bed, client),
                |pages| scheduler_rules_at_rest(pages),
            )
            .await,
        );
    }
    (findings, last.map(|read| read.gateways))
}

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

async fn settle<T, F: Future<Output = Result<T>>>(
    deadline: impl Future<Output = ()>,
    mut read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> (Vec<String>, Option<T>) {
    let mut last: Option<(Vec<String>, T)> = None;
    let reads = async {
        loop {
            let page = match read().await {
                Ok(page) => page,
                Err(error) => {
                    return (
                        vec![format!(
                            "the rules could not read the bed at rest: {error:#}"
                        )],
                        None,
                    )
                }
            };
            let findings = rules(&page);
            if findings.is_empty() {
                return (findings, Some(page));
            }
            last = Some((findings, page));
            sleep(POLL).await;
        }
    };
    let settled = select! {
        biased;
        () = deadline => None,
        findings = reads => Some(findings),
    };
    settled.unwrap_or_else(|| {
        last.map_or_else(
            || {
                (
                    vec![format!(
                        "the rules finished no reading at rest within {REST_WITHIN:?}: a worker's \
                         count or the metrics page did not answer"
                    )],
                    None,
                )
            },
            |(findings, page)| (findings, Some(page)),
        )
    })
}

async fn settle_after<T, F: Future<Output = Result<T>>, D: Future<Output = ()>>(
    ready: impl Future<Output = ()>,
    deadline: impl FnOnce() -> D,
    read: impl FnMut() -> F,
    rules: impl Fn(&T) -> Vec<String>,
) -> Vec<String> {
    ready.await;
    settle(deadline(), read, rules).await.0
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
        gateways.push((
            name,
            metrics::parse_strict(&page).with_context(|| format!("GET {url}"))?,
        ));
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

/// Each worker's count is read first, so a request it counted was booked at its gateway before the
/// pages are read.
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
        if placed_since_registration(seen, worker, count) {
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
            let parsed = metrics::parse_strict(&page).with_context(|| format!("GET {url}"))?;
            Some((name.to_string(), parsed))
        }
        None => None,
    };
    Ok(AtRest {
        booked,
        gateways,
        controller,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    pub gauge: &'static str,
    pub label: &'static str,
    pub value: String,
}

impl Series {
    fn is(&self, sample: &Sample) -> bool {
        sample.name == self.gauge
            && sample.labels.get(self.label).is_some_and(|value| {
                let value = value.trim_end_matches('/');
                value == self.value
                    || (self.label == "worker" && crate::bed::strip_dp_rank(value) == self.value)
            })
    }
}

/// Removal on `replace` retires the earlier registration's active-request series. A provider's
/// router books nothing on the worker it picks.
fn placed_since_registration(seen: &Seen, worker: &Worker, counted: u64) -> bool {
    if worker.is_provider() {
        return false;
    }
    let since = counted.saturating_sub(worker.prior_before_registration());
    let own_before = seen
        .own_before_replace
        .get(&worker.name)
        .copied()
        .unwrap_or(0);
    let own_since = seen
        .own
        .get(&worker.name)
        .copied()
        .unwrap_or(0)
        .saturating_sub(own_before);
    if seen.stopped_gateways.is_empty() {
        return since > own_since;
    }
    let (after, replace_at) = seen
        .replaced_at
        .get(&worker.name)
        .copied()
        .unwrap_or((0, Duration::ZERO));
    let default_gw = seen.gateways.first().map_or("gateway", String::as_str);
    let booked_row = Series {
        gauge: BOOKED,
        label: "worker",
        value: worker.url.clone(),
    };
    let has_booked = |page: &[Sample]| page.iter().any(|s| booked_row.is(s));
    let include_send = |idx: usize, entry: &crate::receipts::Sent| {
        if entry.to.as_deref().is_some_and(|to| to != worker.name) {
            return false;
        }
        idx >= after
            || (entry.open
                && !seen
                    .open_ended
                    .get(&entry.send)
                    .and_then(|slots| slots.get(entry.number as usize))
                    .copied()
                    .flatten()
                    .is_some_and(|at| at <= replace_at))
    };
    let stopped_owned = |idx: usize| -> bool {
        let Some(sent) = seen.receipts.sent.get(idx) else {
            return false;
        };
        if sent.to.is_some() {
            return false;
        }
        let gw = sent.via.as_deref().unwrap_or(default_gw);
        seen.stopped_gateways
            .iter()
            .find(|sg| sg.name == gw && idx < sg.sent_end)
            .is_some_and(|sg| has_booked(&sg.page))
    };
    let mut pre = std::collections::HashMap::<&crate::receipts::Receipt, usize>::new();
    for r in worker.prior_receipts_before_registration() {
        *pre.entry(r).or_insert(0) += 1;
    }
    let mut take_pre = |r: &crate::receipts::Receipt| {
        let Some(n) = pre.get_mut(r) else {
            return false;
        };
        *n -= 1;
        if *n == 0 {
            pre.remove(r);
        }
        true
    };
    let mut stopped = 0_u64;
    for (idx, entry) in seen.receipts.sent.iter().enumerate() {
        let owned = include_send(idx, entry) && stopped_owned(idx);
        for r in seen.receipts.receipts_of_sent(idx) {
            if r.worker == worker.name && !take_pre(r) && owned {
                stopped = stopped.saturating_add(1);
            }
        }
    }
    stopped = stopped.saturating_add(seen.receipts.count_unmatched_where(
        &worker.name,
        include_send,
        |r| !take_pre(r),
        stopped_owned,
    ));
    since > own_since.saturating_add(stopped)
}

fn holding(spec: &Value) -> impl Iterator<Item = Series> + '_ {
    let on = bound_admissions(spec).into_iter();
    on.filter(|(_, admission)| enforces(admission))
        .map(|(name, _)| Series {
            gauge: HELD,
            label: "admission",
            value: name.to_string(),
        })
}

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
                let all_local = metrics.iter().all(|m| {
                    m["name"]
                        .as_str()
                        .is_some_and(|n| n.starts_with("sent.") || n == "candidate.in_flight")
                });
                let only_in_flight = metrics
                    .iter()
                    .all(|m| m["name"].as_str() == Some("candidate.in_flight"));
                if all_local && (only_in_flight || !retained) {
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
            // With zero counted workers, Grand Central writes use_ratio = 1.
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

fn counted(path: &str) -> bool {
    let route = path.split_once('?').map_or(path, |(route, _)| route);
    let worker_id = route
        .strip_prefix("/workers/")
        .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'));
    !HARNESS_ROUTES.contains(&route) && !worker_id
}

fn sent_by_gateway(cell: &Cell) -> BTreeMap<String, u64> {
    let gateways = cell.gateway_names();
    let mut counts: BTreeMap<String, u64> = gateways.iter().map(|name| (name.clone(), 0)).collect();
    let default = gateways.first().map(String::as_str);
    for step in &cell.script {
        if let Step::Kill(crate::cell::Kill::Process(name))
        | Step::Restart(name)
        | Step::Replace(name) = step
        {
            if let Some(count) = counts.get_mut(name) {
                *count = 0;
            }
            continue;
        }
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

pub(crate) fn bound_admissions(spec: &Value) -> BTreeMap<&str, &Value> {
    let bindings = spec["bindings"].as_array().into_iter().flatten();
    bindings
        .filter_map(|binding| binding["admission"].as_str())
        .map(|name| (name, &spec["admissions"][name]))
        .collect()
}

fn enforces(admission: &Value) -> bool {
    admission["scheduler"].is_object()
}

#[cfg(test)]
#[path = "../tests/unit/invariants/tests.rs"]
mod tests;
