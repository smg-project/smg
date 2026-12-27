use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
    time::Duration,
};

use reqwest::header::HeaderValue;
use serde_json::Value;

use super::{bound_admissions, counted, CHAT};
use crate::{
    bed::HOST,
    cell::{request_id_headers, Cell, Kill, Loaded, SendStep, Step},
    metrics::{self, Sample},
    receipts::{is_acceptable_inbound_id, REQUEST_ID_HEADER},
    script::{send::request_body, Seen, SpecEdit},
};

const RATE_LIMIT_REQUESTS: &str = "smg_policy_admission_rate_limit_requests_total";
const HTTP_RATE_LIMIT: &str = "smg_http_rate_limit_total";
const HOSTS: &str = "smg_policy_hosts";
const DEFAULT_TENANT_HEADER: &str = "x-smg-tenant-id";
const OWN_REQUEST_ID_HEADER: &str = "x-smg-request-id";
const MINUTE_SECS: f64 = 60.0;
/// Matches `SLACK` in `crates/grand_central/src/engine/framework/limits/mod.rs`.
const LIMIT_SLACK: f64 = 1.0 + 4096.0 * f64::EPSILON;

struct TenantConfig<'a> {
    header: Option<&'a str>,
    restates_request_id: bool,
    request_id_headers: Vec<String>,
    sent_ids: HashMap<(&'a str, u32), &'a str>,
    replaced_steps: BTreeMap<&'a str, Vec<usize>>,
}

impl<'a> TenantConfig<'a> {
    fn new(cell: &'a Cell, spec: &Value, seen: &'a Seen) -> Self {
        let args = &cell.gateway.args;
        let sent_ids = seen
            .receipts
            .sent
            .iter()
            .filter(|sent| sent.to.is_none())
            .map(|sent| ((sent.send.as_str(), sent.number), sent.id.as_str()))
            .collect();
        let mut replaced_steps: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
        for (index, step) in cell.script.iter().enumerate() {
            if let Step::Replace(name) = step {
                replaced_steps.entry(name.as_str()).or_default().push(index);
            }
        }
        Self {
            header: trusted_tenant_header(args),
            restates_request_id: spec_restates_request_id(spec),
            request_id_headers: request_id_headers(args),
            sent_ids,
            replaced_steps,
        }
    }

    fn host_gen(&self, gw: &str, step_index: usize) -> usize {
        self.replaced_steps
            .get(gw)
            .map_or(0, |steps| steps.partition_point(|&s| s < step_index))
    }
}

type Span = (Duration, Duration);

#[derive(Default)]
struct Routed {
    all: Vec<Span>,
    by_tenant: BTreeMap<String, Vec<Span>>,
}

#[derive(Default)]
struct ScriptTraffic {
    combined_tenants: BTreeSet<String>,
    by_gateway_tenants: BTreeMap<String, BTreeSet<String>>,
    open_placed: BTreeSet<String>,
}

#[derive(Clone, Copy)]
enum Share {
    Fixed(f64),
    Auto,
}

impl Share {
    fn resolve(self, page: &[Sample]) -> Result<f64, String> {
        match self {
            Self::Fixed(share) => Ok(share),
            Self::Auto => match metrics::sum(page, HOSTS, &BTreeMap::new()) {
                None => Err(format!("rate limit: the page shows no `{HOSTS}` row")),
                Some(hosts) if !hosts.is_finite() || hosts < 0.0 || hosts.fract() != 0.0 => {
                    Err(format!(
                        "rate limit: `{HOSTS}` reads {hosts}, expected a finite nonnegative integer"
                    ))
                }
                Some(0.0) => Ok(1.0),
                Some(hosts) => Ok(1.0 / hosts),
            },
        }
    }
}

struct PolicyRateLimit {
    admission: String,
    index: usize,
    rpm: u64,
    tenant_rpm: BTreeMap<String, u64>,
    burst_s: u64,
    shared: bool,
    by_kind: bool,
    share: Share,
    all_bindings: bool,
}

impl PolicyRateLimit {
    fn rpm_of(&self, tenant: &str) -> u64 {
        self.tenant_rpm.get(tenant).copied().unwrap_or(self.rpm)
    }

    /// Matches `Admission::succeed` and `Limit::succeed` in `crates/grand_central`.
    fn retained_across(&self, next: &Self) -> bool {
        self.admission == next.admission
            && self.index == next.index
            && self.shared == next.shared
            && self.by_kind == next.by_kind
    }

    fn unchanged_across(&self, next: &Self, share: Option<f64>, next_share: Option<f64>) -> bool {
        self.retained_across(next)
            && self.rpm == next.rpm
            && self.tenant_rpm == next.tenant_rpm
            && self.burst_s == next.burst_s
            && share.is_some()
            && share == next_share
    }
}

struct SpecInterval<'a> {
    label: String,
    prefix: String,
    start_page: Option<&'a [Sample]>,
    start_at: Duration,
    end_page: &'a [Sample],
    end_at: Duration,
    limits: Vec<(PolicyRateLimit, Option<f64>)>,
    routed: Routed,
    tenants: BTreeSet<String>,
}

#[derive(Clone, Copy)]
struct GatewayRateLimit {
    capacity: u64,
    rate_per_sec: u64,
    priority_scheduler: bool,
}

struct WindowExcess {
    count: u64,
    allowed: u64,
    window: Duration,
}

pub(crate) fn max_admitted(rpm: u64, share: f64, burst_s: u64, window_secs: f64) -> u64 {
    let whole = (rpm as f64) * share * LIMIT_SLACK;
    let bucket = if burst_s >= 60 {
        whole
    } else {
        (rpm as f64) * share * (burst_s as f64) / MINUTE_SECS * LIMIT_SLACK
    };
    let rate_per_sec = whole / MINUTE_SECS;
    // A bucket under 1 still admits one request on a full counter before refill pays the debt.
    (bucket.max(1.0) + rate_per_sec * window_secs.max(0.0)).floor() as u64
}

fn max_admitted_gateway(capacity: u64, rate_per_sec: u64, window_secs: f64) -> u64 {
    ((capacity as f64) * LIMIT_SLACK + (rate_per_sec as f64) * LIMIT_SLACK * window_secs.max(0.0))
        .floor() as u64
}

pub(crate) fn check_loaded(
    cell: &Loaded,
    seen: &Seen,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    controller: Option<(&str, &[Sample])>,
    fill: &dyn Fn(&str, u32) -> String,
) -> Vec<String> {
    let initial_spec = match serde_yaml::from_slice::<Value>(&cell.spec_text) {
        Ok(spec) => spec,
        Err(error) => {
            return vec![format!(
                "rate limit: could not read the cell's startup spec: {error}"
            )];
        }
    };
    check_with_specs(
        &cell.cell,
        &initial_spec,
        &cell.specs,
        seen,
        gateways,
        window,
        controller,
        fill,
    )
}

#[cfg(test)]
pub(crate) fn check(
    cell: &Cell,
    spec: &Value,
    seen: &Seen,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    controller: Option<(&str, &[Sample])>,
    fill: &dyn Fn(&str, u32) -> String,
) -> Vec<String> {
    check_with_specs(
        cell,
        spec,
        &BTreeMap::new(),
        seen,
        gateways,
        window,
        controller,
        fill,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks policy intervals and gateway rate limits across gateways and controller"
)]
fn check_with_specs(
    cell: &Cell,
    initial_spec: &Value,
    edit_specs: &BTreeMap<String, Vec<u8>>,
    seen: &Seen,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    controller: Option<(&str, &[Sample])>,
    fill: &dyn Fn(&str, u32) -> String,
) -> Vec<String> {
    let mut findings = Vec::new();
    let accepted_edits: Vec<(usize, &str)> = cell
        .script
        .iter()
        .enumerate()
        .filter_map(|(index, step)| match step {
            Step::Spec(change) if !change.refused => Some((index, change.file.as_str())),
            _ => None,
        })
        .collect();
    let gw_limit = gateway_rate_limit(&cell.gateway.args);
    let tenant_cfg = TenantConfig::new(cell, initial_spec, seen);
    if accepted_edits.is_empty() {
        let policy_limits = policy_rate_limits(initial_spec);
        if policy_limits.is_empty() && gw_limit.is_none() {
            return findings;
        }
        let all_steps = 0..cell.script.len();
        let traffic = script_traffic(cell, all_steps.clone(), seen, &tenant_cfg, fill);
        let (_, by_gateway) = routed_intervals(cell, all_steps, seen, &tenant_cfg, fill);
        let process_steps = steps_by_process(cell);
        let by_process: Vec<_> = process_steps
            .iter()
            .map(|s| routed_intervals(cell, s.iter().copied(), seen, &tenant_cfg, fill))
            .collect();
        for limit in &policy_limits {
            check_policy_limit(
                (cell, seen, &tenant_cfg, fill),
                limit,
                gateways,
                window,
                controller,
                &traffic,
                (&process_steps, &by_process),
                &by_gateway,
                &mut findings,
            );
        }
        if let Some(gw) = gw_limit {
            check_gateway_limits(
                (cell, seen),
                gw,
                gateways,
                window,
                &tenant_cfg,
                fill,
                &mut findings,
            );
        }
        return findings;
    }

    check_edited_policy_intervals(
        cell,
        initial_spec,
        edit_specs,
        &accepted_edits,
        seen,
        gateways,
        window,
        controller,
        &tenant_cfg,
        fill,
        &mut findings,
    );
    if let Some(gw) = gw_limit {
        check_gateway_limits(
            (cell, seen),
            gw,
            gateways,
            window,
            &tenant_cfg,
            fill,
            &mut findings,
        );
    }
    findings
}

fn gateway_lifetimes(cell: &Cell, gw_name: &str) -> Vec<Range<usize>> {
    let (mut ranges, mut start, mut alive) = (Vec::new(), 0, true);
    for (i, step) in cell.script.iter().enumerate() {
        match step {
            Step::Kill(Kill::Process(n)) if n == gw_name => {
                ranges.push(start..i);
                alive = false;
                start = i + 1;
            }
            Step::Restart(n) | Step::Replace(n) if n == gw_name => {
                if alive {
                    ranges.push(start..i);
                }
                alive = true;
                start = i + 1;
            }
            _ => {}
        }
    }
    ranges.push(start..cell.script.len());
    ranges
}

fn lifetime_snapshot<'a>(
    seen: &'a Seen,
    gw_name: &str,
    range: &Range<usize>,
    is_last: bool,
    gw_page: &'a [Sample],
    full_window: Duration,
) -> (Option<&'a [Sample]>, Duration) {
    let born = if range.start == 0 {
        Duration::ZERO
    } else {
        seen.gateway_started_at
            .get(gw_name)
            .and_then(|s| {
                s.iter()
                    .rev()
                    .find(|&&(i, _)| i < range.start)
                    .map(|&(_, t)| t)
            })
            .unwrap_or(Duration::ZERO)
    };
    if is_last {
        return (Some(gw_page), full_window.saturating_sub(born));
    }
    match seen
        .stopped_gateways
        .iter()
        .find(|sg| sg.name == gw_name && sg.step == range.end)
    {
        Some(sg) => (Some(sg.page.as_slice()), sg.scraped_at.saturating_sub(born)),
        None => (None, full_window.saturating_sub(born)),
    }
}

fn check_gateway_limits(
    (cell, seen): (&Cell, &Seen),
    gw: GatewayRateLimit,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    tenant_cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
    findings: &mut Vec<String>,
) {
    let many = gateways.len() > 1;
    let any_placed = seen.received.values().any(|&count| count > 0);
    for &(gw_name, gw_page) in gateways {
        let prefix = if many {
            format!("`{gw_name}`: ")
        } else {
            String::new()
        };
        let ranges = gateway_lifetimes(cell, gw_name);
        let last = ranges.len() - 1;
        for (idx, range) in ranges.into_iter().enumerate() {
            let is_last = idx == last;
            let (_, life) = routed_intervals(cell, range.clone(), seen, tenant_cfg, fill);
            let routed = life.get(gw_name).map_or(&[][..], |e| e.all.as_slice());
            let (snap, life_window) =
                lifetime_snapshot(seen, gw_name, &range, is_last, gw_page, window);
            let active = !routed.is_empty()
                || script_traffic(cell, range, seen, tenant_cfg, fill)
                    .open_placed
                    .contains(gw_name);
            let (page, placed) = match snap {
                Some(page) => (
                    page,
                    active || (is_last && last == 0 && !many && any_placed),
                ),
                None => (&[][..], false),
            };
            check_gateway_limit(gw, page, life_window, placed, routed, &prefix, findings);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks policy rate-limit deltas and windows across each live spec interval"
)]
fn check_edited_policy_intervals(
    cell: &Cell,
    initial_spec: &Value,
    edit_specs: &BTreeMap<String, Vec<u8>>,
    accepted_edits: &[(usize, &str)],
    seen: &Seen,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    controller: Option<(&str, &[Sample])>,
    tenant_cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
    findings: &mut Vec<String>,
) {
    let mut parsed_specs = Vec::with_capacity(accepted_edits.len());
    for &(step_index, file) in accepted_edits {
        let Some(bytes) = edit_specs.get(file) else {
            findings.push(format!(
                "rate limit: spec `{file}` for step {} was not loaded",
                step_index + 1
            ));
            return;
        };
        match serde_yaml::from_slice::<Value>(bytes) {
            Ok(spec) => parsed_specs.push(spec),
            Err(error) => {
                findings.push(format!(
                    "rate limit: could not read spec `{file}` for step {}: {error}",
                    step_index + 1
                ));
                return;
            }
        }
    }
    let has_policy_limits = !policy_rate_limits(initial_spec).is_empty()
        || parsed_specs
            .iter()
            .any(|spec| !policy_rate_limits(spec).is_empty());
    if !has_policy_limits {
        return;
    }
    if controller.is_some() || gateways.len() != 1 {
        findings
            .push("rate limit: live spec edits require a single standalone gateway".to_string());
        return;
    }
    let mut edits: Vec<&SpecEdit> = Vec::with_capacity(accepted_edits.len());
    for &(step_index, file) in accepted_edits {
        let Some(edit) = seen
            .spec_edits
            .iter()
            .find(|edit| edit.step_index == step_index)
        else {
            findings.push(format!(
                "rate limit: missing metrics snapshot for accepted spec step {} (`{file}`)",
                step_index + 1
            ));
            return;
        };
        edits.push(edit);
    }

    let Some(&(gw_name, final_gw_page)) = gateways.first() else {
        return;
    };
    let count = edits.len();
    let mut intervals = Vec::with_capacity(count + 1);
    for interval_index in 0..=count {
        let spec = if interval_index == 0 {
            initial_spec
        } else {
            &parsed_specs[interval_index - 1]
        };
        let label = if interval_index == 0 {
            "startup spec".to_string()
        } else {
            format!(
                "`{}` from step {}",
                accepted_edits[interval_index - 1].1,
                edits[interval_index - 1].step_index + 1
            )
        };
        let prefix = format!("{label}: ");
        let step_start = if interval_index == 0 {
            0
        } else {
            edits[interval_index - 1].step_index + 1
        };
        let step_end = if interval_index == count {
            cell.script.len()
        } else {
            edits[interval_index].step_index
        };
        let start_page =
            (interval_index > 0).then(|| edits[interval_index - 1].after_page.as_slice());
        let start_at = if interval_index == 0 {
            Duration::ZERO
        } else {
            edits[interval_index - 1].after_at
        };
        let (end_page, end_at) = if interval_index == count {
            (final_gw_page, window)
        } else {
            (
                edits[interval_index].before_page.as_slice(),
                edits[interval_index].before_at,
            )
        };
        let steps = step_start..step_end;
        let mut traffic = script_traffic(cell, steps.clone(), seen, tenant_cfg, fill);
        let (_, mut by_gateway) = routed_intervals(cell, steps, seen, tenant_cfg, fill);
        let tenants = traffic
            .by_gateway_tenants
            .remove(gw_name)
            .unwrap_or_default();
        let routed = by_gateway.remove(gw_name).unwrap_or_default();
        let limits: Vec<(PolicyRateLimit, Option<f64>)> = policy_rate_limits(spec)
            .into_iter()
            .map(|limit| {
                let gw_share = match limit.share.resolve(end_page) {
                    Ok(share) => Some(share),
                    Err(err) => {
                        push_unique(findings, format!("{prefix}{err}"));
                        None
                    }
                };
                (limit, gw_share)
            })
            .collect();
        intervals.push(SpecInterval {
            label,
            prefix,
            start_page,
            start_at,
            end_page,
            end_at,
            limits,
            routed,
            tenants,
        });
    }

    for interval in &intervals {
        let interval_window = interval.end_at.saturating_sub(interval.start_at);
        let tenants = interval.tenants.len() as u64;
        for (limit, gw_share) in &interval.limits {
            check_policy_metric(
                limit,
                interval.start_page,
                interval.end_page,
                *gw_share,
                interval_window,
                tenants,
                &interval.prefix,
                findings,
            );
        }
    }

    // Retained limits share counter state across compatible edits, so their counters cannot drop.
    for (edit_index, edit) in edits.iter().enumerate() {
        for (prev, _) in &intervals[edit_index].limits {
            let Some((next, _)) = intervals[edit_index + 1]
                .limits
                .iter()
                .find(|(cand, _)| prev.retained_across(cand))
            else {
                continue;
            };
            for result in ["no-tenant", "past-bound", "passed"] {
                let Some(before) =
                    rate_limit_metric(&edit.before_page, &prev.admission, prev.index, result)
                        .filter(|v| v.is_finite())
                else {
                    continue;
                };
                let Some(after) =
                    rate_limit_metric(&edit.after_page, &next.admission, next.index, result)
                        .filter(|v| v.is_finite())
                else {
                    continue;
                };
                if after < before {
                    findings.push(format!(
                        "{}rate limit: admission `{}` rate_limit `{}` {result} decreased across \
                         spec edit from {before} to {after}",
                        intervals[edit_index + 1].prefix,
                        next.admission,
                        next.index
                    ));
                }
            }
        }
    }

    let keys: BTreeSet<(String, usize)> = intervals
        .iter()
        .flat_map(|interval| {
            interval
                .limits
                .iter()
                .map(|(limit, _)| (limit.admission.clone(), limit.index))
        })
        .collect();
    for (admission, index) in keys {
        let mut cursor = 0;
        while cursor < intervals.len() {
            let Some((limit, share)) = find_limit(&intervals[cursor], &admission, index) else {
                cursor += 1;
                continue;
            };
            let run_start = cursor;
            let mut run_end = cursor;
            while run_end + 1 < intervals.len() {
                let Some((next, next_share)) =
                    find_limit(&intervals[run_end + 1], &admission, index)
                else {
                    break;
                };
                if !limit.unchanged_across(next, share, next_share) {
                    break;
                }
                run_end += 1;
            }
            if let Some(share) = share {
                check_unchanged_run(
                    &intervals, &edits, limit, share, run_start, run_end, findings,
                );
            }
            cursor = run_end + 1;
        }
    }
}

fn find_limit<'a>(
    interval: &'a SpecInterval<'_>,
    admission: &str,
    index: usize,
) -> Option<(&'a PolicyRateLimit, Option<f64>)> {
    interval
        .limits
        .iter()
        .find(|(limit, _)| limit.admission == admission && limit.index == index)
        .map(|(limit, share)| (limit, *share))
}

fn passed_delta(
    intervals: &[SpecInterval<'_>],
    limit: &PolicyRateLimit,
    start_idx: usize,
    end_idx: usize,
) -> Option<f64> {
    let end = rate_limit_metric(
        intervals[end_idx].end_page,
        &limit.admission,
        limit.index,
        "passed",
    )
    .filter(|v| v.is_finite())?;
    let start = match intervals[start_idx].start_page {
        Some(page) => rate_limit_metric(page, &limit.admission, limit.index, "passed")
            .filter(|v| v.is_finite())?,
        None => 0.0,
    };
    (end >= start).then_some(end - start)
}

fn check_unchanged_run(
    intervals: &[SpecInterval<'_>],
    edits: &[&SpecEdit],
    limit: &PolicyRateLimit,
    share: f64,
    run_start: usize,
    run_end: usize,
    findings: &mut Vec<String>,
) {
    for l in run_start..run_end {
        for r in (l + 1)..=run_end {
            let Some(passed) = passed_delta(intervals, limit, l, r) else {
                continue;
            };
            if passed_delta(intervals, limit, l + 1, r).is_some_and(|shorter| passed <= shorter)
                || passed_delta(intervals, limit, l, r - 1).is_some_and(|shorter| passed <= shorter)
            {
                continue;
            }
            let span_window = intervals[r].end_at.saturating_sub(intervals[l].start_at);
            let tenants = if limit.shared {
                0
            } else {
                intervals[l..=r]
                    .iter()
                    .flat_map(|interval| interval.tenants.iter())
                    .collect::<BTreeSet<_>>()
                    .len() as u64
            };
            let prefix = format!("{}..{}: ", intervals[l].label, intervals[r].label);
            check_passed_bound(
                limit,
                passed,
                share,
                span_window,
                tenants,
                &prefix,
                findings,
            );
        }
    }

    if limit.shared {
        check_pooled_windows(intervals, limit, share, run_start, run_end, findings);
        return;
    }

    // For per-tenant limits, pool only maximal contiguous sub-runs with zero uncounted requests.
    let mut sub_start: Option<usize> = None;
    for k in run_start..=run_end {
        let interval_clean = zero_uncounted(intervals[k].start_page, intervals[k].end_page, limit);
        if !interval_clean {
            if let Some(s) = sub_start.take() {
                check_pooled_windows(intervals, limit, share, s, k - 1, findings);
            }
            continue;
        }
        if let Some(s) = sub_start {
            let edit_clean = zero_uncounted(
                Some(edits[k - 1].before_page.as_slice()),
                &edits[k - 1].after_page,
                limit,
            );
            if !edit_clean {
                check_pooled_windows(intervals, limit, share, s, k - 1, findings);
                sub_start = Some(k);
            }
        } else {
            sub_start = Some(k);
        }
    }
    if let Some(s) = sub_start {
        check_pooled_windows(intervals, limit, share, s, run_end, findings);
    }
}

fn check_pooled_windows(
    intervals: &[SpecInterval<'_>],
    limit: &PolicyRateLimit,
    share: f64,
    start_idx: usize,
    end_idx: usize,
    findings: &mut Vec<String>,
) {
    let all_bindings = |interval: &SpecInterval<'_>| {
        find_limit(interval, &limit.admission, limit.index).is_some_and(|(l, _)| l.all_bindings)
    };
    if start_idx == end_idx {
        if all_bindings(&intervals[start_idx]) {
            check_policy_windows(
                limit,
                intervals[start_idx].start_page,
                intervals[start_idx].end_page,
                share,
                &intervals[start_idx].routed,
                &intervals[start_idx].prefix,
                findings,
            );
        }
        return;
    }
    let mut pooled = Routed::default();
    for interval in &intervals[start_idx..=end_idx] {
        if !all_bindings(interval) {
            continue;
        }
        pooled.all.extend_from_slice(&interval.routed.all);
        for (tenant, spans) in &interval.routed.by_tenant {
            pooled
                .by_tenant
                .entry(tenant.clone())
                .or_default()
                .extend_from_slice(spans);
        }
    }
    if pooled.all.is_empty() {
        return;
    }
    let prefix = format!(
        "{}..{}: ",
        intervals[start_idx].label, intervals[end_idx].label
    );
    check_policy_windows(
        limit,
        intervals[start_idx].start_page,
        intervals[end_idx].end_page,
        share,
        &pooled,
        &prefix,
        findings,
    );
}

fn policy_rate_limits(spec: &Value) -> Vec<PolicyRateLimit> {
    /// Matches the four kind amounts of `AdmissionRateLimit::amounts` in
    /// `crates/grand_central/src/document/spec.rs`: stating any one makes `Limit::with_kinds` set
    /// the `by_kind` that `Limit::succeed` compares.
    const KIND_FIELDS: [&str; 4] = [
        "output_tokens_per_minute",
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "input_tokens_per_minute",
    ];
    let bindings = spec["bindings"].as_array();
    let mut out = Vec::new();
    for (name, admission) in bound_admissions(spec) {
        let share = match admission["share"].as_f64() {
            Some(v) if v.is_finite() && v > 0.0 => Share::Fixed(v),
            _ => Share::Auto,
        };
        let all_bindings = bindings.is_some_and(|list| {
            !list.is_empty() && list.iter().all(|b| b["admission"].as_str() == Some(name))
        });
        let limits = admission["rate_limits"].as_array().into_iter().flatten();
        for (index, limit) in limits.enumerate() {
            if limit["mode"].as_str() != Some("enforce") {
                continue;
            }
            let Some(rpm) = limit["requests_per_minute"].as_u64().filter(|&r| r > 0) else {
                continue;
            };
            let shared = limit["shared"]
                .as_bool()
                .unwrap_or_else(|| limit["by"].as_str() == Some("admission"));
            let by_kind = KIND_FIELDS
                .iter()
                .any(|field| limit[field].as_u64().is_some());
            let own = |(id, entry): (&String, &Value)| {
                let rpm = entry["requests_per_minute"].as_u64().filter(|&r| r > 0)?;
                Some((id.clone(), rpm))
            };
            let tenants = limit["tenants"].as_object().into_iter().flatten();
            out.push(PolicyRateLimit {
                admission: name.to_string(),
                index,
                rpm,
                tenant_rpm: tenants.filter_map(own).collect(),
                burst_s: limit["burst_s"].as_u64().unwrap_or(60),
                shared,
                by_kind,
                share,
                all_bindings,
            });
        }
    }
    out
}

fn gateway_rate_limit(args: &[String]) -> Option<GatewayRateLimit> {
    let rate = flag_value(args, "--rate-limit-tokens-per-second")?
        .parse::<i64>()
        .ok()
        .filter(|&v| v > 0)?;
    let capacity = flag_value(args, "--max-concurrent-requests")?
        .parse::<i64>()
        .ok()
        .filter(|&v| v > 0)?;
    Some(GatewayRateLimit {
        capacity: capacity as u64,
        rate_per_sec: rate as u64,
        priority_scheduler: args.iter().any(|arg| arg == "--priority-scheduler-enabled"),
    })
}

fn trusted_tenant_header(args: &[String]) -> Option<&str> {
    args.iter()
        .any(|arg| arg == "--trust-tenant-header")
        .then(|| flag_value(args, "--tenant-header-name").unwrap_or(DEFAULT_TENANT_HEADER))
}

fn worst_window(intervals: &[Span], allowed: impl Fn(f64) -> u64) -> Option<WindowExcess> {
    if intervals.is_empty() {
        return None;
    }
    let mut by_end = intervals.to_vec();
    by_end.sort_by_key(|&(start, end)| (end, start));
    let mut starts: Vec<Duration> = intervals.iter().map(|&(start, _)| start).collect();
    starts.sort_unstable();
    starts.dedup();
    let mut worst: Option<WindowExcess> = None;
    for a in starts {
        let mut count = 0_u64;
        for &(start, end) in &by_end {
            if start < a || end < a {
                continue;
            }
            count += 1;
            let span = end.saturating_sub(a);
            let limit = allowed(span.as_secs_f64());
            if count > limit
                && worst
                    .as_ref()
                    .is_none_or(|prev| count - limit > prev.count - prev.allowed)
            {
                worst = Some(WindowExcess {
                    count,
                    allowed: limit,
                    window: span,
                });
            }
        }
    }
    worst
}

type PolicyCtx<'a> = (
    &'a Cell,
    &'a Seen,
    &'a TenantConfig<'a>,
    &'a dyn Fn(&str, u32) -> String,
);
type ProcessRouted = (Routed, BTreeMap<String, Routed>);
type GatewayLife<'a> = (Range<usize>, Option<&'a [Sample]>, Option<f64>, bool);

fn check_gw_policy_metrics<'a>(
    (cell, seen, tenant_cfg, fill): PolicyCtx<'a>,
    limit: &PolicyRateLimit,
    (gw_name, gw_page, prefix): (&str, &'a [Sample], &str),
    (window, all_tenants): (Duration, u64),
    all_gw_zero: &mut bool,
    findings: &mut Vec<String>,
) -> Vec<GatewayLife<'a>> {
    let ranges = gateway_lifetimes(cell, gw_name);
    let last = ranges.len() - 1;
    let mut lives = Vec::with_capacity(ranges.len());
    for (idx, range) in ranges.into_iter().enumerate() {
        let (snap, life_window) =
            lifetime_snapshot(seen, gw_name, &range, idx == last, gw_page, window);
        let (share, zero) = match snap {
            Some(page) => {
                let s = limit.share.resolve(page).map_or_else(
                    |err| {
                        push_unique(findings, format!("{prefix}{err}"));
                        None
                    },
                    Some,
                );
                let tenants = if last == 0 {
                    all_tenants
                } else {
                    script_traffic(cell, range.clone(), seen, tenant_cfg, fill)
                        .by_gateway_tenants
                        .get(gw_name)
                        .map_or(0, BTreeSet::len) as u64
                };
                check_policy_metric(limit, None, page, s, life_window, tenants, prefix, findings);
                let z = reported_zero_admissions(page, limit);
                *all_gw_zero &= z;
                (s, z)
            }
            None => (limit.share.resolve(gw_page).ok(), false),
        };
        lives.push((range, snap, share, zero));
    }
    lives
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks policy rate-limit metrics and windows across controller and gateway lifetimes"
)]
fn check_policy_limit(
    ctx @ (cell, seen, tenant_cfg, fill): PolicyCtx<'_>,
    limit: &PolicyRateLimit,
    gateways: &[(&str, &[Sample])],
    window: Duration,
    controller: Option<(&str, &[Sample])>,
    traffic: &ScriptTraffic,
    (process_steps, by_process): (&[Vec<usize>], &[ProcessRouted]),
    by_gateway: &BTreeMap<String, Routed>,
    findings: &mut Vec<String>,
) {
    let no_ctl_steps = &process_steps[0];
    let many = gateways.len() > 1;
    let gw_prefix = |name: &str| {
        if many {
            format!("`{name}`: ")
        } else {
            String::new()
        }
    };
    let empty = Routed::default();
    let gw_tenants = |name: &str| {
        traffic
            .by_gateway_tenants
            .get(name)
            .map_or(0, BTreeSet::len) as u64
    };
    match controller {
        Some((ctl_name, ctl_page)) => {
            let ctl_prefix = format!("`{ctl_name}`: ");
            let ctl_tenants = cell
                .script
                .iter()
                .rposition(|s| matches!(s, Step::Restart(n) if n == ctl_name))
                .map_or(traffic.combined_tenants.len(), |i| {
                    script_traffic(cell, (i + 1)..cell.script.len(), seen, tenant_cfg, fill)
                        .combined_tenants
                        .len()
                }) as u64;
            check_policy_metric(
                limit,
                None,
                ctl_page,
                Some(1.0),
                window,
                ctl_tenants,
                &ctl_prefix,
                findings,
            );
            let mut all_gw_zero = true;
            let mut gw_lives = Vec::with_capacity(gateways.len());
            for &(gw_name, gw_page) in gateways {
                let prefix = gw_prefix(gw_name);
                let lives = check_gw_policy_metrics(
                    ctx,
                    limit,
                    (gw_name, gw_page, &prefix),
                    (window, gw_tenants(gw_name)),
                    &mut all_gw_zero,
                    findings,
                );
                gw_lives.push((gw_name, prefix, lives));
            }
            if limit.all_bindings {
                if all_gw_zero {
                    // Each process decided what was sent under it; only the last has left a page.
                    for (back, (routed, _)) in by_process[1..].iter().rev().enumerate() {
                        let page = if back == 0 { ctl_page } else { &[] };
                        check_policy_windows(limit, None, page, 1.0, routed, "", findings);
                    }
                } else {
                    let default_gw = gateways.first().map_or("gateway", |&(name, _)| name);
                    for (back, steps) in process_steps[1..].iter().rev().enumerate() {
                        let known: Vec<usize> = steps
                            .iter()
                            .copied()
                            .filter(|&s| {
                                let Step::Send(send) = &cell.script[s] else {
                                    return false;
                                };
                                if send.to.is_some() {
                                    return false;
                                }
                                let gw = send
                                    .via
                                    .as_ref()
                                    .and_then(Option::as_deref)
                                    .unwrap_or(default_gw);
                                gw_lives.iter().any(|(name, _, lives)| {
                                    *name == gw
                                        && lives.iter().any(|(r, _, _, z)| *z && r.contains(&s))
                                })
                            })
                            .collect();
                        if !known.is_empty() {
                            let (routed, _) = routed_intervals(cell, known, seen, tenant_cfg, fill);
                            let page = if back == 0 { ctl_page } else { &[] };
                            check_policy_windows(limit, None, page, 1.0, &routed, "", findings);
                        }
                    }
                }
                // With no controller a gateway decides alone, as under one that passed none.
                let alone = !all_gw_zero
                    && by_process.len() == 2
                    && reported_zero_admissions(ctl_page, limit);
                let own = if alone { by_gateway } else { &by_process[0].1 };
                if !own.is_empty() {
                    for (gw_name, prefix, lives) in gw_lives {
                        for (range, snap, share, _) in lives {
                            let Some(share) = share else { continue };
                            let steps: Vec<usize> = if alone {
                                range.collect()
                            } else {
                                no_ctl_steps
                                    .iter()
                                    .copied()
                                    .filter(|s| range.contains(s))
                                    .collect()
                            };
                            let (_, life) = routed_intervals(cell, steps, seen, tenant_cfg, fill);
                            let routed = life.get(gw_name).unwrap_or(&empty);
                            check_policy_windows(
                                limit,
                                None,
                                snap.unwrap_or(&[]),
                                share,
                                routed,
                                &prefix,
                                findings,
                            );
                        }
                    }
                }
            }
        }
        None => {
            for &(gw_name, gw_page) in gateways {
                let prefix = gw_prefix(gw_name);
                let gw_share = match limit.share.resolve(gw_page) {
                    Ok(share) => Some(share),
                    Err(err) => {
                        push_unique(findings, format!("{prefix}{err}"));
                        None
                    }
                };
                check_policy_metric(
                    limit,
                    None,
                    gw_page,
                    gw_share,
                    window,
                    gw_tenants(gw_name),
                    &prefix,
                    findings,
                );
                if limit.all_bindings {
                    if let Some(share) = gw_share {
                        let routed = by_gateway.get(gw_name).unwrap_or(&empty);
                        check_policy_windows(
                            limit, None, gw_page, share, routed, &prefix, findings,
                        );
                    }
                }
            }
        }
    }
}

fn steps_by_process(cell: &Cell) -> Vec<Vec<usize>> {
    let (leader, mut by, mut under) = (cell.leader(), vec![Vec::new(); 2], 1);
    for (index, step) in cell.script.iter().enumerate() {
        match step {
            Step::Kill(Kill::Process(name)) if leader == Some(name.as_str()) => under = 0,
            Step::Restart(name) if leader == Some(name.as_str()) => {
                by.push(Vec::new());
                under = by.len() - 1;
            }
            Step::Pause(name) if leader == Some(name.as_str()) => under = 0,
            Step::Resume(name) if leader == Some(name.as_str()) => under = by.len() - 1,
            _ => by[under].push(index),
        }
    }
    by
}

fn push_unique(findings: &mut Vec<String>, message: String) {
    if !findings.contains(&message) {
        findings.push(message);
    }
}

fn zero_uncounted(
    start_page: Option<&[Sample]>,
    end_page: &[Sample],
    limit: &PolicyRateLimit,
) -> bool {
    ["no-tenant", "past-bound"].into_iter().all(|result| {
        let Some(end) = rate_limit_metric(end_page, &limit.admission, limit.index, result) else {
            return false;
        };
        let start = match start_page {
            Some(page) => {
                let Some(value) = rate_limit_metric(page, &limit.admission, limit.index, result)
                else {
                    return false;
                };
                value
            }
            None => 0.0,
        };
        end.is_finite() && start.is_finite() && end == start
    })
}

fn reported_zero_admissions(page: &[Sample], limit: &PolicyRateLimit) -> bool {
    rate_limit_metric(page, &limit.admission, limit.index, "passed") == Some(0.0)
        && zero_uncounted(None, page, limit)
}

fn rate_limit_delta(
    start_page: Option<&[Sample]>,
    end_page: &[Sample],
    limit: &PolicyRateLimit,
    result: &str,
    prefix: &str,
    findings: &mut Vec<String>,
) -> Option<f64> {
    let end = match rate_limit_metric(end_page, &limit.admission, limit.index, result) {
        None => {
            findings.push(format!(
                "{prefix}rate limit: the page shows no `{RATE_LIMIT_REQUESTS}` {result} row for \
                 admission `{}` rate_limit `{}`",
                limit.admission, limit.index
            ));
            return None;
        }
        Some(count) if !count.is_finite() => {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` {result} {count}, which is not \
                 finite",
                limit.admission, limit.index
            ));
            return None;
        }
        Some(count) => count,
    };
    let Some(start_page) = start_page else {
        return Some(end);
    };
    let start = match rate_limit_metric(start_page, &limit.admission, limit.index, result) {
        None => {
            findings.push(format!(
                "{prefix}rate limit: the spec-edit snapshot shows no `{RATE_LIMIT_REQUESTS}` \
                 {result} row for admission `{}` rate_limit `{}`",
                limit.admission, limit.index
            ));
            return None;
        }
        Some(count) if !count.is_finite() => {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` {result} {count} at spec \
                 edit, which is not finite",
                limit.admission, limit.index
            ));
            return None;
        }
        Some(count) => count,
    };
    if end < start {
        findings.push(format!(
            "{prefix}rate limit: admission `{}` rate_limit `{}` {result} decreased from {start} \
             to {end}",
            limit.admission, limit.index
        ));
        return None;
    }
    Some(end - start)
}

fn check_policy_windows(
    limit: &PolicyRateLimit,
    start_page: Option<&[Sample]>,
    end_page: &[Sample],
    deciding_share: f64,
    routed: &Routed,
    prefix: &str,
    findings: &mut Vec<String>,
) {
    let bound = |rpm: u64| move |dt: f64| max_admitted(rpm, deciding_share, limit.burst_s, dt);
    if limit.shared {
        if let Some(excess) = worst_window(&routed.all, bound(limit.rpm)) {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` routed {} requests in {:.3} s, \
                 above the window limit of {}",
                limit.admission,
                limit.index,
                excess.count,
                excess.window.as_secs_f64(),
                excess.allowed
            ));
        }
        return;
    }
    if !zero_uncounted(start_page, end_page, limit) {
        return;
    }
    for (tenant, intervals) in &routed.by_tenant {
        if let Some(excess) = worst_window(intervals, bound(limit.rpm_of(tenant))) {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` routed {} requests for tenant \
                 `{tenant}` in {:.3} s, above the window limit of {}",
                limit.admission,
                limit.index,
                excess.count,
                excess.window.as_secs_f64(),
                excess.allowed
            ));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks policy rate-limit counter delta and uncounted rows over an interval"
)]
fn check_policy_metric(
    limit: &PolicyRateLimit,
    start_page: Option<&[Sample]>,
    end_page: &[Sample],
    share: Option<f64>,
    window: Duration,
    tenants: u64,
    prefix: &str,
    findings: &mut Vec<String>,
) {
    for result in ["no-tenant", "past-bound"] {
        let _ = rate_limit_delta(start_page, end_page, limit, result, prefix, findings);
    }
    let Some(passed) = rate_limit_delta(start_page, end_page, limit, "passed", prefix, findings)
    else {
        return;
    };
    let Some(share) = share else {
        return;
    };
    check_passed_bound(limit, passed, share, window, tenants, prefix, findings);
}

fn check_passed_bound(
    limit: &PolicyRateLimit,
    passed: f64,
    share: f64,
    window: Duration,
    tenants: u64,
    prefix: &str,
    findings: &mut Vec<String>,
) {
    // No tenant's bucket holds more than the largest that the limit or one of its entries states.
    let most = limit.tenant_rpm.values().copied().fold(limit.rpm, u64::max);
    let per_bucket = max_admitted(most, share, limit.burst_s, window.as_secs_f64());
    let allowed = if limit.shared {
        per_bucket
    } else {
        per_bucket.saturating_mul(tenants)
    };
    if passed > allowed as f64 {
        if limit.shared {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` passed {passed} over {:.3} s, \
                 above the limit's {allowed}",
                limit.admission,
                limit.index,
                window.as_secs_f64()
            ));
        } else {
            findings.push(format!(
                "{prefix}rate limit: admission `{}` rate_limit `{}` passed {passed} over {:.3} s \
                 across at most {tenants} tenant(s), above the limit's {allowed}",
                limit.admission,
                limit.index,
                window.as_secs_f64()
            ));
        }
    }
}

fn check_gateway_limit(
    gw: GatewayRateLimit,
    gateway_page: &[Sample],
    gateway_window: Duration,
    any_placed: bool,
    routed: &[Span],
    prefix: &str,
    findings: &mut Vec<String>,
) {
    let labels = BTreeMap::from([("result".to_string(), "allowed".to_string())]);
    match metrics::sum(gateway_page, HTTP_RATE_LIMIT, &labels) {
        Some(allowed_count) if !allowed_count.is_finite() => {
            findings.push(format!(
                "{prefix}rate limit: `{HTTP_RATE_LIMIT}` allowed {allowed_count}, which is not \
                 finite"
            ));
        }
        Some(allowed_count) => {
            let max =
                max_admitted_gateway(gw.capacity, gw.rate_per_sec, gateway_window.as_secs_f64());
            if allowed_count > max as f64 {
                findings.push(format!(
                    "{prefix}rate limit: `{HTTP_RATE_LIMIT}` allowed {allowed_count} over {:.3} s, \
                     above the gateway limit's {max}",
                    gateway_window.as_secs_f64()
                ));
            }
        }
        None if !gw.priority_scheduler && any_placed => {
            findings.push(format!(
                "{prefix}rate limit: the page shows no `{HTTP_RATE_LIMIT}` allowed row"
            ));
        }
        None => {}
    }
    if let Some(excess) = worst_window(routed, |dt| {
        max_admitted_gateway(gw.capacity, gw.rate_per_sec, dt)
    }) {
        findings.push(format!(
            "{prefix}rate limit: gateway routed {} requests in {:.3} s, above the window limit of \
             {}",
            excess.count,
            excess.window.as_secs_f64(),
            excess.allowed
        ));
    }
}

fn rate_limit_metric(page: &[Sample], admission: &str, index: usize, result: &str) -> Option<f64> {
    let labels = BTreeMap::from([
        ("admission".to_string(), admission.to_string()),
        ("rate_limit".to_string(), index.to_string()),
        ("result".to_string(), result.to_string()),
    ]);
    metrics::sum(page, RATE_LIMIT_REQUESTS, &labels)
}

fn script_traffic(
    cell: &Cell,
    steps: Range<usize>,
    seen: &Seen,
    tenant_cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
) -> ScriptTraffic {
    let gateways = cell.gateway_names();
    let default = gateways.first().map(String::as_str);
    let mut traffic = ScriptTraffic::default();
    for step_index in steps {
        let Step::Send(send) = &cell.script[step_index] else {
            continue;
        };
        if send.to.is_some() || send.count == 0 {
            continue;
        }
        let via = send.via.as_ref().and_then(Option::as_deref).or(default);
        if send.open && !send.held {
            let placed = seen
                .open_admitted
                .get(&send.name)
                .map_or_else(|| send.ends.is_none(), |&n| n > 0);
            if placed {
                if let Some(via) = via {
                    traffic.open_placed.insert(via.to_string());
                }
            }
        }
        if !counted(send.path.as_deref().unwrap_or(CHAT)) {
            continue;
        }
        for number in 0..send.count {
            let tenant = request_tenant(send, step_index, number, via, tenant_cfg, fill);
            traffic.combined_tenants.insert(tenant.clone());
            if let Some(via) = via {
                traffic
                    .by_gateway_tenants
                    .entry(via.to_string())
                    .or_default()
                    .insert(tenant);
            }
        }
    }
    traffic
}

fn routed_intervals(
    cell: &Cell,
    steps: impl IntoIterator<Item = usize>,
    seen: &Seen,
    tenant_cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
) -> (Routed, BTreeMap<String, Routed>) {
    let gateways = cell.gateway_names();
    let default = gateways.first().map(String::as_str);
    let mut combined = Routed::default();
    let mut by_gateway: BTreeMap<String, Routed> = BTreeMap::new();
    for step_index in steps {
        let Step::Send(send) = &cell.script[step_index] else {
            continue;
        };
        if send.to.is_some() || send.open {
            continue;
        }
        let Some(answers) = seen.answers.get(&send.name) else {
            continue;
        };
        let via = send.via.as_ref().and_then(Option::as_deref).or(default);
        for (number, answer) in answers.iter().enumerate() {
            if answer.worker.is_none() {
                continue;
            }
            let span = (answer.sent_at, answer.ended_at);
            let tenant = request_tenant(send, step_index, number as u32, via, tenant_cfg, fill);
            combined.all.push(span);
            combined
                .by_tenant
                .entry(tenant.clone())
                .or_default()
                .push(span);
            if let Some(via) = via {
                let entry = by_gateway.entry(via.to_string()).or_default();
                entry.all.push(span);
                entry.by_tenant.entry(tenant).or_default().push(span);
            }
        }
    }
    (combined, by_gateway)
}

enum EffectiveHeader {
    Value(String),
    /// Ephemeral `127.0.0.1:<port>` added by HTTP/1 `Host` for gateway `via`.
    DefaultHost(String),
    /// Unique `x-request-id` injected by `script::send` when `Seen.receipts` was not populated.
    GeneratedRequestId(usize, u32),
}

fn request_tenant(
    send: &SendStep,
    step_index: usize,
    number: u32,
    via: Option<&str>,
    cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
) -> String {
    let Some(header) = cfg.header else {
        return format!("ip:{HOST}");
    };
    let first_id = cfg.request_id_headers.iter().find_map(|name| {
        effective_header(send, step_index, name, via, number, cfg, fill)
            .map(|value| (name.as_str(), value))
    });
    if header.eq_ignore_ascii_case(OWN_REQUEST_ID_HEADER) && cfg.restates_request_id {
        return inbound_id_tenant(first_id.map(|(_, value)| value), step_index, number);
    }
    if let Some((_, value)) = first_id.filter(|(name, _)| name.eq_ignore_ascii_case(header)) {
        return inbound_id_tenant(Some(value), step_index, number);
    }
    match effective_header(send, step_index, header, via, number, cfg, fill) {
        Some(EffectiveHeader::DefaultHost(gw)) => format!("default-host:{gw}"),
        Some(EffectiveHeader::GeneratedRequestId(step, num)) => format!("generated:{step}:{num}"),
        // Mirrors `extract_trusted_tenant_id` in `model_gateway/src/middleware/tenant_resolution.rs`:
        // non-ASCII values fail `HeaderValue::to_str()` and fall back to IP.
        Some(EffectiveHeader::Value(value)) => HeaderValue::from_bytes(value.as_bytes())
            .ok()
            .and_then(|header_value| {
                let trimmed = header_value.to_str().ok()?.trim();
                (!trimmed.is_empty()).then(|| format!("header:{trimmed}"))
            })
            .unwrap_or_else(|| format!("ip:{HOST}")),
        None => format!("ip:{HOST}"),
    }
}

fn inbound_id_tenant(value: Option<EffectiveHeader>, step_index: usize, number: u32) -> String {
    match value {
        Some(EffectiveHeader::DefaultHost(gw)) => format!("default-host:{gw}"),
        Some(EffectiveHeader::GeneratedRequestId(step, num)) => format!("generated:{step}:{num}"),
        Some(EffectiveHeader::Value(value)) if is_acceptable_inbound_id(&value) => {
            format!("header:{value}")
        }
        _ => format!("generated:{step_index}:{number}"),
    }
}

fn effective_header(
    send: &SendStep,
    step_index: usize,
    header: &str,
    via: Option<&str>,
    number: u32,
    cfg: &TenantConfig<'_>,
    fill: &dyn Fn(&str, u32) -> String,
) -> Option<EffectiveHeader> {
    if header.eq_ignore_ascii_case("content-length")
        && header_raw(send, "transfer-encoding").is_some()
    {
        return None;
    }
    if let Some(raw) = header_raw(send, header) {
        let filled = fill(raw, number);
        return Some(EffectiveHeader::Value(trim_http_ows(&filled).to_string()));
    }
    if header.eq_ignore_ascii_case(REQUEST_ID_HEADER) {
        return Some(match cfg.sent_ids.get(&(send.name.as_str(), number)) {
            Some(&id) => EffectiveHeader::Value(trim_http_ows(id).to_string()),
            None => EffectiveHeader::GeneratedRequestId(step_index, number),
        });
    }
    if header.eq_ignore_ascii_case("content-type") {
        return Some(EffectiveHeader::Value("application/json".to_string()));
    }
    if header.eq_ignore_ascii_case("accept") {
        return Some(EffectiveHeader::Value("*/*".to_string()));
    }
    if header.eq_ignore_ascii_case("content-length") {
        let len = request_body(send, number, fill).to_string().len();
        return Some(EffectiveHeader::Value(len.to_string()));
    }
    if header.eq_ignore_ascii_case("host") {
        let gw = via.unwrap_or_default();
        let gen = cfg.host_gen(gw, step_index);
        let key = if gen == 0 {
            gw.to_string()
        } else {
            format!("{gw}:{gen}")
        };
        return Some(EffectiveHeader::DefaultHost(key));
    }
    None
}

fn trim_http_ows(value: &str) -> &str {
    value.trim_matches([' ', '\t'])
}

fn header_raw<'a>(send: &'a SendStep, header: &str) -> Option<&'a str> {
    send.headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(header))
        .map(|(_, value)| value.as_str())
}

fn spec_restates_request_id(spec: &Value) -> bool {
    if spec["explain"]["sample"].as_u64().is_some_and(|n| n > 0) {
        return true;
    }
    spec["bindings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|binding| binding["sessions"].as_str())
        .any(|name| spec["sessions"][name]["issue_session_id"].as_bool() == Some(true))
}

pub(crate) fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let mut found = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next().filter(|a| *a != "--") {
        if arg == flag {
            found = iter.next().map(String::as_str);
        } else if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
            found = Some(rest);
        }
    }
    found
}
