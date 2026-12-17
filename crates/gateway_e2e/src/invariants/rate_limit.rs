//! Rule "admitted work never passes a rate limit in any window": checked once
//! per cell from the rate-limit counters over the script's span and from every
//! sliding window of routed answers' monotonic `[sent_at, ended_at]` intervals.

use std::{collections::BTreeMap, time::Duration};

use serde_json::Value;

use super::bound_admissions;
use crate::{
    cell::{Cell, SendStep, Step},
    metrics::{self, Sample},
    script::Seen,
};

const RATE_LIMIT_REQUESTS: &str = "smg_policy_admission_rate_limit_requests_total";
const HTTP_RATE_LIMIT: &str = "smg_http_rate_limit_total";
const HOSTS: &str = "smg_policy_hosts";
const DEFAULT_TENANT_HEADER: &str = "x-smg-tenant-id";
const MINUTE_SECS: f64 = 60.0;
/// Matches `SLACK` in `crates/grand_central/src/engine/framework/limits/mod.rs`.
const LIMIT_SLACK: f64 = 1.0 + 4096.0 * f64::EPSILON;

type Span = (Duration, Duration);

/// State of the controller's metrics page for a cell's rate-limit check.
#[derive(Clone, Copy)]
pub(crate) enum ControllerPage<'a> {
    None,
    Read(&'a str, &'a [Sample], Duration),
    Failed,
}

#[derive(Default)]
struct Routed {
    all: Vec<Span>,
    by_tenant: BTreeMap<String, Vec<Span>>,
}

#[derive(Clone, Copy)]
enum Share {
    Fixed(f64),
    Auto,
}

impl Share {
    fn resolve(self, page: &[Sample]) -> f64 {
        match self {
            Self::Fixed(share) => share,
            Self::Auto => match metrics::sum(page, HOSTS, &BTreeMap::new()) {
                Some(hosts) if hosts >= 1.0 => 1.0 / hosts,
                _ => 1.0,
            },
        }
    }
}

struct PolicyRateLimit {
    admission: String,
    index: usize,
    rpm: u64,
    burst_s: u64,
    shared: bool,
    share: Share,
    all_bindings: bool,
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

pub(crate) fn needs_controller(spec: &Value) -> bool {
    !policy_rate_limits(spec).is_empty()
}

/// Maximum requests a policy token bucket can admit inside `window_secs`.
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

/// Checks policy and gateway request rate limits against the metrics page(s)
/// and every sliding window of routed answers.
pub(crate) fn check(
    cell: &Cell,
    spec: &Value,
    seen: &Seen,
    gateways: &[(&str, &[Sample])],
    gateway_window: Duration,
    controller: ControllerPage<'_>,
    fill: &dyn Fn(&str, u32) -> String,
) -> Vec<String> {
    let mut findings = Vec::new();
    let policy_limits = policy_rate_limits(spec);
    let gw_limit = gateway_rate_limit(&cell.gateway.args);
    if policy_limits.is_empty() && gw_limit.is_none() {
        return findings;
    }
    let tenant_hdr = trusted_tenant_header(&cell.gateway.args);
    let (combined, by_gateway) = routed_intervals(cell, seen, tenant_hdr, fill);
    for limit in &policy_limits {
        check_policy_limit(
            limit,
            gateways,
            gateway_window,
            controller,
            &combined,
            &by_gateway,
            &mut findings,
        );
    }
    if let Some(gw) = gw_limit {
        let many = gateways.len() > 1;
        let any_placed = seen.received.values().any(|&count| count > 0);
        for &(gw_name, gw_page) in gateways {
            let prefix = if many {
                format!("`{gw_name}`: ")
            } else {
                String::new()
            };
            let routed = by_gateway
                .get(gw_name)
                .map_or(&[][..], |entry| entry.all.as_slice());
            let placed_here = !routed.is_empty() || (!many && any_placed);
            check_gateway_limit(
                gw,
                gw_page,
                gateway_window,
                placed_here,
                routed,
                &prefix,
                &mut findings,
            );
        }
    }
    findings
}

fn policy_rate_limits(spec: &Value) -> Vec<PolicyRateLimit> {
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
            out.push(PolicyRateLimit {
                admission: name.to_string(),
                index,
                rpm,
                burst_s: limit["burst_s"].as_u64().unwrap_or(60),
                shared,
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

fn check_policy_limit(
    limit: &PolicyRateLimit,
    gateways: &[(&str, &[Sample])],
    gateway_window: Duration,
    controller: ControllerPage<'_>,
    combined: &Routed,
    by_gateway: &BTreeMap<String, Routed>,
    findings: &mut Vec<String>,
) {
    let many = gateways.len() > 1;
    let gw_prefix = |name: &str| {
        if many {
            format!("`{name}`: ")
        } else {
            String::new()
        }
    };
    match controller {
        ControllerPage::Failed => {}
        ControllerPage::Read(ctl_name, ctl_page, ctl_window) => {
            let ctl_prefix = format!("`{ctl_name}`: ");
            check_policy_metric(
                limit,
                ctl_page,
                1.0,
                ctl_window,
                true,
                &ctl_prefix,
                findings,
            );
            let mut single_decider = true;
            for &(gw_name, gw_page) in gateways {
                let gw_share = limit.share.resolve(gw_page);
                let prefix = gw_prefix(gw_name);
                check_policy_metric(
                    limit,
                    gw_page,
                    gw_share,
                    gateway_window,
                    false,
                    &prefix,
                    findings,
                );
                if rate_limit_metric(gw_page, &limit.admission, limit.index, "passed")
                    .unwrap_or(0.0)
                    != 0.0
                {
                    single_decider = false;
                }
            }
            if limit.all_bindings && single_decider {
                check_policy_windows(limit, ctl_page, 1.0, combined, "", findings);
            }
        }
        ControllerPage::None => {
            let empty = Routed::default();
            for &(gw_name, gw_page) in gateways {
                let gw_share = limit.share.resolve(gw_page);
                let prefix = gw_prefix(gw_name);
                check_policy_metric(
                    limit,
                    gw_page,
                    gw_share,
                    gateway_window,
                    true,
                    &prefix,
                    findings,
                );
                if limit.all_bindings {
                    let routed = by_gateway.get(gw_name).unwrap_or(&empty);
                    check_policy_windows(limit, gw_page, gw_share, routed, &prefix, findings);
                }
            }
        }
    }
}

fn check_policy_windows(
    limit: &PolicyRateLimit,
    deciding_page: &[Sample],
    deciding_share: f64,
    routed: &Routed,
    prefix: &str,
    findings: &mut Vec<String>,
) {
    let bound = |dt: f64| max_admitted(limit.rpm, deciding_share, limit.burst_s, dt);
    if limit.shared {
        if let Some(excess) = worst_window(&routed.all, bound) {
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
    let uncounted = ["no-tenant", "past-bound"].into_iter().any(|result| {
        rate_limit_metric(deciding_page, &limit.admission, limit.index, result).unwrap_or(0.0) > 0.0
    });
    if uncounted {
        return;
    }
    for (tenant, intervals) in &routed.by_tenant {
        if let Some(excess) = worst_window(intervals, bound) {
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

fn check_policy_metric(
    limit: &PolicyRateLimit,
    page: &[Sample],
    share: f64,
    window: Duration,
    required: bool,
    prefix: &str,
    findings: &mut Vec<String>,
) {
    let Some(passed) = rate_limit_metric(page, &limit.admission, limit.index, "passed") else {
        if required {
            findings.push(format!(
                "{prefix}rate limit: the page shows no `{RATE_LIMIT_REQUESTS}` passed row for \
                 admission `{}` rate_limit `{}`",
                limit.admission, limit.index
            ));
        }
        return;
    };
    if !passed.is_finite() {
        findings.push(format!(
            "{prefix}rate limit: admission `{}` rate_limit `{}` passed {passed}, which is not \
             finite",
            limit.admission, limit.index
        ));
        return;
    }
    if !limit.shared {
        return;
    }
    let allowed = max_admitted(limit.rpm, share, limit.burst_s, window.as_secs_f64());
    if passed > allowed as f64 {
        findings.push(format!(
            "{prefix}rate limit: admission `{}` rate_limit `{}` passed {passed} over {:.3} s, \
             above the limit's {allowed}",
            limit.admission,
            limit.index,
            window.as_secs_f64()
        ));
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

fn routed_intervals(
    cell: &Cell,
    seen: &Seen,
    tenant_hdr: Option<&str>,
    fill: &dyn Fn(&str, u32) -> String,
) -> (Routed, BTreeMap<String, Routed>) {
    let gateways = cell.gateway_names();
    let default = gateways.first().map(String::as_str);
    let mut combined = Routed::default();
    let mut by_gateway: BTreeMap<String, Routed> = BTreeMap::new();
    for step in &cell.script {
        let Step::Send(send) = step else { continue };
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
            let tenant = request_tenant(send, number as u32, tenant_hdr, fill);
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

fn request_tenant(
    send: &SendStep,
    number: u32,
    tenant_hdr: Option<&str>,
    fill: &dyn Fn(&str, u32) -> String,
) -> String {
    if let Some(header) = tenant_hdr {
        if let Some((_, raw)) = send
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(header))
        {
            let filled = fill(raw, number);
            let trimmed = filled.trim();
            if !trimmed.is_empty() {
                return format!("header:{trimmed}");
            }
        }
    }
    "ip".to_string()
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let mut found = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            if let Some(value) = iter.next() {
                found = Some(value.as_str());
            }
        } else if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
            found = Some(rest);
        }
    }
    found
}
