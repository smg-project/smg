use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{Client, StatusCode, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    bed::Bed,
    cell::{Cell, Entry, Expectation, Loaded, Step},
    http,
    metrics::{Metric, Rise, Sample, EACH_GATEWAY},
    receipts::{Receipts, Sent},
    script::StoppedGateway,
};

pub const PLACED_WITHOUT_CONTROLLER: &str = "smg_policy_placed_without_controller_total";
const SELECTION: &str = "smg_worker_selection_total";
const SHEDS: &str = "smg_policy_sheds_total";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Explained {
    pub locally: BTreeSet<String>,
    pub ambiguous: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trace {
    pub by_controller: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub without_controller: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub local_sheds: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub explained_locally: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub explained_ambiguous: BTreeSet<String>,
}

impl Trace {
    pub fn from_metrics<'a>(page: impl IntoIterator<Item = &'a Sample>) -> Self {
        let mut trace = Self::default();
        for sample in page {
            if sample.value == 0.0 {
                continue;
            }
            let count = if sample.value.is_finite() && sample.value > 0.0 {
                sample.value.ceil() as u64
            } else {
                1
            };
            match sample.name.as_str() {
                SELECTION => {
                    if sample.labels.get("policy").map(String::as_str) == Some("controller") {
                        trace.by_controller += count;
                    }
                }
                PLACED_WITHOUT_CONTROLLER => {
                    let reason = sample
                        .labels
                        .get("reason")
                        .cloned()
                        .unwrap_or_else(|| "unknown".to_string());
                    *trace.without_controller.entry(reason).or_default() += count;
                }
                SHEDS => {
                    let reason = sample
                        .labels
                        .get("reason")
                        .map_or("unknown", String::as_str);
                    let name = sample.labels.get("name").map_or("unknown", String::as_str);
                    *trace
                        .local_sheds
                        .entry(format!("{reason}/{name}"))
                        .or_default() += count;
                }
                _ => {}
            }
        }
        trace
    }

    pub fn placed_locally(&self) -> u64 {
        self.without_controller.values().sum()
    }

    pub fn shed_locally(&self) -> u64 {
        self.local_sheds.values().sum()
    }

    fn merge(&mut self, other: Self, gateway: Option<&str>) {
        self.by_controller += other.by_controller;
        for (reason, count) in other.without_controller {
            *self.without_controller.entry(reason).or_default() += count;
        }
        for (key, count) in other.local_sheds {
            *self.local_sheds.entry(key).or_default() += count;
        }
        let qualify = |id: String| match gateway {
            Some(name) => format!("{name}:{id}"),
            None => id,
        };
        self.explained_locally
            .extend(other.explained_locally.into_iter().map(qualify));
        self.explained_ambiguous
            .extend(other.explained_ambiguous.into_iter().map(qualify));
    }
}

pub fn spec_explain_sample(spec_text: &[u8]) -> Option<u64> {
    let spec: Value = serde_yaml::from_slice(spec_text).ok()?;
    spec["explain"]["sample"]
        .as_u64()
        .filter(|sample| *sample > 0)
}

fn read_on<'a>(
    expected: &'a [Entry],
    gateway: &'a str,
    is_first: bool,
) -> impl Iterator<Item = &'a Metric> {
    expected.iter().filter_map(move |entry| {
        let Expectation::Metric(metric) = &entry.expectation else {
            return None;
        };
        let applies = match &metric.of {
            None => is_first,
            Some(None) => false,
            Some(Some(of)) => of == EACH_GATEWAY || of == gateway,
        };
        applies.then_some(metric)
    })
}

fn step_pos(script: &[Step], pred: impl Fn(&Step) -> bool) -> Option<usize> {
    Some(script.iter().position(pred)? + 1)
}

fn metric_span(script: &[Step], m: &Metric, positive: bool) -> Option<(usize, usize)> {
    let [since, until] = m.marks();
    let mark = |mk| step_pos(script, |st| matches!(st, Step::Mark(n) if n == mk));
    let abs = if positive {
        m.is > Some(0.0) || m.min > Some(0.0)
    } else {
        m.is.is_some() || m.min.is_some() || m.max.is_some()
    };
    let pos_rose = matches!(
        m.rose,
        Some(Some(Rise::Exactly(v) | Rise::Between { min: Some(v), .. })) if v > 0.0
    );
    let lo = if abs || (!positive && since.is_none()) {
        0
    } else if !positive || pos_rose {
        mark(since?)?
    } else {
        return None;
    };
    let hi = until.map_or(Some(script.len() + 1), mark)?;
    (lo < hi).then_some((lo, hi))
}

type LifeBound = (usize, usize, bool);

fn unstated_sample_for_life(
    cell: &Cell,
    marks: &BTreeMap<String, BTreeMap<String, Vec<Sample>>>,
    gw: &str,
    is_first: bool,
    sample: &Sample,
    (life_lo, life_hi, is_survivor): LifeBound,
) -> Option<Sample> {
    let end = cell.script.len() + 1;
    let mut spans = Vec::new();
    for m in read_on(&cell.expect, gw, is_first) {
        let mut labels = m.labels.iter();
        if m.name != sample.name || !labels.all(|(k, v)| sample.labels.get(k) == Some(v)) {
            continue;
        }
        let Some((lo, hi)) = metric_span(&cell.script, m, false) else {
            continue;
        };
        let in_life = if hi == end {
            is_survivor
        } else {
            life_lo < hi && hi < life_hi
        };
        if !in_life {
            continue;
        }
        let clamped_lo = lo.max(life_lo);
        if clamped_lo == life_lo && hi == life_hi {
            return None;
        }
        if clamped_lo < hi {
            spans.push((clamped_lo, hi));
        }
    }
    if spans.is_empty() || !sample.value.is_finite() {
        return Some(sample.clone());
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (lo, hi) in spans {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    let val_at = |p: usize| -> Option<f64> {
        if p == life_lo {
            return Some(0.0);
        }
        if p == life_hi {
            return Some(sample.value);
        }
        let Step::Mark(mk) = cell.script.get(p - 1)? else {
            return None;
        };
        let page = marks.get(mk)?.get(gw)?;
        page.iter()
            .filter(|s| s.name == sample.name && s.labels == sample.labels)
            .try_fold(0.0, |acc, s| s.value.is_finite().then_some(acc + s.value))
    };
    let mut rem = sample.value;
    for (a, b) in merged {
        if let (Some(x), Some(y)) = (val_at(a), val_at(b)) {
            rem -= (y - x).max(0.0);
        }
    }
    let mut out = sample.clone();
    out.value = rem;
    (rem > 1e-9).then_some(out)
}

fn positive_spans_for_life(
    cell: &Cell,
    gw: &str,
    is_first: bool,
    (life_lo, life_hi, is_survivor): LifeBound,
) -> Vec<(usize, usize)> {
    let end = cell.script.len() + 1;
    read_on(&cell.expect, gw, is_first)
        .filter(|m| m.name == PLACED_WITHOUT_CONTROLLER)
        .filter_map(|m| metric_span(&cell.script, m, true))
        .filter(|&(_, hi)| {
            if hi == end {
                is_survivor
            } else {
                life_lo < hi && hi < life_hi
            }
        })
        .map(|(lo, hi)| (lo.max(life_lo), hi))
        .filter(|&(lo, hi)| lo < hi)
        .collect()
}

fn gateway_life_bounds(
    script: &[Step],
    gw: &str,
    prior: &[&StoppedGateway],
) -> (Vec<LifeBound>, LifeBound) {
    let mut out = Vec::with_capacity(prior.len());
    let mut life_lo = 0;
    for sg in prior {
        out.push((life_lo, sg.step + 1, false));
        life_lo = script
            .iter()
            .enumerate()
            .skip(sg.step)
            .find_map(|(i, st)| {
                matches!(st, Step::Restart(n) | Step::Replace(n) if n == gw).then_some(i + 1)
            })
            .unwrap_or(sg.step + 1);
    }
    (out, (life_lo, script.len() + 1, true))
}

pub fn check_controller(trace: &Trace) -> Vec<String> {
    let mut findings = Vec::new();
    let placed = trace.placed_locally();
    if placed > 0 {
        let reasons = format_counts(&trace.without_controller);
        findings.push(format!(
            "decision origin: the gateway placed {placed} request(s) without its controller \
             ({PLACED_WITHOUT_CONTROLLER}: {reasons})"
        ));
    }
    let shed = trace.shed_locally();
    if shed > 0 {
        let sheds = format_counts(&trace.local_sheds);
        findings.push(format!(
            "decision origin: the gateway refused {shed} request(s) without its controller \
             ({SHEDS}: {sheds})"
        ));
    }
    if let Some(first) = trace.explained_locally.first() {
        findings.push(format!(
            "decision origin: the gateway's explain ring holds {} local decision(s) under a \
             controller (first: `{first}`)",
            trace.explained_locally.len(),
        ));
    }
    if let Some(first) = trace.explained_ambiguous.first() {
        findings.push(format!(
            "decision origin: the gateway's explain ring holds {} local decision(s) under a \
             controller for shared lookup key(s) (first: `{first}`)",
            trace.explained_ambiguous.len(),
        ));
    }
    findings
}

pub async fn explain_requests(
    gateway: &str,
    client: &Client,
    receipts: &Receipts,
) -> Result<Explained> {
    let sent = receipts.gateway_sent();
    Ok(explain_sent(gateway, client, sent).await?.0)
}

pub(crate) async fn explain_requests_via(
    gateway: &str,
    name: &str,
    is_first: bool,
    client: &Client,
    receipts: &Receipts,
) -> Result<(Explained, Vec<(String, String)>)> {
    let sent = receipts.gateway_sent_via(name, is_first);
    explain_sent(gateway, client, sent).await
}

async fn explain_sent<'a>(
    gateway: &str,
    client: &Client,
    sent: impl Iterator<Item = &'a Sent>,
) -> Result<(Explained, Vec<(String, String)>)> {
    let mut keys: Vec<(&str, Vec<(usize, &'a Sent)>)> = Vec::new();
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    for (idx, sent) in sent.enumerate() {
        let effective = sent.effective_id();
        let rid = sent
            .rid
            .as_deref()
            .filter(|rid| !rid.is_empty() && *rid != effective);
        for key in [(!effective.is_empty()).then_some(effective), rid]
            .into_iter()
            .flatten()
        {
            if let Some(&slot) = index_of.get(key) {
                keys[slot].1.push((idx, sent));
            } else {
                index_of.insert(key, keys.len());
                keys.push((key, vec![(idx, sent)]));
            }
        }
    }
    let mut explained = Explained::default();
    let mut local_hits = Vec::new();
    let mut explained_indices = BTreeSet::new();
    for (key, owners) in keys {
        if let [(idx, _)] = owners.as_slice() {
            if explained_indices.contains(idx) {
                continue;
            }
        }
        if explain_one(gateway, client, key).await? {
            if let [(idx, sent)] = owners.as_slice() {
                explained_indices.insert(*idx);
                explained.locally.insert(sent.id.clone());
                local_hits.push((sent.id.clone(), sent.send.clone()));
            } else {
                explained.ambiguous.insert(key.to_string());
            }
        }
    }
    Ok((explained, local_hits))
}

async fn explain_one(gateway: &str, client: &Client, id: &str) -> Result<bool> {
    let url = explain_url(gateway, id)?;
    let response = client
        .get(url.clone())
        .timeout(http::CONTROL_TIMEOUT)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    let status = response.status();
    let body = response
        .text()
        .await
        .with_context(|| format!("GET {url}: reading the answer"))?;
    match status {
        StatusCode::OK => Ok(true),
        StatusCode::NOT_FOUND => {
            // Control-plane refusal envelope: `{"error": "...", "code": "..."}`.
            let code = serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|json| json["code"].as_str().map(str::to_string));
            match code.as_deref() {
                Some("DECISION_NOT_KEPT") => Ok(false),
                _ => bail!("GET {url}: HTTP 404 {body}"),
            }
        }
        other => bail!("GET {url}: HTTP {other} {body}"),
    }
}

pub async fn check(
    cell: &Loaded,
    receipts: &Receipts,
    bed: &Bed,
    client: &Client,
    at_rest: &[(&str, &[Sample])],
    mark_metrics: &BTreeMap<String, BTreeMap<String, Vec<Sample>>>,
) -> (Option<Trace>, Vec<String>) {
    check_with_stopped(cell, receipts, &[], bed, client, at_rest, mark_metrics).await
}

pub(crate) async fn check_with_stopped(
    cell: &Loaded,
    receipts: &Receipts,
    stopped: &[StoppedGateway],
    bed: &Bed,
    client: &Client,
    at_rest: &[(&str, &[Sample])],
    mark_metrics: &BTreeMap<String, BTreeMap<String, Vec<Sample>>>,
) -> (Option<Trace>, Vec<String>) {
    let under_controller = cell.cell.states_controller();
    let sample = cell.final_spec().and_then(spec_explain_sample);
    if !under_controller && sample.is_none() {
        return (None, Vec::new());
    }
    let many = at_rest.len() > 1;
    let label = |name: &str, finding: String| {
        if many {
            format!("`{name}`: {finding}")
        } else {
            finding
        }
    };
    let mut trace = Trace::default();
    let mut findings = Vec::new();
    let bed_names = bed.gateway_names();
    for (index, &(name, page)) in at_rest.iter().enumerate() {
        let is_first = index == 0;
        let prior: Vec<_> = stopped.iter().filter(|sg| sg.name == name).collect();
        let all = prior.iter().flat_map(|sg| &sg.page).chain(page);
        let mut gw_trace = Trace::from_metrics(all);
        for sg in &prior {
            gw_trace
                .explained_locally
                .extend(sg.explained.locally.iter().cloned());
            gw_trace
                .explained_ambiguous
                .extend(sg.explained.ambiguous.iter().cloned());
        }
        let mut local_hits = Vec::new();
        if sample.is_some() {
            let target = if bed_names.is_empty() {
                bed.gateway(None)
            } else {
                bed.gateway(Some(name))
            };
            match target {
                Ok(url) => {
                    let sent = receipts.gateway_sent_via(name, is_first);
                    match explain_sent(url, client, sent).await {
                        Ok((explained, hits)) => {
                            gw_trace.explained_locally.extend(explained.locally);
                            gw_trace.explained_ambiguous.extend(explained.ambiguous);
                            local_hits = hits;
                        }
                        Err(error) => {
                            findings.push(label(
                                name,
                                format!(
                                    "decision origin: could not read explain records: {error:#}"
                                ),
                            ));
                        }
                    }
                }
                Err(error) => {
                    findings.push(label(
                        name,
                        format!(
                            "decision origin: could not find gateway for explain check: {error:#}"
                        ),
                    ));
                }
            }
        }
        if under_controller {
            let script = &cell.cell.script;
            let (bounds, surv_life) = gateway_life_bounds(script, name, &prior);
            let mut unstated = Vec::new();
            for (sg, &life) in prior.iter().zip(&bounds) {
                for s in &sg.page {
                    if let Some(u) =
                        unstated_sample_for_life(&cell.cell, mark_metrics, name, is_first, s, life)
                    {
                        unstated.push(u);
                    }
                }
            }
            for s in page {
                if let Some(u) =
                    unstated_sample_for_life(&cell.cell, mark_metrics, name, is_first, s, surv_life)
                {
                    unstated.push(u);
                }
            }
            let mut rest = Trace::from_metrics(&unstated);
            rest.explained_ambiguous
                .clone_from(&gw_trace.explained_ambiguous);
            let check_hits = |hits: &[(String, String)],
                              life: (usize, usize, bool),
                              out: &mut BTreeSet<String>| {
                let spans = positive_spans_for_life(&cell.cell, name, is_first, life);
                for (id, send) in hits {
                    let pos = step_pos(script, |st| matches!(st, Step::Send(x) if x.name == *send));
                    if !pos.is_some_and(|p| spans.iter().any(|&(lo, hi)| lo < p && p < hi)) {
                        out.insert(id.clone());
                    }
                }
            };
            for (sg, &life) in prior.iter().zip(&bounds) {
                check_hits(&sg.local_hits, life, &mut rest.explained_locally);
                for id in &sg.explained.locally {
                    if !sg.local_hits.iter().any(|(hit_id, _)| hit_id == id) {
                        rest.explained_locally.insert(id.clone());
                    }
                }
            }
            check_hits(&local_hits, surv_life, &mut rest.explained_locally);
            for finding in check_controller(&rest) {
                findings.push(label(name, finding));
            }
        }
        trace.merge(gw_trace, many.then_some(name));
    }
    (Some(trace), findings)
}

fn explain_url(gateway: &str, id: &str) -> Result<Url> {
    // WHATWG URL parsing collapses `.` and `..` (even percent-encoded), so refuse them up front.
    ensure!(
        !id.is_empty() && !matches!(id, "." | ".."),
        "request id `{id}` cannot be represented as a path segment in /policy/explain/{{id}}"
    );
    let mut url =
        Url::parse(gateway).with_context(|| format!("invalid gateway URL `{gateway}`"))?;
    url.path_segments_mut()
        .map_err(|()| anyhow!("gateway URL `{gateway}` cannot take path segments"))?
        .push("policy")
        .push("explain")
        .push(id);
    Ok(url)
}

fn format_counts(counts: &BTreeMap<String, u64>) -> String {
    counts
        .iter()
        .map(|(key, count)| format!("{key}={count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
#[path = "../tests/unit/trace/tests.rs"]
mod tests;
