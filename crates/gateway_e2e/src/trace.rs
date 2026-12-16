//! Decision origin under a controller: controller vs local gateway engine.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail, ensure, Context, Result};
use reqwest::{Client, StatusCode, Url};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    bed::Bed,
    cell::{Entry, Expectation, Loaded},
    http,
    metrics::Sample,
    receipts::Receipts,
};

/// Gateway counter of placements made without its controller, by reason.
pub const PLACED_WITHOUT_CONTROLLER: &str = "smg_policy_placed_without_controller_total";
const SELECTION: &str = "smg_worker_selection_total";
const SHEDS: &str = "smg_policy_sheds_total";

/// Who decided one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Origin {
    Controller,
    Gateway,
}

/// Decision origin counts and per-request explain lookups for a cell run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trace {
    pub by_controller: u64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub without_controller: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub local_sheds: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub explained: BTreeMap<String, Origin>,
}

impl Trace {
    /// Reads controller and local-fallback counts from a gateway's metrics page.
    pub fn from_metrics(page: &[Sample]) -> Self {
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

    /// Total placements made locally without the controller.
    pub fn placed_locally(&self) -> u64 {
        self.without_controller.values().sum()
    }

    /// Total refusals answered by the gateway's own local engine.
    pub fn shed_locally(&self) -> u64 {
        self.local_sheds.values().sum()
    }
}

/// Returns `explain.sample` from a cell's `spec.yaml` when positive.
pub fn spec_explain_sample(spec_text: &[u8]) -> Option<u64> {
    let spec: Value = serde_yaml::from_slice(spec_text).ok()?;
    spec["explain"]["sample"]
        .as_u64()
        .filter(|sample| *sample > 0)
}

/// Whether `expected` explicitly expects positive local placements without a controller.
pub fn expects_local_placement(expected: &[Entry]) -> bool {
    expected.iter().any(|entry| {
        let Expectation::Metric(metric) = &entry.expectation else {
            return false;
        };
        metric.name == PLACED_WITHOUT_CONTROLLER
            && (metric.is.is_some_and(|value| value > 0.0)
                || metric.min.is_some_and(|value| value > 0.0))
    })
}

/// Checks decision origin for a controller cell.
pub fn check_controller(trace: &Trace, allow_local: bool) -> Vec<String> {
    if allow_local {
        return Vec::new();
    }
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
    let local: Vec<&str> = trace
        .explained
        .iter()
        .filter_map(|(id, origin)| (*origin == Origin::Gateway).then_some(id.as_str()))
        .collect();
    if !local.is_empty() {
        findings.push(format!(
            "decision origin: the gateway's explain ring holds {} local decision(s) under a \
             controller (first: `{}`)",
            local.len(),
            local[0]
        ));
    }
    findings
}

/// Queries `GET /policy/explain/{id}` on the gateway for each request sent to it.
pub async fn explain_requests(
    gateway: &str,
    client: &Client,
    receipts: &Receipts,
    under_controller: bool,
    sample: u64,
) -> Result<BTreeMap<String, Origin>> {
    let mut explained = BTreeMap::new();
    for sent in receipts.gateway_sent() {
        let origin = if sent.id.is_empty() {
            None
        } else {
            explain_one(gateway, client, &sent.id, under_controller, sample).await?
        };
        let origin = match (origin, sent.rid.as_deref()) {
            (Some(Origin::Gateway), _) => Some(Origin::Gateway),
            (_, Some(rid)) if !rid.is_empty() && rid != sent.id => {
                match explain_one(gateway, client, rid, under_controller, sample).await? {
                    Some(Origin::Gateway) => Some(Origin::Gateway),
                    _ => origin,
                }
            }
            _ => origin,
        };
        if let Some(origin) = origin {
            explained.insert(sent.id.clone(), origin);
        }
    }
    Ok(explained)
}

async fn explain_one(
    gateway: &str,
    client: &Client,
    id: &str,
    under_controller: bool,
    sample: u64,
) -> Result<Option<Origin>> {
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
        StatusCode::OK => Ok(Some(Origin::Gateway)),
        StatusCode::NOT_FOUND => {
            // Control-plane refusal envelope: `{"error": "...", "code": "..."}`.
            let code = serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|json| json["code"].as_str().map(str::to_string));
            match code.as_deref() {
                Some("DECISION_NOT_KEPT") if under_controller && sample == 1 => {
                    Ok(Some(Origin::Controller))
                }
                Some("DECISION_NOT_KEPT") => Ok(None),
                _ => bail!("GET {url}: HTTP 404 {body}"),
            }
        }
        other => bail!("GET {url}: HTTP {other} {body}"),
    }
}

/// Collects decision-origin evidence and checks controller origin rules.
pub async fn check(
    cell: &Loaded,
    receipts: &Receipts,
    bed: &Bed,
    client: &Client,
    at_rest: &[Sample],
) -> (Option<Trace>, Vec<String>) {
    let under_controller = cell.cell.states_controller();
    let sample = spec_explain_sample(&cell.spec_text);
    if !under_controller && sample.is_none() {
        return (None, Vec::new());
    }
    let mut trace = Trace::from_metrics(at_rest);
    if let Some(sample) = sample {
        let gateway = match bed.gateway(None) {
            Ok(gateway) => gateway,
            Err(error) => {
                return (
                    Some(trace),
                    vec![format!(
                        "decision origin: could not find gateway for explain check: {error:#}"
                    )],
                )
            }
        };
        match explain_requests(gateway, client, receipts, under_controller, sample).await {
            Ok(explained) => trace.explained = explained,
            Err(error) => {
                return (
                    Some(trace),
                    vec![format!(
                        "decision origin: could not read explain records: {error:#}"
                    )],
                );
            }
        }
    }
    let findings = if under_controller {
        let allow_local = expects_local_placement(&cell.cell.expect);
        check_controller(&trace, allow_local)
    } else {
        Vec::new()
    };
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
