//! Decision origin under a controller: controller vs local gateway engine.

use std::collections::{BTreeMap, BTreeSet, HashMap};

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

/// Local explain hits split into uniquely owned request IDs and shared lookup keys.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Explained {
    pub locally: BTreeSet<String>,
    pub ambiguous: BTreeSet<String>,
}

/// Decision origin counts and local gateway explain hits for a cell run.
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

    fn merge(&mut self, other: Self) {
        self.by_controller += other.by_controller;
        for (reason, count) in other.without_controller {
            *self.without_controller.entry(reason).or_default() += count;
        }
        for (key, count) in other.local_sheds {
            *self.local_sheds.entry(key).or_default() += count;
        }
        self.explained_locally.extend(other.explained_locally);
        self.explained_ambiguous.extend(other.explained_ambiguous);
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

/// Queries `GET /policy/explain/{id}` on the gateway for each request sent to it,
/// recording shared lookup keys as ambiguous instead of attributing one decision
/// to multiple requests.
pub async fn explain_requests(
    gateway: &str,
    client: &Client,
    receipts: &Receipts,
) -> Result<Explained> {
    let mut keys: Vec<(&str, Vec<(usize, &str)>)> = Vec::new();
    let mut index_of: HashMap<&str, usize> = HashMap::new();
    for (idx, sent) in receipts.gateway_sent().enumerate() {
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
                keys[slot].1.push((idx, sent.id.as_str()));
            } else {
                index_of.insert(key, keys.len());
                keys.push((key, vec![(idx, sent.id.as_str())]));
            }
        }
    }
    let mut explained = Explained::default();
    let mut explained_indices = BTreeSet::new();
    for (key, owners) in keys {
        if let [(idx, _)] = owners.as_slice() {
            if explained_indices.contains(idx) {
                continue;
            }
        }
        if explain_one(gateway, client, key).await? {
            if let [(idx, id)] = owners.as_slice() {
                explained_indices.insert(*idx);
                explained.locally.insert((*id).to_string());
            } else {
                explained.ambiguous.insert(key.to_string());
            }
        }
    }
    Ok(explained)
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

/// Collects decision-origin evidence and checks controller origin rules.
pub async fn check(
    cell: &Loaded,
    receipts: &Receipts,
    bed: &Bed,
    client: &Client,
    at_rest: &[&[Sample]],
) -> (Option<Trace>, Vec<String>) {
    let under_controller = cell.cell.states_controller();
    let sample = spec_explain_sample(&cell.spec_text);
    if !under_controller && sample.is_none() {
        return (None, Vec::new());
    }
    let mut trace = Trace::default();
    for page in at_rest {
        trace.merge(Trace::from_metrics(page));
    }
    if sample.is_some() {
        let names = bed.gateway_names();
        let targets: Result<Vec<&str>> = if names.is_empty() {
            bed.gateway(None).map(|url| vec![url])
        } else {
            names.iter().map(|name| bed.gateway(Some(name))).collect()
        };
        let gateways = match targets {
            Ok(gateways) => gateways,
            Err(error) => {
                return (
                    Some(trace),
                    vec![format!(
                        "decision origin: could not find gateway for explain check: {error:#}"
                    )],
                )
            }
        };
        for gateway in gateways {
            match explain_requests(gateway, client, receipts).await {
                Ok(explained) => {
                    trace.explained_locally.extend(explained.locally);
                    trace.explained_ambiguous.extend(explained.ambiguous);
                }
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
