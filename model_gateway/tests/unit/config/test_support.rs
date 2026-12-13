//! What the crate's tests configure a router with: the routing modes with
//! no worker URLs and no policies.

use super::RoutingMode;

/// Regular routing with no worker URLs.
pub(crate) fn regular_routing_mode() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: vec![],
    }
}

/// Prefill-decode routing with no worker URLs and no policies.
pub(crate) fn pd_routing_mode() -> RoutingMode {
    RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    }
}

/// Encode-prefill-decode routing with no worker URLs and no policies.
pub(crate) fn epd_routing_mode() -> RoutingMode {
    RoutingMode::EncodePrefillDecode {
        encode_urls: vec![],
        prefill_urls: vec![],
        decode_urls: vec![],
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    }
}

/// `spec` with the load limits a gateway's overload flags write at their
/// defaults: 8 queued requests and 800 permille of active KV use.
pub(crate) fn with_flag_limits(
    spec: smg_grand_central::document::PolicySpec,
) -> smg_grand_central::document::PolicySpec {
    with_limits(spec, &super::RouterConfig::default())
}

/// `spec` with the load limits the overload thresholds of `config` write,
/// on every role of each binding's plan, read under a report age of three
/// of its load polls.
pub(crate) fn with_limits(
    spec: smg_grand_central::document::PolicySpec,
    config: &super::RouterConfig,
) -> smg_grand_central::document::PolicySpec {
    use serde_json::{json, Value};

    let mut limits = Vec::new();
    if !config.worker_overload_protection {
        return spec;
    }
    if let Some(waiting) = config.worker_overload_waiting_requests {
        let waiting = f64::from(u32::try_from(waiting).unwrap_or(u32::MAX));
        limits.push(json!({ "limit": waiting, "metrics": [{ "name": "load.queued" }], "reopen_at_percent": 100.0 }));
    }
    if let Some(usage) = config.worker_overload_token_usage {
        let permille = (usage * 1000.0).round().max(1.0);
        limits
            .push(json!({ "limit": permille, "metrics": [{ "name": "load.active_kv_permille" }], "reopen_at_percent": 100.0 }));
    }
    if limits.is_empty() {
        return spec;
    }
    let mut document = serde_json::to_value(&spec).expect("a document serializes");
    let age = config.load_monitor_interval().as_millis().saturating_mul(3);
    document["view"]["max_report_age_ms"] = json!(u64::try_from(age).unwrap_or(u64::MAX));
    let bindings = document["bindings"].as_array_mut().expect("bindings");
    let mut admissions = serde_json::Map::new();
    for binding in bindings {
        let plan = binding["plan"].as_str().unwrap_or("single").to_owned();
        let roles: &[&str] = match plan.as_str() {
            "pd-pair" => &["prefill", "decode"],
            "epd" => &["encode", "prefill", "decode"],
            _ => &["single"],
        };
        let name = format!("worker_load_{}", plan.replace('-', "_"));
        let by_role: serde_json::Map<String, Value> = roles
            .iter()
            .map(|role| ((*role).to_owned(), Value::Array(limits.clone())))
            .collect();
        admissions.insert(name.clone(), json!({ "load_limits": by_role }));
        binding["admission"] = json!(name);
    }
    document["admissions"] = Value::Object(admissions);
    serde_json::from_value(document).expect("the limited document reads back")
}

impl super::RouterConfig {
    /// This configuration with the overload protection off, for a case whose
    /// workers report no load: the load limits of the flags' spec would hold
    /// each of them overloaded.
    pub(crate) fn unreported(&self) -> Self {
        Self {
            worker_overload_protection: false,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each fixture builds the mode its name says, with no worker URLs and
    /// no policies: a test reading one configures that mode and nothing else.
    #[test]
    fn each_fixture_builds_the_mode_its_name_says() {
        assert!(matches!(
            regular_routing_mode(),
            RoutingMode::Regular { worker_urls } if worker_urls.is_empty()
        ));
        assert!(matches!(
            pd_routing_mode(),
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy: None,
                decode_policy: None,
            } if prefill_urls.is_empty() && decode_urls.is_empty()
        ));
        assert!(matches!(
            epd_routing_mode(),
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            } if encode_urls.is_empty() && prefill_urls.is_empty() && decode_urls.is_empty()
        ));
    }
}
