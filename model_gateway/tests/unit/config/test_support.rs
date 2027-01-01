use super::RoutingMode;

pub(crate) fn regular_routing_mode() -> RoutingMode {
    RoutingMode::Regular {
        worker_urls: vec![],
    }
}

pub(crate) fn pd_routing_mode() -> RoutingMode {
    RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    }
}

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

pub(crate) fn with_flag_limits(
    spec: smg_grand_central::document::PolicySpec,
) -> smg_grand_central::document::PolicySpec {
    with_limits(spec, &super::RouterConfig::default())
}

pub(crate) fn with_limits(
    spec: smg_grand_central::document::PolicySpec,
    config: &super::RouterConfig,
) -> smg_grand_central::document::PolicySpec {
    use serde_json::{json, Value};

    let limits_for = |single: bool| {
        let mut limits = Vec::new();
        if !config.worker_overload_protection {
            return limits;
        }
        let plain = single
            && (config.enable_igw || !matches!(config.mode, RoutingMode::PrefillDecode { .. }));
        let keep_w = !plain
            || config.worker_overload_stated.0
            || config.worker_overload_waiting_requests != Some(8);
        if let Some(waiting) = config.worker_overload_waiting_requests.filter(|_| keep_w) {
            let waiting = f64::from(u32::try_from(waiting).unwrap_or(u32::MAX));
            limits.push(json!({ "limit": waiting, "metrics": [{ "name": "load.queued" }] }));
        }
        let keep_kv = !plain
            || config.worker_overload_stated.1
            || config.worker_overload_token_usage.map(f64::to_bits) != Some(0.8_f64.to_bits());
        if let Some(usage) = config.worker_overload_token_usage.filter(|_| keep_kv) {
            let permille = (usage * 1000.0).round().max(1.0);
            limits.push(
                json!({ "limit": permille, "metrics": [{ "name": "load.active_kv_permille" }] }),
            );
        }
        limits
    };
    let mut document = serde_json::to_value(&spec).expect("a document serializes");
    let bindings = document["bindings"].as_array_mut().expect("bindings");
    let any_limited = bindings
        .iter()
        .any(|b| !limits_for(b["plan"].as_str().unwrap_or("single") == "single").is_empty());
    let mut admissions = serde_json::Map::new();
    for binding in bindings {
        if !any_limited {
            let block = binding
                .as_object_mut()
                .expect("binding object")
                .entry("overload")
                .or_insert_with(|| json!({}));
            block["enabled"] = json!(false);
        }
        let plan = binding["plan"].as_str().unwrap_or("single").to_owned();
        let limits = limits_for(plan == "single");
        if limits.is_empty() {
            continue;
        }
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
    if !admissions.is_empty() {
        document["admissions"] = Value::Object(admissions);
    }
    serde_json::from_value(document).expect("the limited document reads back")
}

impl super::RouterConfig {
    pub(crate) fn unreported(&self) -> Self {
        Self {
            worker_overload_waiting_requests: None,
            worker_overload_token_usage: None,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
