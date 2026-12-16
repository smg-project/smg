//! The cases of a policy spec whose admissions hold requests, as this
//! gateway's start checks it: an admission under `enforce` beside the
//! priority scheduler, the caps that reach the bound on requests in
//! flight, and `enforce` under a controller's address. Each refusal is
//! read by field, value and reason.

use super::*;
use crate::config::types::{DiscoveryConfig, KubernetesDiscoveryConfig};

/// A spec of one admission a binding. Each of `admissions` is a name, a
/// mode and a cap, and the binding that names it matches the model of that
/// name.
fn holding(admissions: &[(&str, &str, u16)]) -> PolicySpec {
    let section = |&(name, mode, cap): &(&str, &str, u16)| {
        format!(
            r#""{name}":{{
                "load_limits":{{"single":[{{"limit":4,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"mode":"{mode}","retry_after_s":{{"min":1,"max":2}},
                    "queues":[{{"priority":-1,"size":{cap},"timeout_ms":1000}}]}}}}"#
        )
    };
    let binding = |&(name, ..): &(&str, &str, u16)| {
        format!(r#"{{"match":{{"model":"{name}"}},"profile":"p","admission":"{name}"}}"#)
    };
    let sections: Vec<String> = admissions.iter().map(section).collect();
    let bindings: Vec<String> = admissions.iter().map(binding).collect();
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{{}}},"bindings":[{}]}}"#,
        sections.join(","),
        bindings.join(",")
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The refusal of the admission `name` at `field` and `value` for `reason`.
fn refused(name: &str, field: &str, value: &str, reason: &'static str) -> Result<(), SpecError> {
    Err(SpecError::BadField {
        path: format!("admissions.{name}.{field}"),
        value: value.to_owned(),
        reason,
    })
}

/// What the start answers `spec` over the gateway's own catalog
/// ([`RouterConfig::stage_table`]), with the priority scheduler on or off
/// and `in_flight` as `max_concurrent_requests`.
fn hosted(scheduler: bool, in_flight: i32, spec: &PolicySpec) -> Result<(), SpecError> {
    let config = RouterConfig {
        priority_scheduler_enabled: scheduler,
        max_concurrent_requests: in_flight,
        ..RouterConfig::default()
    };
    let stages = config.stage_table(None);
    config.hosted_policy(spec, &stages).map(|_| ())
}

/// An admission under `enforce` is refused while the priority scheduler is
/// on, at its `mode`: a request waits for its class in one hold alone. The
/// table's judge says so at the start, and the refusal reads as one
/// sentence. An admission that only logs holds nothing and passes the
/// judge, and with the scheduler off so does one under `enforce`.
#[test]
fn an_admission_under_enforce_is_refused_beside_the_priority_scheduler() {
    let spec = holding(&[("batch", "enforce", 8)]);
    let refusal = refused("batch", "scheduler.mode", "enforce", BESIDE_SCHEDULER);
    let beside = Some(BESIDE_SCHEDULER);
    assert_eq!(RouterConfig::holds_fit(&spec, beside, None), refusal);
    let answer = hosted(true, 0, &spec);
    assert_eq!(answer, refusal);
    let said = answer.expect_err("a refusal").to_string();
    let begins = "admissions.batch.scheduler.mode = enforce is not a mode this gateway takes while";
    assert!(said.starts_with(begins), "{said}");
    let logs = holding(&[("batch", "count-only", 8)]);
    assert_eq!(RouterConfig::holds_fit(&logs, beside, None), Ok(()));
    assert_eq!(RouterConfig::holds_fit(&spec, None, None), Ok(()));
}

/// The caps of the admissions under `enforce` stay under the bound on
/// requests in flight: a held request keeps its place there. The admission
/// at which their sum reaches the bound is refused at its scheduler's
/// `size`, in the order of their names. A cap that the spec leaves out
/// is no word of its file: the refusal's value says `unset`, and the sum
/// of the queues' sizes. A cap that the spec writes is the value as it is
/// written. A cap of an admission that only
/// logs is never counted, and with no bound no cap is refused. An
/// admission with no scheduler, one of rate limits alone, adds nothing to
/// the sum.
#[test]
fn the_caps_under_enforce_stay_under_the_bound_on_requests_in_flight() {
    let fits = holding(&[("a", "enforce", 8), ("b", "enforce", 7)]);
    assert_eq!(RouterConfig::holds_fit(&fits, None, Some(16)), Ok(()));
    let reaches = holding(&[("a", "enforce", 8), ("b", "enforce", 8)]);
    let unset = "unset (its queues' sizes sum to 8)";
    let refusal = refused("b", "scheduler.size", unset, HOLDS_REACH_IN_FLIGHT);
    assert_eq!(RouterConfig::holds_fit(&reaches, None, Some(16)), refusal);
    assert_eq!(hosted(false, 16, &reaches), refusal);
    let said = hosted(false, 16, &reaches)
        .expect_err("a refusal")
        .to_string();
    let begins = "admissions.b.scheduler.size = unset (its queues' sizes sum to 8) is not a cap";
    assert!(said.starts_with(begins), "{said}");
    let mut alone = holding(&[("a", "enforce", 16)]);
    let written = alone.admissions.get_mut("a").expect("the admission");
    written.scheduler.as_mut().expect("a scheduler").size = Some(16);
    let refusal = refused("a", "scheduler.size", "16", HOLDS_REACH_IN_FLIGHT);
    assert_eq!(RouterConfig::holds_fit(&alone, None, Some(16)), refusal);
    let mut limited = alone;
    let limits = r#"{"rate_limits":
        [{"by":"admission","requests_per_minute":100000,"mode":"count-only"}]}"#;
    let limits = serde_json::from_str(limits).expect("an admission of rate limits alone");
    limited.admissions.insert("a".to_owned(), limits);
    assert_eq!(RouterConfig::holds_fit(&limited, None, Some(16)), Ok(()));
    assert_eq!(hosted(false, 16, &limited), Ok(()));
    let logged = holding(&[
        ("a", "enforce", 8),
        ("b", "count-only", 900),
        ("c", "enforce", 7),
    ]);
    assert_eq!(RouterConfig::holds_fit(&logged, None, Some(16)), Ok(()));
    let wide = holding(&[("a", "enforce", u16::MAX), ("b", "enforce", u16::MAX)]);
    assert_eq!(RouterConfig::holds_fit(&wide, None, None), Ok(()));
}

/// A gateway under a controller keeps a hold as one under none does: its
/// table says that it holds requests, and a spec under `enforce` is taken
/// there. Beside the priority scheduler the table does not say the word,
/// and the judge refuses `enforce` at its `mode` in the scheduler's words,
/// with a controller's address and with none. The first of those rows is
/// a host's own table that says the word itself: it keeps the word, so the
/// judge alone stands between its spec and a hold. Under a controller a
/// cap is the whole fleet's, so one that reaches this gateway's bound on
/// requests in flight is taken: the same spec is refused at its
/// scheduler's `size` under no controller. An admission that only logs
/// passes beside the scheduler.
#[test]
fn an_admission_under_enforce_is_taken_under_a_controllers_address() {
    let spec = |mode: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "admissions":{{"batch":{{
                    "load_limits":{{"single":[{{"limit":1,"metrics":[{{"name":"sent.requests"}}]}}]}},
                    "scheduler":{{"mode":"{mode}","retry_after_s":{{"min":3,"max":3}},
                        "queues":[{{"priority":0,"size":1,"timeout_ms":1000}}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
        );
        serde_json::from_str(&text).expect("a policy spec")
    };
    let under = |scheduler: bool, in_flight: i32, own: Option<StageRegistry>, spec: &PolicySpec| {
        let config = RouterConfig {
            grand_central_address: Some("127.0.0.1:9".to_owned()),
            priority_scheduler_enabled: scheduler,
            max_concurrent_requests: in_flight,
            ..RouterConfig::default()
        };
        let stages = config.stage_table(own);
        config.hosted_policy(spec, &stages).map(|_| ())
    };
    let enforce = spec("enforce");
    assert_eq!(under(false, 0, None, &enforce), Ok(()));
    let refusal = refused("batch", "scheduler.mode", "enforce", BESIDE_SCHEDULER);
    let says = StageRegistry::builtin().holding_requests();
    assert_eq!(under(true, 0, Some(says), &enforce), refusal);
    assert_eq!(under(true, 0, None, &enforce), refusal);
    assert_eq!(hosted(true, 0, &enforce), refusal);
    assert_eq!(under(false, 1, None, &enforce), Ok(()));
    let unset = "unset (its queues' sizes sum to 1)";
    let reaches = refused("batch", "scheduler.size", unset, HOLDS_REACH_IN_FLIGHT);
    assert_eq!(hosted(false, 1, &enforce), reaches);
    assert_eq!(under(true, 0, None, &spec("count-only")), Ok(()));
}

/// The room a gateway under a controller keeps for the requests that wait
/// on a ticket: one fewer than its bound on requests in flight, and none
/// beside the priority scheduler. Nothing is counted against with the
/// bound off, and with no controller, where the judge holds the caps.
#[test]
fn a_gateway_under_a_controller_keeps_room_for_fewer_waits_than_its_bound() {
    let room = |address: bool, scheduler: bool, in_flight: i32| {
        let config = RouterConfig {
            grand_central_address: address.then(|| "127.0.0.1:9".to_owned()),
            priority_scheduler_enabled: scheduler,
            max_concurrent_requests: in_flight,
            ..RouterConfig::default()
        };
        config.hold_room()
    };
    assert_eq!(room(true, false, 256), Some(255));
    assert_eq!(room(true, false, 1), Some(0));
    assert_eq!(room(true, true, 256), Some(0));
    assert_eq!(room(true, false, 0), None);
    assert_eq!(room(false, false, 256), None);
    assert_eq!(room(false, true, 256), None);
}

/// Only a gateway whose router settings name a watch promises a count.
///
#[test]
fn a_share_of_auto_is_taken_by_every_gateway() {
    let sharing = |share: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "admissions":{{"batch":{{"share":{share},"rate_limits":
                    [{{"requests_per_minute":600}}]}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
        );
        serde_json::from_str(&text).expect("a policy spec")
    };
    let discovering = |selector: &[(&str, &str)]| {
        let pairs = selector
            .iter()
            .map(|&(label, value)| (label.to_owned(), value.to_owned()));
        let kubernetes = KubernetesDiscoveryConfig {
            router_selector: pairs.collect(),
            ..Default::default()
        };
        RouterConfig {
            discovery: Some(DiscoveryConfig::Kubernetes(kubernetes)),
            ..RouterConfig::default()
        }
    };
    let alone = RouterConfig::default();
    let watching = discovering(&[("role", "router")]);
    let unselected = discovering(&[]);
    let under_a_controller = RouterConfig {
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        ..RouterConfig::default()
    };
    let started = |config: &RouterConfig, spec: &PolicySpec| {
        let stages = config.stage_table(None);
        config.hosted_policy(spec, &stages).map(|_| ())
    };

    let auto = sharing(r#""auto""#);
    let half = sharing("0.5");
    for config in [&alone, &watching, &unselected, &under_a_controller] {
        assert_eq!(started(config, &auto), Ok(()));
        assert_eq!(started(config, &half), Ok(()));
    }

    let watch = watching.router_watch().expect("the watch's settings");
    assert_eq!(watch.router_selector["role"], "router");
    for config in [&alone, &unselected, &under_a_controller] {
        assert!(config.router_watch().is_none());
    }
}

/// The gateway states `counting_worker_load` when deciding in its own process,
/// so `sent.in_flight` validates locally and is rejected under a controller.
#[test]
fn sent_in_flight_validates_in_process_and_is_rejected_under_a_controller() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"random"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.in_flight"}]}]},
                "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},
                    "queues":[{"priority":-1,"size":4,"timeout_ms":1000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("a policy spec");

    let local = RouterConfig::default();
    let local_stages = local.stage_table(None);
    assert!(
        local.hosted_policy(&spec, &local_stages).is_ok(),
        "in-process gateway accepts sent.in_flight"
    );

    let remote = RouterConfig {
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        ..RouterConfig::default()
    };
    let remote_stages = remote.stage_table(None);
    assert!(
        matches!(
            remote.hosted_policy(&spec, &remote_stages),
            Err(SpecError::NotInBuild { ref path, .. })
                if path == "admissions.batch.load_limits.single[0].metrics[0].name"
        ),
        "controller-backed gateway rejects sent.in_flight"
    );

    // Even when a caller passes a custom registry that already enables
    // `counting_worker_load`, `stage_table` clears it under a controller.
    let pre_enabled = StageRegistry::builtin().counting_worker_load();
    let remote_from_own = remote.stage_table(Some(pre_enabled));
    assert!(
        matches!(
            remote.hosted_policy(&spec, &remote_from_own),
            Err(SpecError::NotInBuild { ref path, .. })
                if path == "admissions.batch.load_limits.single[0].metrics[0].name"
        ),
        "controller-backed gateway clears pre-enabled counting_worker_load"
    );
}
