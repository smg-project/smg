use super::*;
use crate::config::types::{DiscoveryConfig, KubernetesDiscoveryConfig};

fn holding(admissions: &[(&str, Option<u16>)]) -> PolicySpec {
    let section = |&(name, cap): &(&str, Option<u16>)| match cap {
        Some(cap) => format!(
            r#""{name}":{{
                "load_limits":{{"single":[{{"limit":4,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":1,"max":2}},
                    "queues":[{{"priority":-1,"size":{cap},"timeout_ms":1000}}]}}}}"#
        ),
        None => format!(
            r#""{name}":{{
                "load_limits":{{"single":[{{"limit":4,"metrics":[{{"name":"sent.requests"}}]}}]}}}}"#
        ),
    };
    let binding = |&(name, ..): &(&str, Option<u16>)| {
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

fn refused(name: &str, field: &str, value: &str, reason: &'static str) -> Result<(), SpecError> {
    Err(SpecError::BadField {
        path: format!("admissions.{name}.{field}"),
        value: value.to_owned(),
        reason,
    })
}

fn hosted(scheduler: bool, in_flight: i32, spec: &PolicySpec) -> Result<(), SpecError> {
    let config = RouterConfig {
        priority_scheduler_enabled: scheduler,
        max_concurrent_requests: in_flight,
        ..RouterConfig::default()
    };
    let stages = config.stage_table(None);
    config.hosted_policy(spec, &stages).map(|_| ())
}

#[test]
fn an_admission_under_enforce_is_refused_beside_the_priority_scheduler() {
    let spec = holding(&[("batch", Some(8))]);
    let refusal = refused("batch", "scheduler", "written", BESIDE_SCHEDULER);
    let beside = Some(BESIDE_SCHEDULER);
    assert_eq!(RouterConfig::holds_fit(&spec, beside, None), refusal);
    let answer = hosted(true, 0, &spec);
    assert_eq!(answer, refusal);
    let said = answer.expect_err("a refusal").to_string();
    let begins = "admissions.batch.scheduler = written is not a scheduler this gateway takes while";
    assert!(said.starts_with(begins), "{said}");
    let unscheduled = holding(&[("batch", None)]);
    assert_eq!(RouterConfig::holds_fit(&unscheduled, beside, None), Ok(()));
    assert_eq!(RouterConfig::holds_fit(&spec, None, None), Ok(()));
}

#[test]
fn the_caps_under_enforce_stay_under_the_bound_on_requests_in_flight() {
    let fits = holding(&[("a", Some(8)), ("b", Some(7))]);
    assert_eq!(RouterConfig::holds_fit(&fits, None, Some(16)), Ok(()));
    let reaches = holding(&[("a", Some(8)), ("b", Some(8))]);
    let unset = "unset (its queues' sizes sum to 8)";
    let refusal = refused("b", "scheduler.size", unset, HOLDS_REACH_IN_FLIGHT);
    assert_eq!(RouterConfig::holds_fit(&reaches, None, Some(16)), refusal);
    assert_eq!(hosted(false, 16, &reaches), refusal);
    let said = hosted(false, 16, &reaches)
        .expect_err("a refusal")
        .to_string();
    let begins = "admissions.b.scheduler.size = unset (its queues' sizes sum to 8) is not a cap";
    assert!(said.starts_with(begins), "{said}");
    let mut alone = holding(&[("a", Some(16))]);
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
    let unscheduled = holding(&[("a", Some(8)), ("b", None), ("c", Some(7))]);
    assert_eq!(
        RouterConfig::holds_fit(&unscheduled, None, Some(16)),
        Ok(())
    );
    let wide = holding(&[("a", Some(u16::MAX)), ("b", Some(u16::MAX))]);
    assert_eq!(RouterConfig::holds_fit(&wide, None, None), Ok(()));
}

#[test]
fn default_unset_concurrency_allows_deep_scheduler_while_explicit_enforces_bound() {
    let default_bound = effective_max_concurrent_requests(-1).expect("default host bound");
    let needed = (default_bound / usize::from(u16::MAX)) + 1;
    let names: Vec<String> = (0..needed).map(|i| format!("q{i}")).collect();
    let entries: Vec<(&str, Option<u16>)> = names
        .iter()
        .map(|name| (name.as_str(), Some(u16::MAX)))
        .collect();
    let deep = holding(&entries);

    assert_eq!(
        hosted(false, -1, &deep),
        Ok(()),
        "default -1 must not refuse a deep scheduler queue on small hosts"
    );
    assert_eq!(
        hosted(true, -1, &deep),
        refused("q0", "scheduler", "written", BESIDE_SCHEDULER)
    );
    let explicit = holding(&[("batch", Some(16))]);
    assert_eq!(
        hosted(false, 16, &explicit),
        refused(
            "batch",
            "scheduler.size",
            "unset (its queues' sizes sum to 16)",
            HOLDS_REACH_IN_FLIGHT,
        )
    );
}

#[test]
fn an_admission_under_enforce_is_taken_under_a_controllers_address() {
    let spec = |scheduled: bool| -> PolicySpec {
        let sched = if scheduled {
            r#","scheduler":{"retry_after_s":{"min":3,"max":3},
                "queues":[{"priority":0,"size":1,"timeout_ms":1000}]}"#
        } else {
            ""
        };
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "admissions":{{"batch":{{
                    "load_limits":{{"single":[{{"limit":1,"metrics":[{{"name":"sent.requests"}}]}}]}}{sched}}}}},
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
    let enforce = spec(true);
    assert_eq!(under(false, 0, None, &enforce), Ok(()));
    let refusal = refused("batch", "scheduler", "written", BESIDE_SCHEDULER);
    let says = StageRegistry::builtin().holding_requests();
    assert_eq!(under(true, 0, Some(says), &enforce), refusal);
    assert_eq!(under(true, 0, None, &enforce), refusal);
    assert_eq!(hosted(true, 0, &enforce), refusal);
    assert_eq!(under(false, 1, None, &enforce), Ok(()));
    let unset = "unset (its queues' sizes sum to 1)";
    let reaches = refused("batch", "scheduler.size", unset, HOLDS_REACH_IN_FLIGHT);
    assert_eq!(hosted(false, 1, &enforce), reaches);
    assert_eq!(under(true, 0, None, &spec(false)), Ok(()));
}

#[test]
fn a_gateway_keeps_room_for_fewer_waits_than_its_bound() {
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
    assert!(room(true, false, -1).is_some());
    assert_eq!(room(false, false, 256), Some(255));
    assert_eq!(room(false, false, 1), Some(0));
    assert_eq!(room(false, true, 256), Some(0));
    assert_eq!(room(false, false, 0), None);
    assert_eq!(room(false, false, -1), None);
    assert_eq!(room(false, true, -1), Some(0));
}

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

#[test]
fn candidate_in_flight_validates_in_process_and_is_rejected_under_a_controller() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"random"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":4,"metrics":[{"name":"candidate.in_flight"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":2},
                    "queues":[{"priority":-1,"size":4,"timeout_ms":1000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("a policy spec");

    let local = RouterConfig::default();
    let local_stages = local.stage_table(None);
    assert!(
        local.hosted_policy(&spec, &local_stages).is_ok(),
        "in-process gateway accepts candidate.in_flight"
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
        "controller-backed gateway rejects candidate.in_flight"
    );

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
