use std::{collections::HashMap, time::Instant};

use smg_auth::RequestId;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    tracking::Stated,
};
use tempfile::NamedTempFile;
use tokio::time::{sleep, Duration};

use super::*;
use crate::{
    app_context::AppContextBuilder,
    observability::logging::test_support::{every_line, EveryLine},
    policies::PolicyRegistry,
    routers::{common::place_request::callers::asking, grpc::backend_client::BasicWorkerBuilder},
    tenant::{RouteRequestMeta, TenantKey},
};

#[tokio::test]
async fn priority_mode_applies_capacity_changes_after_startup() {
    let registry = Arc::new(WorkerRegistry::new());
    let config = RouterConfig {
        max_concurrent_requests: 256,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    };
    let AdmissionMode::Priority(state) =
        AdmissionMode::try_build_priority(&config, Arc::clone(&registry), None).unwrap()
    else {
        panic!("priority scheduler should start");
    };

    let mut labels = HashMap::new();
    labels.insert("max_running_requests".to_string(), "1".to_string());
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://capacity-test:8000")
            .labels(labels)
            .status(openai_protocol::worker::WorkerStatus::Ready)
            .build(),
    );
    registry.register(worker).expect("worker should register");

    // The dispatcher must retain the tracker and apply its update. Once
    // capacity drops to one, a second System request cannot acquire a
    // slot while the first is still in flight.
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut attempt = 0;
    loop {
        let first = state.scheduler.acquire_inflight(
            Class::System,
            RequestId(format!("capacity-first-{attempt}")),
        );
        let second = state.scheduler.acquire_inflight(
            Class::System,
            RequestId(format!("capacity-second-{attempt}")),
        );
        let updated = first.is_some() && second.is_none();
        drop(second);
        drop(first);

        if updated {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "scheduler did not apply the worker capacity update"
        );
        attempt += 1;
        sleep(Duration::from_millis(10)).await;
    }
}

const MIXED_POLICIES: &str = r#"
tenant_policies:
  acme: { max_class: system }
  "*": { max_class: system }
  "auth:acme": { max_class: interactive }
  "header:acme": { max_class: system }
"#;

const EXPECTED_CAPS: &[(&str, Class)] = &[
    ("auth:acme", Class::Interactive),
    ("auth:other", Class::Bulk),
    ("*", Class::Bulk),
    ("acme", Class::Bulk),
    ("header:acme", Class::Bulk),
];

fn scheduler_config(yaml: &str) -> (RouterConfig, NamedTempFile) {
    let file = NamedTempFile::new().expect("temporary scheduler file");
    std::fs::write(file.path(), yaml).expect("write scheduler settings");
    let config = RouterConfig {
        grand_central: true,
        priority_scheduler_default_max_class: "bulk".to_owned(),
        priority_scheduler_config: Some(file.path().to_string_lossy().into_owned()),
        ..RouterConfig::default()
    };
    (config, file)
}

fn band_spec() -> PolicySpec {
    serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "pick": "random" } },
        "bindings": [
            { "match": { "priority": { "min": 1 } }, "profile": "default" },
            { "match": { "model": "*" }, "profile": "default" },
        ],
    }))
    .expect("a spec that matches by priority")
}

fn assert_invalid_keys(message: &str, file: &NamedTempFile) {
    let path = file.path().to_str().expect("UTF-8 path");
    for text in [
        "priority_scheduler_config",
        path,
        "tenant_policies",
        r#"["*", "acme", "header:acme"]"#,
        "auth:<id>",
        "trust_tenant_header",
    ] {
        assert!(message.contains(text), "missing {text} in {message}");
    }
    assert!(!message.contains("auth:acme"), "{message}");
}

fn assert_one_warning(logs: &EveryLine, file: &NamedTempFile) {
    logs.assert(|lines| {
        let mut warnings = lines.iter().filter(|line| line.contains("tenant_policies"));
        let line = warnings.next().ok_or("missing tenant policy warning")?;
        assert!(line.contains("WARN"), "{line}");
        assert_invalid_keys(line, file);
        assert_eq!(warnings.next(), None);
        Ok(())
    });
}

fn assert_caps(config: &RouterConfig, spec: &AppliedSpec, caps: &[(&str, Class)]) {
    let registry = PolicyRegistry::of_config(config);
    let callers = registry.callers();
    callers.read_spec(spec);
    let headers = asking("system");
    for &(key, class) in caps {
        let meta = RouteRequestMeta::new(TenantKey::new(key));
        let stated = callers.states(Stated::nothing(), Some(&headers), Some(&meta));
        let expected = Stated::nothing().of_caller(0, class.band());
        assert_eq!(stated, expected, "{key}");
    }
}

#[test]
fn startup_rejects_unreachable_tenant_policies() {
    let (mut config, file) = scheduler_config(MIXED_POLICIES);
    config.priority_scheduler_enabled = true;
    let refused = config.validate().expect_err("invalid scheduler settings");
    assert_invalid_keys(&refused.to_string(), &file);

    config.priority_scheduler_enabled = false;
    config.policy_spec = Some(band_spec());
    let refusal = AppContextBuilder::spec_checked(&config, None)
        .map(drop)
        .expect_err("the spec needs the scheduler's classes");
    assert!(refusal.contains("bindings[0].match.priority"), "{refusal}");
    assert_invalid_keys(&refusal, &file);

    std::fs::write(
        file.path(),
        "tenant_policies:\n  \"header:acme\": { max_class: interactive }\n",
    )
    .expect("write valid settings");
    let logs = every_line();
    config.tenant_resolution.trust_tenant_header = true;
    let (checked, _) = AppContextBuilder::spec_checked(&config, None).expect("trusted header");
    let (_, spec) = checked.expect("the spec can read the classes");
    assert_caps(&config, &spec, &[("header:acme", Class::Interactive)]);
    assert!(!logs.contain("tenant_policies"));
}

#[test]
fn grand_central_keeps_valid_tenant_policies_for_later_specs() {
    let (config, file) = scheduler_config(MIXED_POLICIES);
    let logs = every_line();
    config.validate().expect("the scheduler is off");
    let (checked, _) =
        AppContextBuilder::spec_checked(&config, None).expect("no priority match at startup");
    assert!(checked.is_some());
    let spec = config
        .hosted_policy(&band_spec(), &config.stage_table(None))
        .expect("a valid spec");
    assert_caps(&config, &spec, EXPECTED_CAPS);
    assert_one_warning(&logs, &file);
    assert!(!logs.contain("the gateway states band 0 before the spec applies tenant caps"));
}

#[tokio::test]
async fn admission_keeps_valid_tenant_policies_after_a_file_change() {
    let (mut config, file) = scheduler_config("tenant_policies: {}");
    config.priority_scheduler_enabled = true;
    config.validate().expect("valid settings at startup");
    std::fs::write(file.path(), MIXED_POLICIES).expect("replace scheduler settings");

    let logs = every_line();
    let mode = AdmissionMode::from_config(&config, Arc::new(WorkerRegistry::new()), None);
    let AdmissionMode::Priority(state) = mode else {
        panic!("an unreachable tenant key disabled priority admission");
    };
    for &(key, class) in EXPECTED_CAPS {
        let policy = state.resolver.policy(&TenantKey::new(key));
        assert_eq!(policy.max_class, class, "{key}");
    }
    assert_one_warning(&logs, &file);
}

#[test]
fn class_errors_take_precedence_over_skipped_tenant_policies() {
    for timeout in [0, 1] {
        let yaml = format!(
            "{MIXED_POLICIES}classes:\n  bulk:\n    reserved_floor: 0\n    queue_size: 8\n    \
             queue_timeout_secs: {timeout}\n    starvation_threshold_secs: 1\n    can_preempt: false\n"
        );
        let (config, _file) = scheduler_config(&yaml);
        let logs = every_line();
        let _registry = PolicyRegistry::of_config(&config);
        assert_eq!(logs.contain("queue_timeout_secs must be > 0"), timeout == 0);
        assert_eq!(
            logs.contain("the gateway states band 0 before the spec applies tenant caps"),
            timeout == 0
        );
        assert_eq!(logs.contain("tenant_policies"), timeout > 0);
    }
}
