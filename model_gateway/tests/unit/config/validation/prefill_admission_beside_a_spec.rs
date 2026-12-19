//! The gateway's own prefill admission beside a supplied policy spec
//! (`--prefill-max-inflight-requests-per-worker`, `--prefill-queue-size` and
//! `--prefill-queue-timeout-secs` with `--policy-spec`): refused by the validator and by a start
//! that was handed an unvalidated configuration, and taken everywhere else.

use smg_grand_central::document::PolicySpec;

use super::*;
use crate::app_context::{AppContext, AppContextBuilder};

/// A pair gateway under Grand Central that runs the pair presets as its supplied spec.
fn beside_a_spec() -> RouterConfig {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        policy_spec: Some(presets.expect("the pair presets")),
        ..RouterConfig::default()
    }
}

/// The three settings, each stated alone, with the field and the flag its refusal names.
fn each_setting_alone() -> [(RouterConfig, &'static str, &'static str, &'static str); 3] {
    let cap = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        ..beside_a_spec()
    };
    let size = RouterConfig {
        prefill_queue_size: Some(50),
        ..beside_a_spec()
    };
    let timeout = RouterConfig {
        prefill_queue_timeout_secs: Some(10),
        ..beside_a_spec()
    };
    [
        (
            cap,
            "prefill_max_inflight_requests_per_worker",
            "2",
            "--prefill-max-inflight-requests-per-worker",
        ),
        (size, "prefill_queue_size", "50", "--prefill-queue-size"),
        (
            timeout,
            "prefill_queue_timeout_secs",
            "10",
            "--prefill-queue-timeout-secs",
        ),
    ]
}

/// The whole validator's refusal of `config`, held to the setting's own field and value. Every
/// refusal names the flag, says where a request waits, and says what the spec writes.
fn refusal(config: &RouterConfig, field: &str, value: &str, flag: &str) -> String {
    let refused = config.validate().expect_err("the validator refuses it");
    let ConfigError::InvalidValue {
        field: named,
        value: stated,
        reason,
    } = &refused
    else {
        panic!("the setting is refused under its own field: {refused}");
    };
    assert_eq!((named.as_str(), stated.as_str()), (field, value));
    let first = format!("{flag} is refused beside a policy spec (--policy-spec).");
    assert!(reason.starts_with(&first), "{reason}");
    for words in [
        "A request waits in one place only, the queue of an admission's scheduler",
        "Remove --prefill-max-inflight-requests-per-worker, --prefill-queue-size and --prefill-queue-timeout-secs;",
        "write the cap as a load limit of the `prefill` role on `sent.requests`",
        "and the wait as a queue of that admission's `scheduler`",
        "That load limit is not a strict cap on requests in flight",
        "keep the three flags and state no --policy-spec",
    ] {
        assert!(reason.contains(words), "{words}: {reason}");
    }
    refused.to_string()
}

#[test]
fn each_prefill_admission_setting_beside_a_spec_is_refused_by_its_flag() {
    for (config, field, value, flag) in each_setting_alone() {
        refusal(&config, field, value, flag);
    }
}

/// The cap builds the gateway's queue, so it is named ahead of the queue's two settings.
#[test]
fn the_cap_is_named_ahead_of_its_queue_settings() {
    let all_three = RouterConfig {
        prefill_max_inflight_requests_per_worker: 4,
        prefill_queue_size: Some(50),
        prefill_queue_timeout_secs: Some(10),
        ..beside_a_spec()
    };
    refusal(
        &all_three,
        "prefill_max_inflight_requests_per_worker",
        "4",
        "--prefill-max-inflight-requests-per-worker",
    );
}

/// A start that was handed the configuration unvalidated ends on the validator's words.
#[tokio::test]
async fn a_start_refuses_each_setting_in_the_validators_words() {
    for (config, field, value, flag) in each_setting_alone() {
        let first_step = AppContextBuilder::spec_checked(&config, None)
            .map(drop)
            .expect_err("the start's first step is refused");
        let words = refusal(&config, field, value, flag);
        assert_eq!(first_step, format!("Grand Central: {words}"));
        let refused = AppContext::from_config(config, 30, None, None)
            .await
            .expect_err("the start is refused");
        assert_eq!(refused, first_step);
    }
}

/// A spec with none of the three settings is taken, by the validator and by a start's first
/// step. A cap that is off builds no queue, so it stands beside a spec.
#[test]
fn a_spec_with_no_prefill_admission_setting_is_taken() {
    for cap in [-1, 0] {
        let config = RouterConfig {
            prefill_max_inflight_requests_per_worker: cap,
            ..beside_a_spec()
        };
        config.validate().expect("the validator takes it");
        let (checked, _, _) =
            AppContextBuilder::spec_checked(&config, None).expect("the start takes it");
        assert!(checked.is_some(), "the supplied spec is in force");
    }
}

/// The three settings, all stated, with no supplied spec: the spec that the flags mean holds no
/// request, so the gateway's prefill admission is a pair's one wait there.
fn stated_with_no_spec() -> RouterConfig {
    RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        prefill_queue_size: Some(50),
        prefill_queue_timeout_secs: Some(10),
        policy_spec: None,
        ..beside_a_spec()
    }
}

#[test]
fn without_a_supplied_spec_the_three_settings_stand() {
    let off = RouterConfig {
        grand_central: false,
        ..stated_with_no_spec()
    };
    for config in [stated_with_no_spec(), off] {
        config.validate().expect("the validator takes it");
    }
}

/// Under a controller's address with no supplied spec, the rule reads nothing.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn under_a_controllers_address_the_three_settings_stand() {
    let under_a_controller = RouterConfig {
        grand_central_address: Some("controller:30100".to_owned()),
        ..stated_with_no_spec()
    };
    under_a_controller
        .validate()
        .expect("the validator takes it");
}

/// The address exempts nothing beside a supplied spec, unlike in the priority scheduler's rule.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn under_a_controllers_address_a_supplied_spec_still_refuses_them() {
    let with_a_spec = RouterConfig {
        grand_central_address: Some("controller:30100".to_owned()),
        prefill_max_inflight_requests_per_worker: 2,
        ..beside_a_spec()
    };
    refusal(
        &with_a_spec,
        "prefill_max_inflight_requests_per_worker",
        "2",
        "--prefill-max-inflight-requests-per-worker",
    );
}

/// A path with no loaded document leaves the flags' spec in force, and keeps its own refusal.
#[test]
fn a_path_whose_document_was_never_loaded_keeps_its_own_refusal() {
    let path_alone = RouterConfig {
        prefill_max_inflight_requests_per_worker: 2,
        policy_spec: None,
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..beside_a_spec()
    };
    let refused = path_alone.validate().expect_err("the path was never read");
    assert_eq!(
        refused.to_string(),
        "Invalid value for field 'policy_spec': routing.yaml - the policy document of this path is not loaded: the builder reads it, or set policy_spec"
    );
}

/// The decode admission is on by default and bounds a decode worker by its running window. No
/// spec states that bound for the `decode` role yet, so its two settings stand beside a spec.
#[test]
fn the_decode_admissions_settings_stand_beside_a_spec() {
    let waits_less = RouterConfig {
        pd_admission_wait_secs: 5,
        ..beside_a_spec()
    };
    let disabled = RouterConfig {
        disable_pd_admission: true,
        ..beside_a_spec()
    };
    for config in [waits_less, disabled] {
        config.validate().expect("the validator takes it");
    }
}

/// What the refusal tells an operator to write is a spec that this gateway takes: a cap as a
/// load limit of the `prefill` role, and the wait as a queue of that admission's scheduler.
#[test]
fn the_spec_that_the_refusal_names_passes_this_gateways_check() {
    let mut config = beside_a_spec();
    let admission = serde_json::json!({
        "load_limits": { "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 5 },
            "queues": [{ "size": 50, "timeout_ms": 10_000 }],
        },
    });
    let admission = serde_json::from_value(admission).expect("an admission");
    let document = config.policy_spec.as_mut().expect("the supplied spec");
    document.admissions.insert("pairs".to_owned(), admission);
    document.bindings[0].admission = Some("pairs".to_owned());
    config.validate().expect("the validator takes it");
    let (checked, _, _) =
        AppContextBuilder::spec_checked(&config, None).expect("the start takes the spec");
    let (in_force, _) = checked.expect("the supplied spec is in force");
    assert!(in_force.admissions["pairs"].holds(), "the spec holds pairs");
}
