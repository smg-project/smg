//! Even without prior validation, startup must match the refusal from
//! `ConfigValidator::validate_scheduler_beside_a_waiting_pair` when Grand Central is on and the
//! gateway's own flags (decode admission or a prefill cap) make a pair wait beside the priority
//! scheduler. A loaded spec or controller address exempts the gateway from this rule.

use smg_grand_central::document::PolicySpec;
use smg_worker::identity::basic::ConnectionMode;

use super::*;
use crate::config::RoutingMode;

/// Decode admission can make this gRPC pair wait by default.
fn a_pair_that_waits_beside_both_switches() -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        connection_mode: ConnectionMode::Grpc,
        grand_central: true,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    }
}

#[tokio::test]
async fn a_start_refuses_the_switch_in_the_validators_words() {
    let config = a_pair_that_waits_beside_both_switches();
    let words = config.validate().expect_err("the validator's refusal");
    let refused = AppContext::from_config(config.clone(), 30, None, None)
        .await
        .expect_err("the start is refused");
    assert_eq!(refused, format!("Grand Central: {words}"));
    assert!(
        refused
            .contains("--priority-scheduler-enabled is refused together with --grand-central on"),
        "{refused}"
    );
    let first_step = AppContextBuilder::spec_checked(&config, None)
        .map(drop)
        .expect_err("the first step is refused");
    assert_eq!(first_step, refused);
}

#[test]
fn the_starts_step_takes_a_pair_that_the_rule_passes() {
    let cannot_wait = RouterConfig {
        disable_pd_admission: true,
        ..a_pair_that_waits_beside_both_switches()
    };
    let never_waits = RouterConfig {
        pd_admission_wait_secs: 0,
        ..a_pair_that_waits_beside_both_switches()
    };
    let under_a_controller = RouterConfig {
        grand_central_address: Some("controller:30100".to_owned()),
        ..a_pair_that_waits_beside_both_switches()
    };
    for config in [cannot_wait, never_waits, under_a_controller] {
        let step = AppContextBuilder::policy_in_force(&config, None, None);
        assert!(matches!(step, Ok(Some(_))), "the step takes both switches");
    }
}

/// Without the builder, a path may have no loaded spec. The flags still determine the policy.
#[test]
fn the_starts_step_refuses_the_switch_beside_a_path_that_was_never_loaded() {
    let path_alone = RouterConfig {
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..a_pair_that_waits_beside_both_switches()
    };
    let words = ConfigValidator::validate_scheduler_beside_a_waiting_pair(&path_alone)
        .expect_err("the validator's refusal");
    let refused = AppContextBuilder::spec_checked(&path_alone, None)
        .map(drop)
        .expect_err("the first step is refused");
    assert_eq!(refused, format!("Grand Central: {words}"));
}

/// Validation would reject a cap in regular mode, but startup still builds its queue.
/// With `enable_igw`, pair routers can wait there even when decode admission cannot wait.
#[test]
fn the_starts_step_refuses_a_cap_of_many_routers_in_the_regular_mode() {
    let capped = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: Vec::new(),
        },
        connection_mode: ConnectionMode::Http,
        enable_igw: true,
        prefill_max_inflight_requests_per_worker: 2,
        ..a_pair_that_waits_beside_both_switches()
    };
    let disabled = RouterConfig {
        disable_pd_admission: true,
        ..capped.clone()
    };
    let never_waits = RouterConfig {
        pd_admission_wait_secs: 0,
        ..capped
    };
    for config in [disabled, never_waits] {
        let refused = AppContextBuilder::spec_checked(&config, None)
            .map(drop)
            .expect_err("the first step is refused");
        assert!(
            refused.contains("here --prefill-max-inflight-requests-per-worker sets a prefill cap."),
            "{refused}"
        );
    }
}

/// `--check-policy-spec` requires `--policy-spec`. `with_spec_watch` watches only a supplied
/// spec file and checks each edit with the edited spec in place of the original.
#[test]
fn the_check_of_a_spec_and_of_an_edit_read_nothing_of_the_rule() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let supplied = RouterConfig {
        policy_spec: Some(presets.expect("the pair presets")),
        ..a_pair_that_waits_beside_both_switches()
    };
    ConfigValidator::validate_scheduler_beside_a_waiting_pair(&supplied)
        .expect("nothing to refuse");
    let (checked, _, _) =
        AppContextBuilder::spec_checked(&supplied, None).expect("the check takes the spec");
    assert!(
        checked.is_some(),
        "the check answers with the spec in force"
    );
    let edit = AppContextBuilder::policy_in_force(&supplied, None, None);
    assert!(matches!(edit, Ok(Some(_))), "an edit's check takes it too");
}
