//! The priority scheduler's switch beside a pair that this gateway's flags
//! make wait (`ConfigValidator::validate_scheduler_beside_a_waiting_pair`),
//! on the three roads that read a policy spec: a start, the check of a spec
//! (`--check-policy-spec`), and the check of an edit to a watched spec
//! file. A start that is handed a configuration nobody validated is held to
//! the validator's rule, in its words. The check and an edit run beside a
//! supplied spec alone, where the rule reads nothing.

use smg_grand_central::document::PolicySpec;
use smg_worker::identity::basic::ConnectionMode;

use super::*;
use crate::config::RoutingMode;

/// A pair gateway over gRPC with both switches on: Grand Central and the
/// priority scheduler. Its decode admission runs, so a pair can wait.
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

/// A start refuses the switch in the validator's words, though nobody
/// validated the configuration it was handed. Its first step alone answers
/// the same (`AppContextBuilder::spec_checked`).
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

/// The start's step takes the same pair where the rule reads nothing. Its
/// decode admission is disabled, or never waits: the pair cannot wait. Or
/// the gateway follows a controller, with the admission as it was: it
/// starts as it did.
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

/// A configuration that no builder made may hold a spec's path alone: its
/// document was never loaded, and the start runs the document of the
/// flags. The start's step refuses the switch there as it does with no
/// path, in the validator's words: no validator stood ahead of it to say
/// that the path's document is not loaded.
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

/// A gateway of many routers holds a pair in a prefill cap's queue in the
/// regular mode too: the start builds the queue for any cap, and the pair
/// routers take it. With the decode admission disabled, or with no wait,
/// the cap is the one wait beside the scheduler. The start's step refuses
/// the switch by the cap's flag: no validator stood ahead of it to refuse
/// the cap for its mode.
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

/// The check of a spec and the check of an edit both run beside a supplied
/// spec. The command line takes `--check-policy-spec` with `--policy-spec`
/// alone, and a file is watched only where one was supplied
/// (`AppContextBuilder::with_spec_watch`). There the rule reads nothing:
/// the flags that a start refuses with no spec pass the check's step
/// (`AppContextBuilder::spec_checked`) and an edit's
/// (`AppContextBuilder::policy_in_force`, over the edited document in the
/// supplied one's place).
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
