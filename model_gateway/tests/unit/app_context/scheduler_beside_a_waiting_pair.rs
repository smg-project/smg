//! The priority scheduler's switch beside a pair that this gateway's flags
//! make wait (`ConfigValidator::validate_scheduler_beside_a_waiting_pair`),
//! on the three roads that read a policy spec: a start, the check of a spec
//! (`--check-policy-spec`), and the check of an edit to a watched spec
//! file. A start that is handed a configuration nobody validated is held to
//! the validator's rule, in its words, and so is the check. An edit is
//! checked beside a supplied spec, where the rule reads nothing.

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
/// validated the configuration it was handed. The same pair passes the
/// start's step once its decode admission is disabled: it cannot wait.
#[tokio::test]
async fn a_start_refuses_the_switch_in_the_validators_words() {
    let config = a_pair_that_waits_beside_both_switches();
    let words = config.validate().expect_err("the validator's refusal");
    let refused = AppContext::from_config(config.clone(), 30, None, None)
        .await
        .expect_err("the start is refused");
    assert_eq!(refused, format!("Grand Central: {words}"));
    assert!(
        refused.contains("--priority-scheduler-enabled is refused together with --grand-central on"),
        "{refused}"
    );

    let cannot_wait = RouterConfig {
        disable_pd_admission: true,
        ..config
    };
    let step = AppContextBuilder::policy_in_force(&cannot_wait, None);
    assert!(
        matches!(step, Ok(Some(_))),
        "a pair that cannot wait takes both switches"
    );
}

/// The check of a policy spec runs the start's first step alone
/// (`AppContextBuilder::spec_checked`), so it refuses the switch where a
/// start does, in the same words.
#[test]
fn the_check_of_a_spec_refuses_the_switch_as_a_start_does() {
    let config = a_pair_that_waits_beside_both_switches();
    let words = config.validate().expect_err("the validator's refusal");
    let refused = AppContextBuilder::spec_checked(&config, None)
        .map(drop)
        .expect_err("the check is refused");
    assert_eq!(refused, format!("Grand Central: {words}"));
}

/// An edit of a watched spec file is checked by the start's step, over the
/// edited document in the supplied one's place
/// (`AppContextBuilder::with_spec_watch`). A file is watched beside a
/// supplied spec alone, and there the rule reads nothing: the flags that a
/// start refuses with no spec pass an edit's check.
#[test]
fn the_check_of_an_edit_reads_nothing_of_the_rule() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let edited = RouterConfig {
        policy_spec: Some(presets.expect("the pair presets")),
        ..a_pair_that_waits_beside_both_switches()
    };
    ConfigValidator::validate_scheduler_beside_a_waiting_pair(&edited).expect("nothing to refuse");
    let step = AppContextBuilder::policy_in_force(&edited, None);
    assert!(
        matches!(step, Ok(Some(_))),
        "the edit's check takes the document"
    );
}
