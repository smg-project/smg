//! The check of a configuration that a host built itself.

use smg_grand_central::document::PolicySpec;

use crate::{
    check_policy_spec,
    config::RouterConfig,
    server::{Extensions, ServerConfig},
};

#[test]
fn a_check_requires_a_supplied_policy_document() {
    for grand_central in [false, true] {
        let config = ServerConfig::minimal(RouterConfig {
            grand_central,
            ..RouterConfig::default()
        });
        let refusal = check_policy_spec(&config, Extensions::default())
            .expect_err("the host supplied no document");
        assert!(refusal.contains("policy_spec"), "{refusal}");
    }
}

#[test]
fn a_host_can_check_a_document_without_a_path() {
    let check = |document| {
        let config = ServerConfig::minimal(RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        });
        check_policy_spec(&config, Extensions::default())
    };
    let mut document = PolicySpec::preset("round_robin").expect("a stock policy");
    check(document.clone()).expect("the supplied document passes");

    document.bindings[0].profile = Some("unwritten".into());
    let refusal = check(document).expect_err("the binding names an unknown profile");
    assert!(refusal.contains("unwritten"), "{refusal}");
}

/// A path whose document was never loaded is refused, as a start refuses
/// it, and not passed under that path's name.
#[test]
fn a_path_whose_document_was_never_loaded_is_refused() {
    let config = ServerConfig::minimal(RouterConfig {
        grand_central: true,
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..RouterConfig::default()
    });
    let refusal = check_policy_spec(&config, Extensions::default())
        .expect_err("a check refuses what a start refuses");
    assert!(
        refusal.contains("the policy document of this path is not loaded"),
        "{refusal}"
    );
}
