//! The check of a configuration that a host built itself.

use super::check_policy_spec;
use crate::{
    config::RouterConfig,
    server::{Extensions, ServerConfig},
};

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
