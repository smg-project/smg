//! The case of a spec file that writes a profile under the prefix an audit
//! keeps, as this gateway's start refuses it: by the profile's name, in the
//! words a controller's door refuses the same file by.

use smg_grand_central::document::operator::{dry_run_against, Format};
use tempfile::tempdir;

use super::*;

/// A spec file as an audit's composed document reads, written by hand: one
/// binding of the profile `default`, and the profile `shadow` beside it as
/// that binding's shadow.
fn shadowed_by(shadow: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n  {shadow}:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: {{ model: \"*\" }}\n    profile: default\n    shadow: {shadow}\n"
    )
}

/// What this gateway's start answers the spec file `text`. The builder
/// reads the file as it reads the one `--policy-spec` names, and the check
/// is the start's own, of the document in force over the gateway's table.
fn started(text: &str) -> Result<(), SpecError> {
    let dir = tempdir().expect("a temporary directory");
    let path = dir.path().join("routing.yaml");
    std::fs::write(&path, text).expect("the file is written");
    let config = RouterConfig::builder()
        .grand_central(true)
        .maybe_policy_spec_path(path.to_str())
        .build_with_validation(false)
        .expect("the reader takes the file");
    let stages = config.stage_table(None);
    let document = config
        .policy_document_in_force_over(&stages)
        .expect("the file's document is the one in force");
    config.hosted_policy(&document, &stages).map(|_| ())
}

/// The words a controller's door refuses the spec file `text` in: the
/// crate's own pass of a document an operator hands over, run dry against
/// a stock spec that stands.
fn refused_at_the_door(text: &str) -> String {
    let config = RouterConfig::default();
    let stages = config.stage_table(None);
    let stock = PolicySpec::preset("round_robin").expect("a stock preset");
    let standing = config
        .hosted_policy(&stock, &stages)
        .expect("the stock spec stands");
    let dry = dry_run_against(&standing, &stages, &[], "", text.as_bytes(), Format::Yaml);
    let refused = dry.expect("no guard").would_run;
    refused.expect_err("the door refuses the file").to_string()
}

/// A spec file that writes a profile under `audit/` does not start a
/// gateway: the start names the profile and says why, as a controller's
/// door does of the same file. So one file reads alike in a gateway's own
/// process and under a controller. Beside a fault of the document's own
/// check, both name the profile first. The same file under another name
/// starts.
#[test]
fn a_start_refuses_a_spec_file_that_writes_a_profile_under_the_audits_prefix() {
    assert_eq!(started(&shadowed_by("late")), Ok(()));

    let kept = shadowed_by("audit/late");
    let refused = started(&kept).expect_err("a kept name");
    let named = SpecError::Reserved {
        path: "profiles.audit/late".to_owned(),
        reason: "a profile name under `audit/` is kept for the profiles an audit adds: write another name",
    };
    assert_eq!(refused, named);
    assert_eq!(refused.to_string(), refused_at_the_door(&kept));

    let faulted = kept.replace("profile: default", "profile: nowhere");
    let refused = started(&faulted).expect_err("a kept name beside a fault");
    assert_eq!(refused, named);
    assert_eq!(refused.to_string(), refused_at_the_door(&faulted));
}
