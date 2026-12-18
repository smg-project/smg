//! The priority scheduler's caps are read once, by a start's check of its
//! spec (`AppContextBuilder::spec_checked`). The maker of later specs and
//! the watch of the spec's file take them from there and read no file.

use std::{collections::BTreeMap, path::Path};

use super::*;
use crate::config::PolicyConfig;

/// A gateway under Grand Central whose scheduler file caps `auth:acme` at
/// `bulk`, by a rotation so that its settings differ from the defaults'.
fn capping(file: &Path) -> RouterConfig {
    let text = "tenant_policies:\n  \"auth:acme\":\n    max_class: bulk\n";
    std::fs::write(file, text).expect("the file's text");
    RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        priority_scheduler_config: Some(file.display().to_string()),
        ..RouterConfig::default()
    }
}

/// A spec a worker's label rebuilds holds the caps the start read, though
/// the scheduler's file is gone since.
#[test]
fn a_spec_rebuilt_after_the_start_holds_the_caps_the_start_read() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("priority-scheduler.yaml");
    let config = capping(&file);
    let (policy, _, caps) = AppContextBuilder::spec_checked(&config, None).expect("the start");
    let (started, _) = policy.expect("a spec in force");
    assert_eq!(started.tenants["auth:acme"].max_priority, Some(-100));
    std::fs::remove_file(&file).expect("the file goes");
    let respec = AppContextBuilder::respec(&config, None, caps);
    let labels = BTreeMap::from([("llama".to_owned(), "round_robin".to_owned())]);
    let (rebuilt, _) = respec(&labels, 7).expect("the labelled spec");
    assert_eq!(rebuilt.tenants["auth:acme"].max_priority, Some(-100));
}

/// An edit of a watched spec file is checked with the caps the start read:
/// the spec this configuration printed is taken again once the scheduler's
/// file is gone.
#[test]
fn an_edit_is_checked_with_the_caps_the_start_read() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("priority-scheduler.yaml");
    let config = capping(&file);
    let (_, _, caps) = AppContextBuilder::spec_checked(&config, None).expect("the start");
    let printed = config.policy_document().expect("the printed spec");
    std::fs::remove_file(&file).expect("the file goes");
    let edited = RouterConfig {
        policy_spec: Some(printed),
        ..config
    };
    let checked = AppContextBuilder::policy_in_force(&edited, None, caps.as_ref());
    let (document, _) = checked.expect("the printed spec").expect("a spec in force");
    assert_eq!(document.tenants["auth:acme"].max_priority, Some(-100));
}

/// A spec this configuration printed is taken back at the start, though the
/// scheduler's file holds a tenant key that no request can reach.
#[test]
fn a_printed_spec_is_taken_back_beside_a_key_no_request_reaches() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("priority-scheduler.yaml");
    let text = "tenant_policies:\n  \"header:team\":\n    max_class: bulk\n";
    std::fs::write(&file, text).expect("the file's text");
    let config = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        priority_scheduler_config: Some(file.display().to_string()),
        priority_scheduler_default_max_class: "interactive".to_owned(),
        ..RouterConfig::default()
    };
    let printed = config.policy_document().expect("the printed spec");
    assert_eq!(printed.tenants["*"].max_priority, Some(100));
    let supplied = RouterConfig {
        policy_spec: Some(printed),
        ..config
    };
    let (policy, _, _) = AppContextBuilder::spec_checked(&supplied, None).expect("the start");
    let (document, _) = policy.expect("a spec in force");
    assert_eq!(document.tenants["*"].max_priority, Some(100));
}
