//! A profile under the prefix `audit/`, which an audit keeps. A spec file that writes one does not
//! start this gateway: the start refuses it by the profile's name.

use smg_grand_central::document::operator::{dry_run_against, Format};
use tempfile::tempdir;

use super::*;

fn shadowed_by(shadow: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n  {shadow}:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: {{ model: \"*\" }}\n    profile: default\n    compare: {shadow}\n"
    )
}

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
        .policy_document_in_force_over(&stages, None)
        .expect("the file's document is the one in force");
    config.hosted_policy(&document, &stages).map(|_| ())
}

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

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn as_operator<T>(message: T) -> tonic::Request<T> {
    let mut call = tonic::Request::new(message);
    let operator = tonic::metadata::AsciiMetadataValue::from_static("operator");
    call.metadata_mut().insert("x-smg-principal", operator);
    call
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_controller_refuses_audit_apply_and_keeps_the_file_spec() {
    use smg_grand_central::service::{
        controller::{Controller, Scope, State},
        proto::{
            grand_central_client::GrandCentralClient, ApplyMode, ApplyRequest, GetPolicySpecRequest,
        },
    };
    use tokio::sync::oneshot;

    use crate::app_context::worker_follower_tests::{
        controller_config, controller_shutdown, PUSHED,
    };

    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the file's spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let control = controller
        .addresses()
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let probe = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let mut client = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the control listener accepts");
        let mut audit = ApplyRequest::default();
        audit.document = PUSHED[0].into();
        audit.format = "yaml".to_owned();
        audit.mode = ApplyMode::Audit.into();
        let refused = client
            .apply_policy_spec(as_operator(audit))
            .await
            .expect_err("audit mode refused");
        assert_eq!(refused.code(), tonic::Code::Unimplemented, "{refused:?}");
        let standing = client
            .get_policy_spec(as_operator(GetPolicySpecRequest::default()))
            .await
            .expect("the spec read call")
            .into_inner();
        assert_eq!(standing.generation, 1);
        assert_eq!(standing.document, PUSHED[1].as_bytes());
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, probe);
    served.expect("the controller stops clean");
}
