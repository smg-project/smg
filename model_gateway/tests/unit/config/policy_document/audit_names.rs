//! The cases of a profile under the prefix an audit keeps. A spec file that
//! writes one does not start this gateway: the start refuses it by the
//! profile's name, in the words a controller's door refuses the same file
//! by. A spec that a controller pushes may write one, and a gateway under
//! that controller takes it.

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
        .policy_document_in_force_over(&stages, None)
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

/// A call of a controller's control scope as an operator makes it: under a
/// principal the listener is told.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn as_operator<T>(message: T) -> tonic::Request<T> {
    let mut call = tonic::Request::new(message);
    let operator = tonic::metadata::AsciiMetadataValue::from_static("operator");
    call.metadata_mut().insert("x-smg-principal", operator);
    call
}

/// A spec that a controller pushes may write a profile under `audit/`: an
/// audit's composed spec does, and a gateway under that controller takes
/// it. The controller is the stock one over a spec file. An apply in audit
/// mode has it run the file's spec with the audited profile beside it as a
/// shadow, named under the prefix, and it pushes that spec. The gateway's
/// own engine comes to run the spec of the controller's digest, and the
/// controller holds the gateway's answer to that generation: taken. A start
/// is asked what a push is not: the same text as a start's own file is
/// refused by the profile's name.
///
/// The case stands on the two targets that build a controller.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_gateway_under_a_controller_takes_a_pushed_spec_that_writes_a_profile_under_the_audits_prefix(
) {
    use std::time::Duration;

    use smg_grand_central::service::{
        controller::{Controller, Scope, State},
        proto::{
            grand_central_client::GrandCentralClient, ApplyMode, ApplyRequest, GatewayAckRow,
            GetPolicySpecRequest,
        },
    };
    use tokio::sync::oneshot;

    use crate::app_context::{
        worker_follower_tests::{controller_config, until, PUSHED},
        AppContext,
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
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        // The digest of the spec in force on the gateway's own engine.
        let in_force = || {
            let engine = app.policy_registry.engine();
            let spec = engine.expect("the gateway's own engine").spec();
            spec.digest().map(|digest| digest.to_string())
        };

        // The audit: the controller runs the file's spec with the audited
        // profile beside it, under the prefix.
        let mut client = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the control listener accepts");
        let mut audit = ApplyRequest::default();
        audit.document = PUSHED[0].into();
        audit.format = "yaml".to_owned();
        audit.mode = ApplyMode::Audit.into();
        audit.expected_digest = String::new();
        let audited = client.apply_policy_spec(as_operator(audit)).await;
        let audited = audited.expect("the apply call").into_inner();
        assert!(audited.accepted, "{audited:?}");
        let read = client.get_policy_spec(as_operator(GetPolicySpecRequest::default()));
        let composed = read.await.expect("the spec read call").into_inner();
        assert_eq!(composed.digest, audited.digest);
        let composed = String::from_utf8(composed.document).expect("a YAML document");
        assert!(composed.contains("shadow: audit/default"), "{composed}");

        // The gateway takes the push: its own engine runs that spec, and
        // the controller holds its answer to that generation.
        until("the audit's spec in force at the gateway", || {
            in_force().as_deref() == Some(audited.digest.as_str())
        })
        .await;
        let taken = |acks: &[GatewayAckRow]| match acks {
            [row] => row.accepted && row.generation == audited.generation,
            _ => false,
        };
        let answered = async {
            loop {
                let read = client.get_policy_spec(as_operator(GetPolicySpecRequest::default()));
                let acks = read.await.expect("the spec read call").into_inner().acks;
                if taken(&acks) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(20), answered)
            .await
            .expect("the gateway's answer reaches the controller");

        // The same text as a start's own file is refused.
        let refused = started(&composed).expect_err("a kept name");
        assert!(
            matches!(&refused, SpecError::Reserved { path, .. } if path == "profiles.audit/default"),
            "{refused}"
        );

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
