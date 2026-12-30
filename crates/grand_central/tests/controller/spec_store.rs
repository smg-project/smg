#![cfg(unix)]
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary uses spec helpers; net is read by spec.rs"
)]
#[path = "../common/net.rs"]
mod net;
#[expect(
    dead_code,
    reason = "this binary uses Replica alone; the other helpers are the replicas cases'"
)]
#[path = "../common/replicas.rs"]
mod replicas;
#[expect(
    dead_code,
    reason = "this binary uses dry-run and read helpers; the rest are spec_file's"
)]
#[path = "../common/spec.rs"]
mod spec;

use std::{
    ffi::OsStr,
    fs,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::Instant,
};

use replicas::{Lease, Replica, ROOM};
use smg_grand_central::service::{
    elector::ElectionSettings,
    proto::{ApplyMode, ApplyResult, RollbackRequest},
};
use spec::{answers, apply, as_operator, control, inside, read, until, LEAST_LOAD, PACE, RANDOM};
use tonic::{Code, Response, Status};

const BIN: &str = env!("CARGO_BIN_EXE_smg-grand-central");

const CANARY: &str = "apiVersion: smg.policy/v1
profiles:
  live:
    pick: random
  next:
    pick: random
tenants: { acme: {} }
bindings:
  - profile: live
    canary:
      profile: next
      percent: 5
";

fn start_file(id: &str, file: &Path) -> Replica {
    let flags = [
        OsStr::new("--identity-as-told"),
        OsStr::new("gateway,control"),
        OsStr::new("--spec-file"),
        file.as_os_str(),
    ];
    Replica::start_with(id, Lease::Own, ElectionSettings::default(), 0, &flags)
        .expect("the replica starts")
}

async fn rollback(replica: &Replica, generation: u64) -> Result<ApplyResult, Status> {
    let mut client = control(replica).await?;
    let call = client.rollback_policy_spec(as_operator({
        let mut rollback_request = RollbackRequest::default();
        rollback_request.generation = generation;
        rollback_request
    }));
    inside("the rollback call's answer", call)
        .await
        .map(Response::into_inner)
}

fn refused(flags: &[&OsStr]) -> (Option<i32>, String) {
    let mut child = Command::new(BIN)
        .args(["--controller-id", "store-refused"])
        .args(["--runtime-worker-threads", "1"])
        .args(["--gateway-listen", "127.0.0.1:0"])
        .args(["--control-listen", "127.0.0.1:0"])
        .args(["--replication-listen", "127.0.0.1:0"])
        .args(["--admin-listen", "127.0.0.1:0"])
        .args(flags)
        .env_remove("RUST_LOG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the binary runs");
    let started = Instant::now();
    while child.try_wait().expect("the child's state").is_none() {
        if started.elapsed() > ROOM {
            child.kill().expect("the child is stopped");
            break;
        }
        thread::sleep(PACE);
    }
    let output = child.wait_with_output().expect("the child's output");
    let log = String::from_utf8_lossy(&[output.stdout, output.stderr].concat()).into_owned();
    (output.status.code(), log)
}

#[test]
fn a_start_that_names_no_spec_file_is_refused() {
    let (code, log) = refused(&[]);
    assert_eq!(code, Some(2), "{log}");
    assert!(log.contains("required"), "{log}");
    assert!(
        log.contains("--spec-file") && !log.contains("--spec-store"),
        "{log}"
    );
}

#[test]
fn a_start_passing_spec_store_is_refused_with_exit_two() {
    let dir = tempfile::tempdir().expect("a directory");
    let (code, log) = refused(&[OsStr::new("--spec-store"), dir.path().as_os_str()]);
    assert_eq!(code, Some(2), "{log}");
    assert!(log.contains("--spec-store"), "{log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn controller_serves_spec_read_and_dry_run_only_and_refuses_writes() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = dir.path().join("policy.yaml");
    fs::write(&file, LEAST_LOAD).expect("the spec file");
    let replica = start_file("read-dry-only", &file);
    let stands = answers(&replica, 1).await;
    assert_eq!(stands.document, LEAST_LOAD.as_bytes());

    let led = until(|| apply(&replica, ApplyMode::DryRun, RANDOM), Result::is_ok);
    let would = led.await.expect("the leader answers").expect("a verdict");
    assert!(would.accepted && would.read_only, "{would:?}");
    assert_eq!(would.generation, 2);

    for mode in [ApplyMode::Enforce, ApplyMode::Audit] {
        let refused = apply(&replica, mode, RANDOM)
            .await
            .expect_err("write mode refused");
        assert_eq!(refused.code(), Code::Unimplemented, "{mode:?}: {refused:?}");
    }
    let rolled = rollback(&replica, 1).await.expect_err("rollback refused");
    assert_eq!(rolled.code(), Code::Unimplemented, "{rolled:?}");

    let still = read(&replica, 0).await.expect("the standing document");
    assert_eq!(
        (still.generation, still.document.as_slice()),
        (1, LEAST_LOAD.as_bytes())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stock_controller_takes_a_canary_on_a_binding_of_one_profile_and_of_a_pair() {
    let dir = tempfile::tempdir().expect("a directory");
    let file = dir.path().join("policy.yaml");
    fs::write(&file, LEAST_LOAD).expect("the spec file");
    let replica = start_file("file-canary", &file);
    let _ = answers(&replica, 1).await;
    let led = until(|| apply(&replica, ApplyMode::DryRun, CANARY), Result::is_ok);
    let would = led.await.expect("the leader answers").expect("a verdict");
    assert!(would.accepted && would.read_only, "{would:?}");
    assert_eq!(would.generation, 2);
    let by_tenants = CANARY.replace("percent: 5", "tenants: [acme]");
    let would = apply(&replica, ApplyMode::DryRun, &by_tenants).await;
    let would = would.expect("a verdict");
    assert!(would.accepted, "{would:?}");
    let paired = CANARY.replace(
        "  - profile: live\n",
        "  - plan: pd-pair\n    profile: { prefill: live, decode: live }\n",
    );
    let paired = paired.replace("      profile: next\n", "      profile: { decode: next }\n");
    let would = apply(&replica, ApplyMode::DryRun, &paired).await;
    let would = would.expect("a verdict");
    assert!(would.accepted, "{would:?}");
}
