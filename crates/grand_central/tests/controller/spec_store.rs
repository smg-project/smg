//! End-to-end tests of the controller binary with a directory-backed spec store.
//! Even dry runs require a leader. On timeout, report the last answer if any
//! and distinguish a missing reply from an unmet condition.
#![cfg(unix)]
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary reads the admin pages alone; the other helpers are the listeners' tests'"
)]
#[path = "../common/net.rs"]
mod net;
#[expect(
    dead_code,
    reason = "the election's record and the lease object's replicas are the replicas cases'"
)]
#[path = "../common/replicas.rs"]
mod replicas;
#[path = "../common/spec.rs"]
mod spec;

use std::{
    collections::BTreeSet,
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
    proto::{
        busy, controller_frame, decide_answer, gateway_frame,
        grand_central_client::GrandCentralClient, snapshot_request::Slice, ApplyMode, ApplyResult,
        DecideRequest, GatewayFrame, Hello, RequestFacts, RollbackRequest, SnapshotRequest,
        SpecStatus,
    },
};
use spec::{
    answers, apply, apply_over, as_operator, control, inside, page, read, until, LEAST_LOAD, PACE,
    RANDOM,
};
use tokio::sync::mpsc;
use tonic::{
    codegen::tokio_stream::wrappers::ReceiverStream, metadata::AsciiMetadataValue, Code, Request,
    Response, Status,
};

const BIN: &str = env!("CARGO_BIN_EXE_smg-grand-central");

const LOCK: &str = ".lock";

/// What a start writes once when it finds its directory held.
const WAITS: &str = "spec store held by another controller: waiting for it to stop";

/// `LEAST_LOAD` under a weight the validator refuses.
fn unweighed() -> String {
    LEAST_LOAD.replace("[least-load]", "[{ least-load: { weight: -1.0 } }]")
}

/// The replica holds its own lease in process and trusts stated gateway and control identities.
fn start(id: &str, dir: &Path) -> Replica {
    let flags = [
        OsStr::new("--identity-as-told"),
        OsStr::new("gateway,control"),
        OsStr::new("--spec-store"),
        dir.as_os_str(),
    ];
    Replica::start_with(id, Lease::Own, ElectionSettings::default(), 0, &flags)
        .expect("the replica starts")
}

fn as_gateway<T>(frames: mpsc::Receiver<T>) -> Request<ReceiverStream<T>> {
    let mut request = Request::new(ReceiverStream::new(frames));
    request.metadata_mut().insert(
        "x-smg-principal",
        AsciiMetadataValue::from_static("gateway-a"),
    );
    request
}

/// Keep the gateway's session open after `Welcome` while asking on its decide stream.
/// Each wait on the controller has its own `ROOM` timeout.
async fn decide(replica: &Replica) -> Option<decide_answer::Answer> {
    let dial = GrandCentralClient::connect(format!("http://{}", replica.gateway));
    let mut client = inside("the gateway listener's connection", dial)
        .await
        .expect("the gateway listener takes a connection");
    let (frames, sent) = mpsc::channel(1);
    let mut session = inside("the session's open", client.session(as_gateway(sent)))
        .await
        .expect("a session opens")
        .into_inner();
    let mut hello = Hello::default();
    "gateway-a".clone_into(&mut hello.gateway_id);
    hello.protocol_min = 2;
    hello.protocol_max = 2;
    frames
        .send({
            let mut built = GatewayFrame::default();
            built.seq = 0;
            built.term_floor = 0;
            built.frame = Some(gateway_frame::Frame::Hello(hello));
            built
        })
        .await
        .expect("the session takes the Hello");
    let welcome = inside("the Welcome", session.message())
        .await
        .expect("a frame, not a status");
    assert!(
        matches!(
            welcome.as_ref().and_then(|frame| frame.frame.as_ref()),
            Some(controller_frame::Frame::Welcome(_))
        ),
        "{welcome:?}"
    );
    let (requests, sent) = mpsc::channel(1);
    let mut answers = inside("the decide stream's open", client.decide(as_gateway(sent)))
        .await
        .expect("a present gateway's stream opens")
        .into_inner();
    requests
        .send({
            let mut decide_request = DecideRequest::default();
            decide_request.request_id = vec![1];
            decide_request.facts = Some({
                let mut request_facts = RequestFacts::default();
                "model-a".clone_into(&mut request_facts.model);
                request_facts.budget_micros = 5_000_000;
                request_facts
            });
            decide_request.constraints = None;
            decide_request.again = false;
            decide_request
        })
        .await
        .expect("the stream takes the request");
    inside("the decision", answers.message())
        .await
        .expect("an answer, not a status")
        .expect("an answer, not the stream's end")
        .answer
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

async fn status(replica: &Replica) -> Result<SpecStatus, Status> {
    let mut client = control(replica).await?;
    let mut request = SnapshotRequest::default();
    request.slices = vec![Slice::Spec.into()];
    let call = client.get_snapshot(as_operator(request));
    let answer = inside("the snapshot call's answer", call).await?;
    Ok(answer.into_inner().spec.expect("the spec slice"))
}

fn on_file(dir: &Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .expect("the directory")
        .map(|entry| entry.expect("an entry").file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| name != LOCK)
        .collect()
}

fn name(number: u64) -> String {
    format!("{number:020}.yaml")
}

/// A start still running after `ROOM` is killed and has no exit code.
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

/// Restart must load the newest valid generation on disk before serving any call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_enforce_on_a_spec_store_runs_and_a_start_runs_it_again() {
    let dir = tempfile::tempdir().expect("a directory");
    let mut replica = start("store-0", dir.path());
    // An empty directory is a valid spec source even before the first apply.
    let ready = page(&replica, "/readiness", None).await;
    assert!(ready.contains(r#""status":"ready""#), "{ready}");
    let nothing = read(&replica, 0).await.expect_err("nothing stands");
    assert_eq!(nothing.code(), Code::NotFound, "{nothing:?}");
    // Without a spec, an unspecified `Busy` leaves the decision to the gateway.
    match decide(&replica).await {
        Some(decide_answer::Answer::Busy(told)) => {
            assert_eq!(told.reason(), busy::Reason::Unspecified, "{told:?}");
        }
        other => panic!("`Busy` answers a decision before the first apply: {other:?}"),
    }

    let led = until(
        || apply(&replica, ApplyMode::DryRun, LEAST_LOAD),
        Result::is_ok,
    );
    let would = led.await.expect("the leader answers").expect("a verdict");
    assert!(would.accepted && !would.read_only, "{would:?}");
    assert_eq!(would.generation, 1);
    assert_eq!(on_file(dir.path()), BTreeSet::new());
    let empty = status(&replica).await.expect("the leader's status");
    assert_eq!(
        (
            empty.generation,
            empty.digest.as_str(),
            empty.source.as_str()
        ),
        (0, "", "api")
    );
    assert!(empty.retained.is_empty(), "{empty:?}");

    let first = apply(&replica, ApplyMode::Enforce, LEAST_LOAD)
        .await
        .expect("a verdict");
    assert!(first.accepted && !first.read_only, "{first:?}");
    assert_eq!((first.generation, &first.digest), (1, &would.digest));
    let feed = first.needs.expect("the needs diff");
    assert!(feed.before.expect("the feed before").models.is_empty());
    let after = feed.after.expect("the feed after");
    assert!(
        !after.models.is_empty() && after.models.iter().all(|row| row.loads),
        "{after:?}"
    );
    let stands = answers(&replica, 1).await;
    assert_eq!(stands.document, LEAST_LOAD.as_bytes());
    assert_eq!(
        (stands.format.as_str(), &stands.digest),
        ("yaml", &first.digest)
    );
    assert_eq!(on_file(dir.path()), BTreeSet::from([name(1)]));
    let kept = fs::read(dir.path().join(name(1))).expect("the generation's file");
    assert_eq!(kept, LEAST_LOAD.as_bytes());
    page(&replica, "/metrics", Some("smg_policy_spec_generation 1")).await;

    // When supplied, the expected digest must match the running spec at apply time.
    let second = apply_over(&replica, ApplyMode::Enforce, RANDOM, &first.digest)
        .await
        .expect("a verdict");
    assert!(second.accepted, "{second:?}");
    assert_eq!(second.generation, 2);
    let late = apply_over(&replica, ApplyMode::Enforce, LEAST_LOAD, &first.digest)
        .await
        .expect_err("another apply landed first");
    assert_eq!(late.code(), Code::FailedPrecondition, "{late:?}");
    assert_eq!(
        late.message(),
        format!(
            "expected_digest: generation 2 stands with digest {}",
            second.digest
        )
    );

    // An explicit generation on a store apply must be the next number.
    let numbered = format!("generation: 41\n{LEAST_LOAD}");
    for (document, field) in [
        (unweighed(), "profiles.default.score[0]"),
        (numbered, "generation"),
    ] {
        let refused = apply(&replica, ApplyMode::Enforce, &document)
            .await
            .expect("a verdict");
        assert!(!refused.accepted && !refused.read_only, "{refused:?}");
        assert_eq!((refused.generation, &refused.digest), (2, &second.digest));
        let [issue] = refused.issues.as_slice() else {
            panic!("one issue: {refused:?}")
        };
        assert!(issue.field_path.starts_with(field), "{issue:?}");
    }
    assert_eq!(on_file(dir.path()), BTreeSet::from([name(1), name(2)]));
    let metrics = page(&replica, "/metrics", Some("smg_policy_spec_generation 2")).await;
    for series in [
        "smg_policy_spec_apply_total{result=\"applied\"} 2",
        "smg_policy_spec_apply_total{result=\"rejected\"} 2",
    ] {
        assert!(metrics.lines().any(|line| line == series), "{metrics}");
    }

    replica.kill().expect("the replica is killed");
    replica.exited().expect("the replica is gone");
    drop(replica);
    let again = start("store-1", dir.path());
    let stands = answers(&again, 2).await;
    assert_eq!(stands.document, RANDOM.as_bytes());
    assert_eq!(stands.digest, second.digest);
    page(&again, "/metrics", Some("smg_policy_spec_generation 2")).await;
    let led = until(
        || apply(&again, ApplyMode::Enforce, LEAST_LOAD),
        Result::is_ok,
    );
    let third = led.await.expect("the leader answers").expect("a verdict");
    assert!(third.accepted, "{third:?}");
    assert_eq!(third.generation, 3);
    let three = BTreeSet::from([name(1), name(2), name(3)]);
    assert_eq!(on_file(dir.path()), three);

    // A successful rollback copies the chosen spec into the next generation.
    let back = rollback(&again, 2).await.expect("a verdict");
    assert!(back.accepted && !back.read_only, "{back:?}");
    assert_eq!((back.generation, &back.digest), (4, &second.digest));
    for (generation, document) in [(1, LEAST_LOAD), (2, RANDOM), (3, LEAST_LOAD), (4, RANDOM)] {
        let held = read(&again, generation).await.expect("on file");
        assert_eq!(
            (held.generation, held.document.as_slice()),
            (generation, document.as_bytes())
        );
    }
    let kept = fs::read(dir.path().join(name(4))).expect("the generation's file");
    assert_eq!(kept, RANDOM.as_bytes());
    let gone = rollback(&again, 9).await.expect_err("not on file");
    assert_eq!(gone.code(), Code::NotFound, "{gone:?}");
    let four = BTreeSet::from([name(1), name(2), name(3), name(4)]);
    assert_eq!(on_file(dir.path()), four);
    // The snapshot must include generations from both runs and list the current one separately.
    let told = status(&again).await.expect("the leader's status");
    assert_eq!(
        (told.generation, &told.digest, told.source.as_str()),
        (4, &second.digest, "api")
    );
    assert_eq!(told.retained, [1, 2, 3]);
}

/// A generation rejected at startup stays on disk. The next apply skips its number.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_runs_the_newest_stored_generation_that_validates() {
    let dir = tempfile::tempdir().expect("a directory");
    fs::write(dir.path().join(name(1)), LEAST_LOAD).expect("a generation on file");
    fs::write(dir.path().join(name(2)), unweighed()).expect("a generation on file");
    let replica = start("store-refused", dir.path());
    let stands = answers(&replica, 1).await;
    assert_eq!(stands.document, LEAST_LOAD.as_bytes());
    let metrics = page(&replica, "/metrics", Some("smg_policy_spec_generation 1")).await;
    let rejected = "smg_policy_spec_apply_total{result=\"rejected\"} 1";
    assert!(metrics.lines().any(|line| line == rejected), "{metrics}");
    let refusal = |line: &&str| {
        line.contains("policy spec rejected: the running generation stays")
            && line.contains("generation 2: ")
            && line.contains("profiles.default.score[0]")
    };
    let told_once = |replica: &Replica| replica.log().lines().filter(refusal).count() == 1;
    assert!(replica.logs(told_once).await, "{}", replica.log());
    let ready = page(&replica, "/readiness", None).await;
    assert!(ready.contains(r#""role":"leader""#), "{ready}");
    let told = status(&replica).await.expect("the leader's status");
    assert_eq!((told.generation, told.retained), (1, vec![2]));

    let led = until(
        || apply(&replica, ApplyMode::Enforce, RANDOM),
        Result::is_ok,
    );
    let next = led.await.expect("the leader answers").expect("a verdict");
    assert!(next.accepted, "{next:?}");
    assert_eq!(next.generation, 3);
    let back = rollback(&replica, 2).await.expect("a verdict");
    assert!(!back.accepted, "{back:?}");
    let [issue] = back.issues.as_slice() else {
        panic!("one issue: {back:?}")
    };
    assert!(
        issue.field_path.starts_with("profiles.default.score[0]"),
        "{issue:?}"
    );
    let kept = BTreeSet::from([name(1), name(2), name(3)]);
    assert_eq!(on_file(dir.path()), kept);
}

/// Replacement pods can overlap outside upgrades. The new controller must acquire the lock
/// before reading the directory so it sees any apply made while it waited.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_on_a_held_spec_store_waits_for_its_holder_and_runs_its_last_apply() {
    let dir = tempfile::tempdir().expect("a directory");
    let mut holder = start("store-holder", dir.path());
    let led = until(
        || apply(&holder, ApplyMode::Enforce, LEAST_LOAD),
        Result::is_ok,
    );
    let first = led.await.expect("the leader answers").expect("a verdict");
    assert_eq!(first.generation, 1, "{first:?}");
    assert!(dir.path().join(LOCK).is_file(), "the holder made its lock");

    let mut short = vec![OsStr::new("--spec-store"), dir.path().as_os_str()];
    short.extend(["--shutdown-settle-secs", "0"].map(OsStr::new));
    short.extend(["--shutdown-grace-period-secs", "1"].map(OsStr::new));
    let (code, log) = refused(&short);
    assert_eq!(code, Some(1), "{log}");
    assert!(log.contains("start refused"), "{log}");
    assert!(
        log.contains("another controller holds the directory, waited on for 1s"),
        "{log}"
    );
    assert_eq!(on_file(dir.path()), BTreeSet::from([name(1)]));

    // The 15 s settle time gives this replica a 30 s wait for the lock.
    let flags = [
        OsStr::new("--identity-as-told"),
        OsStr::new("gateway,control"),
        OsStr::new("--spec-store"),
        dir.path().as_os_str(),
    ];
    let settings = ElectionSettings::default();
    let waiter = Replica::start_with("store-waiter", Lease::Own, settings, 15, &flags)
        .expect("the replica starts");
    assert!(
        waiter.logs(|replica| replica.logged(WAITS)).await,
        "{}",
        waiter.log()
    );
    let second = apply(&holder, ApplyMode::Enforce, RANDOM)
        .await
        .expect("a verdict");
    assert_eq!(second.generation, 2, "{second:?}");
    holder.terminate().expect("SIGTERM");
    let status = holder.exited().expect("the holder exits");
    assert!(status.success(), "read {status}:\n{}", holder.log());

    let stands = answers(&waiter, 2).await;
    assert_eq!(stands.document, RANDOM.as_bytes());
    assert_eq!(stands.digest, second.digest);
    let led = until(
        || apply(&waiter, ApplyMode::Enforce, LEAST_LOAD),
        Result::is_ok,
    );
    let third = led.await.expect("the leader answers").expect("a verdict");
    assert_eq!(third.generation, 3, "{third:?}");
    let three = BTreeSet::from([name(1), name(2), name(3)]);
    assert_eq!(on_file(dir.path()), three);
}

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

/// Client frames supply tenants. Leases let a later decode follow the pair's first decision.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stock_controller_takes_a_canary_on_a_binding_of_one_profile_and_of_a_pair() {
    let dir = tempfile::tempdir().expect("a directory");
    let replica = start("store-canary", dir.path());
    let led = until(|| apply(&replica, ApplyMode::DryRun, CANARY), Result::is_ok);
    let would = led.await.expect("the leader answers").expect("a verdict");
    assert!(would.accepted && !would.read_only, "{would:?}");
    assert_eq!(would.generation, 1);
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

#[test]
fn a_start_that_names_no_spec_source_is_refused_naming_both_flags() {
    let (code, log) = refused(&[]);
    assert_eq!(code, Some(2), "{log}");
    assert!(log.contains("required"), "{log}");
    assert!(
        log.contains("--spec-file") && log.contains("--spec-store"),
        "{log}"
    );
}

/// With no valid fallback, a stored generation that fails validation prevents startup.
#[test]
fn a_start_a_spec_store_refuses_exits_naming_why() {
    let dir = tempfile::tempdir().expect("a directory");
    let store = dir.path().join("store");
    fs::create_dir(&store).expect("the store's directory");
    let file = dir.path().join("policy.yaml");
    fs::write(&file, LEAST_LOAD).expect("the file");
    let (lease, nowhere) = (dir.path().join("lease"), dir.path().join("nowhere"));
    let on_store = |flags: &[&OsStr]| {
        let mut all = vec![OsStr::new("--spec-store"), store.as_os_str()];
        all.extend_from_slice(flags);
        refused(&all)
    };

    let (code, log) = on_store(&[OsStr::new("--spec-file"), file.as_os_str()]);
    assert_eq!(code, Some(2), "{log}");
    assert!(
        log.contains("--spec-store") && log.contains("cannot be used with '--spec-file"),
        "{log}"
    );

    let (code, log) = on_store(&[OsStr::new("--lease-file"), lease.as_os_str()]);
    assert_eq!(code, Some(1), "{log}");
    assert!(log.contains("start refused"), "{log}");
    assert!(
        log.contains(&store.display().to_string()),
        "the directory is named: {log}"
    );
    assert!(
        log.contains("another replica can take this controller's lease"),
        "{log}"
    );

    let through = file.join("store");
    for path in [&nowhere, &through] {
        let (code, log) = refused(&[OsStr::new("--spec-store"), path.as_os_str()]);
        assert_eq!(code, Some(1), "{log}");
        assert!(log.contains("the path leads to no directory"), "{log}");
    }

    fs::write(store.join(name(1)), unweighed()).expect("a generation on file");
    let (code, log) = on_store(&[]);
    assert_eq!(code, Some(1), "{log}");
    assert!(
        log.contains("generation 1") && log.contains("profiles.default.score[0]"),
        "the generation and its field are named: {log}"
    );
}

/// The holder and waiter must log the same resolved directory path.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_start_through_a_link_names_the_directory_it_holds() {
    use std::os::unix::fs::symlink;

    let base = tempfile::tempdir().expect("a directory");
    let (dir, link) = (base.path().join("held"), base.path().join("link"));
    fs::create_dir(&dir).expect("the directory");
    symlink(&dir, &link).expect("the link");
    let replica = start("store-link", &link);
    let said = replica.logs(|replica| replica.logged("spec store")).await;
    let log = replica.log();
    assert!(said, "{log}");
    let named = log
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find(|entry| entry["fields"]["message"] == "spec store")
        .and_then(|entry| entry["fields"]["path"].as_str().map(str::to_owned));
    let held = fs::canonicalize(&dir).expect("its path");
    assert_eq!(named.as_deref(), held.to_str(), "{log}");
}
