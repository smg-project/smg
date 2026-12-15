//! The controller binary checks its spec file once a second. Wait for a reply on
//! the control listener and report the last answer on timeout if there was one.
//!
//! Apply calls, including dry runs, require leadership. Before taking the lead,
//! the replica rejects registration without writing, so the membership tests retry.
//! They disable health checks to make workers ready at registration.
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
    ffi::OsStr,
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
    time::Instant,
};

use replicas::{Lease, Replica, ROOM};
use smg_grand_central::service::{elector::ElectionSettings, proto::ApplyMode};
use spec::{answers, apply, as_operator, control, page, read, until, LEAST_LOAD, PACE, RANDOM};
use tempfile::TempDir;
use tokio::time;
use tonic::Code;

const BIN: &str = env!("CARGO_BIN_EXE_smg-grand-central");

/// Match a ConfigMap mount. Keep the policy link stable and swap `..data` in one
/// rename before removing the old version directory.
struct Mount {
    dir: TempDir,
    published: u32,
}

impl Mount {
    fn new(document: &str) -> Self {
        let dir = tempfile::tempdir().expect("a directory");
        symlink("..data/policy.yaml", dir.path().join("policy.yaml")).expect("the file's link");
        let mut mount = Self { dir, published: 0 };
        mount.publish(document);
        mount
    }

    fn file(&self) -> PathBuf {
        self.dir.path().join("policy.yaml")
    }

    fn publish(&mut self, document: &str) {
        let root = self.dir.path();
        let old = (self.published > 0).then(|| root.join(format!("..version_{}", self.published)));
        self.published += 1;
        let version = format!("..version_{}", self.published);
        fs::create_dir(root.join(&version)).expect("the version's directory");
        fs::write(root.join(&version).join("policy.yaml"), document).expect("the document");
        symlink(&version, root.join("..data_tmp")).expect("the staged link");
        fs::rename(root.join("..data_tmp"), root.join("..data")).expect("the swap");
        if let Some(old) = old {
            fs::remove_dir_all(old).expect("the version before it goes");
        }
    }
}

/// Each replica has its own lease file and accepts caller identities on control.
fn start(id: &str, lease: &TempDir, file: &Path) -> Replica {
    let flags = [
        OsStr::new("--identity-as-told"),
        OsStr::new("control"),
        OsStr::new("--spec-file"),
        file.as_os_str(),
    ];
    Replica::start_with(
        id,
        Lease::File(&lease.path().join("lease")),
        ElectionSettings::default(),
        0,
        &flags,
    )
    .expect("the replica starts")
}

#[tokio::test(start_paused = true)]
async fn a_probe_that_never_answers_ends_its_wait_at_the_rooms_end() {
    let waited = time::timeout(2 * ROOM, until(std::future::pending::<u8>, |_| true))
        .await
        .expect("the wait ends inside twice its room");
    let told = waited.expect_err("no probe answered");
    assert!(told.starts_with("no answer in"), "{told}");
}

/// An immediate reply forces the paused clock to reach the deadline between probes.
#[tokio::test(start_paused = true)]
async fn a_probe_never_met_ends_its_wait_by_its_last_answer() {
    let probe = || std::future::ready(7_u8);
    let waited = time::timeout(2 * ROOM, until(probe, |_| false))
        .await
        .expect("the wait ends inside twice its room");
    let told = waited.expect_err("no answer was met");
    assert!(told.starts_with("not met in"), "{told}");
    assert!(told.ends_with("Some(7)"), "{told}");
}

/// The initial generation defaults to 1 unless the file specifies one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_started_on_a_spec_file_answers_its_document() {
    let lease = tempfile::tempdir().expect("a directory");
    let mount = Mount::new(LEAST_LOAD);
    let replica = start("spec-0", &lease, &mount.file());

    let first = answers(&replica, 1).await;
    assert_eq!(first.document, LEAST_LOAD.as_bytes());
    assert_eq!(first.format, "yaml");
    assert!(first.digest.starts_with("sha256:"), "{}", first.digest);
    assert!(first.acks.is_empty());
    let other = read(&replica, 2).await.expect_err("no generation 2");
    assert_eq!(other.code(), Code::NotFound, "{other:?}");
    page(&replica, "/metrics", Some("smg_policy_spec_generation 1")).await;
    let applied = replica.logs(|replica| replica.logged("policy spec applied"));
    assert!(applied.await, "{}", replica.log());

    let lease = tempfile::tempdir().expect("a directory");
    let numbered = format!("generation: 41\n{LEAST_LOAD}");
    let numbered_mount = Mount::new(&numbered);
    let replica = start("spec-1", &lease, &numbered_mount.file());
    let written = answers(&replica, 41).await;
    assert_eq!(written.document, numbered.as_bytes());
    assert_eq!(
        written.digest, first.digest,
        "the line is not in the digest"
    );
}

/// The stock controller gets tenants from client frames. All hosts support priority band matches.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_starts_on_a_document_that_matches_by_a_tenant_and_a_band() {
    const BY_CALLER: &str = "apiVersion: smg.policy/v1
profiles:
  named:
    pick: random
  raised:
    pick: random
  shared:
    pick: random
tenants: { acme: {} }
bindings:
  - match: { tenant: acme }
    profile: named
  - match: { priority: { min: 100 } }
    profile: raised
  - profile: shared
";

    let lease = tempfile::tempdir().expect("a directory");
    let mount = Mount::new(BY_CALLER);
    let replica = start("spec-callers", &lease, &mount.file());

    let first = answers(&replica, 1).await;
    assert_eq!(first.document, BY_CALLER.as_bytes());
    let applied = replica.logs(|replica| replica.logged("policy spec applied"));
    assert!(applied.await, "{}", replica.log());
}

/// A changed spec at the current generation must produce one rejection count and one log event.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_swapped_link_under_a_running_replica_is_the_next_generation() {
    let lease = tempfile::tempdir().expect("a directory");
    let mut mount = Mount::new(LEAST_LOAD);
    let replica = start("spec-watch", &lease, &mount.file());
    let first = answers(&replica, 1).await;

    mount.publish(RANDOM);
    let second = answers(&replica, 2).await;
    assert_eq!(second.document, RANDOM.as_bytes());
    assert_ne!(second.digest, first.digest);
    let older = read(&replica, 1)
        .await
        .expect_err("generation 1 is not retained");
    assert_eq!(older.code(), Code::NotFound, "{older:?}");

    mount.publish(&format!("generation: 2\n{LEAST_LOAD}"));
    let rejected = r#"smg_policy_spec_apply_total{result="rejected"} 1"#;
    page(&replica, "/metrics", Some(rejected)).await;
    let running = read(&replica, 0).await.expect("the running generation");
    assert_eq!(
        (running.generation, running.document.as_slice()),
        (2, RANDOM.as_bytes())
    );
    let event = replica
        .logs(|replica| replica.logged("policy spec rejected: the running generation stays"));
    assert!(event.await, "{}", replica.log());

    mount.publish(&format!("generation: 7\n{LEAST_LOAD}"));
    let third = answers(&replica, 7).await;
    assert_eq!(third.digest, first.digest, "one document, one digest");
    let metrics = page(&replica, "/metrics", Some("smg_policy_spec_generation 7")).await;
    for line in [
        r#"smg_policy_spec_apply_total{result="applied"} 3"#,
        rejected,
    ] {
        assert!(
            metrics.lines().any(|rendered| rendered == line),
            "no line {line:?} in {metrics}"
        );
    }
    // The controller's recorder alone publishes these families. In a gateway
    // the store's engine publishes them instead.
    for family in ["smg_policy_spec_generation", "smg_policy_spec_apply_total"] {
        let head = format!("# TYPE {family} ");
        let heads = metrics.lines().filter(|line| line.starts_with(&head));
        assert_eq!(heads.count(), 1, "{family}: {metrics}");
    }
    let gauge = metrics
        .lines()
        .filter(|line| line.starts_with("smg_policy_spec_generation "));
    assert_eq!(gauge.count(), 1, "{metrics}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dry_run_on_a_running_replica_answers_its_verdict_and_writes_nothing() {
    let lease = tempfile::tempdir().expect("a directory");
    let mount = Mount::new(LEAST_LOAD);
    let replica = start("spec-dry", &lease, &mount.file());
    let first = answers(&replica, 1).await;

    let led = until(|| apply(&replica, ApplyMode::DryRun, RANDOM), Result::is_ok);
    let would = led.await.expect("the leader answers").expect("a verdict");
    assert!(would.accepted && would.read_only, "{would:?}");
    assert_eq!(would.generation, 2);
    let feed = would.needs.expect("the needs diff");
    let before = feed.before.expect("the feed before");
    assert!(
        !before.models.is_empty() && before.models.iter().all(|row| row.loads),
        "{before:?}"
    );
    assert!(feed.after.expect("the feed after").models.is_empty());

    let unweighed = LEAST_LOAD.replace("[least-load]", "[{ least-load: { weight: -1.0 } }]");
    let refused = apply(&replica, ApplyMode::DryRun, &unweighed)
        .await
        .expect("a verdict");
    assert!(!refused.accepted, "{refused:?}");
    assert_eq!((refused.generation, &refused.digest), (1, &first.digest));
    let [issue] = refused.issues.as_slice() else {
        panic!("one issue: {refused:?}")
    };
    assert!(
        issue.field_path.starts_with("profiles.default.score[0]"),
        "{issue:?}"
    );

    let enforced = apply(&replica, ApplyMode::Enforce, RANDOM)
        .await
        .expect("an answer");
    assert!(enforced.read_only && !enforced.accepted, "{enforced:?}");

    let standing = read(&replica, 0).await.expect("the standing document");
    assert_eq!(
        (standing.generation, standing.document.as_slice()),
        (1, LEAST_LOAD.as_bytes())
    );
}

/// A validation failure at startup must stop the controller before it serves requests.
#[test]
fn a_start_on_a_document_the_validator_refuses_exits_naming_the_field() {
    let mount =
        Mount::new(&LEAST_LOAD.replace("[least-load]", "[{ least-load: { weight: -1.0 } }]"));
    let file = mount.file();
    let mut child = Command::new(BIN)
        .args(["--controller-id", "spec-refused"])
        .args(["--runtime-worker-threads", "1"])
        .args(["--gateway-listen", "127.0.0.1:0"])
        .args(["--control-listen", "127.0.0.1:0"])
        .args(["--replication-listen", "127.0.0.1:0"])
        .args(["--admin-listen", "127.0.0.1:0"])
        .arg("--spec-file")
        .arg(&file)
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
            panic!("the start was not refused in {ROOM:?}");
        }
        thread::sleep(PACE);
    }
    let output = child.wait_with_output().expect("the child's output");
    let log = String::from_utf8_lossy(&[output.stdout, output.stderr].concat()).into_owned();
    assert_eq!(output.status.code(), Some(1), "{log}");
    assert!(log.contains("start refused"), "{log}");
    assert!(
        log.contains(&file.display().to_string()),
        "the file is named: {log}"
    );
    assert!(
        log.contains("profiles.default.score[0]"),
        "the field is named by its path: {log}"
    );
}

/// The scrape reads store membership even when no load report has changed an overload verdict.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_on_a_listing_file_counts_the_member_its_list_does_not_name() {
    use openai_protocol::worker::RuntimeType;
    use smg_grand_central::service::proto::{
        register_worker_request::Mode, HealthPolicy, RegisterWorkerRequest, Role, WireMode,
        WorkerSpec,
    };

    let lease = tempfile::tempdir().expect("a directory");
    let listing = format!("{LEAST_LOAD}view:\n  runtimes: [other]\n");
    let mount = Mount::new(&listing);
    let replica = start("spec-listing", &lease, &mount.file());
    let none = "smg_grand_central_members_outside_list{list=\"engines\"} 0";
    let one = "smg_grand_central_members_outside_list{list=\"engines\"} 1";
    page(&replica, "/metrics", Some(none)).await;

    let mut spec = WorkerSpec::default();
    spec.url = "http://127.0.0.1:9/outside".to_owned();
    spec.wire = WireMode::Grpc as i32;
    spec.role = Role::Single as i32;
    spec.runtime = RuntimeType::Vllm.as_str().to_owned();
    spec.models = vec!["model-a".to_owned()];
    spec.health_policy = Some({
        let mut health_policy = HealthPolicy::default();
        health_policy.disabled = true;
        health_policy
    });
    let mut ask = RegisterWorkerRequest::default();
    ask.spec = Some(spec);
    ask.mode = Mode::Add as i32;
    ask.wait_ready = false;
    let registered = until(
        || async {
            let mut operator = control(&replica).await?;
            operator.register_worker(as_operator(ask.clone())).await
        },
        Result::is_ok,
    );
    registered.await.expect("an answer").expect("registered");
    let scrape = page(&replica, "/metrics", Some(one)).await;
    let flips = "smg_grand_central_overload_flips_total 0";
    assert!(scrape.lines().any(|line| line == flips), "{scrape}");
}

/// Runtime matching must agree with the worker crate. A single pass counts both lists,
/// so a scrape that counts the stray zone has seen both workers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_counts_a_listed_runtime_in_another_spelling_inside_its_list() {
    use openai_protocol::worker::RuntimeType;
    use smg_grand_central::service::proto::{
        register_worker_request::Mode, HealthPolicy, RegisterWorkerRequest, Role, WireMode,
        WorkerSpec,
    };

    let name = RuntimeType::Generic.as_str();
    let lease = tempfile::tempdir().expect("a directory");
    let listing = format!("{LEAST_LOAD}view:\n  runtimes: [{name}]\n  zones: [east]\n");
    let mount = Mount::new(&listing);
    let replica = start("spec-spelled", &lease, &mount.file());
    let members = [
        ("spelled", name.to_uppercase(), ""),
        ("stray", "another".to_owned(), "west"),
    ];
    for (path, runtime, zone) in members {
        let mut spec = WorkerSpec::default();
        spec.url = format!("http://127.0.0.1:9/{path}");
        spec.wire = WireMode::Grpc as i32;
        spec.role = Role::Single as i32;
        spec.runtime = runtime;
        spec.zone = zone.to_owned();
        spec.models = vec!["model-a".to_owned()];
        spec.health_policy = Some({
            let mut health_policy = HealthPolicy::default();
            health_policy.disabled = true;
            health_policy
        });
        let mut ask = RegisterWorkerRequest::default();
        ask.spec = Some(spec);
        ask.mode = Mode::Add as i32;
        ask.wait_ready = false;
        let registered = until(
            || async {
                let mut operator = control(&replica).await?;
                operator.register_worker(as_operator(ask.clone())).await
            },
            Result::is_ok,
        );
        registered.await.expect("an answer").expect("registered");
    }
    let strays = "smg_grand_central_members_outside_list{list=\"zones\"} 1";
    let scrape = page(&replica, "/metrics", Some(strays)).await;
    let one = "smg_grand_central_members_outside_list{list=\"engines\"} 1";
    assert!(scrape.lines().any(|line| line == one), "{scrape}");
}
