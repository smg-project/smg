//! The file system's change notices wake the watch's look, and the watch reads a file that moved
//! once it stood still for one look, a second: a case waits about two seconds for an edit.

use std::path::{Path, PathBuf};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::document::{operator::Format, Digest, SpecError};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    test_support::no_health_check,
};

use super::*;
use crate::{
    config::PdPairingMode,
    routers::{
        common::{
            placement::{
                self,
                hold::{holding_spec, until},
                PlacementInputs, RequestHold, Stated,
            },
            snapshot::RoutingPool,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "sample-model";

const ROTATES: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

const AT_RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

const HALF_WRITTEN: &str = "apiVersion: smg.policy/v1\nprofiles: [";

const READS_THE_TENANT_HEADER: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-tenant-id]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

const KEEPS_A_SAMPLE: &str = "apiVersion: smg.policy/v1\nexplain:\n  sample: 1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

const ISSUES_A_SESSION_ID: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\n  routing_key:\n    sources:\n      - header: x-talk\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  sticky: {issue_session_id: true}\nbindings:\n- match: {model: \"*\"}\n  profile: default\n  sessions: sticky\n";

struct SpecFile {
    dir: tempfile::TempDir,
    path: PathBuf,
}

fn spec_file(name: &str, document: &str) -> SpecFile {
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join(name);
    std::fs::write(&path, document).expect("the spec is written");
    SpecFile { dir, path }
}

impl SpecFile {
    fn replace(&self, document: &str) {
        let staged = self.dir.path().join("staged");
        std::fs::write(&staged, document).expect("the staged file");
        std::fs::rename(&staged, &self.path).expect("the rename");
    }
}

fn config_with(path: &Path, settings: RouterConfig) -> RouterConfig {
    let read = Format::of(path).read(&std::fs::read(path).expect("the spec file"));
    RouterConfig {
        grand_central: true,
        policy_spec_path: Some(path.display().to_string()),
        policy_spec: Some(read.expect("the spec reads")),
        ..settings
    }
}

async fn started_with(path: &Path) -> AppContext {
    let start = AppContext::from_config(config_with(path, RouterConfig::default()), 60, None, None);
    Box::pin(start).await.expect("the gateway starts")
}

fn in_force(app: &AppContext) -> (u64, Digest) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    let spec = engine.spec();
    let digest = spec.digest().expect("the engine runs a document");
    (spec.generation(), digest)
}

fn digest_of(document: &str) -> Digest {
    let read = Format::Yaml.read(document.as_bytes());
    read.expect("the spec reads").digest().expect("a digest")
}

fn spec_counted(app: &AppContext) -> (u64, u64, u64) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    let mut page = String::new();
    engine.render_series(&mut page);
    let read = |row: &str| {
        let shown = page
            .lines()
            .find_map(|line| line.strip_prefix(row)?.strip_prefix(' '));
        let shown = shown.unwrap_or_else(|| panic!("no row {row}: {page}"));
        shown.parse::<u64>().expect("a count")
    };
    (
        read("smg_policy_spec_generation"),
        read(r#"smg_policy_spec_apply_total{result="applied"}"#),
        read(r#"smg_policy_spec_apply_total{result="rejected"}"#),
    )
}

/// An apply is counted last and the count is read with `Acquire`, so a read behind the wait finds
/// the spec's document, number and flags.
async fn until_applied(app: &AppContext, what: &str, applied: u64) {
    until(what, || {
        let (generation, counted, _) = spec_counted(app);
        generation == applied && counted == applied
    })
    .await;
}

fn register(app: &AppContext, url: &str) {
    let builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check());
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    app.worker_registry
        .register(worker)
        .expect("the gateway's registry takes the worker");
}

fn ask(app: &AppContext, hold: Option<&RequestHold>) -> Option<placement::Placed> {
    let inputs = PlacementInputs {
        hold,
        ..PlacementInputs::default()
    };
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let (pool, stated) = (RoutingPool::HttpRegular, Stated::nothing);
    let placed = placement::select_single(workers, policies, MODEL, pool, None, inputs, stated);
    placed.ok()
}

#[tokio::test]
async fn an_edit_of_the_spec_file_takes_force_with_no_restart() {
    let file = spec_file("routing.yaml", ROTATES);
    let app = started_with(&file.path).await;
    assert_eq!(in_force(&app), (1, digest_of(ROTATES)));
    assert_eq!(spec_counted(&app), (1, 1, 0));

    file.replace(AT_RANDOM);
    until_applied(&app, "the edit takes force", 2).await;
    assert_eq!(in_force(&app), (2, digest_of(AT_RANDOM)));
    assert_eq!(spec_counted(&app), (2, 2, 0));

    // The file's own line numbers nothing: the engine's next number does.
    file.replace(&format!("generation: 1\n{ROTATES}"));
    until_applied(&app, "the next edit takes force", 3).await;
    assert_eq!(in_force(&app), (3, digest_of(ROTATES)));
    assert_eq!(spec_counted(&app), (3, 3, 0));
}

#[tokio::test]
async fn a_bad_edit_is_counted_rejected_and_the_spec_in_force_decides_on() {
    let file = spec_file("routing.yaml", ROTATES);
    let app = started_with(&file.path).await;
    register(&app, "http://127.0.0.1:9");
    let standing = in_force(&app);

    file.replace(HALF_WRITTEN);
    until("the file that does not read", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), standing);

    file.replace(READS_THE_TENANT_HEADER);
    until("the spec the check refuses", || spec_counted(&app).2 == 2).await;
    assert_eq!(in_force(&app), standing);
    assert_eq!(spec_counted(&app), (1, 1, 2));
    assert!(ask(&app, None).is_some(), "the spec in force decides on");
    let config = config_with(&file.path, RouterConfig::default());
    let start = AppContext::from_config(config, 60, None, None);
    assert!(Box::pin(start).await.is_err(), "no start takes it");

    file.replace(AT_RANDOM);
    until_applied(&app, "the mended file takes force", 2).await;
    assert_eq!(spec_counted(&app), (2, 2, 2));
}

fn spec_saying(pick: &str, pairing: &str, enabled: bool) -> String {
    let block = format!("    overload: {{ enabled: {enabled} }}\n");
    format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy, not-overloaded]\n    pick: {pick}\
         \nplans:\n  pd-pair: {{ pairing: {pairing} }}\nbindings:\n  - match: {{ model: \"*\" }}\
         \n    plan: pd-pair\n    profile: {{ prefill: default, decode: default }}\n\
         {block}  - match: {{ model: \"*\" }}\n    profile: default\n{block}"
    )
}

#[tokio::test]
async fn an_edit_that_turns_a_word_read_at_the_start_is_refused() {
    let file = spec_file("routing.yaml", &spec_saying("random", "strict", true));
    let app = started_with(&file.path).await;
    let standing = in_force(&app);
    let pairing = || app.policy_registry.pd_pairing_mode();
    assert_eq!(pairing(), PdPairingMode::Strict);

    file.replace(&spec_saying("random", "lenient", true));
    until("the edit of the pairing", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), standing);
    assert_eq!(pairing(), PdPairingMode::Strict);

    file.replace(&spec_saying("random", "strict", false));
    until_applied(&app, "the edit of the switch", 2).await;

    file.replace(&spec_saying("round-robin", "strict", false));
    until_applied(&app, "the edit that turns the pick", 3).await;
    assert_eq!(spec_counted(&app), (3, 3, 1));
}

#[tokio::test]
async fn an_edit_that_asks_a_requests_id_under_a_spec_that_asks_none_is_refused() {
    let file = spec_file("routing.yaml", ROTATES);
    let app = started_with(&file.path).await;
    let standing = in_force(&app);

    file.replace(KEEPS_A_SAMPLE);
    until("the edit to a sample", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), standing);

    file.replace(ISSUES_A_SESSION_ID);
    until("the edit to an issued id", || spec_counted(&app).2 == 2).await;
    assert_eq!(in_force(&app), standing);

    file.replace(AT_RANDOM);
    until_applied(&app, "the edit that does neither", 2).await;
    assert_eq!(spec_counted(&app), (2, 2, 2));

    let file = spec_file("routing.yaml", KEEPS_A_SAMPLE);
    let app = started_with(&file.path).await;
    file.replace(ISSUES_A_SESSION_ID);
    until_applied(&app, "the edit under a sample", 2).await;
    assert_eq!(in_force(&app), (2, digest_of(ISSUES_A_SESSION_ID)));
    assert_eq!(spec_counted(&app), (2, 2, 0));

    // An edit that asks none takes force, and behind it no edit asks again, though this
    // gateway's layer stands: the refusal reads the spec in force. A restart asks again.
    file.replace(AT_RANDOM);
    until_applied(&app, "the edit that ends the asking", 3).await;
    file.replace(KEEPS_A_SAMPLE);
    until("the edit that asks again", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), (3, digest_of(AT_RANDOM)));
    assert_eq!(spec_counted(&app), (3, 3, 1));
}

const LIVE_ALONE: &str = "apiVersion: smg.policy/v1\nview:\n  labels: [lane=live, lane=trial]\nprofiles:\n  default:\n    pick: random\nbindings:\n  - labels: [lane=live]\n    profile: default\n";

#[test]
fn an_edit_that_adds_a_shadow_on_a_gateway_that_sends_no_copies_says_so() {
    use crate::observability::logging::test_support::every_line;

    // The watch reads and checks the file on the runtime's blocking threads.
    let lines = every_line();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_start(lines.on_thread_start())
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        let file = spec_file("routing.yaml", LIVE_ALONE);
        let settings = RouterConfig {
            connection_mode: ConnectionMode::Grpc,
            ..RouterConfig::default()
        };
        let start = AppContext::from_config(config_with(&file.path, settings), 60, None, None);
        let app = Box::pin(start).await.expect("the gateway starts");
        assert!(
            app.policy_registry.copies.get().is_none(),
            "a gateway that sends no copies initializes no Copies coordinator"
        );
        file.replace(&format!(
            "{LIVE_ALONE}    shadow: {{ labels: [lane=trial] }}\n"
        ));
        let refused = "an edit of the policy spec file is refused";
        until("the edit is refused", || lines.contain(refused)).await;
        assert_eq!(spec_counted(&app).2, 1);
    });
    assert!(lines.contain("sending a request's copy to other workers is not in this build"));
    assert!(
        !lines.contain("restart it"),
        "a restart would refuse it too"
    );
}

#[tokio::test]
async fn a_held_request_waits_on_across_an_edit_and_goes_where_an_edit_ends_the_hold() {
    let holding = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let file = spec_file("routing.json", &holding.to_string());
    let app = started_with(&file.path).await;
    register(&app, "http://127.0.0.1:9");

    let ahead = ask(&app, None).expect("the load limit has room");
    let hold = RequestHold::default();
    assert!(ask(&app, Some(&hold)).is_none(), "the load limit is full");
    let wait = placement::turn(hold, &app.policy_registry).expect("the request waits");
    tokio::pin!(wait);

    let mut edited = holding.clone();
    edited["profiles"]["p"]["pick"] = "random".into();
    file.replace(&edited.to_string());
    until_applied(&app, "the edit takes force", 2).await;
    let still = tokio::time::timeout(Duration::from_millis(300), &mut wait).await;
    assert!(still.is_err(), "the request waits on");

    edited["admissions"]["batch"]
        .as_object_mut()
        .expect("the admission")
        .remove("scheduler");
    file.replace(&edited.to_string());
    until_applied(&app, "the edit that ends the hold", 3).await;
    let hold = in_time(wait).await.expect("the turn comes");
    assert!(ask(&app, Some(&hold)).is_some(), "the request is placed");
    drop(ahead);
    assert_eq!(spec_counted(&app), (3, 3, 0));
}

async fn in_time<T>(wait: impl std::future::Future<Output = T>) -> T {
    let waited = tokio::time::timeout(Duration::from_secs(20), wait).await;
    waited.expect("the wait ends in time")
}

#[tokio::test]
async fn a_held_request_goes_where_an_edit_switches_its_admission_off() {
    let holding = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let file = spec_file("routing.json", &holding.to_string());
    let app = started_with(&file.path).await;
    register(&app, "http://127.0.0.1:9");

    let ahead = ask(&app, None).expect("the load limit has room");
    let hold = RequestHold::default();
    assert!(ask(&app, Some(&hold)).is_none(), "the load limit is full");
    let wait = placement::turn(hold, &app.policy_registry).expect("the request waits");

    let mut edited = holding.clone();
    let binding = edited["bindings"][0]
        .as_object_mut()
        .expect("the spec's one binding");
    binding
        .remove("admission")
        .expect("the binding names the admission");
    file.replace(&edited.to_string());
    until_applied(&app, "the edit that ends the hold", 2).await;
    let hold = in_time(wait).await.expect("the turn comes");
    assert!(ask(&app, Some(&hold)).is_some(), "the request is placed");
    drop(ahead);
}

#[cfg(unix)]
#[tokio::test]
async fn a_file_a_mounted_volume_swaps_is_read_at_the_swap() {
    use std::os::unix::fs::symlink;

    let mount = tempfile::tempdir().expect("a directory");
    let at = |name: &str| mount.path().join(name);
    for (version, document) in [("v1", ROTATES), ("v2", AT_RANDOM)] {
        std::fs::create_dir(at(version)).expect("a version's directory");
        std::fs::write(at(version).join("routing.yaml"), document).expect("its file");
    }
    symlink("v1", at("data")).expect("the data link");
    symlink("data/routing.yaml", at("routing.yaml")).expect("the file's link");
    let app = started_with(&at("routing.yaml")).await;
    assert_eq!(in_force(&app), (1, digest_of(ROTATES)));

    symlink("v2", at("next")).expect("the next link");
    std::fs::rename(at("next"), at("data")).expect("the swap");
    until_applied(&app, "the swapped file takes force", 2).await;
    assert_eq!(in_force(&app), (2, digest_of(AT_RANDOM)));
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
/// More than the two looks an edit takes: a shorter wait sees no change even with the watch on.
const NO_LOOK: Duration = Duration::from_millis(2500);

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_gateway_under_a_controller_watches_no_file() {
    let file = spec_file("routing.yaml", ROTATES);
    let settings = RouterConfig {
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(config_with(&file.path, settings), 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    assert!(app._spec_file_watch.is_none());
    assert!(app.follows_controller());

    file.replace(AT_RANDOM);
    tokio::time::sleep(NO_LOOK).await;
    assert_eq!(in_force(&app), (1, digest_of(ROTATES)));
    assert_eq!(spec_counted(&app), (1, 1, 0));
}

const ELSEWHERE: &str = "apiVersion: smg.policy/v1\nprofiles:\n  elsewhere:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: { model: \"*\" }\n    profile: elsewhere\n";

fn hosts_judge(spec: &PolicySpec) -> Result<(), SpecError> {
    if !spec.profiles.contains_key("elsewhere") {
        return Ok(());
    }
    Err(SpecError::BadField {
        path: "profiles.elsewhere".to_owned(),
        value: "elsewhere".to_owned(),
        reason: "a profile this host runs",
    })
}

fn labelled(app: &AppContext) -> (u64, u64, u64) {
    app.policy_registry
        .on_worker_added(MODEL, Some("round_robin"));
    app.policy_registry.on_model_unserved(MODEL);
    spec_counted(app)
}

#[tokio::test]
async fn beside_a_spec_file_no_label_makes_a_spec_and_an_edit_meets_the_hosts_judge() {
    let file = spec_file("routing.yaml", ROTATES);
    let config = config_with(&file.path, RouterConfig::default());
    let judged = StageRegistry::builtin().judged_by(hosts_judge);
    let start = AppContext::from_config_with_extensions(config, 60, None, None, None, Some(judged));
    let app = Box::pin(start).await.expect("the gateway starts");
    assert_eq!(labelled(&app), (1, 1, 0), "no label makes a spec");

    let settings = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let own = Box::pin(start).await.expect("the gateway starts");
    let before = spec_counted(&own);
    let (number, applied, refused) = labelled(&own);
    assert_eq!(
        (number, applied, refused),
        (before.0 + 2, before.1 + 2, 0),
        "each call puts a spec in force under the settings' spec"
    );

    file.replace(ELSEWHERE);
    until("the edit the host refuses", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), (1, digest_of(ROTATES)));
    let stock = started_with(&file.path).await;
    assert_eq!(in_force(&stock).1, digest_of(ELSEWHERE));

    file.replace(AT_RANDOM);
    until_applied(&app, "the edit the host takes", 2).await;
    assert_eq!(spec_counted(&app), (2, 2, 1));
}

#[tokio::test]
async fn the_option_off_starts_no_watch() {
    let file = spec_file("routing.yaml", ROTATES);
    let off = RouterConfig {
        grand_central: false,
        ..config_with(&file.path, RouterConfig::default())
    };
    let settings_alone = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    for config in [RouterConfig::default(), off, settings_alone] {
        let start = AppContext::from_config(config, 60, None, None);
        let app = Box::pin(start).await.expect("the gateway starts");
        assert!(app._spec_file_watch.is_none());
    }
    let app = started_with(&file.path).await;
    assert!(app._spec_file_watch.is_some());
}

#[tokio::test]
async fn an_edit_adds_swaps_and_removes_a_shadow_without_restarting_or_stalling_the_watch() {
    let with_shadow = "apiVersion: smg.policy/v1\nview:\n  labels: [lane=live, lane=trial]\nprofiles:\n  default:\n    pick: random\nbindings:\n  - labels: [lane=trial]\n    profile: default\n    shadow: { labels: [lane=live] }\n";
    let swapped = format!("{LIVE_ALONE}    shadow: {{ labels: [lane=trial] }}\n");

    let file = spec_file("routing.yaml", LIVE_ALONE);
    let app = started_with(&file.path).await;
    let copies = app
        .policy_registry
        .copies
        .get()
        .expect("watched gateway keeps dormant copies coordinator");
    assert!(!copies.is_active());

    let old_live = copies.enter_live();
    file.replace(with_shadow);
    until_applied(
        &app,
        "the edit adding a shadow takes force without stalling",
        2,
    )
    .await;
    assert!(
        !copies.is_active(),
        "copies stay paused until live requests started before the shadow end"
    );

    drop(old_live);
    tokio::time::timeout(Duration::from_secs(10), async {
        while !copies.is_active() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("copies resume once pre-existing live guard drops");

    file.replace(&swapped);
    until_applied(&app, "the edit swapping shadow sets takes force", 3).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while !copies.is_active() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("copies resume after swap finishes");

    file.replace(LIVE_ALONE);
    until_applied(&app, "the edit removing the shadow takes force", 4).await;
    assert!(!copies.is_active());
    assert_eq!(spec_counted(&app), (4, 4, 0));
}
