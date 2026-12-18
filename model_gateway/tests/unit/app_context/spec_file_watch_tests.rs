//! A gateway alone that was started with a policy spec file watches that
//! file (`AppContextBuilder::with_spec_watch`). An edit takes force with no
//! restart, under the engine's next number, where the start's own check
//! takes it. A bad edit is counted rejected, and the spec in force decides
//! on. An edit that turns a word this gateway reads at its start alone is
//! refused too, and so is one that asks a request's own id under a spec in
//! force that asks none. A request that waits on a ticket keeps its wait
//! across an edit, and goes where an edit ends its hold. A file that a
//! mounted volume swaps is read at the swap. A gateway under a controller
//! watches no file, and neither does one that leaves the option off. Beside
//! a spec file no worker's label makes a spec, and an edit is judged over
//! the table the start was handed, a host's own judge on it.
//!
//! The file system's change notices wake the watch's look, and the watch
//! reads a file that moved once it stood still for one look, a second: a
//! case waits about two seconds for an edit, on the real clock.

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

/// The spec a case's gateway starts with: every request by a rotation.
const ROTATES: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

/// An edit of it: every request at random.
const AT_RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

/// A file caught half written: it does not read.
const HALF_WRITTEN: &str = "apiVersion: smg.policy/v1\nprofiles: [";

/// A spec whose view reads the header a gateway keeps to itself, its tenant
/// header: it reads, and a gateway's own check refuses it.
const READS_THE_TENANT_HEADER: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-tenant-id]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

/// A spec that keeps a sample of its decisions.
const KEEPS_A_SAMPLE: &str = "apiVersion: smg.policy/v1\nexplain:\n  sample: 1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

/// A spec whose one binding names a rule that issues a session id.
const ISSUES_A_SESSION_ID: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  sticky: {sticky_header: x-talk, issue_session_id: true}\nbindings:\n- match: {model: \"*\"}\n  profile: default\n  sessions: sticky\n";

/// A spec file of a case, in a directory of its own.
struct SpecFile {
    dir: tempfile::TempDir,
    path: PathBuf,
}

/// A spec file named `name` that holds `document`.
fn spec_file(name: &str, document: &str) -> SpecFile {
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join(name);
    std::fs::write(&path, document).expect("the spec is written");
    SpecFile { dir, path }
}

impl SpecFile {
    /// Writes the file as a writer that renames a finished file over it.
    fn replace(&self, document: &str) {
        let staged = self.dir.path().join("staged");
        std::fs::write(&staged, document).expect("the staged file");
        std::fs::rename(&staged, &self.path).expect("the rename");
    }
}

/// The configuration of a gateway of `settings` that runs Grand Central
/// with the spec file at `path`, as a launcher's builder makes one: the
/// path, and the document read off it.
fn config_with(path: &Path, settings: RouterConfig) -> RouterConfig {
    let read = Format::of(path).read(&std::fs::read(path).expect("the spec file"));
    RouterConfig {
        grand_central: true,
        policy_spec_path: Some(path.display().to_string()),
        policy_spec: Some(read.expect("the spec reads")),
        ..settings
    }
}

/// A gateway alone, started with the spec file at `path`.
async fn started_with(path: &Path) -> AppContext {
    let start = AppContext::from_config(config_with(path, RouterConfig::default()), 60, None, None);
    Box::pin(start).await.expect("the gateway starts")
}

/// The number and the digest of the spec in force on a gateway's own engine.
fn in_force(app: &AppContext) -> (u64, Digest) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    let spec = engine.spec();
    let digest = spec.digest().expect("the engine runs a document");
    (spec.generation(), digest)
}

/// The digest of `document`, a spec as YAML writes it.
fn digest_of(document: &str) -> Digest {
    let read = Format::Yaml.read(document.as_bytes());
    read.expect("the spec reads").digest().expect("a digest")
}

/// What the page of a gateway's own engine shows of its spec: the number
/// the engine runs it under, the specs it put in force and the specs
/// refused.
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

/// Waits until the gateway's own engine counts its `applied`th spec put in
/// force: the start's own, then each edit that took force. A gateway alone
/// numbers each spec it puts in force one past the last, so the `applied`th
/// runs under the number `applied`. The count alone orders no read behind
/// it, so the wait also reads that number off the spec in force, on the
/// same page: once one page shows both, the spec in force read behind this
/// is the edit.
async fn until_applied(app: &AppContext, what: &str, applied: u64) {
    until(what, || {
        let (generation, counted, _) = spec_counted(app);
        generation == applied && counted == applied
    })
    .await;
}

/// Registers at the gateway a ready worker at `url` that serves [`MODEL`].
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

/// One ask of the gateway's own engine for a single request of [`MODEL`]
/// that states no band, with `hold` lent: the placement, kept, or `None`
/// where the engine places nobody.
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

/// An edit of the file takes force with no restart: the engine runs the
/// edited spec under its next number and counts it applied. The start's own
/// spec is counted once: the watch takes the file it finds as read.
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

/// A bad edit is counted rejected, once, and the spec in force stays and
/// decides on: a file that does not read, and a spec the start's own check
/// refuses, which no start takes either. The edit that mends the file takes
/// force.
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
    // A start refuses that file too: an edit is held to a start's check.
    let config = config_with(&file.path, RouterConfig::default());
    let start = AppContext::from_config(config, 60, None, None);
    assert!(Box::pin(start).await.is_err(), "no start takes it");

    file.replace(AT_RANDOM);
    until_applied(&app, "the mended file takes force", 2).await;
    assert_eq!(spec_counted(&app), (2, 2, 2));
}

/// A spec of one profile for every model's pair and for its single
/// requests: `pick` is the profile's pick, `pairing` the pair plan's word
/// and `enabled` the switch of each binding's `overload` block.
fn spec_saying(pick: &str, pairing: &str, enabled: bool) -> String {
    let block = format!("    overload: {{ enabled: {enabled} }}\n");
    format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy, not-overloaded]\n    pick: {pick}\
         \nplans:\n  pd-pair: {{ pairing: {pairing} }}\nbindings:\n  - match: {{ model: \"*\" }}\
         \n    plan: pd-pair\n    profile: {{ prefill: default, decode: default }}\n\
         {block}  - match: {{ model: \"*\" }}\n    profile: default\n{block}"
    )
}

/// One word of a spec is read by a gateway at its start alone: the pair
/// plan's `pairing`. An edit that turns it is refused and counted, the
/// spec in force stays, and the routes read the start's word on. The
/// switch of the `overload` blocks is read by no gateway, so an edit that
/// turns it takes force, as does one that turns the pick.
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

/// A gateway alone states a request's own id by a layer it lays at its
/// start, where the start's spec asks that id: it keeps a sample of its
/// decisions or issues a session id. An edit that asks the id under a spec
/// in force that asks none is refused and counted, and the spec in force
/// stays: where no layer stands it would take force and do nothing. Under a
/// spec that asks, an edit that asks by the other word takes force, and so
/// does an edit that asks none. Behind that one no edit asks again: a
/// restart does.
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

    // A gateway that started under a sample laid the layer: an edit that
    // issues a session id in the sample's place takes force.
    let file = spec_file("routing.yaml", KEEPS_A_SAMPLE);
    let app = started_with(&file.path).await;
    file.replace(ISSUES_A_SESSION_ID);
    until_applied(&app, "the edit under a sample", 2).await;
    assert_eq!(in_force(&app), (2, digest_of(ISSUES_A_SESSION_ID)));
    assert_eq!(spec_counted(&app), (2, 2, 0));

    // An edit that asks none takes force, and behind it no edit asks
    // again, though this gateway's layer stands: the refusal reads the
    // spec in force.
    file.replace(AT_RANDOM);
    until_applied(&app, "the edit that ends the asking", 3).await;
    file.replace(KEEPS_A_SAMPLE);
    until("the edit that asks again", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), (3, digest_of(AT_RANDOM)));
    assert_eq!(spec_counted(&app), (3, 3, 1));
}

/// An edit while a request is held. The spec holds a request behind one
/// send a worker. A first request takes the send, and the next takes a
/// ticket and waits. An edit of the profile's pick takes force: the request
/// waits on, on the ticket it took. The next edit writes the scheduler's
/// mode `count-only`, which holds nobody: the turn of the request that
/// waited comes, though the request ahead still keeps its send, and the
/// engine places it. The request ahead, placed three specs before, ends as
/// any other.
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

    edited["admissions"]["batch"]["scheduler"]["mode"] = "count-only".into();
    file.replace(&edited.to_string());
    until_applied(&app, "the edit that ends the hold", 3).await;
    let hold = in_time(wait).await.expect("the turn comes");
    assert!(ask(&app, Some(&hold)).is_some(), "the request is placed");
    drop(ahead);
    assert_eq!(spec_counted(&app), (3, 3, 0));
}

/// What `wait` answers, twenty seconds at most: a wait that no edit ends
/// fails its case where it would hang it.
async fn in_time<T>(wait: impl std::future::Future<Output = T>) -> T {
    let waited = tokio::time::timeout(Duration::from_secs(20), wait).await;
    waited.expect("the wait ends in time")
}

/// The other edit that ends a hold: one that takes the admission's name
/// from its binding switches the admission off, and ends the hold as
/// `count-only` does. The turn of the request that waited comes, though
/// the request ahead still keeps its send, and the engine places it.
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

/// A file swapped as a mounted volume swaps it: the path is a link into a
/// version's directory, and an update turns one link to the next version.
/// The gateway reads the next version's spec at the swap.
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

/// How long a case waits to see that no watch took an edit: more than the
/// two looks that an edit takes.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const NO_LOOK: Duration = Duration::from_millis(2500);

/// A gateway under a controller watches no file: its controller's pushes
/// are its later specs. It starts with its file's spec, and an edit of the
/// file moves nothing. Nobody serves the case's address: the start waits
/// for no controller.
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

/// A spec of one profile, `elsewhere`, for every request: the gateway's own
/// check takes it, and the case's host refuses it.
const ELSEWHERE: &str = "apiVersion: smg.policy/v1\nprofiles:\n  elsewhere:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: { model: \"*\" }\n    profile: elsewhere\n";

/// A host's own judge: it refuses a spec that holds a profile named
/// `elsewhere`, in words of its own.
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

/// What a worker's `policy` label does at `app`: a registration of
/// [`MODEL`] under the label `round_robin`, then the leave of the model's
/// last worker, as the registry is told each. The answer is what the
/// engine's page shows of its spec behind the two.
fn labelled(app: &AppContext) -> (u64, u64, u64) {
    app.policy_registry
        .on_worker_added(MODEL, Some("round_robin"));
    app.policy_registry.on_model_unserved(MODEL);
    spec_counted(app)
}

/// Beside a spec file no worker's label makes a spec: the maker of later
/// specs is never called there, so the start hands it the stock table and
/// hands the table it checked its spec over to the file's watch. The case's
/// host brings a table with a judge of its own. A registration under a
/// `policy` label and the leave of the model's last worker put no spec in
/// force beside the file, where the same two calls put two in force under
/// the spec the routing settings mean. And the watch judges an edit over the
/// start's table: an edit that the gateway's own check takes and the host's
/// judge refuses is refused, and the next edit takes force.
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

    // No judge stands on the stock table: the same file starts a gateway.
    file.replace(ELSEWHERE);
    until("the edit the host refuses", || spec_counted(&app).2 == 1).await;
    assert_eq!(in_force(&app), (1, digest_of(ROTATES)));
    let stock = started_with(&file.path).await;
    assert_eq!(in_force(&stock).1, digest_of(ELSEWHERE));

    file.replace(AT_RANDOM);
    until_applied(&app, "the edit the host takes", 2).await;
    assert_eq!(spec_counted(&app), (2, 2, 1));
}

/// With the option off no watch is started, beside a spec file too: a
/// configuration nobody validated can name one there, and no engine runs
/// it. A gateway that runs Grand Central with no file of its own, under
/// the spec its routing settings mean, starts none either. One that was
/// started with a file holds its watch.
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

/// Under `--disable-load-monitoring`, a worker registered under `round_robin`
/// gets no stream. Hot-reloading a policy that reads KV events via
/// `put_pushed` must reconcile existing workers and open the events stream.
#[tokio::test]
async fn a_policy_reload_that_turns_on_events_opens_kv_streams() {
    use smg_grand_central::document::PolicySpec;

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::preset("round_robin").expect("round_robin preset")),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&worker), None).await;
    assert!(
        monitor.get_indexer(MODEL).is_none(),
        "round_robin under --disable-load-monitoring opens no KV-event stream"
    );

    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");
    let mut document = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    document.generation = engine.spec().generation() + 1;
    let spec = AppliedSpec::validate(&document).expect("valid cache_aware spec");
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, document, spec)
        .expect("put_pushed applies cache_aware");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.get_indexer(MODEL).is_none() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        monitor.get_indexer(MODEL).is_some(),
        "policy hot-reload turning on events must open a KV-event stream for existing workers"
    );
    monitor.stop().await;
}

/// Under `--disable-load-monitoring`, policy hot-reloads via `put_pushed`
/// reconcile existing workers across `None -> Loads -> Loads (idempotent) ->
/// Events -> None` transitions.
#[tokio::test]
async fn a_policy_reload_reconciles_load_and_event_streams_idempotently() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::kv_events::SubscriptionKind;

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    const URL: &str = "grpc://127.0.0.1:2";
    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::preset("round_robin").expect("round_robin preset")),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");
    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&worker), None).await;
    assert_eq!(monitor.subscription_kind(URL).await, None);

    let push = |preset: &str| {
        let mut document = PolicySpec::preset(preset).expect("valid preset");
        document.generation = engine.spec().generation() + 1;
        let spec = AppliedSpec::validate(&document).expect("valid spec");
        app.policy_registry
            .put_pushed(engine, &app.worker_registry, document, spec)
            .expect("put_pushed succeeds");
    };

    // None -> Loads
    push("power_of_two");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(URL).await,
        Some(SubscriptionKind::Loads)
    );
    assert!(monitor.get_indexer(MODEL).is_none());
    let loads_id = monitor.slot_ids(URL).await.0.expect("loads stream opened");

    // Loads -> Loads (idempotent: slot id unchanged)
    push("power_of_two");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        monitor.slot_ids(URL).await,
        (Some(loads_id), None),
        "reconciling the same kind must not restart an active stream"
    );

    // Loads -> Events
    push("cache_aware");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(URL).await != Some(SubscriptionKind::Events)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(URL).await,
        Some(SubscriptionKind::Events)
    );
    assert!(monitor.get_indexer(MODEL).is_some());

    // Events -> None
    push("round_robin");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(URL).await != (None, None) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    assert!(monitor.get_indexer(MODEL).is_none());
    monitor.stop().await;
}

/// Moving cache-aware routing from one PD side to the other when the model's
/// KV index is at its 1,024-worker ceiling must retire obsolete event streams
/// before opening new ones, so the new side takes the freed index slot instead
/// of hitting `WorkerIdExhausted`.
#[tokio::test]
async fn a_policy_reload_swapping_events_between_sides_retires_before_opening() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::kv_events::SubscriptionKind;

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let build_spec = |prefill: &str, decode: &str, generation: u64| {
        let mut doc = PolicySpec::pair_presets(prefill, decode).expect("pair spec");
        let mut single = PolicySpec::preset("cache_aware").expect("cache_aware preset");
        let single_cache = single.profiles.remove("cache_aware").expect("profile");
        doc.profiles.insert("cache_aware".into(), single_cache);
        doc.bindings.push(single.bindings.remove(0));
        doc.generation = generation;
        doc
    };

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(build_spec("cache_aware", "round_robin", 1)),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");
    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        )
    };
    const PREFILL_URL: &str = "grpc://127.0.0.1:21";
    const DECODE_URL: &str = "grpc://127.0.0.1:22";
    let keeper = make("grpc://127.0.0.1:20", WorkerType::Regular);
    let prefill = make(PREFILL_URL, WorkerType::Prefill);
    let decode = make(DECODE_URL, WorkerType::Decode);
    for w in [&keeper, &prefill, &decode] {
        app.worker_registry
            .register(Arc::clone(w))
            .expect("worker registers");
    }

    // Choose which side starts with Events so the opening side always precedes
    // the retiring side in `workers.get_all()` iteration order.
    let order = app.worker_registry.get_all();
    let prefill_pos = order
        .iter()
        .position(|w| w.url() == PREFILL_URL)
        .expect("prefill present");
    let decode_pos = order
        .iter()
        .position(|w| w.url() == DECODE_URL)
        .expect("decode present");
    let (start_pair, swap_pair, retiring_url, opening_url) = if prefill_pos < decode_pos {
        (
            ("round_robin", "cache_aware"),
            ("cache_aware", "round_robin"),
            DECODE_URL,
            PREFILL_URL,
        )
    } else {
        (
            ("cache_aware", "round_robin"),
            ("round_robin", "cache_aware"),
            PREFILL_URL,
            DECODE_URL,
        )
    };

    let doc = build_spec(start_pair.0, start_pair.1, engine.spec().generation() + 1);
    let spec = AppliedSpec::validate(&doc).expect("valid start spec");
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("start spec applies");
    UpdatePoliciesStep::register(&app, &[keeper, prefill, decode], None).await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !monitor
        .get_indexer(MODEL)
        .is_some_and(|idx| idx.worker_id(retiring_url).is_some())
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(retiring_url).is_some());
    assert!(indexer.worker_id(opening_url).is_none());

    // Fill the remaining slots up to CHAIN_INDEX_MAX_WORKERS (1,024).
    let mut filled = 0usize;
    while indexer.intern_worker(&format!("filler-{filled}")).is_ok() {
        filled += 1;
    }
    assert!(indexer.intern_worker("overflow").is_err());

    let swapped = build_spec(swap_pair.0, swap_pair.1, engine.spec().generation() + 1);
    let spec = AppliedSpec::validate(&swapped).expect("valid swap spec");
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, swapped, spec)
        .expect("swap spec applies");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while (monitor.subscription_kind(retiring_url).await != Some(SubscriptionKind::Loads)
        || monitor.subscription_kind(opening_url).await != Some(SubscriptionKind::Events)
        || (indexer.worker_id(opening_url).is_none() && !monitor.task_ended(opening_url).await))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(retiring_url).await,
        Some(SubscriptionKind::Loads)
    );
    assert_eq!(
        monitor.subscription_kind(opening_url).await,
        Some(SubscriptionKind::Events)
    );
    assert!(
        !monitor.task_ended(opening_url).await,
        "opening side must not fail enrollment with WorkerIdExhausted"
    );
    assert!(
        indexer.worker_id(opening_url).is_some(),
        "opening side must intern into the slot freed by the retiring side"
    );
    monitor.stop().await;
}

/// If a policy reload lands while a bulk `reconcile_kv_streams` walk is
/// mid-flight (for example during startup or lag recovery), the walk must
/// notice the policy generation change and re-reconcile instead of leaving a
/// stale stream open after the watcher finishes.
#[tokio::test]
async fn reconcile_kv_streams_rechecks_policy_generation_after_concurrent_reload() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::kv_events::SubscriptionKind;

    use crate::workflow::steps::shared::reconcile_kv_streams;

    const URL: &str = "grpc://127.0.0.1:23";
    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::preset("power_of_two").expect("power_of_two preset")),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");
    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.get_indexer(MODEL).is_none() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(monitor.get_indexer(MODEL).is_some());

    // Start a bulk walk under gen 1 (`power_of_two` -> `Loads`). Its first poll
    // begins retiring the `Events` stream and suspends while the old task exits.
    let mut walk = Box::pin(reconcile_kv_streams(
        &app.policy_registry,
        &app.worker_registry,
        monitor,
        app.worker_monitor.as_deref(),
    ));
    assert!(
        futures::poll!(walk.as_mut()).is_pending(),
        "bulk walk suspends while retiring the previous Events stream"
    );
    assert!(
        monitor.slot_ids(URL).await.1.is_some(),
        "previous Events stream is in Removing state while walk is suspended"
    );

    // Push gen 2 (`round_robin` under --disable-load-monitoring -> `None`) and
    // let the spec reconciler finish retiring the slot before `walk` resumes.
    let mut rr = PolicySpec::preset("round_robin").expect("round_robin preset");
    rr.generation = engine.spec().generation() + 1;
    let rr_spec = AppliedSpec::validate(&rr).expect("valid round_robin spec");
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, rr, rr_spec)
        .expect("put_pushed applies round_robin");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(URL).await != (None, None) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    // Give the spec reconciler task a chance to return to waiting on `changes`.
    tokio::time::sleep(Duration::from_millis(50)).await;

    walk.await;
    assert_eq!(
        monitor.subscription_kind(URL).await,
        None,
        "bulk walk must not leave a stale Loads stream open after a concurrent reload to None"
    );
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    monitor.stop().await;
}

/// If a prefill worker joins after the reconciler took its worker snapshot and
/// fills the model's last KV-index slot, a consecutive reload moving events to
/// decode must retry with a fresh full-registry snapshot so the late prefill is
/// retired before decode workers open event streams.
#[tokio::test]
async fn consecutive_reloads_refresh_registry_snapshot_before_opening_events() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::kv_events::{
        SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS,
    };

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let build_spec = |prefill: &str, decode: &str, generation: u64| {
        let mut doc = PolicySpec::pair_presets(prefill, decode).expect("pair spec");
        let mut single = PolicySpec::preset("cache_aware").expect("cache_aware preset");
        let single_cache = single.profiles.remove("cache_aware").expect("profile");
        doc.profiles.insert("cache_aware".into(), single_cache);
        doc.bindings.push(single.bindings.remove(0));
        doc.generation = generation;
        doc
    };

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(build_spec("cache_aware", "cache_aware", 1)),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");
    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        )
    };
    const DECODE_A_URL: &str = "grpc://127.0.0.1:24";
    const DECODE_B_URL: &str = "grpc://127.0.0.1:25";
    const LATE_PREFILL_URL: &str = "grpc://127.0.0.1:26";
    let keeper = make("grpc://127.0.0.1:20", WorkerType::Regular);
    let decode_a = make(DECODE_A_URL, WorkerType::Decode);
    let decode_b = make(DECODE_B_URL, WorkerType::Decode);
    let late_prefill = make(LATE_PREFILL_URL, WorkerType::Prefill);
    for w in [&keeper, &decode_a, &decode_b] {
        app.worker_registry
            .register(Arc::clone(w))
            .expect("worker registers");
    }
    // Open Events only on keeper and decode_a so 2 slots are taken initially.
    UpdatePoliciesStep::register(&app, &[keeper, decode_a], None).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !monitor
        .get_indexer(MODEL)
        .is_some_and(|idx| idx.worker_id(DECODE_A_URL).is_some())
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(DECODE_A_URL).is_some());

    // Leave exactly one free slot out of CHAIN_INDEX_MAX_WORKERS (1,024) for late_prefill.
    for i in 0..1021 {
        indexer
            .intern_worker(&format!("filler-{i}"))
            .expect("filler fits");
    }

    // Hold sink-removal permits so gen 2 pauses while retiring decode_a after
    // taking its snapshot (which does not contain late_prefill).
    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("sink-removal semaphore open");

    let push = |prefill: &str, decode: &str| {
        let doc = build_spec(prefill, decode, engine.spec().generation() + 1);
        let spec = AppliedSpec::validate(&doc).expect("valid spec");
        app.policy_registry
            .put_pushed(engine, &app.worker_registry, doc, spec)
            .expect("put_pushed applies");
    };
    push("cache_aware", "round_robin");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(DECODE_A_URL).await.1.is_none() && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        monitor.slot_ids(DECODE_A_URL).await.1.is_some(),
        "gen 2 reconciler paused while retiring decode_a"
    );

    // Register late_prefill while gen 2 is active and paused; it takes the
    // 1,024th slot in the index.
    app.worker_registry
        .register(Arc::clone(&late_prefill))
        .expect("late prefill registers");
    UpdatePoliciesStep::register(&app, &[late_prefill], None).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while indexer.worker_id(LATE_PREFILL_URL).is_none() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(indexer.worker_id(LATE_PREFILL_URL).is_some());
    assert!(indexer.intern_worker("overflow").is_err());

    // Push gen 3 moving events from prefill to decode before releasing permits.
    push("round_robin", "cache_aware");
    drop(permits);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while (monitor.subscription_kind(LATE_PREFILL_URL).await != Some(SubscriptionKind::Loads)
        || monitor.subscription_kind(DECODE_A_URL).await != Some(SubscriptionKind::Events)
        || monitor.subscription_kind(DECODE_B_URL).await != Some(SubscriptionKind::Events)
        || (indexer.worker_id(DECODE_A_URL).is_none() && !monitor.task_ended(DECODE_A_URL).await)
        || (indexer.worker_id(DECODE_B_URL).is_none() && !monitor.task_ended(DECODE_B_URL).await))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(LATE_PREFILL_URL).await,
        Some(SubscriptionKind::Loads),
        "late prefill must downgrade to Loads under gen 3"
    );
    for url in [DECODE_A_URL, DECODE_B_URL] {
        assert_eq!(
            monitor.subscription_kind(url).await,
            Some(SubscriptionKind::Events),
            "{url} must hold an Events stream under gen 3"
        );
        assert!(
            !monitor.task_ended(url).await,
            "{url} must not fail enrollment with WorkerIdExhausted"
        );
        assert!(
            indexer.worker_id(url).is_some(),
            "{url} must be interned in the model's KV index"
        );
    }
    monitor.stop().await;
}

/// If a mesh peer replaces a retiring prefill worker in place while
/// `retire_unheld` is paused on another model's removal, `reconcile_kv_streams`
/// must still retire the superseded prefill's Events stream before decode
/// workers enroll at the 1,024-worker cap.
#[tokio::test]
async fn in_place_mesh_replacement_during_sweep_retires_before_opening_events() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::{
        identity::basic::RuntimeType,
        kv_events::{SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS},
        registry::RemoteWorkerState,
    };

    use crate::workflow::steps::shared::UpdatePoliciesStep;

    let build_spec = |prefill: &str, decode: &str, generation: u64| {
        let mut doc = PolicySpec::pair_presets(prefill, decode).expect("pair spec");
        let mut single = PolicySpec::preset("cache_aware").expect("cache_aware preset");
        let single_cache = single.profiles.remove("cache_aware").expect("profile");
        doc.profiles.insert("cache_aware".into(), single_cache);
        doc.bindings.push(single.bindings.remove(0));
        doc.generation = generation;
        doc
    };

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(build_spec("cache_aware", "round_robin", 1)),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");
    let engine = app
        .policy_registry
        .engine()
        .expect("gateway runs Grand Central");

    const OTHER_MODEL: &str = "other-model";
    // Sorted URLs ensure `retire_unheld` spares `KEEPER_URL` and `PREFILL_URL`
    // before pausing on `BLOCKER_URL`'s unheld removal.
    const KEEPER_URL: &str = "grpc://127.0.0.1:30";
    const PREFILL_URL: &str = "grpc://127.0.0.1:31";
    const DECODE_URL: &str = "grpc://127.0.0.1:32";
    const BLOCKER_URL: &str = "grpc://127.0.0.1:33";

    let make = |url: &str, model: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .build(),
        )
    };
    let import_prefill = |version: u64, priority: u32| {
        let worker = BasicWorkerBuilder::new(PREFILL_URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .priority(priority)
            .health_config(no_health_check())
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: "peer-prefill".to_string(),
                model_id: MODEL.to_string(),
                url: PREFILL_URL.to_string(),
                health: true,
                version,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
            });
    };

    let keeper = make(KEEPER_URL, MODEL, WorkerType::Regular);
    let decode = make(DECODE_URL, MODEL, WorkerType::Decode);
    let blocker = make(BLOCKER_URL, OTHER_MODEL, WorkerType::Prefill);
    for w in [&keeper, &decode, &blocker] {
        app.worker_registry
            .register(Arc::clone(w))
            .expect("worker registers");
    }
    import_prefill(1, 50);
    let prefill_v1 = app
        .worker_registry
        .get_by_url(PREFILL_URL)
        .expect("prefill imported");

    UpdatePoliciesStep::register(&app, &[keeper, decode, blocker], None).await;
    monitor
        .on_worker_added(&prefill_v1, SubscriptionKind::Events)
        .await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while (!monitor.get_indexer(MODEL).is_some_and(|idx| {
        idx.worker_id(KEEPER_URL).is_some() && idx.worker_id(PREFILL_URL).is_some()
    }) || !monitor
        .get_indexer(OTHER_MODEL)
        .is_some_and(|idx| idx.worker_id(BLOCKER_URL).is_some()))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(KEEPER_URL).is_some());
    assert!(indexer.worker_id(PREFILL_URL).is_some());
    assert!(monitor
        .get_indexer(OTHER_MODEL)
        .is_some_and(|idx| idx.worker_id(BLOCKER_URL).is_some()));

    // Fill the remaining 1,022 slots up to CHAIN_INDEX_MAX_WORKERS (1,024).
    for i in 0..1022 {
        indexer
            .intern_worker(&format!("filler-{i}"))
            .expect("filler fits");
    }
    assert!(indexer.intern_worker("overflow").is_err());

    // Pause `retire_unheld` on `BLOCKER_URL` (another model) after sparing `PREFILL_URL`.
    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("sink-removal semaphore open");
    app.worker_registry
        .remove_by_url(BLOCKER_URL)
        .expect("blocker removes");

    let swapped = build_spec("round_robin", "cache_aware", engine.spec().generation() + 1);
    let spec = AppliedSpec::validate(&swapped).expect("valid swap spec");
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, swapped, spec)
        .expect("swap spec applies");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while monitor.slot_ids(BLOCKER_URL).await.1.is_none() && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        monitor.slot_ids(BLOCKER_URL).await.1.is_some(),
        "retire_unheld must pause on blocker after sparing prefill"
    );
    assert!(
        monitor.slot_ids(PREFILL_URL).await.0.is_some(),
        "prefill stream must still be active after retire_unheld spared it"
    );

    // Replace the mesh prefill worker in place while `retire_unheld` is paused on blocker.
    import_prefill(2, 60);
    let prefill_v2 = app
        .worker_registry
        .get_by_url(PREFILL_URL)
        .expect("replaced prefill present");
    assert!(
        !std::ptr::addr_eq(Arc::as_ptr(&prefill_v1), Arc::as_ptr(&prefill_v2)),
        "mesh update must replace the prefill worker object in place"
    );
    drop(permits);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while (monitor.slot_ids(BLOCKER_URL).await != (None, None)
        || monitor.subscription_kind(DECODE_URL).await != Some(SubscriptionKind::Events)
        || (indexer.worker_id(DECODE_URL).is_none() && !monitor.task_ended(DECODE_URL).await))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(monitor.slot_ids(BLOCKER_URL).await, (None, None));
    assert_eq!(
        monitor.subscription_kind(DECODE_URL).await,
        Some(SubscriptionKind::Events),
        "decode must hold an Events stream after the swap"
    );
    assert!(
        !monitor.task_ended(DECODE_URL).await,
        "decode must not fail enrollment with WorkerIdExhausted"
    );
    assert!(
        indexer.worker_id(DECODE_URL).is_some(),
        "decode must be interned in the model's KV index"
    );
    assert_eq!(
        monitor.subscription_kind(PREFILL_URL).await,
        Some(SubscriptionKind::Loads),
        "replaced prefill must downgrade to Loads before decode enrolls"
    );
    monitor.stop().await;
}

/// Unrelated model-card refreshes on another model must not discard the bulk
/// reconciliation pass and starve stable workers from opening `Events` streams.
#[tokio::test]
async fn unrelated_model_refresh_churn_does_not_starve_event_stream_opening() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use smg_grand_central::document::PolicySpec;
    use smg_worker::kv_events::SubscriptionKind;

    use crate::workflow::steps::shared::reconcile_kv_streams;

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::preset("cache_aware").expect("cache_aware preset")),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");

    const TARGET_URL: &str = "grpc://127.0.0.1:40";
    let target: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(TARGET_URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    app.worker_registry
        .register(Arc::clone(&target))
        .expect("target registers");

    // Register enough non-streaming workers on an unrelated model so Pass 1
    // exceeds Tokio's 128-poll cooperative budget and yields to the refresh task.
    let mut unrelated = None;
    for i in 0..150u16 {
        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 5000 + i))
                .model(ModelCard::new("other-model"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .build(),
        );
        app.worker_registry
            .register(Arc::clone(&http))
            .expect("http worker registers");
        if unrelated.is_none() {
            unrelated = Some(http);
        }
    }
    let unrelated = unrelated.expect("unrelated worker registered");

    let stop = Arc::new(AtomicBool::new(false));
    let refreshes = Arc::new(AtomicU64::new(0));
    let registry = Arc::clone(&app.worker_registry);
    let stop_flag = Arc::clone(&stop);
    let refresh_count = Arc::clone(&refreshes);
    #[expect(
        clippy::disallowed_methods,
        reason = "test task joined right after timeout"
    )]
    let churn = tokio::spawn(async move {
        let mut generation = 0u64;
        while !stop_flag.load(Ordering::Relaxed) {
            generation += 1;
            if registry.refresh_models(
                &unrelated,
                vec![ModelCard::new(format!("other-card-{generation}"))],
            ) {
                refresh_count.fetch_add(1, Ordering::Release);
            }
            tokio::task::yield_now().await;
        }
    });

    let refreshes_before = refreshes.load(Ordering::Acquire);
    let completed = tokio::time::timeout(
        Duration::from_secs(2),
        reconcile_kv_streams(
            &app.policy_registry,
            &app.worker_registry,
            monitor,
            app.worker_monitor.as_deref(),
        ),
    )
    .await;
    let refreshes_after = refreshes.load(Ordering::Acquire);
    stop.store(true, Ordering::Relaxed);
    churn.await.expect("churn task must not panic");

    assert!(
        completed.is_ok(),
        "unrelated model-card refreshes must not stall reconcile_kv_streams"
    );
    assert!(
        refreshes_after > refreshes_before,
        "at least one unrelated model-card refresh must publish during reconciliation"
    );
    assert_eq!(
        monitor.subscription_kind(TARGET_URL).await,
        Some(SubscriptionKind::Events),
        "stable worker must open its Events stream despite unrelated fleet churn"
    );
    monitor.stop().await;
}

/// A registered worker whose `url_to_id` binding was dropped by a concurrent
/// `release_reservation` must not trap `reconcile_kv_streams` in an endless retry.
#[tokio::test]
async fn worker_without_url_binding_does_not_trap_reconciliation() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Weak,
    };

    use smg_grand_central::document::PolicySpec;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, WorkerMetadata},
            error::WorkerResult,
        },
        kv_events::SubscriptionKind,
    };

    use crate::{
        routers::common::snapshot::WorkerRegistry, workflow::steps::shared::reconcile_kv_streams,
    };

    #[derive(Debug)]
    struct OrphanedUrlWorker {
        inner: BasicWorker,
        registry: Weak<WorkerRegistry>,
        released: AtomicBool,
    }

    #[async_trait::async_trait]
    impl Worker for OrphanedUrlWorker {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.inner.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.inner.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.inner.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn models(&self) -> Vec<ModelCard> {
            // Reproduces the `release_reservation` race between the `url_to_id`
            // binding check and `workers.insert` inside `register_inner`.
            if !self.released.swap(true, Ordering::AcqRel) {
                if let Some(registry) = self.registry.upgrade() {
                    registry.release_reservation(self.inner.url());
                }
            }
            self.inner.models()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::preset("cache_aware").expect("cache_aware preset")),
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Box::pin(start).await.expect("the gateway starts");
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");

    const ORPHAN_URL: &str = "http://127.0.0.1:41";
    const TARGET_URL: &str = "grpc://127.0.0.1:42";
    let _reserved = app.worker_registry.reserve_id_for_url(ORPHAN_URL);
    let orphan: Arc<dyn Worker> = Arc::new(OrphanedUrlWorker {
        inner: BasicWorkerBuilder::new(ORPHAN_URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
        registry: Arc::downgrade(&app.worker_registry),
        released: AtomicBool::new(false),
    });
    let orphan_id = app
        .worker_registry
        .register(orphan)
        .expect("orphan registers under reserved id");
    assert!(
        app.worker_registry.get(&orphan_id).is_some(),
        "orphan worker must remain registered by id"
    );
    assert!(
        app.worker_registry.get_by_url(ORPHAN_URL).is_none(),
        "release_reservation must have dropped the URL binding"
    );

    let target: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(TARGET_URL)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    app.worker_registry
        .register(Arc::clone(&target))
        .expect("target registers");

    let completed = tokio::time::timeout(
        Duration::from_secs(2),
        reconcile_kv_streams(
            &app.policy_registry,
            &app.worker_registry,
            monitor,
            app.worker_monitor.as_deref(),
        ),
    )
    .await;
    assert!(
        completed.is_ok(),
        "missing URL binding must not trap reconcile_kv_streams in an endless retry"
    );
    assert_eq!(
        monitor.subscription_kind(TARGET_URL).await,
        Some(SubscriptionKind::Events),
        "target worker must still open its Events stream"
    );
    monitor.stop().await;
}

/// During lag recovery at the 1,024-worker KV-index cap, if an already-queued
/// prefill worker is removed while Pass 1 is still running and a not-yet-visited
/// loads-only decode worker is replaced in place with a prefill worker,
/// `reconcile_kv_streams` must retire the removed prefill before opening the
/// replacement's `Events` feed so it does not fail with `WorkerIdExhausted`.
#[tokio::test]
async fn queued_prefill_removed_before_decode_replacement_frees_index_slot() {
    use smg_grand_central::document::PolicySpec;
    use smg_worker::{
        identity::basic::RuntimeType,
        kv_events::{SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS},
        registry::RemoteWorkerState,
    };

    use crate::workflow::steps::shared::reconcile_kv_streams;

    let settings = RouterConfig {
        grand_central: true,
        policy_spec: Some(PolicySpec::pair_presets("cache_aware", "round_robin").expect("pair")),
        disable_load_monitoring: false,
        ..RouterConfig::default()
    };
    let start = AppContext::from_config(settings, 60, None, None);
    let app = Arc::new(Box::pin(start).await.expect("the gateway starts"));
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("gateway keeps a KV event monitor");

    const OTHER_MODEL: &str = "other-model";
    let import_worker = |peer_id: &str, url: &str, model: &str, wt: WorkerType, version: u64| {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(wt)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(no_health_check())
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: peer_id.to_string(),
                model_id: model.to_string(),
                url: url.to_string(),
                health: true,
                version,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
            });
    };

    let seeds = [
        ("peer-0", "grpc://127.0.0.1:50"),
        ("peer-1", "grpc://127.0.0.1:51"),
        ("peer-2", "grpc://127.0.0.1:52"),
        ("peer-3", "grpc://127.0.0.1:53"),
    ];
    for (peer_id, url) in seeds {
        import_worker(peer_id, url, OTHER_MODEL, WorkerType::Decode, 1);
    }

    // Assign roles according to the registry's actual `get_all_with_ids()` order
    // so Pass 1 deterministically visits keeper and prefill A, pauses on pauser,
    // then visits decode B. Keeper holds an Events stream so retiring prefill A
    // does not drop MODEL's KV index and its fillers.
    let ordered: Vec<_> = app
        .worker_registry
        .get_all_with_ids()
        .into_iter()
        .map(|(id, w)| {
            let url = w.url().to_string();
            let peer_id = seeds
                .iter()
                .find_map(|(pid, u)| (*u == url).then_some(*pid))
                .expect("seeded peer");
            (id, peer_id, url)
        })
        .collect();
    assert_eq!(ordered.len(), 4);
    let (keeper_id, keeper_peer, keeper_url) = ordered[0].clone();
    let (prefill_a_id, prefill_a_peer, prefill_a_url) = ordered[1].clone();
    let (pauser_id, pauser_peer, pauser_url) = ordered[2].clone();
    let (decode_b_id, decode_b_peer, decode_b_url) = ordered[3].clone();

    import_worker(keeper_peer, &keeper_url, MODEL, WorkerType::Prefill, 2);
    import_worker(
        prefill_a_peer,
        &prefill_a_url,
        MODEL,
        WorkerType::Prefill,
        2,
    );
    import_worker(pauser_peer, &pauser_url, OTHER_MODEL, WorkerType::Decode, 2);
    import_worker(decode_b_peer, &decode_b_url, MODEL, WorkerType::Decode, 2);

    let after_ids: Vec<_> = app
        .worker_registry
        .get_all_with_ids()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(
        after_ids,
        vec![keeper_id, prefill_a_id, pauser_id, decode_b_id],
        "in-place replacements must preserve get_all_with_ids iteration order"
    );

    let keeper = app
        .worker_registry
        .get_by_url(&keeper_url)
        .expect("keeper registered");
    let prefill_a = app
        .worker_registry
        .get_by_url(&prefill_a_url)
        .expect("prefill A registered");
    let pauser = app
        .worker_registry
        .get_by_url(&pauser_url)
        .expect("pauser registered");
    let decode_b = app
        .worker_registry
        .get_by_url(&decode_b_url)
        .expect("decode B registered");

    monitor
        .on_worker_added(&keeper, SubscriptionKind::Events)
        .await;
    monitor
        .on_worker_added(&prefill_a, SubscriptionKind::Events)
        .await;
    // Give pauser an Events stream so Pass 1 downgrades it to Loads and pauses on permits.
    monitor
        .on_worker_added(&pauser, SubscriptionKind::Events)
        .await;
    monitor
        .on_worker_added(&decode_b, SubscriptionKind::Loads)
        .await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while (!monitor.get_indexer(MODEL).is_some_and(|idx| {
        idx.worker_id(&keeper_url).is_some() && idx.worker_id(&prefill_a_url).is_some()
    }) || !monitor
        .get_indexer(OTHER_MODEL)
        .is_some_and(|idx| idx.worker_id(&pauser_url).is_some()))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(&keeper_url).is_some());
    assert!(indexer.worker_id(&prefill_a_url).is_some());
    assert!(monitor
        .get_indexer(OTHER_MODEL)
        .is_some_and(|idx| idx.worker_id(&pauser_url).is_some()));

    // Fill the remaining 1,022 slots up to CHAIN_INDEX_MAX_WORKERS (1,024).
    for i in 0..1022 {
        indexer
            .intern_worker(&format!("filler-{i}"))
            .expect("filler fits");
    }
    assert!(indexer.intern_worker("overflow").is_err());

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("sink-removal semaphore open");

    let reconcile_app = Arc::clone(&app);
    #[expect(
        clippy::disallowed_methods,
        reason = "test task joined right after permits drop"
    )]
    let reconcile = tokio::spawn(async move {
        let monitor = reconcile_app
            .kv_event_monitor
            .as_ref()
            .expect("monitor present");
        reconcile_kv_streams(
            &reconcile_app.policy_registry,
            &reconcile_app.worker_registry,
            monitor,
            reconcile_app.worker_monitor.as_deref(),
        )
        .await;
    });

    // Wait until Pass 1 has queued prefill A and paused on pauser before visiting decode B.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while monitor.slot_ids(&pauser_url).await.1.is_none() && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        monitor.slot_ids(&pauser_url).await.1.is_some(),
        "Pass 1 must pause on pauser after queuing prefill A"
    );
    assert!(
        monitor.slot_ids(&prefill_a_url).await.0.is_some(),
        "prefill A must still hold its Events stream when queued"
    );

    // Remove prefill A and replace decode B in place with a prefill worker.
    app.worker_registry
        .remove_by_url(&prefill_a_url)
        .expect("prefill A removes");
    import_worker(decode_b_peer, &decode_b_url, MODEL, WorkerType::Prefill, 3);
    drop(permits);

    tokio::time::timeout(Duration::from_secs(5), reconcile)
        .await
        .expect("reconcile_kv_streams finishes")
        .expect("reconcile task does not panic");

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while (monitor.subscription_kind(&decode_b_url).await != Some(SubscriptionKind::Events)
        || (indexer.worker_id(&decode_b_url).is_none() && !monitor.task_ended(&decode_b_url).await))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(&decode_b_url).await,
        Some(SubscriptionKind::Events),
        "replaced decode B must hold an Events stream"
    );
    assert!(
        !monitor.task_ended(&decode_b_url).await,
        "replaced decode B must not fail enrollment with WorkerIdExhausted"
    );
    assert!(
        indexer.worker_id(&decode_b_url).is_some(),
        "replaced decode B must be interned in the model's KV index"
    );
    assert_eq!(
        monitor.slot_ids(&prefill_a_url).await,
        (None, None),
        "removed prefill A must be retired before Pass 2 opens decode B's replacement"
    );
    assert!(
        indexer.worker_id(&prefill_a_url).is_none(),
        "removed prefill A must release its KV-index slot"
    );
    monitor.stop().await;
}
