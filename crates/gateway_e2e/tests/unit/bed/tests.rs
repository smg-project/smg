use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    net::TcpListener,
    thread,
};

use serde_json::json;

use super::*;

/// A bed of named workers at the given addresses, with no program behind
/// it: what a test of the script's or the checks' own logic needs.
pub(crate) fn bed_of(workers: &[(&str, &str)]) -> Bed {
    Bed {
        gateways: vec![Gateway {
            name: "gateway".to_string(),
            url: "http://127.0.0.1:1".to_string(),
            metrics: "http://127.0.0.1:2/metrics".to_string(),
            ports: (1, 2),
            alive: true,
        }],
        cell: None,
        controller: None,
        controller_place: None,
        workers: workers
            .iter()
            .map(|(name, url)| Worker {
                name: (*name).to_string(),
                url: (*url).to_string(),
                admin: String::new(),
                listener: String::new(),
                place: WorkerPlace {
                    spec: cell::Worker {
                        name: (*name).to_string(),
                        args: Vec::new(),
                        wire: None,
                        role: None,
                        ranks: None,
                        provider: None,
                        joins: None,
                    },
                    ports: (0, 0),
                    bootstrap_port: None,
                },
                listed: true,
                alive: true,
                prior_received: 0,
                prior_received_at_replace: 0,
                prior_receipts: Vec::new(),
            })
            .collect(),
        later: Vec::new(),
        programs: Vec::new(),
        paths: stand_ins(),
        dir: PathBuf::new(),
        specs: BTreeMap::new(),
        client: http::client().unwrap(),
        ports: HANDED.pick(0).unwrap(),
        cleanup_errors: None,
        before_reap: None,
    }
}

/// Loads `bytes` under `name` for `bed` in `dir`, for testing `spec` steps.
pub(crate) fn with_spec(bed: &mut Bed, dir: PathBuf, name: &str, bytes: &[u8]) {
    bed.dir = dir;
    bed.specs.insert(name.to_string(), bytes.to_vec());
}

/// The address of the bed's default gateway, for a test to set.
pub(crate) fn gateway_of(bed: &mut Bed) -> &mut String {
    &mut bed.gateways[0].url
}

/// The address of the default gateway's metrics page, for a test to set.
pub(crate) fn metrics_of(bed: &mut Bed) -> &mut String {
    &mut bed.gateways[0].metrics
}

/// Adds a named gateway to `bed`, for a unit test.
pub(crate) fn add_gateway(bed: &mut Bed, name: &str, url: &str, metrics: &str) {
    bed.gateways.push(Gateway {
        name: name.to_string(),
        url: url.to_string(),
        metrics: metrics.to_string(),
        ports: (0, 0),
        alive: true,
    });
}

/// Sets the controller of `bed`, for a unit test.
pub(crate) fn with_controller(bed: &mut Bed, name: &str, address: &str, metrics: &str) {
    bed.controller = Some(Controller {
        name: name.to_string(),
        address: address.to_string(),
        metrics: metrics.to_string(),
    });
}

/// Starts the controller `lead` of `bed` in `dir`: a stand-in that lives on,
/// with its readiness route at `readiness`, a server of the test's own.
pub(crate) async fn with_standing_controller(bed: &mut Bed, dir: &Path, readiness: &str) {
    use std::os::unix::fs::PermissionsExt;

    let program = dir.join("standing-controller");
    fs::write(&program, "#!/bin/sh\nexec sleep 60\n").unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
    bed.dir = dir.to_path_buf();
    bed.paths.controller = Some(program);
    let place = ControllerPlace {
        name: "lead".to_string(),
        gateway_port: 1,
        control_port: 2,
        replication_port: 3,
        admin_port: readiness.rsplit(':').next().unwrap().parse().unwrap(),
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    bed.start_controller(&place, deadline).await.unwrap();
}

pub(crate) async fn with_standing_gateway(bed: &mut Bed, dir: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let program = dir.join("standing-gateway");
    fs::write(&program, "#!/bin/sh\nexec sleep 60\n").unwrap();
    fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
    bed.dir = dir.to_path_buf();
    bed.paths.gateway = program.clone();
    bed.gateways[0].alive = true;
    bed.spawn("gateway".to_string(), Command::new(&program), dir)
        .await
        .unwrap();
}

/// Gives the bed's worker `name` an admin API at `admin`, which calls the
/// worker `listener`.
pub(crate) fn with_admin(bed: &mut Bed, name: &str, admin: &str, listener: &str) {
    let worker = bed
        .workers
        .iter_mut()
        .find(|worker| worker.name == name)
        .unwrap();
    worker.admin = admin.to_string();
    worker.listener = listener.to_string();
}

/// A server on a loopback port that reads each request, writes the text
/// `answer` gives for the request's number, from 0, and ends the
/// connection. It serves until the test's process ends. Its address is
/// returned.
pub(crate) fn writing(answer: impl Fn(usize) -> String + Send + 'static) -> String {
    writing_on(TcpListener::bind((HOST, 0)).unwrap(), answer)
}

/// As `writing`, on a listener the test bound.
fn writing_on(listener: TcpListener, answer: impl Fn(usize) -> String + Send + 'static) -> String {
    let address = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        for (number, stream) in listener.incoming().enumerate() {
            let mut stream = stream.unwrap();
            // A request to one of a program's own routes is small: one read
            // takes all of it.
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request);
            let _ = stream.write_all(answer(number).as_bytes());
        }
    });
    address
}

/// A server that answers every request with status 200 and the JSON body
/// `answer` gives for the request's number, from 0.
pub(crate) fn serving(answer: impl Fn(usize) -> Value + Send + 'static) -> String {
    writing(move |number| json_answer(&answer(number)))
}

/// A mock worker's admin API for `listener` reporting `requests` received on
/// `/admin/ops/all` and an empty page on `/admin/received`.
pub(crate) fn idle_admin(listener: &str, requests: u64) -> String {
    let body = json!({
        "workers": [{ "worker": listener, "requests": requests }],
        "records": [],
        "next": 0,
    });
    serving(move |_| body.clone())
}

/// An answer of status 200 with the JSON `body`.
fn json_answer(body: &Value) -> String {
    let body = body.to_string();
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

/// A server that writes `answer` to every request and hangs up. With no
/// text a request gets no answer at all. With a head that states more body
/// than follows it, a request gets an answer that is cut.
pub(crate) fn hanging_up(answer: &'static str) -> String {
    writing(move |_| answer.to_string())
}

/// The error of a wait that ended at its deadline, behind its first answer. An error that holds
/// `unanswered` is of a wait cut ahead of any answer, as a loaded machine cuts it: `run` then
/// waits again with twice the time, up to the time a call to a program's own route may take.
pub(crate) async fn timed_out_behind_an_answer(
    unanswered: &str,
    mut run: impl AsyncFnMut(Instant) -> Result<()>,
) -> String {
    let mut within = Duration::from_millis(200);
    loop {
        let cut = run(Instant::now() + within).await.unwrap_err();
        let cut = format!("{cut:#}");
        if !cut.contains(unanswered) || within >= http::CONTROL_TIMEOUT {
            return cut;
        }
        within = (within * 2).min(http::CONTROL_TIMEOUT);
    }
}

#[tokio::test]
async fn a_wait_cut_ahead_of_an_answer_runs_again_up_to_the_control_timeout() {
    let (mut before, mut longest, mut last) = (Instant::now(), Duration::ZERO, Duration::ZERO);
    let cut = timed_out_behind_an_answer("no answer", async |deadline| {
        let at = Instant::now();
        // The helper set `deadline` between `before` and `at`: the two bounds of the wait's time.
        longest = longest.max(deadline.saturating_duration_since(at));
        last = deadline.saturating_duration_since(before);
        before = at;
        bail!("no answer")
    })
    .await;
    assert_eq!(cut, "no answer");
    let cap = http::CONTROL_TIMEOUT;
    assert!(longest <= cap, "a wait of {longest:?} or more");
    assert!(last >= cap, "the last wait is {last:?} or less");
}

#[tokio::test]
async fn idle_admin_answers_received_and_receipts() {
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 3);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let client = http::client().unwrap();
    let worker = bed.worker("a").unwrap();
    assert_eq!(bed.received(&client, worker).await.unwrap(), 3);
    assert!(bed.receipts(&client, worker).await.unwrap().is_empty());
}

#[tokio::test]
async fn a_program_that_ended_is_named_with_the_end_of_its_log() {
    let dir = tempfile::tempdir().unwrap();
    // A program that ends at once, and thirty lines in its log.
    let mut bed = bed_of(&[]);
    bed.spawn("gateway".to_string(), Command::new("true"), dir.path())
        .await
        .unwrap();
    let lines: Vec<String> = (1..=30).map(|n| format!("line {n}")).collect();
    fs::write(dir.path().join("gateway.log"), lines.join("\n")).unwrap();
    bed.programs[0].child.wait().await.unwrap();
    let ended = format!("{:#}", bed.all_alive().unwrap_err());
    assert!(ended.starts_with("gateway ended: "), "{ended}");
    assert!(
        ended.contains("line 30") && ended.contains("line 11"),
        "{ended}"
    );
    assert!(!ended.contains("line 10\n"), "{ended}");

    // A program that runs is alive, until the bed stops it.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, dir.path())
        .await
        .unwrap();
    bed.all_alive().unwrap();
    assert!(dir.path().join("worker-a.log").is_file());
    bed.stop().await;
}

#[tokio::test]
async fn a_run_writes_through_no_link_that_its_run_folder_holds() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let (dir, kept) = (root.path().join("run"), root.path().join("kept.txt"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(&kept, "kept").unwrap();
    // An earlier run folder whose log is a link to a file outside it.
    let log = dir.join("gateway.log");
    symlink(&kept, &log).unwrap();
    let mut bed = bed_of(&[]);
    bed.spawn("gateway".to_string(), Command::new("true"), &dir)
        .await
        .unwrap();
    bed.programs[0].child.wait().await.unwrap();
    // The log is a file of the run's own, and the linked file is whole.
    assert!(log.is_file() && !log.is_symlink());
    assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");

    // Making way removes a link and not what it leads to, and takes a path
    // where nothing stands.
    symlink(&kept, dir.join("spec.yaml")).unwrap();
    make_way(&dir.join("spec.yaml")).unwrap();
    assert!(!dir.join("spec.yaml").exists());
    assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");
    make_way(&dir.join("spec.yaml")).unwrap();
}

/// A bed started in its cell's own folder would remove the cell's only spec
/// to copy it there: the start is refused first, and the spec is whole.
#[tokio::test]
async fn a_bed_started_in_its_cells_own_folder_leaves_the_cells_spec_whole() {
    let root = tempfile::tempdir().unwrap();
    let own = root.path().join("plans/only");
    fs::create_dir_all(&own).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(own.join(cell::CELL_FILE), cell_file).unwrap();
    fs::write(own.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    let only = cell::load(root.path(), &own).unwrap();
    let programs = Programs {
        gateway: PathBuf::from("true"),
        mock_worker: PathBuf::from("true"),
        controller: Some(PathBuf::from("true")),
    };
    let client = http::client().unwrap();
    for dir in [own.clone(), root.path().join("plans/../plans/only")] {
        let Err(refused) = Bed::start(&only, &programs, &dir, &client).await else {
            panic!("{}: the start was not refused", dir.display());
        };
        let refused = format!("{refused:#}");
        assert_eq!(
            refused,
            format!(
                "the run folder {} is the folder of the cell plans/only itself",
                dir.display()
            )
        );
    }
    assert_eq!(
        fs::read_to_string(own.join(SPEC_FILE)).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!own.join("worker-only.log").exists());
}

/// A run folder of its own whose spec is a link to the cell's spec, by a
/// symbolic or a hard link, is no folder of the cell: the bed starts there,
/// the link makes way for a copy, and the cell's spec is whole.
#[tokio::test]
async fn a_bed_starts_where_the_run_folders_spec_is_a_link_to_the_cells_spec() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let own = root.path().join("cells/only");
    fs::create_dir_all(&own).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(own.join(cell::CELL_FILE), cell_file).unwrap();
    let source = own.join(SPEC_FILE);
    fs::write(&source, "apiVersion: smg.policy/v1\n").unwrap();
    let only = cell::load(&own, &own).unwrap();
    // Stand-in programs that end at once: the start fails at its first
    // worker, after the spec was copied.
    let programs = Programs {
        gateway: PathBuf::from("true"),
        mock_worker: PathBuf::from("true"),
        controller: Some(PathBuf::from("true")),
    };
    let client = http::client().unwrap();
    for kind in ["symbolic", "hard"] {
        // A run folder that an earlier run made.
        let dir = root.path().join(format!("run-{kind}"));
        own_run_folder(&dir).unwrap();
        let spec = dir.join(SPEC_FILE);
        match kind {
            "symbolic" => symlink(&source, &spec).unwrap(),
            _ => fs::hard_link(&source, &spec).unwrap(),
        }
        let Err(ended) = Bed::start(&only, &programs, &dir, &client).await else {
            panic!("{kind}: a stand-in worker came up");
        };
        let ended = format!("{ended:#}");
        assert!(ended.starts_with("worker-only ended: "), "{kind}: {ended}");
        assert!(!spec.is_symlink(), "{kind}");
        assert_eq!(
            fs::read_to_string(&spec).unwrap(),
            "apiVersion: smg.policy/v1\n",
            "{kind}"
        );
        // The run folder's spec is a file of its own: other bytes written
        // there leave the cell's spec as it was.
        fs::write(&spec, "changed\n").unwrap();
        assert_eq!(
            fs::read_to_string(&source).unwrap(),
            "apiVersion: smg.policy/v1\n",
            "{kind}"
        );
    }
}

/// A cell's spec that is a link to a file in another folder, and a run
/// folder that is another path to that folder: the run folder's spec entry
/// is the file the cell's spec leads to. Removing it would leave the cell
/// with no spec, so the start is refused and the file is whole.
#[tokio::test]
async fn a_bed_is_refused_where_the_run_folders_spec_is_the_file_the_cells_spec_leads_to() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let (own, shared) = (root.path().join("cells/only"), root.path().join("shared"));
    fs::create_dir_all(&own).unwrap();
    fs::create_dir_all(&shared).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(own.join(cell::CELL_FILE), cell_file).unwrap();
    let target = shared.join(SPEC_FILE);
    fs::write(&target, "apiVersion: smg.policy/v1\n").unwrap();
    symlink(&target, own.join(SPEC_FILE)).unwrap();
    let only = cell::load(&own, &own).unwrap();
    let programs = Programs {
        gateway: PathBuf::from("true"),
        mock_worker: PathBuf::from("true"),
        controller: Some(PathBuf::from("true")),
    };
    let client = http::client().unwrap();
    let run = root.path().join("run");
    symlink(&shared, &run).unwrap();
    let Err(refused) = Bed::start(&only, &programs, &run, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(format!("{refused:#}"), not_made_by_a_run(&run));
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!shared.join("worker-only.log").exists());
}

/// As above, with a folder that holds the marker of a run folder: the
/// start reads the spec before it makes way, so the file the cell's spec
/// leads to holds the same bytes after the start, whatever the start ends in.
#[tokio::test]
async fn a_marked_run_folder_that_holds_the_file_the_cells_spec_leads_to_keeps_that_file() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let shared = root.path().join("shared");
    own_run_folder(&shared).unwrap();
    let target = shared.join(SPEC_FILE);
    fs::write(&target, "apiVersion: smg.policy/v1\n").unwrap();
    let own = root.path().join("cells/only");
    fs::create_dir_all(&own).unwrap();
    symlink(&target, own.join(SPEC_FILE)).unwrap();
    let only = cell_in(&own, "");
    let run = root.path().join("run");
    symlink(&shared, &run).unwrap();
    let client = http::client().unwrap();
    let _ = Bed::start(&only, &stand_ins(), &run, &client).await;
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
}

#[tokio::test]
async fn a_cell_changed_past_its_check_starts_no_program() {
    let root = tempfile::tempdir().unwrap();
    let mut only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let cell::Step::Send(send) = &mut only.cell.script[0] else {
        panic!("the first step is a send");
    };
    send.at_once = cell::AtOnce::AtMost(1);
    let dir = root.path().join("run");
    let client = http::client().unwrap();
    let Err(refused) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(
        format!("{refused:#}"),
        "step 1 of the script: `send.at_once` as a number is not supported yet"
    );
    assert!(!dir.exists());
}

#[tokio::test]
async fn an_invalid_selected_cell_leaves_all_run_folders_untouched() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let first = cell_in(&cells.join("first"), "first spec");
    let mut changed = cell_in(&cells.join("changed"), "new spec");
    changed.cell.controller = Some(None);
    let cells = vec![first, changed];
    let out = root.path().join("run");
    let mut previous = Vec::new();
    for cell in &cells {
        let dir = out.join(&cell.name);
        own_run_folder(&dir).unwrap();
        for file in ["seen.json", SPEC_FILE, "gateway.log", "worker-only.log"] {
            let path = dir.join(file);
            let text = format!("old {file} of {}", cell.name);
            fs::write(&path, &text).unwrap();
            previous.push((path, text));
        }
    }
    let fresh = root.path().join("fresh");
    let settings = |out: &Path| suite::Settings {
        programs: stand_ins(),
        out: out.to_path_buf(),
        jobs: 1,
    };
    for (folder, names) in [
        (&out, vec!["changed".to_string()]),
        (&out, vec![]),
        (&fresh, vec![]),
    ] {
        let refused = suite::run(cells.clone(), &names, settings(folder)).await;
        for (path, text) in &previous {
            let saved = fs::read_to_string(path);
            assert_eq!(saved.as_ref().ok(), Some(text), "{}", path.display());
        }
        assert!(!fresh.exists());
        assert_eq!(
            format!("{:#}", refused.unwrap_err()),
            "the cell changed: `controller` is null: name its replica, or leave the key out"
        );
    }
    let ran = suite::run(cells, &["first".to_string()], settings(&out))
        .await
        .unwrap();
    assert_eq!(ran.len(), 1);
    assert_eq!(ran[0].name, "first");
}

/// A cell of one worker in the folder `dir`, with `spec` as its spec's
/// text, read as the cells folder's only cell.
fn cell_in(dir: &Path, spec: &str) -> Loaded {
    fs::create_dir_all(dir).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(dir.join(cell::CELL_FILE), cell_file).unwrap();
    if !dir.join(SPEC_FILE).is_symlink() {
        fs::write(dir.join(SPEC_FILE), spec).unwrap();
    }
    cell::load(dir, dir).unwrap()
}

/// Stand-in programs that end at once: a start that gets past its run
/// folder fails at its first worker.
fn stand_ins() -> Programs {
    Programs {
        gateway: PathBuf::from("true"),
        mock_worker: PathBuf::from("true"),
        controller: Some(PathBuf::from("true")),
    }
}

/// The refusal of a run folder that no run made.
pub(crate) fn not_made_by_a_run(dir: &Path) -> String {
    format!(
        "the run folder {} holds files that no run of the harness made: name an empty \
         folder, or one that an earlier run made",
        dir.display()
    )
}

/// A cell's spec that leads through a link in a folder to a file in
/// another, and a run folder that is another path to the middle folder: a
/// run would remove the middle link, and the cell would have no spec.
#[tokio::test]
async fn a_run_folder_that_is_another_path_to_a_folder_on_the_specs_link_chain_is_refused() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let (middle, last) = (root.path().join("a"), root.path().join("b"));
    fs::create_dir_all(&middle).unwrap();
    fs::create_dir_all(&last).unwrap();
    fs::write(last.join("real.yaml"), "apiVersion: smg.policy/v1\n").unwrap();
    symlink(last.join("real.yaml"), middle.join(SPEC_FILE)).unwrap();
    let own = root.path().join("cells/only");
    fs::create_dir_all(&own).unwrap();
    symlink(middle.join(SPEC_FILE), own.join(SPEC_FILE)).unwrap();
    let only = cell_in(&own, "");
    let run = root.path().join("run");
    symlink(&middle, &run).unwrap();
    let client = http::client().unwrap();
    let Err(refused) = Bed::start(&only, &stand_ins(), &run, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(format!("{refused:#}"), not_made_by_a_run(&run));
    assert!(middle.join(SPEC_FILE).is_symlink());
    assert_eq!(
        fs::read_to_string(own.join(SPEC_FILE)).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
}

/// A run folder that is a link to another cell's folder: a run would write
/// its spec over that cell's spec.
#[tokio::test]
async fn a_run_folder_that_is_another_cells_folder_is_refused_and_that_spec_is_whole() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let other = root.path().join("cells/other");
    cell_in(&other, "kind: other\n");
    let run = root.path().join("run");
    symlink(&other, &run).unwrap();
    let client = http::client().unwrap();
    let Err(refused) = Bed::start(&only, &stand_ins(), &run, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(format!("{refused:#}"), not_made_by_a_run(&run));
    assert_eq!(
        fs::read_to_string(other.join(SPEC_FILE)).unwrap(),
        "kind: other\n"
    );
    assert!(!other.join("worker-only.log").exists());
}

/// A folder that holds files and no marker is no run folder of the
/// harness: the start is refused and nothing in it is removed or written.
/// Nor does a marker count that is a link: a plain file alone is one.
#[tokio::test]
async fn a_folder_with_files_and_no_marker_is_refused_and_left_as_it_is() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let dir = root.path().join("mine");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("notes.txt"), "mine").unwrap();
    fs::write(dir.join(SPEC_FILE), "kept").unwrap();
    let client = http::client().unwrap();
    let Err(refused) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(format!("{refused:#}"), not_made_by_a_run(&dir));
    let mut left: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    left.sort();
    assert_eq!(left, ["notes.txt", SPEC_FILE]);
    assert_eq!(fs::read_to_string(dir.join(SPEC_FILE)).unwrap(), "kept");

    // A marker that is a link to a plain file.
    fs::write(root.path().join("marker"), "").unwrap();
    symlink(root.path().join("marker"), dir.join(RUN_MARKER)).unwrap();
    let refused = format!("{:#}", own_run_folder(&dir).unwrap_err());
    assert_eq!(refused, not_made_by_a_run(&dir));
}

/// A run folder the harness made is its own on the next run as well: a
/// second start there gets past the folder, as the first did.
#[tokio::test]
async fn a_second_run_into_the_same_run_folder_starts_again() {
    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let dir = root.path().join("run");
    let client = http::client().unwrap();
    for start in ["first", "second"] {
        let Err(ended) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
            panic!("{start}: a stand-in worker came up");
        };
        let ended = format!("{ended:#}");
        assert!(ended.starts_with("worker-only ended: "), "{start}: {ended}");
        assert!(dir.join("worker-only.log").is_file(), "{start}");
    }
}

#[tokio::test]
async fn a_program_that_lives_on_without_its_port_ends_the_wait_at_once() {
    let dir = tempfile::tempdir().unwrap();
    // A program that runs on, and whose log says its port was taken.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, dir.path())
        .await
        .unwrap();
    fs::write(
        dir.path().join("worker-a.log"),
        "admin bind 127.0.0.1:7 failed: Address already in use (os error 98)\n",
    )
    .unwrap();
    // A server of the test's own that hangs up on every request: without
    // the log's line the wait would last the bed's whole time to come up.
    let client = http::client().unwrap();
    let start = Instant::now();
    let url = format!("{}/admin/health", hanging_up(""));
    let deadline = Instant::now() + START_TIMEOUT;
    let waited = bed.until_ready(&client, &url, deadline, |_| true).await;
    let taken = format!("{:#}", waited.unwrap_err());
    assert!(
        taken.starts_with("worker-a found a port taken (Address already in use)"),
        "{taken}"
    );
    assert!(start.elapsed() < START_TIMEOUT / 2, "{:?}", start.elapsed());
    bed.stop().await;
}

/// A program of a bed is handed no proxy setting, and none of the settings
/// by which a gateway asks its callers for a key or a token: a gateway that
/// took one would shut its worker list to the harness. The program here
/// prints what it was handed, of an environment that holds those fifteen
/// and one more alone.
#[tokio::test]
async fn a_program_is_handed_no_proxy_and_no_gateway_key_of_the_environment() {
    let names = [
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "SMG_API_KEY",
        "SMG_API_KEY_FILE",
        "SMG_TENANT_API_KEYS",
        "SMG_TENANT_API_KEYS_FILE",
        "CONTROL_PLANE_API_KEYS",
        "CONTROL_PLANE_API_KEYS_FILE",
        "JWT_ISSUER",
        "JWT_AUDIENCE",
        "JWT_JWKS_URI",
    ];
    let dir = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[]);
    let mut printer = Command::new("/usr/bin/env");
    printer.env_clear().env("KEPT", "c");
    printer.envs(names.map(|name| (name, "a")));
    bed.spawn("gateway".to_string(), printer, dir.path())
        .await
        .unwrap();
    bed.programs[0].child.wait().await.unwrap();
    let handed = fs::read_to_string(dir.path().join("gateway.log")).unwrap();
    let mut handed: Vec<&str> = handed.lines().collect();
    handed.sort_unstable();
    let own = format!("TOKIO_WORKER_THREADS={RUNTIME_THREADS}");
    assert_eq!(handed, ["KEPT=c", own.as_str()]);
}

/// A program is handed on by the whole path of the file that stands, with
/// a link on its way followed, and a folder is no program. A bare name is
/// read in the folder the harness runs in and never on the search path: no
/// file `sh` stands where a test runs.
#[test]
fn a_program_is_named_by_the_whole_path_of_its_file() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kept");
    fs::write(&file, "").unwrap();
    let named = dir.path().join("named");
    symlink(&file, &named).unwrap();
    assert_eq!(program(&named).unwrap(), file.canonicalize().unwrap());
    assert!(program(dir.path()).is_err(), "a folder");
    assert!(
        program(Path::new("sh")).is_err(),
        "a name of the search path"
    );
}

/// The harness's client follows no redirect: a cell reads the answer of the
/// program it asked, the place that answer names with it, and no request
/// of it goes to that place. The server here answers a second request 200.
#[tokio::test]
async fn the_client_follows_no_redirect() {
    let address = writing(|number| match number {
        0 => "HTTP/1.1 302 Found\r\nlocation: /next\r\ncontent-length: 0\r\n\r\n".to_string(),
        _ => "HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n".to_string(),
    });
    let client = http::client().unwrap();
    let answer = client.get(&address).send().await.unwrap();
    assert_eq!(answer.status(), 302);
    assert_eq!(answer.headers()["location"], "/next");
}

/// A probe whose healthy answer comes after the bed's deadline does not
/// bring the bed up: the wait ends at the deadline.
#[tokio::test]
async fn a_healthy_answer_that_comes_after_the_deadline_does_not_bring_the_bed_up() {
    let late = writing(|_| {
        thread::sleep(Duration::from_millis(1500));
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    let mut bed = bed_of(&[]);
    let client = http::client().unwrap();
    let start = Instant::now();
    let deadline = start + Duration::from_millis(300);
    let waited = bed.until_ready(&client, &late, deadline, |_| true).await;
    let Err(late) = waited else {
        panic!("the bed came up {:?} after its start", start.elapsed());
    };
    let late = format!("{late:#}");
    assert!(late.starts_with("the bed was not up within"), "{late}");
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "{:?}",
        start.elapsed()
    );
}

/// A spec over the size the gateway reads is refused at load, before any
/// run folder is touched: what an earlier run left there, its spec's copy
/// and its logs, stays as it was, since no start of this run begins.
#[test]
fn a_spec_over_the_size_the_gateway_reads_is_refused_before_any_file_is_touched() {
    let root = tempfile::tempdir().unwrap();
    let spec = format!("apiVersion: smg.policy/v1\n#{}\n", "x".repeat(128 * 1024));
    let cells = root.path().join("cells/only");
    cell_in(&cells, "apiVersion: smg.policy/v1\n");
    fs::write(cells.join(SPEC_FILE), spec).unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    fs::write(dir.join(SPEC_FILE), "earlier\n").unwrap();
    fs::write(dir.join("gateway.log"), "an earlier run\n").unwrap();
    let refused = format!("{:#}", cell::load(&cells, &cells).unwrap_err());
    assert!(refused.contains("over 131072 bytes"), "{refused}");
    let read = |file: &str| fs::read_to_string(dir.join(file)).unwrap();
    assert_eq!(read(SPEC_FILE), "earlier\n");
    assert_eq!(read("gateway.log"), "an earlier run\n");
}

/// What a run writes under a folder a user named is its owner's alone,
/// whatever the umask and whatever the source's own mode: the run folder,
/// its marker, the spec's copy and every log.
#[tokio::test]
async fn what_a_run_writes_is_open_to_its_owner_alone() {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let source = only.spec();
    fs::set_permissions(&source, fs::Permissions::from_mode(0o644)).unwrap();
    let dir = root.path().join("out/run");
    let client = http::client().unwrap();
    let Err(_) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("a stand-in worker came up");
    };
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode();
    for folder in [root.path().join("out"), dir.clone()] {
        assert_eq!(mode(&folder) & 0o077, 0, "{}", folder.display());
    }
    for file in [RUN_MARKER, SPEC_FILE, "worker-only.log"] {
        assert_eq!(mode(&dir.join(file)) & 0o077, 0, "{file}");
    }
}

/// A run's start removes every log an earlier run of the cell left, so a
/// start that fails before the gateway shows no older gateway log.
#[tokio::test]
async fn a_start_removes_the_logs_an_earlier_run_left() {
    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    fs::write(dir.join("gateway.log"), "an earlier run\n").unwrap();
    let client = http::client().unwrap();
    let Err(_) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("a stand-in worker came up");
    };
    assert!(!dir.join("gateway.log").exists());
}

/// A start whose time is up tries no more, whatever its failure says.
#[test]
fn a_start_is_tried_again_for_a_taken_port_while_its_time_lasts() {
    let taken = anyhow!("worker-a found a port taken ({PORT_TAKEN})");
    let later = Instant::now() + START_TIMEOUT;
    assert!(try_again(&taken, 1, later));
    assert!(!try_again(&taken, START_TRIES, later));
    assert!(!try_again(&anyhow!("worker-a ended"), 1, later));
    assert!(!try_again(&taken, 1, Instant::now()));
}

/// A program file of the test's own that runs the shell `script`.
fn script_file(dir: &Path, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let file = dir.join("stand-in");
    fs::write(&file, format!("#!/bin/sh\n{script}\n")).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
    file
}

/// The port that follows `flag` among a program's words.
fn port_after(words: &str, flag: &str) -> u16 {
    let mut words = words.split_whitespace();
    words.find(|word| *word == flag).unwrap();
    words.next().unwrap().parse().unwrap()
}

/// Another process takes the worker's port before the worker binds it: the
/// bind fails, and the bed starts again on new ports.
#[tokio::test]
async fn a_bed_whose_port_was_taken_before_its_worker_bound_it_starts_on_its_second_try() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use tokio::sync::mpsc;

    let root = tempfile::tempdir().unwrap();
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let dir = root.path().join("run");
    // Every port for both tries is bound up front so no other process can take one.
    let g1 = TcpListener::bind((HOST, 0)).unwrap();
    let gm1 = TcpListener::bind((HOST, 0)).unwrap();
    let taken = TcpListener::bind((HOST, 0)).unwrap();
    let taken_port = taken.local_addr().unwrap().port();
    let wa1 = port_of(&hanging_up(""));
    let w2 = port_of(&serving(|_| json!({})));
    let ops = json!({ "workers": [{ "worker": format!("http:{w2}") }] });
    let worker_ready = Arc::new(AtomicBool::new(false));
    let ready = Arc::clone(&worker_ready);
    let wa2 = port_of(&writing(move |_| {
        if ready.load(Ordering::Acquire) {
            json_answer(&ops)
        } else {
            String::new()
        }
    }));
    let url = format!("http://{HOST}:{w2}");
    let list = json!({ "workers": [{ "url": url, "is_healthy": true }] });
    let gateway_ready = Arc::new(AtomicBool::new(false));
    let ready = Arc::clone(&gateway_ready);
    let g2 = port_of(&writing(move |_| {
        if ready.load(Ordering::Acquire) {
            json_answer(&list)
        } else {
            String::new()
        }
    }));
    let gm2 = TcpListener::bind((HOST, 0)).unwrap();
    let source = ports::preset([
        g1.local_addr().unwrap().port(),
        gm1.local_addr().unwrap().port(),
        taken_port,
        wa1,
        g2,
        gm2.local_addr().unwrap().port(),
        w2,
        wa2,
    ]);
    // Each program sends its words to a pipe and lives on: the test checks the
    // ports those words name, then lets the matching pre-bound server answer.
    let started = root.path().join("started");
    let made = std::process::Command::new("mkfifo").arg(&started).status();
    assert!(made.unwrap().success());
    let script = format!("echo \"$*\" >> '{}'\nexec sleep 60", started.display());
    let stand_in = script_file(root.path(), &script);
    let programs = Programs {
        gateway: stand_in.clone(),
        mock_worker: stand_in.clone(),
        controller: Some(stand_in),
    };
    // Three programs start: a worker on each try, then the gateway.
    let (sent, mut words) = mpsc::unbounded_channel();
    let reader = thread::spawn(move || {
        let mut read = 0;
        while read < 3 {
            for line in fs::read_to_string(&started).unwrap().lines() {
                sent.send(line.to_string()).unwrap();
                read += 1;
            }
        }
    });
    let log = dir.join("worker-only.log");
    let play = async {
        let first = words.recv().await.unwrap();
        assert_eq!(port_after(&first, "--http-base-port"), taken_port);
        let refused = TcpListener::bind((HOST, taken_port)).unwrap_err();
        let mut worker_log = fs::OpenOptions::new().append(true).open(&log).unwrap();
        writeln!(
            worker_log,
            "http bind {HOST}:{taken_port} failed: {refused}"
        )
        .unwrap();
        let second = words.recv().await.unwrap();
        assert_eq!(port_after(&second, "--http-base-port"), w2);
        assert_eq!(port_after(&second, "--admin-port"), wa2);
        worker_ready.store(true, Ordering::Release);
        let gateway = words.recv().await.unwrap();
        assert_eq!(port_after(&gateway, "--port"), g2);
        gateway_ready.store(true, Ordering::Release);
    };
    let client = http::client().unwrap();
    let start = Bed::start_from(&only, &programs, &dir, &client, &source);
    tokio::pin!(start);
    tokio::select! {
        biased;
        () = play => {}
        ended = &mut start => match ended {
            Ok(_) => panic!("the bed came up on its first try"),
            Err(error) => panic!("{error:#}"),
        },
    }
    let bed = start.await.unwrap();
    assert_eq!(bed.workers[0].url, url);
    assert_ne!(url, format!("http://{}", taken.local_addr().unwrap()));
    bed.stop().await;
    drop((g1, gm1, gm2, taken));
    reader.join().unwrap();
}

/// How a stand-in program of a bed stands when the bed looks at it.
enum StandIn {
    Running,
    Ended,
    RunningOnATakenPort,
    EndedOfATakenPort,
}

/// A bed's named programs, the first words of the failure they make, if
/// any, and whether the start is tried again for it.
struct Standing {
    programs: &'static [(&'static str, StandIn)],
    failure: Option<&'static str>,
    tried_again: bool,
}

const STANDINGS: &[Standing] = &[
    Standing {
        programs: &[("worker-a", StandIn::Running)],
        failure: None,
        tried_again: false,
    },
    Standing {
        programs: &[("worker-a", StandIn::Ended)],
        failure: Some("worker-a ended"),
        tried_again: false,
    },
    Standing {
        programs: &[("worker-a", StandIn::RunningOnATakenPort)],
        failure: Some("worker-a found a port taken"),
        tried_again: true,
    },
    Standing {
        programs: &[("worker-a", StandIn::EndedOfATakenPort)],
        failure: Some("worker-a found a port taken"),
        tried_again: true,
    },
    Standing {
        programs: &[
            ("worker-a", StandIn::Ended),
            ("worker-b", StandIn::RunningOnATakenPort),
        ],
        failure: Some("worker-a ended"),
        tried_again: false,
    },
    Standing {
        programs: &[
            ("worker-b", StandIn::RunningOnATakenPort),
            ("worker-a", StandIn::Ended),
        ],
        failure: Some("worker-a ended"),
        tried_again: false,
    },
    Standing {
        programs: &[
            ("worker-a", StandIn::EndedOfATakenPort),
            ("worker-b", StandIn::Ended),
        ],
        failure: Some("worker-b ended"),
        tried_again: false,
    },
    Standing {
        programs: &[
            ("worker-a", StandIn::Running),
            ("worker-b", StandIn::EndedOfATakenPort),
        ],
        failure: Some("worker-b found a port taken"),
        tried_again: true,
    },
    Standing {
        programs: &[
            ("worker-a", StandIn::RunningOnATakenPort),
            ("worker-b", StandIn::EndedOfATakenPort),
        ],
        failure: Some("worker-b found a port taken"),
        tried_again: true,
    },
];

/// A start is tried again only where every program that ended names a taken
/// port in its own log, however long that log ran on after the line.
#[tokio::test]
async fn a_bed_is_started_again_only_where_each_end_is_of_a_taken_port() {
    let client = http::client().unwrap();
    let later = Instant::now() + START_TIMEOUT;
    let hangs_up = hanging_up("");
    for (row, standing) in STANDINGS.iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let mut bed = bed_of(&[]);
        for (name, stand_in) in standing.programs {
            let ends = matches!(stand_in, StandIn::Ended | StandIn::EndedOfATakenPort);
            let mut command = Command::new(if ends { "true" } else { "sleep" });
            if !ends {
                command.arg("30");
            }
            bed.spawn((*name).to_string(), command, dir.path())
                .await
                .unwrap();
            let mut log = format!("{name} log\n");
            if matches!(
                stand_in,
                StandIn::RunningOnATakenPort | StandIn::EndedOfATakenPort
            ) {
                log.push_str(&format!("http bind {HOST}:1 failed: {PORT_TAKEN}\n"));
            }
            for line in 1..=30 {
                log.push_str(&format!("line {line}\n"));
            }
            fs::write(dir.path().join(format!("{name}.log")), log).unwrap();
            if ends {
                bed.programs.last_mut().unwrap().child.wait().await.unwrap();
            }
        }
        // A wait on a server that hangs up at once ends only on a failure.
        let stood = match standing.failure {
            Some(_) => bed.until_ready(&client, &hangs_up, later, |_| false).await,
            None => bed.standing(),
        };
        match (standing.failure, &stood) {
            (None, Ok(())) => {}
            (Some(first), Err(error)) => {
                let text = format!("{error:#}");
                assert!(text.starts_with(first), "row {row}: {text}");
                let again = try_again(error, 1, later);
                assert_eq!(again, standing.tried_again, "row {row}: {text}");
            }
            _ => panic!("row {row}: {stood:?}"),
        }
        bed.stop().await;
    }
}

/// A publish writes through a file of its own: a file at any other name
/// beside the target, one a user left at a partial file's name too, is
/// left alone, and a publish that fails leaves no file of its own behind.
#[test]
fn a_publish_touches_no_file_but_its_own_and_its_target() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    fs::write(dir.join(".spec.yaml.partial"), "the user's own\n").unwrap();
    files::publish(&dir.join(SPEC_FILE), b"new\n").unwrap();
    assert_eq!(fs::read_to_string(dir.join(SPEC_FILE)).unwrap(), "new\n");
    let names = || -> BTreeSet<String> {
        fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(
        names(),
        BTreeSet::from([".spec.yaml.partial".to_string(), SPEC_FILE.to_string()])
    );
    assert_eq!(
        fs::read_to_string(dir.join(".spec.yaml.partial")).unwrap(),
        "the user's own\n"
    );
    // A folder in the target's place makes the rename fail.
    fs::create_dir(dir.join("taken")).unwrap();
    fs::write(dir.join("taken/inside"), "").unwrap();
    files::publish(&dir.join("taken"), b"new\n").unwrap_err();
    assert_eq!(names().len(), 3, "{:?}", names());
}

/// A start reads the spec whole before it touches the run folder: a spec
/// that is a link to a log the start removes is still copied as it was.
#[tokio::test]
async fn a_spec_read_through_a_log_of_the_run_folder_is_copied_whole() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    let spec = "apiVersion: smg.policy/v1\n";
    fs::write(dir.join("gateway.log"), spec).unwrap();
    let cells = root.path().join("cells/only");
    fs::create_dir_all(&cells).unwrap();
    symlink(dir.join("gateway.log"), cells.join(SPEC_FILE)).unwrap();
    let only = cell_in(&cells, spec);
    let client = http::client().unwrap();
    let Err(failed) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("a stand-in worker came up");
    };
    assert!(!format!("{failed:#}").contains("the spec of"), "{failed:#}");
    assert_eq!(fs::read_to_string(dir.join(SPEC_FILE)).unwrap(), spec);
}

/// A log that is no file, a pipe here, is read as empty at once: a pipe's
/// open would wait for a writer.
#[test]
fn a_log_that_is_a_pipe_is_read_without_a_wait() {
    use std::{process::Command, sync::mpsc, thread, time::Duration};

    let root = tempfile::tempdir().unwrap();
    let log = root.path().join("gateway.log");
    assert!(Command::new("mkfifo").arg(&log).status().unwrap().success());
    let (sent, read) = mpsc::channel();
    thread::spawn(move || sent.send((files::log_end(&log), files::log_holds(&log, "x"))));
    let read = read.recv_timeout(Duration::from_secs(5));
    assert_eq!(
        read.expect("the read waited on the pipe"),
        (String::new(), false)
    );
}

/// A folder or a device where a file is read is refused before it is opened.
#[test]
fn a_folder_or_a_device_is_not_read_as_a_file() {
    let root = tempfile::tempdir().unwrap();
    for path in [root.path(), Path::new("/dev/null")] {
        let refused = format!("{:#}", files::read_document(path).unwrap_err());
        assert!(refused.ends_with("is no file"), "{refused}");
    }
}

/// A folder or a device that was opened, as one swapped in after the look
/// at the path would be, is refused by what was opened.
#[test]
fn an_open_folder_or_device_is_no_file() {
    let root = tempfile::tempdir().unwrap();
    for path in [root.path(), Path::new("/dev/null")] {
        let opened = fs::File::open(path).unwrap();
        let refused = files::a_file(opened, path).unwrap_err().to_string();
        assert!(refused.ends_with("is no file"), "{refused}");
    }
}

/// A pipe that stands where a file is read is refused unopened: a writer
/// waiting on its open stays waiting, as if the harness had not looked.
#[test]
fn a_pipe_that_stands_there_is_not_opened() {
    use std::{os::unix::fs::OpenOptionsExt, process::Command, sync::mpsc, thread, time::Duration};

    let root = tempfile::tempdir().unwrap();
    let pipe = root.path().join("spec.yaml");
    assert!(Command::new("mkfifo")
        .arg(&pipe)
        .status()
        .unwrap()
        .success());
    let (sent, opened) = mpsc::channel();
    let writing = pipe.clone();
    thread::spawn(move || sent.send(fs::OpenOptions::new().write(true).open(writing).is_ok()));
    thread::sleep(Duration::from_millis(100));
    let refused = format!("{:#}", files::read_document(&pipe).unwrap_err());
    assert!(refused.ends_with("is no file"), "{refused}");
    let woken = opened.recv_timeout(Duration::from_millis(500));
    // A reader of the test's own, which does not wait, lets a writer still waiting go.
    let _reader = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(&pipe)
        .unwrap();
    assert!(woken.is_err(), "the refusal opened the pipe");
}

/// A cell of these words of its topology, read without the check: it
/// refuses the ones no cell may write yet.
fn stating(words: &str) -> Loaded {
    let text = format!(
        "shows: A cell.\n{words}\nscript: [{{ send: {{ as: one }} }}]\n\
         expect: [{{ answers: {{ of: one, status: 200 }} }}]\n"
    );
    Loaded {
        name: "only".to_string(),
        dir: PathBuf::from("cells/only"),
        cell: serde_yaml::from_str(&text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    }
}

/// The names of the programs a bed has started, in the order it did.
fn started(bed: &Bed) -> Vec<&str> {
    let names = bed.programs.iter();
    names.map(|program| program.name.as_str()).collect()
}

/// Each stand-in ends at once, so a start fails at the first program it
/// waits for, and the logs in its run folder are of the programs it had
/// started: the workers ahead of the controller, the controller ahead of the
/// gateways, the gateways in the cell's order, and no worker stated for later.
#[tokio::test]
async fn a_bed_starts_its_workers_then_its_controller_then_its_gateways() {
    let later = "{ name: c, joins: later }";
    let controller = "controller: { replicas: [lead] }";
    let cases = [
        (
            format!("gateways: [g1, g2]\nworkers: [{{ name: a }}, {later}]"),
            "worker-a ended: ",
            vec!["worker-a.log"],
        ),
        (
            format!("{controller}\nworkers: [{{ name: a }}]"),
            "worker-a ended: ",
            vec!["worker-a.log"],
        ),
        (
            format!("{controller}\nworkers: [{later}]"),
            "lead ended: ",
            vec!["lead.log"],
        ),
        (
            format!("gateways: [g1, g2]\nworkers: [{later}]"),
            "the gateway starts with no worker",
            vec![],
        ),
    ];
    let client = http::client().unwrap();
    for (words, failure, logs) in cases {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("run");
        let cell = stating(&words);
        let Err(failed) = Bed::start_checked(&cell, &stand_ins(), &dir, &client).await else {
            panic!("{words}: the stand-ins came up");
        };
        let failed = format!("{failed:#}");
        assert!(failed.starts_with(failure), "{words}: {failed}");
        let mut left: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".log"))
            .collect();
        left.sort();
        assert_eq!(left, logs, "{words}");
    }
}

/// A program file of the test's own that lives on, whatever its words.
fn living(dir: &Path) -> PathBuf {
    stand_in(dir, "exec sleep 60")
}

/// A program file of the test's own in `dir`: each start writes a line into
/// `stand-in.tries`, then does what `does` says.
fn stand_in(dir: &Path, does: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let file = dir.join("stand-in");
    let script = format!("#!/bin/sh\necho try >> \"$0.tries\"\n{does}\n");
    fs::write(&file, script).unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
    file
}

/// Two gateways, a worker and a worker stated for later, as stand-ins that
/// live on, with servers of the test's own on their ports: the bed is up
/// with no word of the later worker, and starts it when told.
#[tokio::test]
async fn a_bed_of_two_gateways_starts_its_later_worker_when_told() {
    use std::sync::{Arc, Mutex, OnceLock};

    let root = tempfile::tempdir().unwrap();
    let cell =
        stating("gateways: [g1, g2]\nworkers: [{ name: a }, { name: c, joins: later }]").cell;
    // Every server answers as a worker's admin API and as a gateway's worker
    // list from its second request on, and notes each request by its place.
    let list = Arc::new(OnceLock::new());
    let asked = Arc::new(Mutex::new(Vec::new()));
    let numbers: Vec<u16> = (0..Topology::ports(&cell))
        .map(|at| {
            let (list, asked) = (Arc::clone(&list), Arc::clone(&asked));
            port_of(&serving(move |number| {
                asked.lock().unwrap().push(at);
                let list = list.get().filter(|_| number > 0);
                list.cloned().unwrap_or_default()
            }))
        })
        .collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    let gateways = topology.gateways.clone();
    let url = |place: &WorkerPlace| format!("http://{HOST}:{}", place.ports.0);
    let (a, c) = (url(&topology.workers[0]), url(&topology.later[0]));
    let listeners = [&topology.workers[0], &topology.later[0]];
    let [at_a, at_c] = listeners.map(|place| format!("http:{}", place.ports.0));
    let healthy = serde_json::json!({ "workers": [
        { "url": a, "is_healthy": true, "worker": at_a },
        { "worker": at_c },
    ] });
    list.set(healthy).unwrap();
    let mut bed = bed_of(&[]);
    bed.gateways.clear();
    bed.dir = root.path().to_path_buf();
    bed.paths.gateway = living(root.path());
    bed.paths.mock_worker = bed.paths.gateway.clone();
    let deadline = Instant::now() + START_TIMEOUT;
    bed.start_topology(topology, &cell, deadline).await.unwrap();

    assert_eq!(started(&bed), ["worker-a", "g1", "g2"]);
    // Each gateway was read on its own port until its list named the worker.
    for gateway in gateways {
        let asked = asked.lock().unwrap();
        let own = asked.iter().filter(|at| numbers[**at] == gateway.ports.0);
        assert_eq!(own.count(), 2, "{}", gateway.name);
    }
    assert_eq!(bed.gateway(None).unwrap(), bed.gateway(Some("g1")).unwrap());
    assert_ne!(bed.gateway(None).unwrap(), bed.gateway(Some("g2")).unwrap());
    assert!(bed.worker("a").is_ok() && bed.worker("c").is_err());

    bed.start_later("c").await.unwrap();
    assert_eq!(started(&bed), ["worker-a", "g1", "g2", "worker-c"]);
    assert_eq!(bed.worker("c").unwrap().url, c);
    assert!(root.path().join("worker-c.log").is_file());
    // A worker starts later once, and only where the cell states it so.
    for name in ["c", "a", "gone"] {
        let refused = bed.start_later(name).await.unwrap_err().to_string();
        let no_such = format!("the bed has no worker `{name}` that starts later");
        assert_eq!(refused, no_such);
    }
    bed.stop().await;
}

/// The gateway's name here leads to `kept.log` beside the run folder.
#[tokio::test]
async fn a_start_removes_no_file_that_a_program_name_leads_to_out_of_the_run_folder() {
    let root = tempfile::tempdir().unwrap();
    let kept = root.path().join("kept.log");
    fs::write(&kept, "kept").unwrap();
    let cell = stating("gateways: [../kept]\nworkers: [{ name: a }]");
    let client = http::client().unwrap();
    let dir = root.path().join("run");
    let Err(refused) = Bed::start_checked(&cell, &stand_ins(), &dir, &client).await else {
        panic!("the stand-ins came up");
    };
    assert_eq!(fs::read_to_string(&kept).ok().as_deref(), Some("kept"));
    assert_eq!(
        format!("{refused:#}"),
        "the program name `../kept` is not small letters, digits and dashes"
    );
}

/// The listeners here are no gateways: with no worker to list, nothing tells them from one.
#[tokio::test]
async fn no_gateway_starts_where_no_worker_has() {
    let root = tempfile::tempdir().unwrap();
    let cell = stating("workers: [{ name: c, joins: later }]").cell;
    let numbers: Vec<u16> = (0..Topology::ports(&cell))
        .map(|_| port_of(&serving(|_| Value::Null)))
        .collect();
    let topology = Topology::of(&cell, &numbers).unwrap();
    let mut bed = bed_of(&[]);
    bed.gateways.clear();
    bed.dir = root.path().to_path_buf();
    bed.paths.gateway = living(root.path());
    let deadline = Instant::now() + START_TIMEOUT;
    let started_up = bed.start_topology(topology, &cell, deadline).await;
    assert_eq!(
        started_up.map_err(|refused| refused.to_string()),
        Err(
            "the gateway starts with no worker: the bed tells its own gateway by the workers \
             it lists"
                .to_string()
        )
    );
    assert!(started(&bed).is_empty());
}

fn port_of(address: &str) -> u16 {
    address.rsplit(':').next().unwrap().parse().unwrap()
}

/// A 200 answer with `body`.
fn ok(body: &str) -> String {
    let length = body.len();
    format!("HTTP/1.1 200 OK\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n{body}")
}

/// What a mock worker's admin API answers once its listener has bound `port`.
fn listing(port: u16) -> String {
    ok(&format!(r#"{{"workers":[{{"worker":"http:{port}"}}]}}"#))
}

/// A test server's port that answers `answer` once `marker` exists, and hangs
/// up before.
fn answering_once(marker: PathBuf, answer: String) -> u16 {
    port_of(&writing(move |_| {
        if marker.exists() {
            answer.clone()
        } else {
            String::new()
        }
    }))
}

/// A bed in `root` whose worker `c` starts later as a stand-in that does
/// `does`, and the ports kept for it. A test server on each answers as the
/// worker and its admin API once the stand-in has written `stand-in.up`,
/// and hangs up before.
fn bed_with_a_later_worker(root: &Path, does: &str) -> (Bed, (u16, u16)) {
    let up = root.join("stand-in.up");
    let worker = answering_once(up.clone(), ok(""));
    let ports = (worker, answering_once(up, listing(worker)));
    let mut bed = bed_of(&[]);
    bed.gateways.clear();
    bed.dir = root.to_path_buf();
    bed.paths.mock_worker = stand_in(root, does);
    bed.later = vec![WorkerPlace {
        spec: serde_yaml::from_str("{ name: c, joins: later }").unwrap(),
        ports,
        bootstrap_port: None,
    }];
    (bed, ports)
}

/// How a later start ended and what it left of its bed.
#[derive(Debug, PartialEq)]
struct Left {
    /// `up`, or the first line of the failure.
    ended: String,
    workers: usize,
    programs: usize,
    later: usize,
    /// Whether the worker is kept for other ports than at first.
    moved: bool,
    tries: usize,
}

/// Each row: what the stand-in does, then how the start ended and what it left of its bed.
#[tokio::test]
async fn a_later_start_that_fails_leaves_its_bed_as_it_was_and_a_taken_port_moves_it() {
    let left = |ended: &str, started: usize, moved, tries| Left {
        ended: ended.to_string(),
        workers: started,
        programs: started,
        later: 1 - started,
        moved,
        tries,
    };
    let taken = "worker-c found a port taken (Address already in use)";
    let cases = [
        (": > \"$0.up\"; exec sleep 60", left("up", 1, false, 1)),
        (
            "exit 3",
            left("worker-c ended: exit status: 3", 0, false, 1),
        ),
        (
            "echo 'bind failed: Address already in use'; exec sleep 60",
            left(taken, 0, true, START_TRIES as usize),
        ),
    ];
    for (does, expected) in cases {
        let root = tempfile::tempdir().unwrap();
        let (mut bed, kept) = bed_with_a_later_worker(root.path(), does);
        let retry_ports: Vec<u16> = if expected.moved {
            (0..2 * (START_TRIES as usize - 1))
                .map(|_| port_of(&hanging_up("")))
                .collect()
        } else {
            Vec::new()
        };
        bed.ports = ports::preset(retry_ports).pick(0).unwrap();
        let ended = match bed.start_later("c").await {
            Ok(()) => "up".to_string(),
            Err(failed) => format!("{failed:#}").lines().take(1).collect(),
        };
        let tries = fs::read_to_string(root.path().join("stand-in.tries")).unwrap();
        let seen = Left {
            ended,
            workers: bed.workers.len(),
            programs: bed.programs.len(),
            later: bed.later.len(),
            moved: bed.later.iter().any(|place| place.ports != kept),
            tries: tries.lines().count(),
        };
        assert_eq!(seen, expected, "{does}");
        bed.stop().await;
    }
}

#[tokio::test]
async fn a_later_worker_whose_start_failed_starts_when_told_again() {
    let root = tempfile::tempdir().unwrap();
    let does = "[ -e \"$0.again\" ] || exit 3; : > \"$0.up\"; exec sleep 60";
    let (mut bed, kept) = bed_with_a_later_worker(root.path(), does);
    let failed = format!("{:#}", bed.start_later("c").await.unwrap_err());
    assert!(failed.starts_with("worker-c ended: "), "{failed}");
    fs::write(root.path().join("stand-in.again"), "").unwrap();
    bed.start_later("c").await.unwrap();
    assert_eq!(started(&bed), ["worker-c"]);
    let url = format!("http://{HOST}:{}", kept.0);
    assert_eq!(bed.worker("c").unwrap().url, url);
    bed.stop().await;
}

/// The stand-in finds a port taken at its first start. At its second it writes
/// its new ports and marks itself up, and pre-bound servers answer on them.
#[tokio::test]
async fn a_later_worker_that_found_a_port_taken_comes_up_on_new_ports() {
    let root = tempfile::tempdir().unwrap();
    let retry_up = root.path().join("stand-in.retry-up");
    let next_worker = answering_once(retry_up.clone(), ok(""));
    let next_admin = answering_once(retry_up, listing(next_worker));
    let does =
        "[ -e \"$0.again\" ] && { echo \"$4 $8\" > \"$0.ports\"; : > \"$0.retry-up\"; exec sleep 60; }\n\
                : > \"$0.again\"; echo 'bind failed: Address already in use'; exec sleep 60";
    let (mut bed, kept) = bed_with_a_later_worker(root.path(), does);
    bed.ports = ports::preset([next_worker, next_admin]).pick(0).unwrap();
    bed.start_later("c").await.unwrap();
    assert_eq!(started(&bed), ["worker-c"]);
    assert_eq!(
        bed.worker("c").unwrap().url,
        format!("http://{HOST}:{next_worker}")
    );
    assert_ne!(port_of(&bed.worker("c").unwrap().url), kept.0);
    let reported = fs::read_to_string(root.path().join("stand-in.ports")).unwrap();
    assert_eq!(reported.trim(), format!("{next_worker} {next_admin}"));
    let tries = fs::read_to_string(root.path().join("stand-in.tries")).unwrap();
    assert_eq!(tries.lines().count(), 2);
    bed.stop().await;
}

/// The start is dropped once its stand-in runs. The stand-in holds the only
/// writing end of a pipe, so the pipe's end shows that the stand-in ended.
#[tokio::test]
async fn a_later_start_that_is_given_up_leaves_no_program_and_its_bed_as_it_was() {
    use std::{process, time::Duration};

    use tokio::{sync::mpsc::unbounded_channel, time::timeout};

    let root = tempfile::tempdir().unwrap();
    let held = root.path().join("stand-in.held");
    let made = process::Command::new("mkfifo").arg(&held).status();
    assert!(made.unwrap().success());
    let (tell, mut told) = unbounded_channel();
    thread::spawn(move || {
        // The open waits for the stand-in's, and the read for its end.
        let pipe = fs::File::open(held);
        let _ = tell.send(());
        let _ = pipe.and_then(|mut pipe| pipe.read_to_end(&mut Vec::new()));
        let _ = tell.send(());
    });
    let (mut bed, _) = bed_with_a_later_worker(root.path(), "exec sleep 60 > \"$0.held\"");
    tokio::select! {
        biased;
        _ = told.recv() => {}
        ended = bed.start_later("c") => panic!("the start ended: {ended:?}"),
    }
    let left = (bed.workers.len(), bed.programs.len(), bed.later.len());
    assert_eq!(left, (0, 0, 1));
    let ended = timeout(Duration::from_secs(5), told.recv()).await;
    assert_eq!(ended, Ok(Some(())), "the stand-in lives on");
}

/// Each row: what the admin port answers first, then how often it is asked until the worker is up.
#[tokio::test]
async fn a_worker_is_up_once_its_admin_api_lists_its_listener() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let cases = [
        (None, 1),
        (Some("ok"), 2),
        (Some(r#"{"workers":[]}"#), 2),
        (Some(r#"{"workers":[{"worker":"http:1"}]}"#), 2),
    ];
    for (first, asks) in cases {
        let root = tempfile::tempdir().unwrap();
        let port = port_of(&writing(|_| ok("")));
        let asked = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&asked);
        let admin = writing(move |number| {
            count.fetch_add(1, Ordering::SeqCst);
            let first = first.filter(|_| number == 0);
            first.map_or_else(|| listing(port), ok)
        });
        let place = WorkerPlace {
            spec: serde_yaml::from_str("{ name: a }").unwrap(),
            ports: (port, port_of(&admin)),
            bootstrap_port: None,
        };
        let mut bed = bed_of(&[]);
        bed.dir = root.path().to_path_buf();
        bed.paths.mock_worker = living(root.path());
        let deadline = Instant::now() + START_TIMEOUT;
        let started = bed.start_workers(slice::from_ref(&place), deadline).await;
        started.unwrap();
        assert_eq!(asked.load(Ordering::SeqCst), asks, "{first:?}");
        bed.stop().await;
    }
}

#[tokio::test]
async fn each_program_writes_its_pid_file_and_removes_it_on_stop_or_drop() {
    use std::os::unix::fs::{symlink, PermissionsExt};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    let kept = root.path().join("kept.txt");
    fs::write(&kept, "kept").unwrap();
    symlink(&kept, dir.join("worker-a.pid")).unwrap();

    // `spawn` writes an owner-only pid file without following links; `stop` removes it.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, &dir)
        .await
        .unwrap();
    let pid_file = dir.join("worker-a.pid");
    let pid = bed.programs[0].child.id().unwrap();
    assert!(!pid_file.is_symlink());
    assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");
    assert_eq!(fs::read_to_string(&pid_file).unwrap(), format!("{pid}\n"));
    let mode = fs::metadata(&pid_file).unwrap().permissions().mode();
    assert_eq!(mode & 0o077, 0);
    bed.stop().await;
    assert!(!pid_file.exists());

    // Dropping a bed kills, reaps, and removes the pid file.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, &dir)
        .await
        .unwrap();
    assert!(pid_file.is_file());
    drop(bed);
    assert!(!pid_file.exists());

    // A start removes stale pid files left behind by an earlier killed run.
    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    fs::write(dir.join("gateway.pid"), format!("{}\n", i32::MAX)).unwrap();
    let client = http::client().unwrap();
    let Err(_) = Bed::start(&only, &stand_ins(), &dir, &client).await else {
        panic!("a stand-in worker came up");
    };
    assert!(!dir.join("gateway.pid").exists());
}

#[tokio::test]
async fn reaping_an_exited_program_in_all_alive_or_standing_removes_its_pid_file() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    let pid_file = dir.join("worker-a.pid");

    let mut bed = bed_of(&[]);
    bed.spawn("worker-a".to_string(), Command::new("true"), &dir)
        .await
        .unwrap();
    assert!(pid_file.is_file());
    let deadline = Instant::now() + Duration::from_secs(5);
    while bed.all_alive().is_ok() {
        assert!(Instant::now() < deadline, "exited program was not reaped");
        sleep(Duration::from_millis(5)).await;
    }
    assert!(
        !pid_file.exists(),
        "all_alive left pid file behind after reaping"
    );
    drop(bed);

    let mut bed = bed_of(&[]);
    bed.spawn("worker-a".to_string(), Command::new("true"), &dir)
        .await
        .unwrap();
    assert!(pid_file.is_file());
    let deadline = Instant::now() + Duration::from_secs(5);
    while bed.standing().is_ok() {
        assert!(Instant::now() < deadline, "exited program was not reaped");
        sleep(Duration::from_millis(5)).await;
    }
    assert!(
        !pid_file.exists(),
        "standing left pid file behind after reaping"
    );
    drop(bed);
}

#[tokio::test]
async fn reusing_a_run_folder_refuses_live_pid_files() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();
    let live_pid = std::process::id();
    let pid_file = dir.join("gateway.pid");
    fs::write(&pid_file, format!("{live_pid}\n")).unwrap();

    let only = cell_in(
        &root.path().join("cells/only"),
        "apiVersion: smg.policy/v1\n",
    );
    let client = http::client().unwrap();
    let error = format!(
        "{:#}",
        Bed::start(&only, &stand_ins(), &dir, &client)
            .await
            .err()
            .expect("Bed::start should refuse a live pid file")
    );
    assert!(
        error.contains(&live_pid.to_string()),
        "expected live pid in error, got: {error}"
    );
    assert_eq!(
        fs::read_to_string(&pid_file).unwrap(),
        format!("{live_pid}\n"),
        "Bed::start removed or overwrote live pid file"
    );

    let mut bed = bed_of(&[]);
    let spawn_err = format!(
        "{:#}",
        bed.spawn("gateway".to_string(), Command::new("true"), &dir)
            .await
            .unwrap_err()
    );
    assert!(
        spawn_err.contains(&live_pid.to_string()),
        "expected live pid in spawn error, got: {spawn_err}"
    );
    assert_eq!(
        fs::read_to_string(&pid_file).unwrap(),
        format!("{live_pid}\n"),
        "spawn removed or overwrote live pid file"
    );

    // An unparsable pid file is also refused rather than treated as stale.
    fs::write(&pid_file, "not-a-pid\n").unwrap();
    let corrupt_err = format!("{:#}", own_run_folder(&dir).unwrap_err());
    assert!(
        corrupt_err.contains("valid process id"),
        "expected invalid pid error, got: {corrupt_err}"
    );
    assert_eq!(fs::read_to_string(&pid_file).unwrap(), "not-a-pid\n");
}

#[tokio::test]
async fn clear_pid_preserves_replacement_folder_and_file() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();

    // Moving the run folder and replacing it must not delete the replacement's pid file.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, &dir)
        .await
        .unwrap();
    let moved = root.path().join("run-old");
    fs::rename(&dir, &moved).unwrap();
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("worker-a.pid"), "12345\n").unwrap();
    drop(bed);
    assert_eq!(
        fs::read_to_string(dir.join("worker-a.pid")).unwrap(),
        "12345\n",
        "teardown removed replacement folder's pid file"
    );
    assert!(
        !moved.join("worker-a.pid").exists(),
        "teardown left stale pid file in original moved folder"
    );

    // Replacing the pid file in place must leave the replacement file intact.
    let in_place = root.path().join("run-in-place");
    own_run_folder(&in_place).unwrap();
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, &in_place)
        .await
        .unwrap();
    fs::remove_file(in_place.join("worker-a.pid")).unwrap();
    fs::write(in_place.join("worker-a.pid"), "54321\n").unwrap();
    drop(bed);
    assert_eq!(
        fs::read_to_string(in_place.join("worker-a.pid")).unwrap(),
        "54321\n",
        "teardown removed in-place replacement pid file"
    );

    // A genuine removal error (unwritable directory) must be surfaced.
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if fs::metadata(&in_place).unwrap().uid() != 0 {
        let locked = root.path().join("run-locked");
        own_run_folder(&locked).unwrap();
        let errors = Arc::new(Mutex::new(Vec::new()));
        let mut bed = bed_of(&[]);
        bed.cleanup_errors = Some(Arc::clone(&errors));
        let mut sleeper = Command::new("sleep");
        sleeper.arg("30");
        bed.spawn("worker-a".to_string(), sleeper, &locked)
            .await
            .unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o500)).unwrap();
        drop(bed);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o700)).unwrap();
        let recorded = errors.lock().unwrap();
        assert_eq!(
            recorded.len(),
            1,
            "expected one removal error: {recorded:?}"
        );
        assert!(
            recorded[0].contains("worker-a.pid"),
            "removal error did not name pid file: {}",
            recorded[0]
        );
    }
}

#[expect(
    unsafe_code,
    reason = "tests reap one child externally with waitpid to trigger ECHILD in Program::reap"
)]
fn reap_externally(pid: u32) {
    let pid = i32::try_from(pid).unwrap();
    let mut status = 0;
    loop {
        // SAFETY: waitpid writes to a valid stack integer for an owned child pid.
        let rc = unsafe { libc::waitpid(pid, &raw mut status, 0) };
        if rc == pid {
            return;
        }
        let err = io::Error::last_os_error();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted, "{err}");
    }
}

#[tokio::test]
async fn reap_reports_timeout_and_wait_error_while_continuing_cleanup() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();

    // Expired deadline: reports program name and PID and retains the pid file.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, &dir)
        .await
        .unwrap();
    let pid = bed.programs[0].pid.unwrap();
    let timeout_err = format!(
        "{:#}",
        bed.programs[0]
            .reap(Instant::now())
            .expect_err("reap should fail when deadline has expired")
    );
    assert!(
        timeout_err.contains("worker-a") && timeout_err.contains(&pid.to_string()),
        "timeout error missing name or pid: {timeout_err}"
    );
    assert!(
        dir.join("worker-a.pid").is_file(),
        "timed-out reap removed pid file"
    );
    drop(bed);
    assert!(!dir.join("worker-a.pid").exists());

    // `try_wait` error (ECHILD): reports name and PID, keeps its pid file,
    // and still kills and reaps subsequent programs in the bed.
    let errors = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed_of(&[]);
    bed.cleanup_errors = Some(Arc::clone(&errors));
    bed.spawn("worker-a".to_string(), Command::new("true"), &dir)
        .await
        .unwrap();
    let a_pid = bed.programs[0].pid.unwrap();
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-b".to_string(), sleeper, &dir)
        .await
        .unwrap();
    reap_externally(a_pid);
    drop(bed);

    let recorded = errors.lock().unwrap();
    assert_eq!(recorded.len(), 1, "expected one reap error: {recorded:?}");
    assert!(
        recorded[0].contains("worker-a") && recorded[0].contains(&a_pid.to_string()),
        "wait error missing name or pid: {}",
        recorded[0]
    );
    assert!(
        dir.join("worker-a.pid").is_file(),
        "failed reap removed unresolved pid file"
    );
    assert!(
        !dir.join("worker-b.pid").exists(),
        "cleanup did not continue to reap worker-b"
    );
}

#[tokio::test]
async fn failed_pid_publish_keeps_child_registered_in_bed_for_drop_cleanup() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    own_run_folder(&dir).unwrap();

    // A 240-byte name fits `<name>.log` (244 bytes) but makes the atomic
    // `.partial` file name in `PublishedFile::publish` exceed NAME_MAX (255).
    let long_name = "w".repeat(240);
    let errors = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed_of(&[]);
    bed.cleanup_errors = Some(Arc::clone(&errors));
    let err = bed
        .spawn(long_name.clone(), Command::new("true"), &dir)
        .await
        .expect_err("oversized partial pid filename should fail publish");
    assert!(
        format!("{err:#}").contains(&long_name),
        "unexpected error: {err:#}"
    );
    assert_eq!(
        bed.programs.len(),
        1,
        "child must stay registered in Bed when pid publication fails"
    );
    let pid = bed.programs[0].pid.unwrap();
    reap_externally(pid);
    drop(bed);

    let recorded = errors.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1, "expected one reap error: {recorded:?}");
    assert!(
        recorded[0].contains(&long_name) && recorded[0].contains(&pid.to_string()),
        "reap error missing program name or pid: {}",
        recorded[0]
    );

    // Without an external reap, dropping the bed kills and reaps the child cleanly.
    let sleeper_name = "s".repeat(240);
    let clean_errors = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed_of(&[]);
    bed.cleanup_errors = Some(Arc::clone(&clean_errors));
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn(sleeper_name, sleeper, &dir)
        .await
        .expect_err("oversized partial pid filename should fail publish");
    assert_eq!(bed.programs.len(), 1);
    drop(bed);
    assert!(
        clean_errors.lock().unwrap().is_empty(),
        "unexpected cleanup errors: {:?}",
        clean_errors.lock().unwrap()
    );
}

#[tokio::test]
async fn standalone_program_spawn_writes_no_pid_file() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("run");
    fs::create_dir_all(&dir).unwrap();

    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    let program = Program::spawn("worker-a".to_string(), sleeper, &dir)
        .await
        .unwrap();
    assert!(
        !dir.join("worker-a.pid").exists(),
        "standalone Program::spawn should not publish a pid file"
    );
    program.stop().await;
}

#[tokio::test]
async fn stop_program_handles_exited_child_and_keeps_child_tracked_on_error() {
    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[]);

    // An already-exited child is removed without error.
    let mut done = Command::new("sh").args(["-c", "exit 0"]).spawn().unwrap();
    let done_pid = done.id();
    done.wait().await.unwrap();
    bed.programs.push(Program {
        name: "worker-done".to_string(),
        log: root.path().join("worker-done.log"),
        pid: done_pid,
        pid_file: None,
        child: done,
    });
    bed.stop_program("worker-done").await.unwrap();
    assert!(bed.programs.is_empty());

    // A child whose wait fails stays tracked and names the program.
    let gone = Command::new("sh").args(["-c", "exit 0"]).spawn().unwrap();
    let pid = gone.id().unwrap();
    bed.programs.push(Program {
        name: "worker-gone".to_string(),
        log: root.path().join("worker-gone.log"),
        pid: Some(pid),
        pid_file: None,
        child: gone,
    });
    reap_externally(pid);
    let err = format!("{:#}", bed.stop_program("worker-gone").await.unwrap_err());
    assert!(err.contains("worker-gone"), "{err}");
    assert_eq!(bed.programs.len(), 1);
}

#[tokio::test]
async fn a_missing_replacement_spec_leaves_run_folders_untouched_and_starts_no_program() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let first = cell_in(&cells.join("first"), "first spec\n");
    let changed_dir = cells.join("changed");
    fs::create_dir_all(&changed_dir).unwrap();
    let cell_file = "
shows: A cell with a spec step.
workers: [{ name: only }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(changed_dir.join(cell::CELL_FILE), cell_file).unwrap();
    fs::write(changed_dir.join(SPEC_FILE), "first spec\n").unwrap();
    fs::write(changed_dir.join("spec-2.yaml"), "second spec\n").unwrap();
    let mut changed = cell::load(&cells, &changed_dir).unwrap();
    let cell::Step::Spec(spec) = &mut changed.cell.script[1] else {
        panic!("the second step is a spec change");
    };
    spec.file = "missing.yaml".to_string();

    let fresh_bed = root.path().join("bed-run");
    let client = http::client().unwrap();
    let Err(refused) = Bed::start(&changed, &stand_ins(), &fresh_bed, &client).await else {
        panic!("the start was not refused");
    };
    assert!(
        format!("{refused:#}").contains("missing.yaml"),
        "{refused:#}"
    );
    assert!(!fresh_bed.exists());

    let loaded = vec![first, changed];
    let out = root.path().join("run");
    let mut previous = Vec::new();
    for cell in &loaded {
        let dir = out.join(&cell.name);
        own_run_folder(&dir).unwrap();
        for file in ["seen.json", SPEC_FILE, "gateway.log", "worker-only.log"] {
            let path = dir.join(file);
            let text = format!("old {file} of {}", cell.name);
            fs::write(&path, &text).unwrap();
            previous.push((path, text));
        }
    }
    let settings = suite::Settings {
        programs: stand_ins(),
        out: out.clone(),
        jobs: 1,
    };
    let refused = suite::run(loaded.clone(), &[], settings.clone()).await;
    for (path, text) in &previous {
        assert_eq!(
            fs::read_to_string(path).ok().as_ref(),
            Some(text),
            "{}",
            path.display()
        );
    }
    let err = format!("{:#}", refused.unwrap_err());
    assert!(err.contains("missing.yaml"), "{err}");

    let ran = suite::run(loaded, &["first".to_string()], settings)
        .await
        .unwrap();
    assert_eq!(ran.len(), 1);
    assert_eq!(ran[0].name, "first");
}
