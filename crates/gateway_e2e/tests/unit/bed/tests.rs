use std::{
    io::{Read, Write},
    thread,
};

use serde_json::json;

use super::*;

/// A bed of named workers at the given addresses, with no program behind
/// it: what a test of the script's or the checks' own logic needs.
pub(crate) fn bed_of(workers: &[(&str, &str)]) -> Bed {
    Bed {
        gateway: "http://127.0.0.1:1".to_string(),
        metrics: "http://127.0.0.1:2/metrics".to_string(),
        workers: workers
            .iter()
            .map(|(name, url)| Worker {
                name: (*name).to_string(),
                url: (*url).to_string(),
                admin: String::new(),
                listener: String::new(),
            })
            .collect(),
        programs: Vec::new(),
        _ports: Ports {
            numbers: Vec::new(),
            from: &HANDED,
        },
    }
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
    let listener = TcpListener::bind((HOST, 0)).unwrap();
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
    writing(move |number| {
        let body = answer(number).to_string();
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    })
}

/// A server that writes `answer` to every request and hangs up. With no
/// text a request gets no answer at all. With a head that states more body
/// than follows it, a request gets an answer that is cut.
pub(crate) fn hanging_up(answer: &'static str) -> String {
    writing(move |_| answer.to_string())
}

/// The gateway's worker list, in the shape the gateway answers it.
fn worker_list() -> Value {
    json!({
        "workers": [
            {
                "id": "a", "url": "http://127.0.0.1:7001", "is_healthy": true, "load": 0,
                "engine_load": { "dp_rank_count": 2, "loads": [
                    { "dp_rank": 0, "num_running_reqs": 1, "num_waiting_reqs": 3 },
                    { "dp_rank": 1, "num_running_reqs": 2, "num_waiting_reqs": 4 },
                ] },
            },
            { "id": "b", "url": "http://127.0.0.1:7002", "is_healthy": false, "load": 0 },
        ],
        "total": 2,
        "stats": { "prefill_count": 0, "decode_count": 0, "regular_count": 2 },
    })
}

#[test]
fn a_gateways_list_is_ready_when_it_names_every_worker_of_the_bed_as_healthy() {
    let list = worker_list().to_string();
    let urls =
        |urls: &[&str]| -> Vec<String> { urls.iter().map(|url| (*url).to_string()).collect() };
    assert!(all_healthy(&list, &urls(&["http://127.0.0.1:7001"])));
    // A worker the list names as not healthy.
    assert!(!all_healthy(
        &list,
        &urls(&["http://127.0.0.1:7001", "http://127.0.0.1:7002"])
    ));
    // A worker the list does not name: the list of another bed's gateway,
    // which answers on a port this bed's gateway could not bind.
    assert!(!all_healthy(&list, &urls(&["http://127.0.0.1:7003"])));
    assert!(!all_healthy("{}", &urls(&["http://127.0.0.1:7001"])));
    assert!(!all_healthy("not JSON", &urls(&["http://127.0.0.1:7001"])));
}

#[test]
fn a_workers_load_is_the_sum_over_the_ranks_of_its_last_report() {
    let list = worker_list();
    assert_eq!(
        load_of(&list, "http://127.0.0.1:7001"),
        Some(Load {
            running: 3,
            waiting: 7
        })
    );
    // A worker the gateway has read no report of, and a worker it does not list.
    assert_eq!(load_of(&list, "http://127.0.0.1:7002"), None);
    assert_eq!(load_of(&list, "http://127.0.0.1:7003"), None);
}

#[test]
fn a_routed_address_names_its_worker() {
    let bed = bed_of(&[
        ("idle", "http://127.0.0.1:7001"),
        ("busy", "http://127.0.0.1:7002"),
    ]);
    assert_eq!(bed.name_of("http://127.0.0.1:7002"), Some("busy"));
    assert_eq!(bed.name_of("http://127.0.0.1:7001/"), Some("idle"));
    assert_eq!(bed.name_of("http://127.0.0.1:7009"), None);
    assert_eq!(bed.worker("idle").unwrap().url, "http://127.0.0.1:7001");
    assert!(bed.worker("gone").is_err());
}

#[test]
fn a_gateways_command_holds_one_attempt_where_its_cell_leaves_requests_to_it_open() {
    let bed = bed_of(&[("only", "http://127.0.0.1:7001")]);
    // The words of the gateway's command behind the harness's fixed ones,
    // for a cell of these steps ahead of a read send, and of these words.
    let words = |steps: &str, args: &str| -> Vec<String> {
        let text = format!(
            "
shows: A cell.
gateway: {{ args: [{args}] }}
workers: [{{ name: only }}]
script: [{steps}{{ send: {{ as: read }} }}]
expect: [{{ answers: {{ of: read, status: 200 }} }}]
"
        );
        let cell = cell::parse(&text).unwrap();
        let command = bed.launch(Path::new("gateway"), &cell, Path::new("run"), (7000, 7100));
        let words: Vec<String> = command
            .as_std()
            .get_args()
            .map(|word| word.to_string_lossy().into_owned())
            .collect();
        let fixed = words.iter().position(|word| word == LOAD_READ_MS).unwrap();
        words[fixed + 1..].to_vec()
    };
    let workers = &["--worker-urls", "http://127.0.0.1:7001"][..];
    let log = &["--log-level", "debug"][..];
    // An open send to the gateway: the limit stands ahead of the workers'
    // addresses and of the cell's own words.
    assert_eq!(
        words("{ send: { as: held, open: true } }, ", "--log-level, debug"),
        [&["--retry-max-retries", "1"][..], workers, log].concat()
    );
    // A cell that reads every answer keeps the limit it names, and one
    // whose open requests go to a worker itself is given none.
    assert_eq!(
        words("", "--retry-max-retries, \"3\""),
        [workers, &["--retry-max-retries", "3"][..]].concat()
    );
    assert_eq!(
        words(
            "{ send: { as: held, to: only, open: true } }, ",
            "--log-level, debug"
        ),
        [workers, log].concat()
    );
}

#[test]
fn free_ports_are_each_a_different_one() {
    let ports = HANDED.pick(8).unwrap();
    let different: BTreeSet<u16> = ports.numbers.iter().copied().collect();
    assert_eq!(different.len(), 8);
    assert!(ports.numbers.iter().all(|port| *port != 0));
}

#[test]
fn a_port_handed_to_a_bed_is_handed_to_no_other_until_that_bed_is_gone() {
    // A set of this case's own. No other case takes from it or gives back
    // to it, so it holds what this case's beds were handed and nothing else.
    static OWN: Handed = Handed::new();
    let held = |port: &u16| OWN.0.lock().unwrap().contains(port);

    // The first bed's ports are bound by nothing here, as before its
    // programs bind them: the second bed still gets none of them.
    let first = OWN.pick(8).unwrap();
    let second = OWN.pick(8).unwrap();
    assert!(first
        .numbers
        .iter()
        .all(|port| !second.numbers.contains(port)));
    assert!(first.numbers.iter().all(held));

    // The ports go back with the bed, and the other bed's stay.
    let numbers = first.numbers.clone();
    drop(first);
    assert!(!numbers.iter().any(held));
    assert!(second.numbers.iter().all(held));
}

#[tokio::test]
async fn a_program_that_ended_is_named_with_the_end_of_its_log() {
    let dir = tempfile::tempdir().unwrap();
    // A program that ends at once, and thirty lines in its log.
    let mut bed = bed_of(&[]);
    bed.spawn("gateway".to_string(), Command::new("true"), dir.path())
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
        .unwrap();
    bed.all_alive().unwrap();
    assert!(dir.path().join("worker-a.log").is_file());
    bed.stop().await;
}

#[cfg(unix)]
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
#[cfg(unix)]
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
    };
    let client = http::client().unwrap();
    for kind in ["symbolic", "hard"] {
        let dir = root.path().join(format!("run-{kind}"));
        fs::create_dir_all(&dir).unwrap();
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
#[cfg(unix)]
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
    };
    let client = http::client().unwrap();
    let run = root.path().join("run");
    symlink(&shared, &run).unwrap();
    let Err(refused) = Bed::start(&only, &programs, &run, &client).await else {
        panic!("the start was not refused");
    };
    assert_eq!(
        format!("{refused:#}"),
        format!(
            "the run folder {} holds the file the spec of the cell only leads to",
            run.display()
        )
    );
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!shared.join("worker-only.log").exists());
}

#[tokio::test]
async fn a_program_that_lives_on_without_its_port_ends_the_wait_at_once() {
    let dir = tempfile::tempdir().unwrap();
    // A program that runs on, and whose log says its port was taken.
    let mut bed = bed_of(&[]);
    let mut sleeper = Command::new("sleep");
    sleeper.arg("30");
    bed.spawn("worker-a".to_string(), sleeper, dir.path())
        .unwrap();
    fs::write(
        dir.path().join("worker-a.log"),
        "admin bind 127.0.0.1:7 failed: Address already in use (os error 98)\n",
    )
    .unwrap();
    // Nothing answers at the address: without the log's line the wait
    // would last the bed's whole time to come up.
    let client = http::client().unwrap();
    let start = Instant::now();
    let waited = bed
        .until_ready(&client, "http://127.0.0.1:1/admin/health", |_| true)
        .await;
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
#[cfg(unix)]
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
