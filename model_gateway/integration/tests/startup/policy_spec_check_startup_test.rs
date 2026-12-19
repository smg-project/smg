//! `--check-policy-spec` checks the file as startup would and starts nothing.
//! Success prints a pass line, the stages and built-in picker settings to stdout and exits 0.
//! A refusal prints the startup error to stderr and exits 1. A parser error exits 2.
//! Warnings from the check go to stderr as `WARNING:` rows and leave the exit code unchanged.

use std::{
    io::{self, Write},
    net::TcpListener,
    process::{Command, Output},
};

use smg_grand_central::document::PolicySpec;

const ROUND_ROBIN_ROW: &str = r#"- "round_robin": filter=["healthy", "not-overloaded", "not-tried"] score=[] pick="round-robin""#;
const MISSING_LIMIT: &str = "WARNING: Grand Central: bindings[0] requests overload handling for \
                             single workers but states no load limit. Set load_limits.single in \
                             an admission attached to the binding\n";

/// A spec with a hold: an admission under `enforce`. A gateway takes it,
/// but for one whose priority scheduler is on. It caps every tenant at
/// 200, the highest value of the priority table: a spec that states a load
/// limit and no cap earns a start's warning of the values nobody can claim.
const HOLDING: &str = r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
tenants:
  "*": { max_priority: 200 }
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      single:
        - limit: 4
          metrics:
            - name: load.queued
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: -1
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
"#;

/// A spec that a start's engine warns of twice where it takes it. Its
/// first binding reads no source of a routing key for its hash ring, and
/// matches by a request's estimated uncached tokens under a shallow view
/// depth (`max_block_hashes: 256`).
const WARNED: &str = r#"apiVersion: smg.policy/v1
generation: 1
view:
  max_block_hashes: 256
profiles:
  ring:
    filter: [healthy]
    score: [consistent-hash]
    pick: best
  rest:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: { model: "*", uncached_tokens: { min: 4096 } }
    profile: ring
  - match: { model: "*" }
    profile: rest
"#;

/// The binary's whole answer to `args`.
fn run(args: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(args)
        .output()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// A file named `.yaml` that holds `words`.
fn file_of(words: &str) -> io::Result<tempfile::NamedTempFile> {
    let mut file = tempfile::Builder::new().suffix(".yaml").tempfile()?;
    file.write_all(words.as_bytes())?;
    Ok(file)
}

/// The start's line for one worker and the spec at `path`, with `more`
/// behind it.
fn line<'a>(path: &'a str, more: &[&'a str]) -> Vec<&'a str> {
    let mut line = vec![
        "launch",
        "--worker-urls",
        "http://worker-a:8000",
        "--grand-central",
        "on",
        "--policy-spec",
        path,
    ];
    line.extend_from_slice(more);
    line
}

/// A port that the test holds, with its number as a flag's value: a start
/// of a line that names it cannot bind it.
fn held_port() -> io::Result<(TcpListener, String)> {
    let held = TcpListener::bind("127.0.0.1:0")?;
    let port = held.local_addr()?.port();
    Ok((held, port.to_string()))
}

/// The pass line stays first so its existing readers can still use it.
fn rows_behind_the_pass<'a>(stdout: &'a str, path: &str) -> Vec<&'a str> {
    let passes = format!("Grand Central: the policy spec {path} passes this gateway's checks");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some(passes.as_str()), "{stdout}");
    assert!(stdout.ends_with('\n'), "{stdout}");
    let heading = "Grand Central: stages named by each profile";
    assert_eq!(lines.next(), Some(heading), "{stdout}");
    lines.collect()
}

/// Whether `stderr` is one `Error:` line that holds `Grand Central:`.
fn is_the_starts_refusal(stderr: &str) -> bool {
    let one_line = stderr
        .strip_suffix('\n')
        .is_some_and(|said| !said.contains('\n'));
    one_line && stderr.starts_with("Error: ") && stderr.contains("Grand Central:")
}

#[test]
fn a_passing_check_lists_stages_by_profile_and_exits_zero() {
    const BEST: &str = r#"- "default": filter=["healthy", "not-overloaded", "not-tried"] score=["least-load"] pick="best""#;
    let preset = PolicySpec::preset("round_robin").expect("a preset");
    let preset = serde_yaml::to_string(&preset).expect("the preset as YAML");
    // The port is held: a start of this line could not bind it.
    let (_held, port) = held_port().expect("a held port");
    for (words, row, warnings) in [
        (preset.as_str(), ROUND_ROBIN_ROW, MISSING_LIMIT),
        (HOLDING, BEST, ""),
    ] {
        let file = file_of(words).expect("a spec file");
        let path = file.path().to_str().expect("a UTF-8 path");
        let more = [
            "--host",
            "127.0.0.1",
            "--port",
            &port,
            "--check-policy-spec",
        ];
        let answer = run(&line(path, &more)).expect("the binary runs");
        assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
        assert_eq!(text(&answer.stderr), warnings);
        let said = text(&answer.stdout);
        assert_eq!(rows_behind_the_pass(&said, path), [row]);
    }
}

#[test]
fn the_same_profile_shows_which_picker_parameters_the_spec_sets() {
    let (_held, port) = held_port().expect("a held port");
    for (pick, expected) in [
        ("best", r#""best""#),
        ("{best: {sample: 4}}", r#"{"best":{"sample":4}}"#),
        (
            "{best-with-temperature: {temperature: 0.5}}",
            r#"{"best-with-temperature":{"temperature":0.5}}"#,
        ),
    ] {
        let document = format!(
            r#"apiVersion: smg.policy/v1
profiles:
  live:
    filter: [healthy]
    score: [least-requests]
    pick: {pick}
bindings:
  - match: {{ model: "*" }}
    profile: live
"#
        );
        let file = file_of(&document).expect("a spec file");
        let path = file.path().to_str().expect("a UTF-8 path");
        let answer =
            run(&line(path, &["--port", &port, "--check-policy-spec"])).expect("the binary runs");
        assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
        let row =
            format!(r#"- "live": filter=["healthy"] score=["least-requests"] pick={expected}"#);
        assert_eq!(
            rows_behind_the_pass(&text(&answer.stdout), path),
            [row.as_str()]
        );
    }
}

#[test]
fn a_closed_stdout_pipe_leaves_a_passing_check_successful() {
    let file = file_of(HOLDING).expect("a spec file");
    let path = file.path().to_str().expect("a UTF-8 path");
    let (reader, writer) = io::pipe().expect("a stdout pipe");
    drop(reader);
    let answer = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(line(path, &["--check-policy-spec"]))
        .stdout(writer)
        .output()
        .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
}

#[test]
fn the_check_lists_each_declared_profile_once_regardless_of_its_bindings() {
    let document = r#"apiVersion: smg.policy/v1
profiles:
  trial: { score: [{ least-requests: { weight: 2 } }], pick: best }
  "spare\nprofile": { pick: random }
  live: { filter: [healthy], pick: round-robin }
  beside: { filter: [healthy], pick: random }
bindings:
  - match: { model: "first" }
    profile: live
    canary: { profile: trial, percent: 5 }
  - match: { model: "*" }
    profile: live
    shadow: beside
"#;
    let file = file_of(document).expect("a spec file");
    let path = file.path().to_str().expect("a UTF-8 path");
    let (_held, port) = held_port().expect("a held port");
    let answer =
        run(&line(path, &["--port", &port, "--check-policy-spec"])).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(
        rows_behind_the_pass(&text(&answer.stdout), path),
        [
            r#"- "beside": filter=["healthy"] score=[] pick="random""#,
            r#"- "live": filter=["healthy"] score=[] pick="round-robin""#,
            r#"- "spare\nprofile": filter=[] score=[] pick="random""#,
            r#"- "trial": filter=[] score=[{"least-requests":{"weight":2.0}}] pick="best""#,
        ]
    );
}

#[test]
fn a_spec_that_leaves_requests_out_passes_with_the_starts_warning_on_stderr() {
    let preset = PolicySpec::preset("round_robin").expect("a preset");
    let preset = serde_yaml::to_string(&preset).expect("the preset as YAML");
    let file = file_of(&preset).expect("a spec file");
    let path = file.path().to_str().expect("a UTF-8 path");
    // Both ports are held: a start of this line logs its warnings, then
    // ends at a bind.
    let (_held, port) = held_port().expect("a held port");
    let (_held_too, metrics) = held_port().expect("a held port");
    // A gateway of many routers serves pairs and encode requests too, and
    // the preset binds single requests alone.
    let mut start = line(path, &["--enable-igw", "--prometheus-port", &metrics]);
    start.extend_from_slice(&["--host", "127.0.0.1", "--port", &port]);
    let mut check = start.clone();
    check.push("--check-policy-spec");
    let checked = run(&check).expect("the binary runs");
    let started = run(&start).expect("the binary runs");
    let logged = text(&started.stdout);
    assert_eq!(checked.status.code(), Some(0), "{}", text(&checked.stderr));
    assert_eq!(
        rows_behind_the_pass(&text(&checked.stdout), path),
        [ROUND_ROBIN_ROW]
    );
    let plans = "WARNING: Grand Central: the policy spec in force binds no plan for the requests \
               that need these plans: pd-pair, epd. Each such request is answered 501 \
               no_policy_plan_for_model\n";
    let warnings = [plans, MISSING_LIMIT];
    assert_eq!(
        text(&checked.stderr),
        warnings.concat(),
        "a start logged: {logged}"
    );
    assert_eq!(started.status.code(), Some(1), "{logged}");
    for warning in warnings {
        let words = warning.trim_start_matches("WARNING: ").trim_end();
        assert_eq!(
            logged.lines().filter(|row| row.ends_with(words)).count(),
            1,
            "{logged}"
        );
    }
}

/// A start's engine warns of a spec where it takes it: of an estimate read
/// at a shallow view depth, and of a hash ring that no request can key.
/// The check starts no engine, and says the same two warnings behind its
/// pass, each one `WARNING:` row. A start of the same line logs each once.
#[test]
fn a_spec_that_the_engine_warns_of_passes_with_its_warnings_on_stderr() {
    const OF_DEPTH: &str = "a binding's match or an admission's load limit reads a request's \
                            estimated uncached tokens";
    const OF_RING: &str = "a binding reads no source of a routing key";
    let file = file_of(WARNED).expect("a spec file");
    let path = file.path().to_str().expect("a UTF-8 path");
    // Both ports are held: a start of this line logs its warnings, then
    // ends at a bind.
    let (_held, port) = held_port().expect("a held port");
    let (_held_too, metrics) = held_port().expect("a held port");
    let mut start = line(path, &["--prometheus-port", &metrics]);
    start.extend_from_slice(&["--host", "127.0.0.1", "--port", &port]);
    let mut check = start.clone();
    check.push("--check-policy-spec");
    let checked = run(&check).expect("the binary runs");
    let started = run(&start).expect("the binary runs");
    let logged = text(&started.stdout);
    let said = text(&checked.stderr);
    assert_eq!(checked.status.code(), Some(0), "{said}");
    assert_eq!(
        rows_behind_the_pass(&text(&checked.stdout), path),
        [
            r#"- "rest": filter=["healthy"] score=[] pick="round-robin""#,
            r#"- "ring": filter=["healthy"] score=["consistent-hash"] pick="best""#,
        ]
    );
    let rows: Vec<&str> = said.lines().collect();
    let [of_depth, of_ring] = rows.as_slice() else {
        panic!(
            "two rows, not {}: {said}; a start logged: {logged}",
            rows.len()
        );
    };
    assert!(
        of_depth.starts_with(&format!("WARNING: {OF_DEPTH}")),
        "{said}"
    );
    let fields = "generation=1 depth_blocks=256 by_match=true by_line=false";
    assert!(of_depth.ends_with(fields), "{said}");
    assert!(
        of_ring.starts_with(&format!("WARNING: {OF_RING}")),
        "{said}"
    );
    assert!(of_ring.ends_with("generation=1 bindings=0"), "{said}");
    // A start of the same line logs each once, and ends at its bind.
    assert_eq!(started.status.code(), Some(1), "{logged}");
    for words in [OF_DEPTH, OF_RING] {
        let times = logged.lines().filter(|row| row.contains(words)).count();
        assert_eq!(times, 1, "{words}: {logged}");
    }
}

#[test]
fn a_spec_that_a_start_would_refuse_is_the_starts_own_error_line_and_exit_one() {
    let holding = file_of(HOLDING).expect("a spec file");
    let holding = holding.path().to_str().expect("a UTF-8 path");
    let no_spec = file_of("not: [a spec\n").expect("a file");
    let no_spec = no_spec.path().to_str().expect("a UTF-8 path");
    // The port is held here too. A start that took one of these lines would
    // end at its bind, on another line: the case would fail, and not wait
    // on a gateway that serves.
    let (_held, port) = held_port().expect("a held port");
    let listener = ["--host", "127.0.0.1", "--port", port.as_str()];
    // The file that does not read, the hold beside the gateway's own
    // scheduler, and the spec beside the option off.
    let mut scheduler = listener.to_vec();
    scheduler.push("--priority-scheduler-enabled");
    let mut off = vec!["launch", "--policy-spec", holding];
    off.extend_from_slice(&listener);
    for start in [line(no_spec, &listener), line(holding, &scheduler), off] {
        let mut check = start.clone();
        check.push("--check-policy-spec");
        let checked = run(&check).expect("the binary runs");
        let said = text(&checked.stderr);
        assert_eq!(checked.status.code(), Some(1), "{check:?}: {said}");
        assert_eq!(text(&checked.stdout), "", "{check:?}");
        assert!(is_the_starts_refusal(&said), "{check:?}: {said}");
        // A start of the same line ends on the same line.
        let started = run(&start).expect("the binary runs");
        assert_eq!(started.status.code(), Some(1), "{start:?}");
        let ended = text(&started.stderr);
        assert_eq!(ended.lines().last(), said.lines().last(), "{start:?}");
    }
}

#[test]
fn the_parser_refuses_the_switch_with_no_file_and_beside_the_print() {
    // The parser knows the switch: it names the flag that the switch needs,
    // and not an argument it did not expect.
    let alone = run(&["launch", "--check-policy-spec"]).expect("the binary runs");
    assert_eq!(alone.status.code(), Some(2));
    assert_eq!(text(&alone.stdout), "");
    let said = text(&alone.stderr);
    assert!(
        said.contains("required") && said.contains("--policy-spec <FILE>"),
        "{said}"
    );

    let beside = ["launch", "--print-policy-spec", "--check-policy-spec"];
    let beside = run(&beside).expect("the binary runs");
    assert_eq!(beside.status.code(), Some(2));
    assert_eq!(text(&beside.stdout), "");
    let said = text(&beside.stderr);
    assert!(said.contains("cannot be used with"), "{said}");
    assert!(
        said.contains("--print-policy-spec") && said.contains("--check-policy-spec"),
        "{said}"
    );
}
