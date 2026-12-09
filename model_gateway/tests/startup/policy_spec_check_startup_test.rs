//! `--check-policy-spec` says whether a start of its command line would take
//! the file of `--policy-spec`, and starts nothing. A spec that a start would
//! take is one line on stdout and a zero exit. One that a start would refuse
//! is the start's own `Error:` line on stderr and exit 1. A line that the
//! parser refuses is exit 2, as at a start. A warning that a start logs
//! while it checks the spec is a `WARNING:` row on stderr, in the start's
//! own words, and changes no exit.

use std::{
    io::{self, Write},
    net::TcpListener,
    process::{Command, Output},
};

use smg_grand_central::document::PolicySpec;

/// A spec with a hold: an admission under `enforce`. A gateway takes it,
/// but for one whose priority scheduler is on.
const HOLDING: &str = r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 15000
profiles:
  default:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
admissions:
  batch:
    load_limits:
      - used: { load.queued: 1, sent.requests: 1 }
        capacity_per_worker: 4
    scheduler:
      mode: enforce
      retry_after_s: { min: 10, max: 30 }
      queues:
        - priority: { max: -1 }
          size: 500
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: batch
"#;

/// A spec that a start's engine warns of twice where it takes it. Its
/// first binding names no source of a routing key for its hash ring, and
/// matches by a request's estimated uncached tokens under the view's
/// default depth.
const WARNED: &str = r#"apiVersion: smg.policy/v1
generation: 1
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

/// A spec with that hash ring that a start refuses behind the spec's own
/// check: the first binding's shadow would load and never run.
const WARNED_AND_REFUSED: &str = r#"apiVersion: smg.policy/v1
generation: 1
profiles:
  ring:
    filter: [healthy]
    score: [consistent-hash]
    pick: best
  rest:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: { model: "*", phase: [prefill] }
    profile: ring
    shadow: rest
  - match: { model: "*" }
    profile: rest
"#;

/// The binary's whole answer to `args`.
fn run(args: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_smg")).args(args).output()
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

/// Whether `stderr` is one `Error:` line that holds `Grand Central:`.
fn is_the_starts_refusal(stderr: &str) -> bool {
    let one_line = stderr
        .strip_suffix('\n')
        .is_some_and(|said| !said.contains('\n'));
    one_line && stderr.starts_with("Error: ") && stderr.contains("Grand Central:")
}

#[test]
fn a_spec_that_a_start_would_take_is_one_line_and_a_zero_exit() {
    let preset = PolicySpec::preset("round_robin").expect("a preset");
    let preset = serde_yaml::to_string(&preset).expect("the preset as YAML");
    // The port is held: a start of this line could not bind it.
    let (_held, port) = held_port().expect("a held port");
    for words in [preset.as_str(), HOLDING] {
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
        assert_eq!(text(&answer.stderr), "");
        let passes =
            format!("Grand Central: the policy spec {path} passes this gateway's checks\n");
        assert_eq!(text(&answer.stdout), passes);
    }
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
    let passes = format!("Grand Central: the policy spec {path} passes this gateway's checks\n");
    assert_eq!(text(&checked.stdout), passes);
    // One row in the shape of the command line's own warnings: no clock,
    // no level and no source file stand in it.
    let row = "WARNING: Grand Central: the policy spec in force binds no plan for the requests \
               that need these plans: pd-pair, epd. Each such request is answered 501 \
               no_policy_plan_for_model\n";
    assert_eq!(text(&checked.stderr), row, "a start logged: {logged}");
    // A start of the same line logs the same words, and ends at its bind.
    assert_eq!(started.status.code(), Some(1), "{logged}");
    let words = row.trim_start_matches("WARNING: ").trim_end();
    assert!(logged.lines().any(|row| row.ends_with(words)), "{logged}");
}

/// A start's engine warns of a spec where it takes it: of an estimate read
/// at the view's default depth, and of a hash ring that no request can key.
/// The check starts no engine, and says the same two warnings behind its
/// pass, each one `WARNING:` row. A start of the same line logs each once.
/// A spec with that ring that the start refuses says its refusal alone.
#[test]
fn a_spec_that_the_engine_warns_of_passes_with_its_warnings_on_stderr() {
    const OF_DEPTH: &str = "a binding's match or an admission's load limit reads a request's \
                            estimated uncached tokens";
    const OF_RING: &str = "a binding names no source of a routing key";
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
    let passes = format!("Grand Central: the policy spec {path} passes this gateway's checks\n");
    assert_eq!(text(&checked.stdout), passes);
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

    let refused = file_of(WARNED_AND_REFUSED).expect("a spec file");
    let refused = refused.path().to_str().expect("a UTF-8 path");
    let mut check = line(refused, &["--host", "127.0.0.1", "--port", &port]);
    check.push("--check-policy-spec");
    let checked = run(&check).expect("the binary runs");
    let said = text(&checked.stderr);
    assert_eq!(checked.status.code(), Some(1), "{said}");
    assert_eq!(text(&checked.stdout), "");
    assert!(is_the_starts_refusal(&said), "{said}");
    assert!(said.contains("shadow"), "the shadow's refusal: {said}");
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
