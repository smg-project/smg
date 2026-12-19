//! A pair gateway refuses the three flags of its own prefill admission beside `--policy-spec`:
//! the start and `--check-policy-spec` end on one `Error:` line that names the flag, with exit
//! 1. The same line without them passes, and so does the spec that the refusal names. With no
//! spec the three flags are taken.

use std::{
    io::{self, Write},
    net::TcpListener,
    process::{Command, Output},
};

use smg_grand_central::document::PolicySpec;

/// What every refusal says behind its flag.
const REFUSED: &str = "is refused beside a policy spec (--policy-spec). A request waits in one \
                       place only, the queue of an admission's scheduler";

/// The spec that the refusal names: the cap as a load limit of the `prefill` role, and the wait
/// as a queue of that admission's scheduler.
const NAMED: &str = r#"apiVersion: smg.policy/v1
profiles:
  prefill:
    filter: [healthy, not-overloaded, has-capacity, not-tried]
    pick: round-robin
  decode:
    filter: [healthy, not-overloaded, not-tried]
    pick: round-robin
admissions:
  pairs:
    load_limits:
      prefill:
        - limit: 4
          metrics:
            - name: sent.requests
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 50
          timeout_ms: 10000
bindings:
  - match: { model: "*" }
    plan: pd-pair
    profile: { prefill: prefill, decode: decode }
    admission: pairs
"#;

fn run(args: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(args)
        .output()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn file_of(words: &str) -> io::Result<tempfile::NamedTempFile> {
    let mut file = tempfile::Builder::new().suffix(".yaml").tempfile()?;
    file.write_all(words.as_bytes())?;
    Ok(file)
}

/// The start's line of a pair gateway under Grand Central on `port`, with `more` behind it.
fn pair_line<'a>(port: &'a str, more: &[&'a str]) -> Vec<&'a str> {
    let mut line = vec![
        "launch",
        "--pd-disaggregation",
        "--prefill",
        "http://prefill-a:8000",
        "--decode",
        "http://decode-a:8000",
        "--grand-central",
        "on",
        "--host",
        "127.0.0.1",
        "--port",
        port,
    ];
    line.extend_from_slice(more);
    line
}

/// A port that the test holds: a start of a line that names it cannot bind it.
fn held_port() -> io::Result<(TcpListener, String)> {
    let held = TcpListener::bind("127.0.0.1:0")?;
    let port = held.local_addr()?.port();
    Ok((held, port.to_string()))
}

#[test]
fn each_flag_beside_a_spec_ends_the_start_and_the_check_on_its_refusal() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("the presets");
    let presets = serde_yaml::to_string(&presets).expect("the presets as YAML");
    let file = file_of(&presets).expect("a spec file");
    let path = file.path().to_str().expect("a UTF-8 path");
    let (_held, port) = held_port().expect("a held port");
    for (flag, value, field) in [
        (
            "--prefill-max-inflight-requests-per-worker",
            "4",
            "prefill_max_inflight_requests_per_worker",
        ),
        ("--prefill-queue-size", "50", "prefill_queue_size"),
        (
            "--prefill-queue-timeout-secs",
            "10",
            "prefill_queue_timeout_secs",
        ),
    ] {
        let start = pair_line(&port, &["--policy-spec", path, flag, value]);
        let mut check = start.clone();
        check.push("--check-policy-spec");
        // The binary prints a configuration error by its field, its value and its reason.
        let named = [
            format!("field: \"{field}\""),
            format!("value: \"{value}\""),
            format!("reason: \"{flag} {REFUSED}"),
        ];
        for line in [check, start] {
            let answer = run(&line).expect("the binary runs");
            let said = text(&answer.stderr);
            assert_eq!(answer.status.code(), Some(1), "{line:?}: {said}");
            assert!(said.starts_with("Error: "), "{line:?}: {said}");
            assert_eq!(said.lines().count(), 1, "{line:?}: {said}");
            for words in &named {
                assert!(said.contains(words.as_str()), "{words}: {said}");
            }
        }
    }
}

#[test]
fn the_same_line_without_the_flags_passes_and_so_does_the_spec_the_refusal_names() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("the presets");
    let presets = serde_yaml::to_string(&presets).expect("the presets as YAML");
    let (_held, port) = held_port().expect("a held port");
    for words in [presets.as_str(), NAMED] {
        let file = file_of(words).expect("a spec file");
        let path = file.path().to_str().expect("a UTF-8 path");
        let check = pair_line(&port, &["--policy-spec", path, "--check-policy-spec"]);
        let answer = run(&check).expect("the binary runs");
        assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
        let passes = format!("Grand Central: the policy spec {path} passes this gateway's checks");
        assert_eq!(text(&answer.stdout).lines().next(), Some(passes.as_str()));
    }
}

/// With no spec the gateway's prefill admission is a pair's one wait: a start takes the three
/// flags and ends at its bind, on a line that is not the refusal.
#[test]
fn with_no_spec_a_start_takes_the_three_flags() {
    let (_held, port) = held_port().expect("a held port");
    let (_held_too, metrics) = held_port().expect("a held port");
    let flags = [
        "--prometheus-host",
        "127.0.0.1",
        "--prometheus-port",
        metrics.as_str(),
        "--prefill-max-inflight-requests-per-worker",
        "4",
        "--prefill-queue-size",
        "50",
        "--prefill-queue-timeout-secs",
        "10",
    ];
    let started = run(&pair_line(&port, &flags)).expect("the binary runs");
    let ended = text(&started.stderr);
    assert_eq!(started.status.code(), Some(1), "{ended}");
    assert!(!ended.contains("is refused"), "{ended}");
    // The metrics listener binds first, so the start ends there, past every check.
    assert!(ended.contains(&format!("127.0.0.1:{metrics}")), "{ended}");
}
