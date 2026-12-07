//! `--policy-spec`, edited while the gateway runs: a gateway that runs Grand
//! Central in its own process takes an edit of its spec file with no
//! restart, as an operator's tool writes one (a staged file renamed over the
//! spec file). The metrics page shows the number the gateway runs its spec
//! under, and the log says that the file is watched and names each edit that
//! took force. An edit that the gateway refuses leaves the spec in force,
//! and one warning says why. The gateway runs as a process on purpose: the
//! lines an operator reads, and the metrics page, are the binary's.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes
)]

use std::{
    fs,
    net::SocketAddr,
    path::Path,
    thread,
    time::{Duration, Instant},
};

use gateway_launch::{
    base_args, free_ports, log_with_line, request, serial, Gateway, EXIT_TIMEOUT, IP,
};

use crate::gateway_launch;

/// The spec the gateway starts with: every request by a rotation.
const ROTATES: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

/// An edit of it: every request at random.
const AT_RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

/// An edit that turns the overload switch, which a gateway reads at its
/// start alone.
const SWITCH_OFF: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\nbindings:\n  - match: { model: \"*\" }\n    profile: default\n    overload: { enabled: false }\n";

/// An edit that keeps a sample of the decisions. A gateway states a
/// request's own id by a layer it lays at its start alone, so under a spec
/// in force that asks no such id the edit is refused.
const KEEPS_A_SAMPLE: &str = "apiVersion: smg.policy/v1\nexplain:\n  sample: 1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

/// An edit that lists an overload limit. Each worker object's limits are
/// built at the start, so the edit is refused.
const LIMITED: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\noverload_limits:\n  decode:\n    - used: { load.queued: 1 }\n      capacity: 48\n";

/// Writes `file` as an operator's tool does: the new content staged beside
/// it and renamed over it.
fn edit(file: &Path, content: &str) {
    let staged = file.with_extension("staged");
    fs::write(&staged, content).unwrap();
    fs::rename(&staged, file).unwrap();
}

/// Polls `reached` until it holds, within ten seconds.
fn within_ten_seconds(what: &str, mut reached: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !reached() {
        assert!(Instant::now() < deadline, "{what} did not happen in time");
        thread::sleep(Duration::from_millis(50));
    }
}

/// The log once it holds `line`, or a failed case that shows the log.
fn logged(gateway: &Gateway, line: &str) -> String {
    match log_with_line(&gateway.log, line, EXIT_TIMEOUT) {
        Ok(log) => log,
        Err(log) => panic!("the log does not say `{line}`:\n{log}"),
    }
}

/// The value the metrics page at `addr` shows in the row `row`.
fn shown(addr: SocketAddr, row: &str) -> Option<String> {
    let (_, page) = request(addr, "GET", "/metrics", None, None)?;
    let value = page.lines().find_map(|line| line.strip_prefix(row))?;
    Some(value.trim().to_owned())
}

#[test]
fn an_edit_of_the_spec_file_is_in_force_with_no_restart() {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let spec = dir.path().join("policy.yaml");
    fs::write(&spec, ROTATES).unwrap();
    let [port, metrics_port] = free_ports();
    let mut args = base_args(port, metrics_port);
    let more = ["--grand-central", "on", "--policy-spec"];
    args.extend(more.map(str::to_string));
    args.push(spec.to_str().unwrap().to_owned());
    let addr = SocketAddr::from((IP, port));
    let metrics = SocketAddr::from((IP, metrics_port));
    let gateway = Gateway::start(&args, addr, &dir.path().join("gateway.log"));
    let number = || shown(metrics, "smg_policy_spec_generation ");
    let runs = |wanted: &str| number().as_deref() == Some(wanted);
    assert!(runs("1"), "the start's spec: {:?}", number());

    // An edit: in force with no restart, under the engine's next number.
    edit(&spec, AT_RANDOM);
    within_ten_seconds("the edit's taking force", || runs("2"));
    let log = logged(&gateway, "an edit of the policy spec file is in force");
    assert!(log.contains("generation=2"), "the edit's number:\n{log}");
    // The start said that the file is watched.
    assert!(log.contains("the policy spec file is watched"), "{log}");

    // A file that does not read: one warning, and the spec in force stays.
    edit(&spec, "apiVersion: smg.policy/v1\nprofiles: [");
    let refused = "an edit of the policy spec file is refused: the spec in force stays";
    logged(&gateway, refused);
    let rejected = r#"smg_policy_spec_apply_total{result="rejected"} "#;
    assert_eq!(shown(metrics, rejected).as_deref(), Some("1"));
    assert!(runs("2"), "the spec in force stays: {:?}", number());

    // An edit that turns a word the gateway reads at its start alone is
    // refused in words that say so.
    edit(&spec, SWITCH_OFF);
    let words = "reads each at its start alone: restart it";
    let log = logged(&gateway, words);
    assert!(log.contains("overload.enabled"), "the word's name:\n{log}");
    assert!(runs("2"), "the spec in force stays: {:?}", number());

    // So is an edit that keeps a sample under a spec in force that keeps
    // none and issues no session id: it is counted, and told a second time.
    edit(&spec, KEEPS_A_SAMPLE);
    let told_twice = || {
        let log = fs::read_to_string(&gateway.log).unwrap_or_default();
        log.matches(words).count() == 2
    };
    within_ten_seconds("the refusal of the sample", told_twice);
    assert!(logged(&gateway, words).contains("explain.sample"));
    assert_eq!(shown(metrics, rejected).as_deref(), Some("3"));
    assert!(runs("2"), "the spec in force stays: {:?}", number());

    // So is an edit that lists an overload limit: the workers' limits are
    // built at the start, and a third refusal says so.
    edit(&spec, LIMITED);
    let told_thrice = || {
        let log = fs::read_to_string(&gateway.log).unwrap_or_default();
        log.matches(words).count() == 3
    };
    within_ten_seconds("the refusal of the limits", told_thrice);
    assert!(logged(&gateway, words).contains("overload_limits"));
    assert_eq!(shown(metrics, rejected).as_deref(), Some("4"));
    assert!(runs("2"), "the spec in force stays: {:?}", number());

    // The mended file takes force.
    edit(&spec, ROTATES);
    within_ten_seconds("the mended file's taking force", || runs("3"));
}
