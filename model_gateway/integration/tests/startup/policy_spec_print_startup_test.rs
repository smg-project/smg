//! `--print-policy-spec` answers with the policy document of a command line
//! and starts nothing: the document alone on stdout and a zero exit, or one
//! sentence on stderr and a failing exit. It reads the routing part of the
//! line, and one file where the line names it: the priority scheduler's,
//! whose caps the document holds.

use std::{
    io,
    process::{Command, Output},
};

use smg_grand_central::document::PolicySpec;

/// The binary's whole answer to `args` and the print option.
fn print(args: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(args)
        .arg("--print-policy-spec")
        .output()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Whether `stderr` is the binary's one sentence of error that begins with
/// `head`: one line, ended by one line break. The words behind the head are
/// the Grand Central crate's, and no case of the gateway holds them.
fn is_one_sentence_headed(stderr: &str, head: &str) -> bool {
    stderr
        .strip_prefix("error: ")
        .and_then(|sentence| sentence.strip_prefix(head))
        .and_then(|words| words.strip_suffix('\n'))
        .is_some_and(|words| !words.is_empty() && !words.contains('\n'))
}

#[test]
fn disabling_protection_prints_the_switch_on_every_binding_without_limits() {
    let answer =
        print(&["--enable-igw", "--disable-worker-overload-protection"]).expect("the binary runs");
    assert!(answer.status.success(), "{}", text(&answer.stderr));
    let spec: PolicySpec = serde_yaml::from_slice(&answer.stdout).expect("a printed spec");
    assert!(spec.bindings.len() > 1);
    assert!(spec.admissions.is_empty());
    assert_eq!(spec.view.max_report_age_ms, None);
    for binding in spec.bindings {
        assert!(binding.admission.is_none());
        assert!(!binding.overload.expect("the explicit switch").enabled);
    }
}

#[test]
fn the_print_is_the_document_alone_on_stdout_and_a_zero_exit() {
    let workers = ["http://worker-a:8000", "http://worker-b:8000"];
    let answer = print(&[
        "launch",
        "--worker-urls",
        workers[0],
        workers[1],
        "--policy",
        "cache_aware",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let mut document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is a document and nothing else");
    // The preset, beside the load limits the default overload thresholds write.
    let preset = PolicySpec::preset("cache_aware").expect("a preset");
    let limits: Vec<&str> = document.admissions.keys().map(String::as_str).collect();
    assert_eq!(limits, ["worker_load_single"]);
    assert_eq!(document.view.max_report_age_ms, None);
    document.admissions.clear();
    for binding in &mut document.bindings {
        assert_eq!(binding.admission.as_deref(), Some("worker_load_single"));
        binding.admission = None;
    }
    assert_eq!(document, preset);

    // A pair mode under the sticky override has its document too: the
    // override's rule stands on the pair's binding and on the binding of
    // single requests behind it.
    let answer = print(&[
        "--pd-disaggregation",
        "--prefill",
        "http://prefill-a:8000",
        "--decode",
        "http://decode-a:8000",
        "--routing-key-override",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is a document and nothing else");
    let rules: Vec<bool> = document
        .bindings
        .iter()
        .map(|binding| binding.sessions.is_some())
        .collect();
    assert_eq!(rules, [true, true]);

    // A gateway of many routers under the override has that document too:
    // its routers share one sticky map, so the pair's binding stands ahead
    // of the binding of every other request, each with the rule.
    let answer = print(&["--enable-igw", "--routing-key-override"]).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is a document and nothing else");
    let rules: Vec<bool> = document
        .bindings
        .iter()
        .map(|binding| binding.sessions.is_some())
        .collect();
    assert_eq!(rules, [true, true]);

    // Beside a prefill under `consistent_hashing` the rule on the pair's
    // binding names the decode side, which it covers alone.
    let answer = print(&[
        "--pd-disaggregation",
        "--prefill",
        "http://prefill-a:8000",
        "--decode",
        "http://decode-a:8000",
        "--prefill-policy",
        "consistent_hashing",
        "--routing-key-override",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is a document and nothing else");
    // Each of the two bindings names a rule, and the pair's alone names a
    // side.
    assert_eq!(document.bindings.len(), 2);
    let sides: Vec<Option<Vec<String>>> = document
        .bindings
        .iter()
        .filter_map(|binding| binding.sessions.as_ref())
        .filter_map(|name| Some(document.sessions.get(name)?.sides.clone()))
        .collect();
    assert_eq!(sides, [Some(vec!["decode".to_string()]), None]);

    // A pair whose main policy is the hash policy itself, beside a decode
    // side the override places. No binding of the override stands behind
    // the pair's: its rule is the document's one, and the view lists no
    // client header of the hash side.
    let answer = print(&[
        "--pd-disaggregation",
        "--prefill",
        "http://prefill-a:8000",
        "--decode",
        "http://decode-a:8000",
        "--policy",
        "consistent_hashing",
        "--decode-policy",
        "round_robin",
        "--routing-key-override",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is a document and nothing else");
    let rules: Vec<bool> = document
        .bindings
        .iter()
        .map(|binding| binding.sessions.is_some())
        .collect();
    assert_eq!(rules, [true, false]);
    assert!(!document.view.headers.iter().any(|name| name == "cookie"));
}

#[test]
fn the_print_validates_static_workers_alongside_discovery() {
    let answer = print(&[
        "--discovery-provider",
        "file",
        "--discovery-file",
        "workers.json",
        "--worker-urls",
        "bad-url",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(1));
    assert!(answer.stdout.is_empty());
    let stderr = text(&answer.stderr);
    assert!(
        is_one_sentence_headed(&stderr, "Invalid value for field 'worker_url'"),
        "{stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn the_print_reports_a_failed_stdout_write() {
    use std::fs::File;

    let full = File::options()
        .write(true)
        .open("/dev/full")
        .expect("a full device");
    let answer = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .arg("--print-policy-spec")
        .stdout(full)
        .output()
        .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(1));
    let stderr = text(&answer.stderr);
    assert!(
        is_one_sentence_headed(&stderr, "failed to write policy spec"),
        "{stderr}"
    );
}

#[test]
fn a_setting_no_document_says_is_one_sentence_on_stderr_and_a_failing_exit() {
    // The document has no rank policy, so the minimum-tokens scheduler has
    // none.
    let answer = print(&["--dp-minimum-tokens-scheduler"]).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(1));
    assert_eq!(text(&answer.stdout), "");
    let stderr = text(&answer.stderr);
    assert!(
        is_one_sentence_headed(&stderr, "dp_minimum_tokens_scheduler = true: "),
        "{stderr}"
    );
}

/// The uncached credit beside a hash index prints its document, and this
/// gateway's check takes it: no word on stderr, and a passing exit.
#[test]
fn the_uncached_credit_beside_a_hash_index_prints_its_document() {
    let answer = print(&[
        "--cache-index",
        "hash",
        "--cache-boundaries",
        "512,2048",
        "--balance-uncached-credit",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert_eq!(text(&answer.stderr), "");
    let document: PolicySpec =
        serde_yaml::from_slice(&answer.stdout).expect("stdout is the document");
    assert_ne!(
        document,
        PolicySpec::preset("cache_aware").expect("a preset")
    );
}

#[test]
fn the_print_reads_no_secret_file() {
    // A start refuses this line at the key file it cannot read. The print
    // comes before the secrets and has its document.
    let answer = print(&["--api-key-file", "/nonexistent/smg-api-key"]).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert!(!answer.stdout.is_empty());
}

#[test]
fn the_print_reads_no_file_a_start_reads() {
    // A start refuses each of these lines: the store has no address, and the
    // certificate, the key and the MCP configuration are not there. The
    // print reads none of those flags and none of those files, and has its
    // document.
    let lines: [&[&str]; 3] = [
        &["--history-backend", "postgres"],
        &[
            "--tls-cert-path",
            "/nonexistent/cert.pem",
            "--tls-key-path",
            "/nonexistent/key.pem",
        ],
        &["--mcp-config-path", "/nonexistent/mcp.yaml"],
    ];
    for line in lines {
        let answer = print(line).expect("the binary runs");
        assert_eq!(text(&answer.stderr), "", "{line:?}");
        assert_eq!(answer.status.code(), Some(0), "{line:?}");
        assert!(!answer.stdout.is_empty(), "{line:?}");
    }
}

#[test]
fn the_tenant_header_as_a_routing_key_prints_with_the_gateways_refusal() {
    // The gateway is the controller's host and denies its tenant header to
    // the view. The document prints, with the refusal a hosted start gives.
    let answer = print(&[
        "--policy",
        "manual",
        "--routing-key-headers",
        "x-tenant-id",
        "--tenant-header-name",
        "x-tenant-id",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(1));
    assert!(!answer.stdout.is_empty());
    assert_eq!(
        text(&answer.stderr),
        "error: view.headers[0]: header \"x-tenant-id\" is on the deny-list\n"
    );
}
