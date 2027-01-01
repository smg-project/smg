use std::{
    io,
    process::{Command, Output},
};

use smg_grand_central::document::PolicySpec;

fn print(args: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(args)
        .arg("--print-policy-spec")
        .output()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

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
    for binding in spec.bindings {
        assert!(binding.admission.is_none());
        assert!(!binding.overload.expect("the explicit switch").enabled);
    }
}

#[test]
fn shed_only_print_warns_on_stderr_while_keeping_stdout_yaml_only() {
    let answer = print(&["--worker-overload-shed"]).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0));
    let spec: PolicySpec = serde_yaml::from_slice(&answer.stdout).expect("stdout stays pure YAML");
    assert!(spec.admissions.is_empty());
    let stderr = text(&answer.stderr);
    assert!(
        stderr.contains("WARNING: Grand Central: --worker-overload-shed"),
        "{stderr}"
    );

    let protected = print(&["--worker-overload-shed", "--worker-overload-protection"])
        .expect("the binary runs");
    assert_eq!(protected.status.code(), Some(0));
    assert!(serde_yaml::from_slice::<PolicySpec>(&protected.stdout).is_ok());
    assert_eq!(text(&protected.stderr), "");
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
    let preset = PolicySpec::preset("cache_aware").expect("a preset");
    assert!(document.admissions.is_empty());
    for binding in &mut document.bindings {
        assert!(binding.admission.is_none());
        assert!(!binding.overload.take().expect("overload switch").enabled);
    }
    assert_eq!(document, preset);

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
    assert_eq!(document.bindings.len(), 2);
    let sides: Vec<Option<Vec<String>>> = document
        .bindings
        .iter()
        .filter_map(|binding| binding.sessions.as_ref())
        .filter_map(|name| Some(document.sessions.get(name)?.sides.clone()))
        .collect();
    assert_eq!(sides, [Some(vec!["decode".to_string()]), None]);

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
    let answer = print(&[
        "--prefill-dp-aware",
        "false",
        "--dp-minimum-tokens-scheduler",
    ])
    .expect("the binary runs");
    assert_eq!(answer.status.code(), Some(1));
    assert_eq!(text(&answer.stdout), "");
    let stderr = text(&answer.stderr);
    assert!(
        is_one_sentence_headed(&stderr, "dp_minimum_tokens_scheduler = true: ")
            && stderr.contains("--grand-central off"),
        "{stderr}"
    );
}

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
    // A start refuses this line at the key file it cannot read; the print comes before the secrets.
    let answer = print(&["--api-key-file", "/nonexistent/smg-api-key"]).expect("the binary runs");
    assert_eq!(answer.status.code(), Some(0), "{}", text(&answer.stderr));
    assert!(!answer.stdout.is_empty());
}

#[test]
fn the_print_reads_no_file_a_start_reads() {
    // A start refuses each line; the print reads none of those flags or files.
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
