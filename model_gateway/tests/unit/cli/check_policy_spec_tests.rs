use std::io::{BufWriter, ErrorKind};

use smg_grand_central::document::PolicySpec;

use super::write_policy_check;
use crate::{
    check_policy_spec,
    config::RouterConfig,
    server::{Extensions, ServerConfig},
};

#[test]
fn profile_rows_escape_names_keep_stage_order_and_show_only_built_in_parameters() {
    let spec: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "team\none": {
                    "filter": ["healthy", {"local-filter": {"limit": 9}}],
                    "score": [{"price": {"unit": 7}}, {"least-load": {"weight": 2}}, "price"],
                    "pick": {"best": {"sample": 4}}
                },
                "plain": {"pick": {"local\"pick": {"size": 3}}}
            }
        }"#,
    )
    .expect("a document with host stages");

    let mut output = Vec::new();
    write_policy_check(&mut output, "(inline)", &spec).expect("a report");
    assert_eq!(
        String::from_utf8(output).expect("a UTF-8 report"),
        r#"Grand Central: the policy spec (inline) passes this gateway's checks
Grand Central: stages named by each profile
- "plain": filter=[] score=[] pick="local\"pick"
- "team\none": filter=["healthy", "local-filter"] score=["price", {"least-load":{"weight":2.0}}, "price"] pick={"best":{"sample":4}}
"#
    );
}

#[test]
fn a_row_shows_the_kv_pressure_spread_that_decides_whether_best_can_sample() {
    let row_for = |spread: &str| {
        let spec: PolicySpec = serde_json::from_str(&format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "profiles": {{
                    "cache": {{
                        "score": ["prefix-affinity", {{"kv-pressure": {{"spread": {spread}}}}}],
                        "pick": {{"best": {{"sample": 4}}}}
                    }}
                }}
            }}"#
        ))
        .expect("a prefix-affinity document");
        let mut output = Vec::new();
        write_policy_check(&mut output, "(inline)", &spec).expect("a report");
        let report = String::from_utf8(output).expect("a UTF-8 report");
        report
            .lines()
            .last()
            .map(str::to_owned)
            .expect("a profile row")
    };
    assert_eq!(
        row_for("1"),
        r#"- "cache": filter=[] score=["prefix-affinity", {"kv-pressure":{"weight":1.0,"spread":1.0}}] pick={"best":{"sample":4}}"#
    );
    assert_eq!(
        row_for("0.5"),
        r#"- "cache": filter=[] score=["prefix-affinity", {"kv-pressure":{"weight":1.0,"spread":0.5}}] pick={"best":{"sample":4}}"#
    );
}

#[test]
fn a_check_propagates_write_and_flush_errors_after_the_pass_line() {
    const PASS: &[u8] = b"Grand Central: the policy spec file.yaml passes this gateway's checks\n";
    let spec = PolicySpec::preset("round_robin").expect("a stock policy");
    for capacity in [0, 1024] {
        let mut bytes = [0; PASS.len()];
        let out = BufWriter::with_capacity(capacity, bytes.as_mut_slice());
        let error = write_policy_check(out, "file.yaml", &spec)
            .expect_err("only the pass line fits in the output");
        assert_eq!(error.kind(), ErrorKind::WriteZero);
        assert_eq!(bytes.as_slice(), PASS);
    }
}

#[test]
fn a_check_requires_a_supplied_policy_document() {
    for grand_central in [false, true] {
        let config = ServerConfig::minimal(RouterConfig {
            grand_central,
            ..RouterConfig::default()
        });
        let refusal = check_policy_spec(&config, Extensions::default())
            .expect_err("the host supplied no document");
        assert!(refusal.contains("policy_spec"), "{refusal}");
    }
}

#[test]
fn a_host_can_check_a_document_without_a_path() {
    let check = |document| {
        let config = ServerConfig::minimal(RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        });
        check_policy_spec(&config, Extensions::default())
    };
    let mut document = PolicySpec::preset("round_robin").expect("a stock policy");
    check(document.clone()).expect("the supplied document passes");

    document.bindings[0].profile = Some("unwritten".into());
    let refusal = check(document).expect_err("the binding names an unknown profile");
    assert!(refusal.contains("unwritten"), "{refusal}");
}

#[test]
fn a_path_whose_document_was_never_loaded_is_refused() {
    let config = ServerConfig::minimal(RouterConfig {
        grand_central: true,
        policy_spec_path: Some("routing.yaml".to_owned()),
        ..RouterConfig::default()
    });
    let refusal = check_policy_spec(&config, Extensions::default())
        .expect_err("a check refuses what a start refuses");
    assert!(
        refusal.contains("the policy document of this path is not loaded"),
        "{refusal}"
    );
}

#[test]
fn check_policy_spec_warns_once_for_non_prefill_bucket_and_stays_quiet_for_prefill() {
    use tracing_subscriber::fmt::writer::BoxMakeWriter;

    use super::warning_rows;
    use crate::{
        config::RoutingMode,
        observability::logging::test_support::{Capture, TestSubscriber},
        server::policy_spec_checked,
    };

    let check = |document: PolicySpec, mode: RoutingMode| {
        let config = ServerConfig::minimal(RouterConfig {
            grand_central: true,
            mode,
            policy_spec: Some(document),
            ..RouterConfig::default()
        });
        let capture = Capture::default();
        let subscriber = TestSubscriber::install(warning_rows(BoxMakeWriter::new(capture.clone())));
        let result = policy_spec_checked(&config, Extensions::default());
        drop(subscriber);
        result.expect("the supplied document passes");
        capture.text()
    };
    fn bucket_rows(said: &str) -> Vec<&str> {
        said.lines()
            .filter(|line| line.contains("only scores `prefill`"))
            .collect()
    }
    fn one_bucket_row<'a>(said: &'a str, label: &str) -> &'a str {
        let rows = bucket_rows(said);
        assert_eq!(rows.len(), 1, "{label}: {said}");
        rows[0]
    }
    let parse = |json: &str| serde_json::from_str::<PolicySpec>(json).expect("a valid document");
    let regular = RoutingMode::Regular {
        worker_urls: Vec::new(),
    };
    let pair_mode = RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    };

    let single = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}},
            "bindings":[{"match":{"model":"*"},"profile":"b"}]}"#,
    );
    let said = check(single, regular.clone());
    let row = one_bucket_row(&said, "single warns once");
    assert!(row.starts_with("WARNING:"), "{row}");
    for expected in ["outside `prefill`", "0.0", "random routing"] {
        assert!(row.contains(expected), "{expected}: {row}");
    }
    assert!(
        row.ends_with("generation=1 bindings=0 (single, profile b)"),
        "{row}"
    );

    let implicit = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}}}"#,
    );
    let said = check(implicit, regular);
    let row = one_bucket_row(&said, "implicit single warns once");
    assert!(row.starts_with("WARNING:"), "{row}");
    assert!(
        row.ends_with("generation=1 bindings=0 (single, profile b)"),
        "{row}"
    );

    let decode_bucket = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "rr":{"filter":["healthy"],"pick":"round-robin"},
              "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}
            },
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                         "profile":{"prefill":"rr","decode":"b"}}]}"#,
    );
    let said = check(decode_bucket, pair_mode.clone());
    let row = one_bucket_row(&said, "pd-pair decode warns once");
    assert!(row.starts_with("WARNING:"), "{row}");
    assert!(
        row.ends_with("generation=1 bindings=0 (decode, profile b)"),
        "{row}"
    );

    let prefill_bucket = parse(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{
              "rr":{"filter":["healthy"],"pick":"round-robin"},
              "b":{"filter":["healthy"],"score":["bucket"],"pick":"best"}
            },
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
                         "profile":{"prefill":"b","decode":"rr"}}]}"#,
    );
    let said = check(prefill_bucket, pair_mode);
    assert!(
        bucket_rows(&said).is_empty(),
        "pd-pair prefill emits zero warnings: {said}"
    );
}

#[test]
fn check_policy_spec_warns_once_with_serving_identities_and_warns_for_priority_header() {
    use tracing_subscriber::fmt::writer::BoxMakeWriter;

    use super::warning_rows;
    use crate::{
        observability::logging::test_support::{Capture, TestSubscriber},
        server::policy_spec_checked,
    };

    let check = |json: &str| {
        let document: PolicySpec = serde_json::from_str(json).expect("well-formed document");
        let config = ServerConfig::minimal(RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        });
        let capture = Capture::default();
        let subscriber = TestSubscriber::install(warning_rows(BoxMakeWriter::new(capture.clone())));
        let result = policy_spec_checked(&config, Extensions::default());
        drop(subscriber);
        result.expect("the supplied document passes");
        capture.text()
    };

    let unserved = check(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{"*":{"max_priority":0},"auth:vip":{"max_priority":100}},
            "profiles":{"p":{"pick":"random"}},
            "admissions":{"sla":{
                "load_limits":{"single":[{"limit":10,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":5},
                    "queues":[{"priority":300,"size":10,"timeout_ms":1000},
                              {"priority":100,"size":10,"timeout_ms":1000},
                              {"priority":0,"size":10,"timeout_ms":1000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"sla"}]}"#,
    );
    let queue_rows: Vec<_> = unserved
        .lines()
        .filter(|line| {
            line.contains("no new request reaches under this spec")
                || line.contains("sits above the highest priority reachable")
        })
        .collect();
    assert_eq!(queue_rows.len(), 1, "expected 1 warning: {unserved}");
    assert!(
        queue_rows[0].contains("serving identities in force") && queue_rows[0].contains("above 0"),
        "{queue_rows:?}"
    );

    let redundant_header = check(
        r#"{"apiVersion":"smg.policy/v1","generation":2,
            "view":{"headers":["x-smg-priority"],
                    "priority":{"header":"x-smg-priority",
                                "values":{"system":200,"interactive":100,"default":0,"bulk":-100},
                                "default":0}},
            "profiles":{"p":{"pick":"random"}}}"#,
    );
    let header_rows: Vec<_> = redundant_header
        .lines()
        .filter(|line| line.contains("has no effect on priority"))
        .collect();
    assert_eq!(
        header_rows.len(),
        1,
        "expected 1 priority header warning: {redundant_header}"
    );
    assert!(
        header_rows[0].contains("view.headers[0]"),
        "{header_rows:?}"
    );
}
