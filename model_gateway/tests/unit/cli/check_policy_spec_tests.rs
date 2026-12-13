//! The policy check shared by the gateway and hosts that build their own configuration.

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

/// A `kv-pressure` spread below 1 keeps `prefix-affinity` off a sampled pool.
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

/// A path whose document was never loaded is refused, as a start refuses
/// it, and not passed under that path's name.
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
