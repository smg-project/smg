//! Every end-to-end cell's spec starts this gateway. A cell's own check
//! reads its spec file as bytes, so a spec the gateway refuses would fail
//! only when the cell runs, at the gateway's start, before any of its
//! answers is checked.

use std::path::{Path, PathBuf};

use serde_yaml::Value;

use super::*;

/// The folders under `root` that hold a `spec.yaml`.
fn cell_specs(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut open = vec![root.to_path_buf()];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable folder") {
            let path = entry.expect("a folder entry").path();
            if path.is_dir() {
                open.push(path);
            } else if path.file_name().is_some_and(|name| name == "spec.yaml") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Whether `node` holds a metric check on the overloaded-workers gauge.
fn reads_the_overloaded_gauge(node: &Value) -> bool {
    match node {
        Value::Mapping(fields) => {
            fields.get("name").and_then(Value::as_str) == Some("smg_workers_overloaded")
                || fields.values().any(reads_the_overloaded_gauge)
        }
        Value::Sequence(items) => items.iter().any(reads_the_overloaded_gauge),
        _ => false,
    }
}

/// The start's own check of the spec file at `path`, over the settings the
/// cell's gateway runs with: Grand Central on, and the tenant header
/// trusted where the cell's `cell.yaml` asks for it.
fn started(path: &Path) -> Result<(), String> {
    let cell = std::fs::read_to_string(path.with_file_name("cell.yaml")).unwrap_or_default();
    let config = RouterConfig::builder()
        .grand_central(true)
        .trust_tenant_header(cell.contains("--trust-tenant-header"))
        .maybe_policy_spec_path(path.to_str())
        .build_with_validation(false)
        .map_err(|error| format!("{error:#}"))?;
    let stages = config.stage_table(None);
    let document = config
        .policy_document_in_force_over(&stages, None)
        .map_err(|error| format!("{error:#}"))?;
    config
        .hosted_policy(&document, &stages)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[test]
fn every_end_to_end_cell_spec_starts_the_gateway() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway_e2e/cells");
    let specs = cell_specs(&root);
    assert!(!specs.is_empty(), "the cells are found under {root:?}");
    let refused: Vec<String> = specs
        .iter()
        .filter_map(|path| started(path).err().map(|why| format!("{path:?}: {why}")))
        .collect();
    assert!(refused.is_empty(), "{refused:#?}");
}

/// Every cell runs under Grand Central with its own spec, where no worker
/// turns overloaded, so the gauge's model series is never written, not even 0.
#[test]
fn no_cell_reads_the_overloaded_gauge() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway_e2e/cells");
    let reading: Vec<PathBuf> = cell_specs(&root)
        .into_iter()
        .map(|spec| spec.with_file_name("cell.yaml"))
        .filter(|cell| {
            let text = std::fs::read_to_string(cell).expect("a readable cell");
            let script: Value = serde_yaml::from_str(&text).expect("a cell in YAML");
            reads_the_overloaded_gauge(&script)
        })
        .collect();
    assert!(reading.is_empty(), "{reading:#?}");
}

#[test]
fn a_read_of_the_overloaded_gauge_is_found_whatever_value_it_expects() {
    let found = |text: &str| {
        reads_the_overloaded_gauge(&serde_yaml::from_str::<Value>(text).expect("a script in YAML"))
    };
    for (script, reads) in [
        (
            "- until: { metric: { name: smg_workers_overloaded, is: 1 } }",
            true,
        ),
        (
            "- until: { metric: { name: smg_workers_overloaded, is: 0 } }",
            true,
        ),
        (
            "expect: [{ metric: { name: smg_workers_overloaded, labels: { model: m } } }]",
            true,
        ),
        (
            "- until: { metric: { name: smg_policy_admission_load_limit_use_ratio, is: 0 } }",
            false,
        ),
    ] {
        assert_eq!(found(script), reads, "{script}");
    }
}
