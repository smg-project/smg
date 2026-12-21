use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use serde_yaml::Value;

use super::*;

#[derive(Deserialize)]
struct CellManifest {
    #[serde(default)]
    not_under: Option<Vec<NotUnderEntry>>,
    #[serde(default)]
    script: Option<Vec<ScriptStep>>,
}

#[derive(Deserialize)]
struct NotUnderEntry {
    file: Option<String>,
}

#[derive(Deserialize)]
struct ScriptStep {
    spec: Option<SpecStep>,
}

#[derive(Deserialize)]
struct SpecStep {
    file: String,
    #[serde(default)]
    refused: bool,
}

fn cell_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut open = vec![root.to_path_buf()];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable folder") {
            let path = entry.expect("a folder entry").path();
            if path.is_dir() {
                open.push(path);
            } else if path.file_name().is_some_and(|name| name == "cell.yaml") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn cell_specs(root: &Path) -> Vec<PathBuf> {
    let mut found = BTreeSet::new();
    for cell in cell_files(root) {
        let dir = cell.parent().expect("a cell folder");
        found.insert(dir.join("spec.yaml"));
        let text = std::fs::read_to_string(&cell).expect("a readable cell");
        let manifest: CellManifest = serde_yaml::from_str(&text).expect("a cell in YAML");
        for entry in manifest.not_under.into_iter().flatten() {
            if let Some(file) = entry.file {
                found.insert(dir.join(file));
            }
        }
        for step in manifest.script.into_iter().flatten() {
            if let Some(spec) = step.spec.filter(|spec| !spec.refused) {
                found.insert(dir.join(spec.file));
            }
        }
    }
    found.into_iter().collect()
}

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

fn refused_specs(specs: &[PathBuf]) -> Vec<String> {
    specs
        .iter()
        .filter_map(|path| started(path).err().map(|why| format!("{path:?}: {why}")))
        .collect()
}

#[test]
fn every_end_to_end_cell_spec_starts_the_gateway() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway_e2e/cells");
    let specs = cell_specs(&root);
    assert!(!specs.is_empty(), "the cells are found under {root:?}");
    assert!(
        specs
            .iter()
            .any(|path| path.file_name().is_some_and(|name| name != "spec.yaml")),
        "extra cell specs are collected alongside spec.yaml under {root:?}"
    );
    let refused = refused_specs(&specs);
    assert!(refused.is_empty(), "{refused:#?}");
}

const VALID_SPEC: &str = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\nbindings:\n  - match: { model: \"*\" }\n    profile: rr\n";

#[test]
fn a_broken_not_under_spec_is_refused() {
    let dir = tempfile::tempdir().expect("a temp folder");
    let cell = dir.path().join("sample");
    std::fs::create_dir(&cell).expect("a cell folder");
    let broken = format!("{VALID_SPEC}view:\n  max_report_age_ms: 1000\n");
    std::fs::write(cell.join("spec.yaml"), VALID_SPEC).expect("write spec.yaml");
    std::fs::write(cell.join("not-under-broken.yaml"), broken).expect("write not_under spec");
    std::fs::write(
        cell.join("cell.yaml"),
        "shows: broken not_under spec is caught\nnot_under:\n  - file: not-under-broken.yaml\n",
    )
    .expect("write cell.yaml");

    let refused = refused_specs(&cell_specs(dir.path()));
    assert_eq!(refused.len(), 1, "{refused:#?}");
    assert!(
        refused[0].contains("not-under-broken.yaml"),
        "{}",
        refused[0]
    );
}

#[test]
fn script_spec_steps_check_accepted_and_skip_refused() {
    let dir = tempfile::tempdir().expect("a temp folder");
    let cell = dir.path().join("sample");
    std::fs::create_dir(&cell).expect("a cell folder");
    let broken = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\nbindings:\n  - match: { model: \"*\" }\n    profile: missing\n";
    std::fs::write(cell.join("spec.yaml"), VALID_SPEC).expect("write spec.yaml");
    std::fs::write(cell.join("spec-2.yaml"), broken).expect("write spec-2.yaml");
    std::fs::write(cell.join("refused.yaml"), broken).expect("write refused.yaml");
    std::fs::write(
        cell.join("cell.yaml"),
        "shows: accepted script spec is checked while refused spec is skipped\nscript:\n  - spec: { file: spec-2.yaml }\n  - spec: { file: refused.yaml, refused: true }\n",
    )
    .expect("write cell.yaml");

    let specs = cell_specs(dir.path());
    assert!(
        !specs.iter().any(|path| path.ends_with("refused.yaml")),
        "{specs:#?}"
    );
    let refused = refused_specs(&specs);
    assert_eq!(refused.len(), 1, "{refused:#?}");
    assert!(refused[0].contains("spec-2.yaml"), "{}", refused[0]);
}

/// Every cell runs under Grand Central with its own spec, where no worker
/// turns overloaded, so the gauge's model series is never written, not even 0.
#[test]
fn no_cell_reads_the_overloaded_gauge() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway_e2e/cells");
    let reading: Vec<PathBuf> = cell_files(&root)
        .into_iter()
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
