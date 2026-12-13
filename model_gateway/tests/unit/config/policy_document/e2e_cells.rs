//! Every end-to-end cell's spec starts this gateway. A cell's own check
//! reads its spec file as bytes, so a spec the gateway refuses would fail
//! only when the cell runs, at the gateway's start, before any of its
//! answers is checked.

use std::path::{Path, PathBuf};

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
