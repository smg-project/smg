use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use serde_yaml::Value;
use smg_grand_central::document::{PlanName, ProfileNames, ProfileSpec};

use super::*;

/// Mirrors `Cell::not_under` (`crates/gateway_e2e/src/cell.rs`) and `Step::Spec(SpecChange)`
/// (`cell/step.rs`, `cell/spec_change.rs`); keep keys aligned with the harness schema.
#[derive(Deserialize)]
struct CellManifest {
    not_under: Option<Vec<NotUnderEntry>>,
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

struct CollectedSpecs {
    paths: Vec<PathBuf>,
    not_under: usize,
    script: usize,
}

fn cell_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut missing_manifests = Vec::new();
    let mut open = vec![root.to_path_buf()];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable folder") {
            let path = entry.expect("a folder entry").path();
            if path.is_dir() {
                open.push(path);
            } else if path.file_name().is_some_and(|name| name == "cell.yaml") {
                found.push(path);
            } else if path.file_name().is_some_and(|name| name == "spec.yaml")
                && !path.with_file_name("cell.yaml").is_file()
            {
                missing_manifests.push(path);
            }
        }
    }
    missing_manifests.sort();
    assert!(
        missing_manifests.is_empty(),
        "spec.yaml without sibling cell.yaml: {missing_manifests:#?}"
    );
    found.sort();
    found
}

fn cell_specs(root: &Path) -> CollectedSpecs {
    let mut found = BTreeSet::new();
    let mut not_under = 0;
    let mut script = 0;
    for cell in cell_files(root) {
        let dir = cell.parent().expect("a cell folder");
        found.insert(dir.join("spec.yaml"));
        let text = std::fs::read_to_string(&cell).expect("a readable cell");
        let manifest: CellManifest = serde_yaml::from_str(&text).expect("a cell in YAML");
        for entry in manifest.not_under.into_iter().flatten() {
            if let Some(file) = entry.file {
                not_under += 1;
                found.insert(dir.join(file));
            }
        }
        for step in manifest.script.into_iter().flatten() {
            if let Some(spec) = step.spec.filter(|spec| !spec.refused) {
                script += 1;
                found.insert(dir.join(spec.file));
            }
        }
    }
    CollectedSpecs {
        paths: found.into_iter().collect(),
        not_under,
        script,
    }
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

fn yaml_files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut open = vec![root.to_path_buf()];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(&dir).expect("a readable folder") {
            let path = entry.expect("a folder entry").path();
            if path.is_dir() {
                open.push(path);
            } else if path.extension().is_some_and(|kind| kind == "yaml") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// `document` over two sets of workers, with a `shadow` on each binding that may have one.
fn shadowed(mut document: PolicySpec) -> PolicySpec {
    let sides = ["lane=live", "lane=trial"].map(str::to_owned);
    document.view.labels.extend(sides);
    if document.bindings.is_empty() {
        let every = r#"[{"profile":""}]"#;
        document.bindings = serde_json::from_str(every).expect("a binding");
        let only = document.profiles.keys().next().cloned();
        document.bindings[0].profile = only.map(ProfileNames::One);
    }
    for binding in &mut document.bindings {
        binding.labels.push("lane=live".to_owned());
        if binding.plan.unwrap_or_default() == PlanName::Single {
            let copies = r#"[{"labels":["lane=trial"]}]"#;
            binding.shadow = serde_json::from_str(copies).expect("a shadow");
        }
    }
    document
}

#[test]
fn every_spec_that_takes_a_shadow_gives_a_document_for_its_copies() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/gateway_e2e");
    let config = RouterConfig::builder()
        .grand_central(true)
        .trust_tenant_header(true)
        .build_with_validation(false)
        .expect("a gateway");
    let stages = config.stage_table(None).sending_copies();
    let (mut taken, mut timed, mut refused) = (0, 0, Vec::new());
    for path in ["cells", "documents"]
        .map(|part| yaml_files(&root.join(part)))
        .concat()
    {
        let text = std::fs::read_to_string(&path).expect("a readable file");
        let Ok(document) = serde_yaml::from_str::<PolicySpec>(&text) else {
            continue;
        };
        let document = shadowed(document);
        // A document of pairs alone takes no `shadow`.
        let Some(copies) = document.for_copies().next() else {
            continue;
        };
        if config.hosted_policy(&document, &stages).is_err() {
            continue;
        }
        taken += 1;
        let states_a_time = |profile: &ProfileSpec| {
            profile.sent_ttl_ms.is_some() || profile.sent_report_delay_ms.is_some()
        };
        timed += usize::from(document.profiles.values().any(states_a_time));
        if let Err(why) = config.hosted_policy(&copies, &stages) {
            refused.push(format!("{path:?}: {why}"));
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
    assert!(
        taken >= 200 && timed > 0,
        "{taken} specs, {timed} with a time of a send"
    );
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
    assert!(
        !specs.paths.is_empty(),
        "the cells are found under {root:?}"
    );
    assert!(
        specs.not_under > 0,
        "not_under specs are collected under {root:?}"
    );
    assert!(
        specs.script > 0,
        "accepted script specs are collected under {root:?}"
    );
    let refused = refused_specs(&specs.paths);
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

    let specs = cell_specs(dir.path());
    assert_eq!(specs.not_under, 1);
    let refused = refused_specs(&specs.paths);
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
    assert_eq!(specs.script, 1);
    assert!(
        !specs
            .paths
            .iter()
            .any(|path| path.ends_with("refused.yaml")),
        "{:#?}",
        specs.paths
    );
    let refused = refused_specs(&specs.paths);
    assert_eq!(refused.len(), 1, "{refused:#?}");
    assert!(refused[0].contains("spec-2.yaml"), "{}", refused[0]);
}

#[test]
#[should_panic(expected = "spec.yaml without sibling cell.yaml")]
fn a_spec_without_a_cell_manifest_fails_discovery() {
    let dir = tempfile::tempdir().expect("a temp folder");
    let cell = dir.path().join("orphan");
    std::fs::create_dir(&cell).expect("a cell folder");
    std::fs::write(cell.join("spec.yaml"), VALID_SPEC).expect("write spec.yaml");

    let _ = cell_files(dir.path());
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
