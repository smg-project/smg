use std::{env, fs, os::unix::fs::symlink, path::PathBuf};

use serde_json::json;

use super::*;
use crate::{
    bed::Programs,
    cell::{self, Mutant, CELL_FILE, SPEC_FILE},
};

fn mutant(yaml: &str) -> Mutant {
    serde_yaml::from_str(yaml).unwrap()
}

fn cell_at(cells: &Path, name: &str, spec: &str, extra: &str) -> Loaded {
    let dir = cells.join(name);
    fs::create_dir_all(&dir).unwrap();
    let cell_file = format!(
        "
shows: A cell.
{extra}
workers: [{{ name: only }}]
script: [{{ send: {{ as: one }} }}]
expect: [{{ answers: {{ of: one, status: 200 }} }}]
"
    );
    fs::write(dir.join(CELL_FILE), cell_file).unwrap();
    fs::write(dir.join(SPEC_FILE), spec).unwrap();
    cell::load(cells, &dir).unwrap()
}

fn stand_ins(out: PathBuf) -> Settings {
    Settings {
        programs: Programs {
            gateway: PathBuf::from("true"),
            mock_worker: PathBuf::from("true"),
            controller: Some(PathBuf::from("true")),
        },
        out,
        jobs: 1,
    }
}

fn built_programs() -> Option<Programs> {
    let here = env::current_exe().ok()?;
    let profile = here
        .ancestors()
        .find(|dir| dir.join("smg").is_file() && dir.join("mock-worker").is_file())?;
    Some(Programs {
        gateway: profile.join("smg"),
        mock_worker: profile.join("mock-worker"),
        controller: None,
    })
}

#[test]
fn a_spec_patch_updates_removes_and_replaces_values() {
    let base = b"
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy]
    score: [least-load]
    pick: best
bindings:
  - match: { model: '*' }
    profile: default
    shadow: default
";
    let remove_and_update = mutant(
        "
name: pick-round-robin
spec:
  profiles:
    default:
      score: null
      pick: round-robin
  bindings:
    - match: { model: '*' }
      profile: default
",
    );
    let patched = remove_and_update.patch_spec(base).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(value["apiVersion"], "smg.policy/v1");
    assert_eq!(value["profiles"]["default"]["filter"], json!(["healthy"]));
    assert!(value["profiles"]["default"].get("score").is_none());
    assert_eq!(value["profiles"]["default"]["pick"], "round-robin");
    assert!(value["bindings"][0].get("shadow").is_none());

    let scalar_to_map = mutant(
        "
name: sampled-best
spec:
  profiles:
    default:
      pick: { best: { sample: 2 } }
",
    );
    let patched = scalar_to_map.patch_spec(base).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(
        value["profiles"]["default"]["pick"],
        json!({ "best": { "sample": 2 } })
    );

    let map_to_scalar = mutant(
        "
name: plain-pick
spec:
  profiles:
    default:
      pick: passthrough
",
    );
    let patched = map_to_scalar.patch_spec(&patched).unwrap();
    let value: serde_json::Value = serde_yaml::from_slice(&patched).unwrap();
    assert_eq!(value["profiles"]["default"]["pick"], "passthrough");
}

#[test]
fn a_spec_patch_that_does_nothing_or_deletes_an_absent_key_is_refused() {
    let base = b"
apiVersion: smg.policy/v1
profiles:
  default:
    pick: best
";
    let cases = [
        (
            base.as_slice(),
            "name: same\nspec:\n  profiles:\n    default:\n      pick: best\n",
            "leaves `spec.yaml` unchanged",
        ),
        (
            base.as_slice(),
            "name: typo-null\nspec:\n  profiles:\n    default:\n      scores: null\n",
            "`spec.profiles.default.scores` is null, and `spec.yaml` has no such key",
        ),
        (
            base.as_slice(),
            "name: nested-null\nspec:\n  profiles:\n    missing:\n      score: null\n",
            "`spec.profiles.missing.score` is null, and `spec.yaml` has no such key",
        ),
        (
            base.as_slice(),
            "name: empty-nested\nspec:\n  profiles:\n    default: {}\n",
            "`spec.profiles.default` is an empty map and changes nothing",
        ),
        (
            b"apiVersion: smg.policy/v1\nprofiles:\n  a: 1\n  a: 2\n".as_slice(),
            "name: fix\nspec:\n  apiVersion: v2\n",
            "the key `a` is written twice",
        ),
        (
            b"- not\n- a-map\n".as_slice(),
            "name: fix\nspec:\n  apiVersion: v2\n",
            "`spec.yaml` is no mapping",
        ),
    ];
    for (spec, yaml, expected) in cases {
        let got = format!("{:#}", mutant(yaml).patch_spec(spec).unwrap_err());
        assert!(got.contains(expected), "{yaml}: {got}");
    }

    let huge = format!(
        "name: huge\nspec:\n  pad: \"{}\"\n",
        "x".repeat(128 * 1024 + 1)
    );
    let got = format!("{:#}", mutant(&huge).patch_spec(base).unwrap_err());
    assert!(got.contains("over 131072 bytes"), "{got}");
}

#[test]
fn plan_splits_mutated_and_unmutated_cells_and_patches_each_mutant() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let loaded = vec![
        cell_at(
            &cells,
            "plans/two",
            spec,
            "mutants:\n  - name: first\n    spec: { profiles: { rr: { pick: passthrough } } }\n  - name: second\n    spec: { profiles: { rr: { pick: random } } }",
        ),
        cell_at(
            &cells,
            "plans/plain",
            spec,
            "controller: { replicas: [lead] }",
        ),
        cell_at(
            &cells,
            "plans/one",
            spec,
            "controller: { replicas: [lead] }\nmutants:\n  - name: swap\n    spec: { profiles: { rr: { pick: passthrough } } }",
        ),
    ];

    let all = plan(&loaded, &[]).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(all.mutated_cells, 2);
    assert_eq!(all.cells, 3);
    assert_eq!(all.unmutated, ["plans/plain"]);
    assert!(all.states_controller());

    let no_ctrl = plan(&loaded, &["plans/two".into(), "plans/plain".into()]).unwrap();
    assert_eq!(no_ctrl.len(), 2);
    assert_eq!(no_ctrl.mutated_cells, 1);
    assert_eq!(no_ctrl.cells, 2);
    assert_eq!(no_ctrl.unmutated, ["plans/plain"]);
    assert!(!no_ctrl.states_controller());

    let missing = format!("{:#}", plan(&loaded, &["plans/absent".into()]).unwrap_err());
    assert!(
        missing.contains("no cell is named `plans/absent`"),
        "{missing}"
    );
}

#[test]
fn every_mutant_in_the_cells_patches_its_spec() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let dirs = cell::find(&root).unwrap();
    let cells: Vec<Loaded> = dirs
        .iter()
        .map(|dir| cell::load(&root, dir).unwrap())
        .collect();
    let planned = plan(&cells, &[]).unwrap();
    assert!(
        planned.mutated_cells >= 9 && planned.len() >= 10,
        "expected pilot mutants under cells/canaries, found {} across {}",
        planned.len(),
        planned.mutated_cells
    );
    assert_eq!(
        planned.mutated_cells + planned.unmutated.len(),
        planned.cells
    );
}

#[tokio::test]
async fn a_bed_that_does_not_come_up_fails_the_mutant_instead_of_killing_it() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let only = cell_at(
        &cells,
        "plans/only",
        spec,
        "mutants:\n  - name: break-pick\n    spec: { profiles: { rr: { pick: passthrough } } }",
    );
    let out = root.path().join("out");
    let report = run(vec![only], &[], stand_ins(out.clone())).await.unwrap();
    assert_eq!(report.outcomes.len(), 1);
    assert!(report.unmutated.is_empty());
    let entry = &report.outcomes[0];
    assert_eq!(entry.cell, "plans/only");
    assert_eq!(entry.mutant, "break-pick");
    assert_eq!(entry.outcome.name, "plans/only [break-pick]");
    assert!(!entry.passed());
    assert!(entry.killed_by.is_none());
    assert!(
        entry.outcome.findings[0].starts_with("the bed did not come up under mutant `break-pick`:"),
        "{:?}",
        entry.outcome.findings
    );
    assert_eq!(report.exit_code(), suite::A_CELL_FAILED);

    let written_spec = fs::read_to_string(entry.outcome.dir.join(SPEC_FILE)).unwrap();
    assert!(written_spec.contains("passthrough"), "{written_spec}");
}

#[tokio::test]
async fn a_run_with_only_unmutated_cells_leaves_the_run_folder_untouched() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let plain = cell_at(&cells, "plans/plain", "apiVersion: smg.policy/v1\n", "");
    let out = root.path().join("never-made");
    let report = run(vec![plain], &[], stand_ins(out.clone())).await.unwrap();
    assert!(report.outcomes.is_empty());
    assert_eq!(report.unmutated, ["plans/plain"]);
    assert_eq!(report.cells, 1);
    assert_eq!(report.exit_code(), suite::ALL_PASSED);
    assert!(!out.exists());
}

#[tokio::test]
async fn a_symlink_into_the_run_folder_refuses_a_mutant_run() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    let spec = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n";
    let only = cell_at(
        &cells,
        "plans/only",
        spec,
        "mutants:\n  - name: break-pick\n    spec: { profiles: { rr: { pick: passthrough } } }",
    );
    fs::create_dir_all(out.join("plans/only")).unwrap();
    let elsewhere = root.path().join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    symlink(&elsewhere, out.join("plans/only/break-pick")).unwrap();

    let refused = format!(
        "{:#}",
        run(vec![only], &[], stand_ins(out)).await.unwrap_err()
    );
    assert!(refused.contains("is a link"), "{refused}");
}

#[tokio::test]
async fn a_cell_kills_a_breaking_mutant_and_fails_on_a_surviving_or_invalid_mutant() {
    let Some(programs) = built_programs() else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("plans/check");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join(SPEC_FILE),
        "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    pick: round-robin\n",
    )
    .unwrap();
    fs::write(
        dir.join(CELL_FILE),
        "
shows: Round-robin splits four requests across two workers.
workers: [{ name: a }, { name: b }]
script:
  - send: { as: turns, count: 4 }
expect:
  - answers: { of: turns, status: 200, worker: { a: 2, b: 2 }, in_turn: true }
mutants:
  - name: pick-passthrough
    spec: { profiles: { rr: { pick: passthrough } } }
  - name: harmless-view
    spec: { view: { max_report_age_ms: 4000 } }
  - name: invalid-picker
    spec: { profiles: { rr: { pick: not-a-picker } } }
",
    )
    .unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let settings = Settings {
        programs,
        out: root.path().join("out"),
        jobs: 3,
    };
    let report = run(vec![loaded], &[], settings).await.unwrap();
    assert_eq!(report.outcomes.len(), 3);
    assert_eq!(report.exit_code(), suite::A_CELL_FAILED);

    assert_eq!(report.outcomes[0].mutant, "pick-passthrough");
    assert!(
        report.outcomes[0].passed(),
        "{:?}",
        report.outcomes[0].outcome.findings
    );
    assert!(report.outcomes[0].killed_by.is_some());

    assert_eq!(report.outcomes[1].mutant, "harmless-view");
    assert!(!report.outcomes[1].passed());
    assert!(
        report.outcomes[1].outcome.findings[0]
            .contains("the cell still passed under mutant `harmless-view`"),
        "{:?}",
        report.outcomes[1].outcome.findings
    );

    assert_eq!(report.outcomes[2].mutant, "invalid-picker");
    assert!(!report.outcomes[2].passed());
    assert!(
        report.outcomes[2].outcome.findings[0]
            .starts_with("the bed did not come up under mutant `invalid-picker`:"),
        "{:?}",
        report.outcomes[2].outcome.findings
    );
}
