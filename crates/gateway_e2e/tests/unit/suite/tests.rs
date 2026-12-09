use super::*;
use crate::cell::{self, CELL_FILE, SPEC_FILE};

/// A cells folder under `root` that holds one cell, `plans/only`.
fn cells_under(root: &Path) -> PathBuf {
    let cells = root.join("cells");
    let only = cells.join("plans/only");
    fs::create_dir_all(&only).unwrap();
    let cell_file = "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(only.join(CELL_FILE), cell_file).unwrap();
    fs::write(only.join(SPEC_FILE), "apiVersion: smg.policy/v1\n").unwrap();
    cells
}

/// A run into `out` with stand-in programs that end at once: no worker ever
/// answers.
fn stand_ins(out: PathBuf) -> Settings {
    Settings {
        programs: Programs {
            gateway: PathBuf::from("true"),
            mock_worker: PathBuf::from("true"),
        },
        out,
        jobs: 1,
    }
}

#[tokio::test]
async fn a_cell_whose_bed_does_not_come_up_fails_and_fails_the_run() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let settings = stand_ins(root.path().join("out"));
    let outcomes = run(vec![only], settings).await.unwrap();
    assert_eq!(outcomes.len(), 1);
    let failed = &outcomes[0];
    assert_eq!(failed.name, "plans/only");
    assert!(!failed.passed());
    assert_eq!(failed.findings.len(), 1, "{:?}", failed.findings);
    assert!(
        failed.findings[0].starts_with("the cell did not run to its end: worker-only ended: "),
        "{:?}",
        failed.findings
    );
    // The cell's logs stand in the run folder, under the cell's name.
    assert_eq!(failed.dir, root.path().join("out/plans/only"));
    assert!(failed.dir.join("worker-only.log").is_file());

    // One failed cell fails the run, whatever passed beside it.
    assert_eq!(exit_code(&outcomes), A_CELL_FAILED);
    let passed = Outcome {
        findings: Vec::new(),
        ..failed.clone()
    };
    assert!(passed.passed());
    assert_eq!(exit_code(&[passed.clone(), failed.clone()]), A_CELL_FAILED);
    assert_eq!(exit_code(&[passed]), ALL_PASSED);
}

#[test]
fn a_run_folder_that_meets_the_cells_folder_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let spec = cells.join("plans/only").join(SPEC_FILE);

    // Apart: a folder beside the cells folder, whether it stands yet or not.
    apart(&root.path().join("out"), &cells).unwrap();
    apart(&root.path().join("not/yet/there"), &cells).unwrap();
    apart(&root.path().join("not-there/../out"), &cells).unwrap();

    // The cells folder itself, by two spellings: a cell's run folder would
    // be the cell's own, and its spec would be copied onto itself. A folder
    // inside the cells folder, whether it stands yet or not. A folder that
    // holds the cells folder.
    for out in [
        cells.clone(),
        cells.join("plans/.."),
        // A path through a folder that does not stand yet, back into the
        // cells folder: the run would make that folder on its way.
        root.path().join("not-there/../cells"),
        root.path().join("not-there/deeper/../../cells/plans"),
        cells.join("plans"),
        cells.join("not/yet/there"),
        root.path().to_path_buf(),
    ] {
        let refusal = format!("{:#}", apart(&out, &cells).unwrap_err());
        assert!(
            refusal.contains("are not apart"),
            "{}: {refusal}",
            out.display()
        );
    }
    // A refusal wrote nothing: the cell's spec is whole.
    assert_eq!(
        fs::read_to_string(spec).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_cell_whose_run_folder_leads_out_of_the_run_folder_does_not_run() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let own = cells.join("plans/only");
    let only = cell::load(&cells, &own).unwrap();
    // A run folder that is apart from the cells folder, and in which the
    // cell's group is a link into the cells: the cell's run folder would be
    // the cell's own folder.
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    symlink(cells.join("plans"), out.join("plans")).unwrap();
    apart(&out, &cells).unwrap();
    let outcomes = run(vec![only], stand_ins(out)).await.unwrap();
    let findings = &outcomes[0].findings;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("leads out of the run folder"),
        "{findings:?}"
    );
    // The cell did not run: its spec is whole, and no log stands beside it.
    assert_eq!(
        fs::read_to_string(own.join(SPEC_FILE)).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!own.join("worker-only.log").exists());

    // A run folder that is a link itself is the folder it leads to, and a
    // cell's run folder lies inside it, whether it stands yet or not.
    let (real, linked) = (root.path().join("real"), root.path().join("linked"));
    fs::create_dir_all(&real).unwrap();
    symlink(&real, &linked).unwrap();
    inside(&linked.join("plans/only"), &linked).unwrap();
    inside(
        &root.path().join("new/plans/only"),
        &root.path().join("new"),
    )
    .unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn a_cell_whose_spec_leads_into_the_run_folder_does_not_run() {
    use std::os::unix::fs::symlink;

    // A link on the cell's folder, to the cell's own run folder, or a link
    // on the spec alone, to the copy in that folder: either way the spec
    // that a run would copy is the copy it removes first.
    for on_folder in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let cells = cells_under(root.path());
        let (out, own) = (root.path().join("out"), cells.join("plans/only"));
        let kept = out.join("plans/only");
        fs::create_dir_all(out.join("plans")).unwrap();
        if on_folder {
            fs::rename(&own, &kept).unwrap();
            symlink(&kept, &own).unwrap();
        } else {
            fs::create_dir(&kept).unwrap();
            fs::rename(own.join(SPEC_FILE), kept.join(SPEC_FILE)).unwrap();
            symlink(kept.join(SPEC_FILE), own.join(SPEC_FILE)).unwrap();
        }
        apart(&out, &cells).unwrap();
        let cell = cell::load(&cells, &own).unwrap();
        let outcomes = run(vec![cell], stand_ins(out)).await.unwrap();
        let findings = &outcomes[0].findings;
        assert!(
            findings[0].contains("leads into the run folder"),
            "a link on the folder ({on_folder}): {findings:?}"
        );
        // The cell did not run: its spec stands.
        let spec = fs::read_to_string(kept.join(SPEC_FILE)).unwrap();
        assert_eq!(spec, "apiVersion: smg.policy/v1\n");
    }
}
