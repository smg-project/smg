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

#[tokio::test]
async fn a_cell_whose_bed_does_not_come_up_fails_and_fails_the_run() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    // Stand-in programs that end at once: no worker ever answers.
    let settings = Settings {
        programs: Programs {
            gateway: PathBuf::from("true"),
            mock_worker: PathBuf::from("true"),
        },
        out: root.path().join("out"),
        jobs: 1,
    };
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
