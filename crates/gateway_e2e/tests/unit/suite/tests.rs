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
    let outcomes = run(vec![only], &[], settings).await.unwrap();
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
    let out = whole(&root.path().join("out")).unwrap();
    assert_eq!(failed.dir, out.join("plans/only"));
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

#[tokio::test]
async fn a_run_of_no_cell_or_of_two_cells_in_one_folder_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let out = root.path().join("out");
    // A name that no cell carries, and no cell at all: either run would run
    // nothing and pass.
    let unknown = ["plans/onyl".to_string()];
    let refused = run(vec![only.clone()], &unknown, stand_ins(out.clone())).await;
    let refused = format!("{:#}", refused.unwrap_err());
    assert_eq!(refused, "no cell is named `plans/onyl`");
    let refused = run(Vec::new(), &[], stand_ins(out.clone())).await;
    assert_eq!(format!("{:#}", refused.unwrap_err()), "no cell to run");
    // No run was made: its folder does not stand.
    assert!(!out.exists());
    // Two cells whose names are one folder in the run folder, by the same
    // letters or by another spelling of the path: both would run in it. The
    // folder is known by what it is once it stands, so a file system that
    // holds two names for one, as one that folds case does, says so too.
    for twin in ["plans/only", "plans//only", "plans/./only", "plans/only/"] {
        let twin = Loaded {
            name: twin.to_string(),
            ..only.clone()
        };
        let said = format!("the cells `plans/only` and `{}` have one", twin.name);
        let refused = run(vec![only.clone(), twin], &[], stand_ins(out.clone())).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(refused.starts_with(&said), "{refused}");
    }
    // The folder was made to be read, and no cell ran in it: it is empty.
    let made = fs::read_dir(out.join("plans/only")).unwrap();
    assert_eq!(made.count(), 0);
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
    // The run folder is read as the folder its path will name: by its own
    // path, and by one through a folder that does not stand yet, which a
    // run would make on its way.
    for out in [out, root.path().join("not-there/../out")] {
        let refused = run(vec![only.clone()], &[], stand_ins(out)).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(
            refused.starts_with("the cell plans/only: its run folder ")
                && refused.contains("does not stand in the run folder"),
            "{refused}"
        );
    }
    assert!(!root.path().join("not-there").exists());
    // No cell ran: its spec is whole, and no log stands beside it.
    assert_eq!(
        fs::read_to_string(own.join(SPEC_FILE)).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!own.join("worker-only.log").exists());

    // A run folder that is a link itself is the folder it leads to, and a
    // cell's run folder stands in it, whether it stands yet or not.
    let (real, linked) = (root.path().join("real"), root.path().join("linked"));
    fs::create_dir_all(real.join("others")).unwrap();
    symlink(&real, &linked).unwrap();
    inside("plans/only", &linked).unwrap();
    inside("plans/only", &root.path().join("new")).unwrap();
    // A link there on the cell's path is refused, whether it leads to
    // another folder of the run folder or to none yet: the cell would write
    // over the files of the cell whose own folder that is, or will be.
    for to in ["others", "not-yet"] {
        symlink(real.join(to), real.join("plans")).unwrap();
        let refusal = format!("{:#}", inside("plans/only", &linked).unwrap_err());
        assert!(
            refusal.contains("does not stand in the run folder"),
            "{to}: {refusal}"
        );
        fs::remove_file(real.join("plans")).unwrap();
    }
    // So is a name that is no path of plain names: joined to the run
    // folder, it names a folder elsewhere.
    for name in ["", "/tmp/elsewhere", "../beside", "plans/../.."] {
        let refusal = format!("{:#}", inside(name, &linked).unwrap_err());
        assert!(
            refusal.contains("is not a path of plain names"),
            "{name}: {refusal}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn a_run_is_refused_where_a_cells_file_leads_into_the_run_folder() {
    use std::os::unix::fs::symlink;

    // What stands at `from` is moved to `to`, and `from` is a link to it.
    let linked = |from: &Path, to: &Path| {
        fs::rename(from, to).unwrap();
        symlink(to, from).unwrap();
    };
    // The links that a run would remove a cell's file by, or the link that
    // leads to it. The cell's folder is its own run folder. The spec alone
    // is the copy in that folder. Both: the folder is the run folder, and
    // the spec there is a link to a file elsewhere. A chain: the spec leads
    // to a link of the run folder, which leads elsewhere. The cell file is
    // a file of the run folder. Another cell's spec is the copy in this
    // cell's run folder. The last two are none of them: a spec that is a
    // link to a file elsewhere, and cells that are named by a path through
    // the run folder and back out of it.
    for links in [
        "folder",
        "spec",
        "both",
        "chain",
        "cell file",
        "other",
        "none",
        "spelled",
    ] {
        let root = tempfile::tempdir().unwrap();
        let cells = cells_under(root.path());
        let (out, own) = (root.path().join("out"), cells.join("plans/only"));
        let (kept, shared) = (out.join("plans/only"), root.path().join("shared.yaml"));
        let spec = own.join(SPEC_FILE);
        fs::create_dir_all(&kept).unwrap();
        match links {
            "folder" => linked(&own, &kept),
            "spec" => linked(&spec, &kept.join(SPEC_FILE)),
            "both" => {
                linked(&own, &kept);
                linked(&kept.join(SPEC_FILE), &shared);
            }
            "chain" => {
                linked(&spec, &shared);
                linked(&spec, &out.join("via"));
            }
            "cell file" => linked(&own.join(CELL_FILE), &kept.join(CELL_FILE)),
            "other" => {
                let other = cells.join("plans/other");
                fs::create_dir(&other).unwrap();
                fs::copy(own.join(CELL_FILE), other.join(CELL_FILE)).unwrap();
                fs::copy(&spec, other.join(SPEC_FILE)).unwrap();
                linked(&other.join(SPEC_FILE), &kept.join(SPEC_FILE));
            }
            "none" => linked(&spec, &shared),
            _ => {}
        }
        // The run is handed its folder by another name than the links spell:
        // a link to it, behind a folder that does not stand yet. The folder
        // is known by what it is, and is read as the path will name it.
        let cells = match links {
            "spelled" => out.join("../cells"),
            _ => cells,
        };
        symlink(&out, root.path().join("run")).unwrap();
        let out = root.path().join("not-there/../run");
        apart(&out, &cells).unwrap();
        let dirs = cell::find(&cells).unwrap();
        let load = |dir: &PathBuf| cell::load(&cells, dir).unwrap();
        let loaded: Vec<Loaded> = dirs.iter().map(load).collect();
        if ["none", "spelled"].contains(&links) {
            outside(&loaded, &whole(&out).unwrap()).unwrap();
            continue;
        }
        // The run names the one cell: the cell beside it, whose spec that
        // cell's run would write over, is read though no name names it.
        let names = ["plans/only".to_string()];
        let refused = run(loaded.clone(), &names, stand_ins(out)).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(
            refused.contains("leads into the run folder"),
            "{links}: {refused}"
        );
        // No cell ran: no program left a log, and every spec reads as it did.
        assert!(!kept.join("worker-only.log").exists(), "{links}");
        for cell in &loaded {
            let text = fs::read_to_string(cell.spec()).unwrap();
            assert_eq!(text, "apiVersion: smg.policy/v1\n", "{links}");
        }
    }
}
