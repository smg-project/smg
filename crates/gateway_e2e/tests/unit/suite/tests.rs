use super::*;
use crate::cell::{self, CELL_FILE, SPEC_FILE};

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
    let out = whole(&root.path().join("out")).unwrap();
    assert_eq!(failed.dir, out.join("plans/only"));
    assert!(failed.dir.join("worker-only.log").is_file());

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

    apart(&root.path().join("out"), &cells).unwrap();
    apart(&root.path().join("not/yet/there"), &cells).unwrap();
    apart(&root.path().join("not-there/../out"), &cells).unwrap();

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
    assert_eq!(
        fs::read_to_string(spec).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
}

#[test]
fn a_new_run_folder_is_made_where_nothing_stood_and_for_its_owner_alone() {
    let root = tempfile::tempdir().unwrap();
    let taken = root.path().join("run-0");
    fs::create_dir(&taken).unwrap();
    fs::write(taken.join(SEEN_FILE), "kept").unwrap();
    let names = || (0..3).map(|n| format!("run-{n}"));
    let (made, _) = new_folder(root.path(), names()).unwrap();
    assert_eq!(made, root.path().join("run-1"));
    assert_eq!(
        new_folder(root.path(), names()).unwrap().0,
        root.path().join("run-2")
    );
    assert_eq!(fs::read_to_string(taken.join(SEEN_FILE)).unwrap(), "kept");
    let refused = format!("{:#}", new_folder(root.path(), names()).unwrap_err());
    assert_eq!(
        refused,
        format!(
            "no new run folder could be made under {}",
            root.path().display()
        )
    );
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&made).unwrap().permissions().mode();
        assert_eq!(mode & 0o077, 0);
    }

    let one = new_run_folder().unwrap();
    let other = new_run_folder().unwrap();
    assert_ne!(one.0, other.0);
    for (dir, folder) in [one, other] {
        assert!(
            dir.starts_with(std::env::temp_dir()) && dir.is_dir(),
            "{}",
            dir.display()
        );
        folder.remove(&whole(&dir).unwrap()).unwrap();
        assert!(!dir.try_exists().unwrap());
    }
}

#[tokio::test]
async fn a_run_of_no_cell_or_of_two_cells_in_one_folder_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let out = root.path().join("out");
    let unknown = ["plans/absent".to_string()];
    let refused = run(vec![only.clone()], &unknown, stand_ins(out.clone())).await;
    let refused = format!("{:#}", refused.unwrap_err());
    assert_eq!(refused, "no cell is named `plans/absent`");
    let refused = run(Vec::new(), &[], stand_ins(out.clone())).await;
    assert_eq!(format!("{:#}", refused.unwrap_err()), "no cell to run");
    assert!(!out.exists());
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
    let made: Vec<_> = fs::read_dir(out.join("plans/only"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(made, [bed::RUN_MARKER]);
}

#[test]
fn a_run_folder_is_one_by_what_it_is_and_a_read_that_fails_is_no_answer() {
    let root = tempfile::tempdir().unwrap();
    let at = |name: &str| root.path().join(name);
    let (one, other) = (at("one"), at("other"));
    fs::create_dir(&one).unwrap();
    fs::create_dir(&other).unwrap();
    unshared(&[("plans/one", one.clone()), ("plans/other", other)]).unwrap();
    let (first, second) = (at("first"), at("second"));
    fs::write(&first, "").unwrap();
    fs::hard_link(&first, &second).unwrap();
    assert!(same(&first, &second).unwrap());
    let twins = [("plans/only", first.clone()), ("plans/ONLY", second)];
    let refused = format!("{:#}", unshared(&twins).unwrap_err());
    let said = "the cells `plans/only` and `plans/ONLY` have one run folder, ";
    assert!(refused.starts_with(said), "{refused}");
    let unread = first.join("beneath");
    let failed = unshared(&[("plans/one", one.clone()), ("plans/other", unread.clone())]);
    let failed = format!("{:#}", failed.unwrap_err());
    let reading = format!("reading {}: ", unread.display());
    assert!(failed.starts_with(&reading), "{failed}");
    assert!(same(&one, &unread).is_err());
    let failed = format!("{:#}", inside("beneath", &first).unwrap_err());
    assert!(failed.starts_with(&reading), "{failed}");
    let gone = format!("{:#}", unshared(&[("plans/one", at("gone"))]).unwrap_err());
    assert!(gone.ends_with("does not stand"), "{gone}");
}

#[tokio::test]
async fn two_names_that_differ_by_case_run_as_two_cells_or_refuse_the_run() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let upper = Loaded {
        name: "plans/ONLY".to_string(),
        ..only.clone()
    };
    let out = root.path().join("out");
    let kept = out.join("plans/only").join(SEEN_FILE);
    bed::own_run_folder(&out.join("plans/only")).unwrap();
    fs::write(&kept, "kept").unwrap();
    let folds = out.join("plans/ONLY").join(SEEN_FILE).exists();
    let ran = run(vec![only, upper], &[], stand_ins(out.clone())).await;
    if folds {
        let refused = format!("{:#}", ran.unwrap_err());
        let said = "the cells `plans/only` and `plans/ONLY` have one run folder, ";
        assert!(refused.starts_with(said), "{refused}");
        assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");
    } else {
        let out = whole(&out).unwrap();
        let dirs: Vec<PathBuf> = ran.unwrap().into_iter().map(|ran| ran.dir).collect();
        assert_eq!(dirs, [out.join("plans/only"), out.join("plans/ONLY")]);
        assert!(dirs.iter().all(|dir| dir.join("worker-only.log").is_file()));
        assert!(!kept.exists());
    }
}

#[tokio::test]
async fn a_run_folder_through_a_link_that_leads_to_nothing_is_refused() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    // The system reads no path through a link that leads to nothing; with the link folded away by
    // the `..` behind it, the path would name the folder beside it and a run would write over its
    // files.
    let kept = root.path().join("results/plans/only").join(SEEN_FILE);
    fs::create_dir_all(root.path().join("results/plans/only")).unwrap();
    fs::write(&kept, "kept").unwrap();
    symlink(root.path().join("nowhere"), root.path().join("current")).unwrap();
    for out in ["current/../results", "current/new", "current"] {
        let out = root.path().join(out);
        let refusal = format!("{:#}", apart(&out, &cells).unwrap_err());
        assert!(refusal.ends_with("leads to nothing"), "{refusal}");
        let refused = run(vec![only.clone()], &[], stand_ins(out)).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(refused.ends_with("leads to nothing"), "{refused}");
    }
    assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");
    assert!(!root.path().join("nowhere").exists());

    fs::create_dir_all(root.path().join("deep/real")).unwrap();
    symlink(root.path().join("deep/real"), root.path().join("linked")).unwrap();
    let deep = whole(&root.path().join("deep")).unwrap();
    let through = whole(&root.path().join("linked/../new")).unwrap();
    assert_eq!(through, deep.join("new"));
}

#[tokio::test]
async fn a_cell_whose_run_folder_leads_out_of_the_run_folder_does_not_run() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let own = cells.join("plans/only");
    let only = cell::load(&cells, &own).unwrap();
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    symlink(cells.join("plans"), out.join("plans")).unwrap();
    apart(&out, &cells).unwrap();
    let beside = Loaded {
        name: "beside/only".to_string(),
        ..only.clone()
    };
    for out in [out, root.path().join("not-there/../out")] {
        let both = vec![beside.clone(), only.clone()];
        let refused = run(both, &[], stand_ins(out)).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(
            refused.starts_with("the cell plans/only: its run folder ")
                && refused.contains("does not stand in the run folder"),
            "{refused}"
        );
    }
    assert!(!root.path().join("not-there").exists());
    assert!(!root.path().join("out/beside").exists());
    assert_eq!(
        fs::read_to_string(own.join(SPEC_FILE)).unwrap(),
        "apiVersion: smg.policy/v1\n"
    );
    assert!(!own.join("worker-only.log").exists());

    let (real, linked) = (root.path().join("real"), root.path().join("linked"));
    fs::create_dir_all(real.join("others")).unwrap();
    symlink(&real, &linked).unwrap();
    inside("plans/only", &linked).unwrap();
    inside("plans/only", &root.path().join("new")).unwrap();
    for to in ["others", "not-yet"] {
        symlink(real.join(to), real.join("plans")).unwrap();
        let refusal = format!("{:#}", inside("plans/only", &linked).unwrap_err());
        assert!(
            refusal.contains("does not stand in the run folder"),
            "{to}: {refusal}"
        );
        fs::remove_file(real.join("plans")).unwrap();
    }
    for name in ["", "/tmp/elsewhere", "../beside", "plans/../.."] {
        let refusal = format!("{:#}", inside(name, &linked).unwrap_err());
        assert!(
            refusal.contains("is not a path of plain names"),
            "{name}: {refusal}"
        );
    }
}

#[tokio::test]
async fn a_run_is_refused_where_a_cells_file_leads_into_the_run_folder() {
    use std::os::unix::fs::symlink;

    let linked = |from: &Path, to: &Path| {
        fs::rename(from, to).unwrap();
        symlink(to, from).unwrap();
    };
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
        let names = ["plans/only".to_string()];
        let refused = run(loaded.clone(), &names, stand_ins(out)).await;
        let refused = format!("{:#}", refused.unwrap_err());
        assert!(
            refused.contains("leads into the run folder"),
            "{links}: {refused}"
        );
        assert!(!kept.join("worker-only.log").exists(), "{links}");
        for cell in &loaded {
            let text = fs::read_to_string(cell.spec()).unwrap();
            assert_eq!(text, "apiVersion: smg.policy/v1\n", "{links}");
        }
    }
}

/// Nested run folders are taken as the harness's own from the shallower down, whatever order the
/// cells come in: the shallower folder, taken first, is empty yet.
#[tokio::test]
async fn a_cells_run_folder_inside_another_cells_is_taken_after_that_one() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let leaf = Loaded {
        name: "plans/only/leaf".to_string(),
        ..only.clone()
    };
    let out = root.path().join("out");
    let ran = run(vec![leaf, only], &[], stand_ins(out.clone()))
        .await
        .unwrap();
    let out = whole(&out).unwrap();
    let dirs: Vec<PathBuf> = ran.into_iter().map(|ran| ran.dir).collect();
    assert_eq!(dirs, [out.join("plans/only/leaf"), out.join("plans/only")]);
}

#[test]
fn what_a_run_saw_is_written_through_no_link() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let (dir, kept) = (root.path().join("run"), root.path().join("kept.txt"));
    fs::create_dir(&dir).unwrap();
    fs::write(&kept, "kept").unwrap();
    symlink(&kept, dir.join(SEEN_FILE)).unwrap();
    for _ in 0..2 {
        write_seen(&dir, &Seen::default()).unwrap();
        assert!(!dir.join(SEEN_FILE).is_symlink());
        assert_eq!(fs::read_to_string(&kept).unwrap(), "kept");
    }
}

#[test]
fn what_a_run_saw_is_open_to_its_owner_alone() {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().unwrap();
    write_seen(root.path(), &Seen::default()).unwrap();
    let mode = fs::metadata(root.path().join(SEEN_FILE))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0);
}

#[tokio::test]
async fn a_run_of_more_jobs_than_a_semaphore_holds_runs() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let mut settings = stand_ins(root.path().join("out"));
    settings.jobs = usize::MAX;
    let outcomes = run(vec![only], &[], settings).await.unwrap();
    assert_eq!(outcomes.len(), 1);
}

#[tokio::test]
async fn a_spec_that_leads_to_what_an_earlier_run_saw_is_copied_whole() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let out = root.path().join("out");
    let dir = out.join("plans/only");
    bed::own_run_folder(&dir).unwrap();
    let spec = "apiVersion: smg.policy/v1\n";
    fs::write(dir.join(SEEN_FILE), spec).unwrap();
    let source = cells.join("plans/only").join(SPEC_FILE);
    fs::remove_file(&source).unwrap();
    symlink(dir.join(SEEN_FILE), &source).unwrap();
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let client = http::client().unwrap();
    let failed = findings(
        &only,
        &stand_ins(out),
        &dir,
        &client,
        Arc::new(Mutex::new(Vec::new())),
    )
    .await;
    let failed = format!("{:#}", failed.unwrap_err());
    assert!(!failed.contains("the spec"), "{failed}");
    assert_eq!(fs::read_to_string(dir.join(SPEC_FILE)).unwrap(), spec);
    assert!(!dir.join(SEEN_FILE).exists());
}

#[test]
fn a_made_run_folder_goes_when_every_cell_passed_and_a_named_one_stays() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let ended = |name: &str, finding: Option<&str>| Outcome {
        name: name.to_string(),
        findings: finding.map(str::to_string).into_iter().collect(),
        took: Duration::ZERO,
        dir: root.path().join(name),
    };
    let passed = [ended("plans/one", None), ended("plans/two", None)];
    let failed = [
        ended("plans/one", None),
        ended("plans/two", Some("no answer")),
    ];
    let filled = |name: &str| {
        let (out, folder) = new_folder(root.path(), [name.to_string()]).unwrap();
        fs::create_dir_all(out.join("plans/one")).unwrap();
        fs::write(out.join("plans/one").join(SEEN_FILE), "seen").unwrap();
        (out, folder)
    };

    let (named, _) = filled("named-passed");
    let (made, folder) = filled("made-passed");
    symlink(&named, made.join("plans/link")).unwrap();
    let line = close_run_folder(&made, Some(folder), &passed).unwrap();
    assert_eq!(line, None);
    assert!(!made.exists());
    assert!(named.join("plans/one").join(SEEN_FILE).is_file());

    let (made, folder) = filled("made-failed");
    let line = close_run_folder(&made, Some(folder), &failed).unwrap();
    assert_eq!(
        line,
        Some(format!("the run folder is kept: {}", made.display()))
    );
    assert!(made.join("plans/one").join(SEEN_FILE).is_file());

    assert_eq!(close_run_folder(&named, None, &passed).unwrap(), None);
    assert!(named.join("plans/one").join(SEEN_FILE).is_file());
    let line = close_run_folder(&named, None, &failed).unwrap();
    assert_eq!(
        line,
        Some(format!("the run folder is kept: {}", named.display()))
    );
    assert!(named.join("plans/one").join(SEEN_FILE).is_file());
}

#[test]
fn a_passing_run_leaves_a_replacement_run_folder_alone() {
    let root = tempfile::tempdir().unwrap();
    let (out, folder) = new_folder(root.path(), ["run".to_string()]).unwrap();
    let passed = Outcome {
        name: "one".to_string(),
        findings: vec![],
        took: Duration::ZERO,
        dir: out.join("one"),
    };
    fs::create_dir(&passed.dir).unwrap();
    fs::write(passed.dir.join(SEEN_FILE), "seen").unwrap();
    let moved = root.path().join("moved");
    fs::rename(&out, &moved).unwrap();
    fs::create_dir(&out).unwrap();
    let file = out.join("keep");
    fs::write(&file, "mine").unwrap();

    let closed = close_run_folder(&out, Some(folder), &[passed]);
    assert_eq!(fs::read_to_string(file).ok().as_deref(), Some("mine"));
    let seen = moved.join("one").join(SEEN_FILE);
    assert_eq!(fs::read_to_string(seen).unwrap(), "seen");
    let error = format!("{:#}", closed.unwrap_err());
    assert!(error.contains("the run folder was replaced"), "{error}");
}

#[tokio::test]
async fn when_a_script_fails_open_requests_are_drained_and_seen_is_still_written() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
    };

    use serde_json::{json, Value};

    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("cell");
    bed::own_run_folder(&dir).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gateway_url = format!("http://{}", listener.local_addr().unwrap());
    let (closed_tx, closed_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf);
        let body = r#"{"ok":true}"#;
        let reply = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(reply.as_bytes());
        drop(stream);

        let (mut open_stream, _) = listener.accept().unwrap();
        let _ = open_stream.read(&mut buf);
        loop {
            match open_stream.read(&mut buf) {
                Ok(0) | Err(_) => {
                    let _ = closed_tx.send(());
                    break;
                }
                Ok(_) => {}
            }
        }
    });

    let metrics_url = writing(|_| {
        let body = "smg_policy_admission_requests_total{admission=\"gate\",band=\"0\",result=\"held\"} 0\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let admin = serving(|_| {
        json!({
            "workers": [{ "worker": "http:7001", "requests": 1 }],
            "records": [{
                "seq": 1,
                "arrived_unix_ns": 100,
                "worker": "http:7001",
                "role": null,
                "request_id": "",
                "x_request_id": "e2e-1-first"
            }],
            "next": 1
        })
    });

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = gateway_url;
    *metrics_of(&mut bed) = format!("{metrics_url}/metrics");
    with_admin(&mut bed, "a", &admin, "http:7001");

    let loaded = Loaded {
        name: "fail/seen".to_string(),
        dir: dir.clone(),
        cell: cell::parse(
            "
shows: A script that fails mid-run with an open request.
workers: [{ name: a }]
script:
  - send: { as: first }
  - send: { as: held, open: true, held: true }
  - until:
      metric: { name: smg_policy_admission_held, is: 99 }
      within_ms: 100
expect:
  - answers: { of: first, status: 200 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };

    let client = http::client().unwrap();
    let failed = run_on_bed(&loaded, &mut bed, &dir, &client)
        .await
        .unwrap_err();
    assert!(format!("{failed:#}").contains("step 3"), "{failed:#}");

    closed_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("open request connection closed when script failed");

    let seen_text = fs::read_to_string(dir.join(SEEN_FILE)).expect("seen.json written on failure");
    let seen: Value = serde_json::from_str(&seen_text).unwrap();
    assert_eq!(seen["answers"]["first"][0]["status"], 200);
    assert_eq!(seen["answers"]["first"][0]["id"], "e2e-1-first");
    assert_eq!(seen["receipts"]["sent"].as_array().unwrap().len(), 2);
    assert_eq!(seen["receipts"]["by_id"]["e2e-1-first"][0]["worker"], "a");
}

#[tokio::test]
async fn controller_cell_fails_when_gateway_places_a_request_without_its_controller() {
    use serde_json::{json, Value};

    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("cell");
    bed::own_run_folder(&dir).unwrap();

    let gateway = serving(|_| json!({ "ok": true }));
    let metrics_url = writing(|_| {
        let body = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n\
smg_worker_selection_total{policy=\"default\"} 1\n\
smg_policy_placed_without_controller_total{reason=\"late\"} 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let admin = serving(|_| {
        json!({
            "workers": [{ "worker": "http:7001", "requests": 1 }],
            "records": [{
                "seq": 1,
                "arrived_unix_ns": 100,
                "worker": "http:7001",
                "role": null,
                "request_id": "",
                "x_request_id": "e2e-1-burst"
            }],
            "next": 1
        })
    });

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = gateway;
    *metrics_of(&mut bed) = format!("{metrics_url}/metrics");
    with_admin(&mut bed, "a", &admin, "http:7001");

    let loaded = Loaded {
        name: "controller/local-fallback".to_string(),
        dir: dir.clone(),
        cell: cell::parse(
            "
shows: A controller cell whose gateway fell back locally.
controller: { replicas: [lead] }
workers: [{ name: a }]
script:
  - send: { as: burst }
expect:
  - answers: { of: burst, status: 200 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };

    let client = http::client().unwrap();
    let findings = run_on_bed(&loaded, &mut bed, &dir, &client).await.unwrap();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("smg_policy_placed_without_controller_total")
            && findings[0].contains("late=1"),
        "{findings:?}"
    );
    let seen: Value =
        serde_json::from_str(&fs::read_to_string(dir.join(SEEN_FILE)).unwrap()).unwrap();
    assert_eq!(seen["trace"]["without_controller"]["late"], 1);
}

#[tokio::test]
async fn seen_is_written_before_invariants_and_explain_checks_can_time_out() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    };

    use serde_json::{json, Value};

    use crate::bed::tests::{bed_of, gateway_of, metrics_of, serving, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("cell");
    bed::own_run_folder(&dir).unwrap();

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let reads = Arc::new(AtomicUsize::new(0));
    let metrics_url = writing(move |_| {
        let read = reads.fetch_add(1, Ordering::SeqCst);
        if read == 0 {
            let body = "\
smg_worker_requests_active{worker=\"http://127.0.0.1:7001\"} 0\n\
smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        } else {
            let _ = entered_tx.send(());
            let _ = release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5));
            String::new()
        }
    });
    let gateway = serving(|_| json!({ "ok": true }));
    let admin = serving(|_| {
        json!({
            "workers": [{ "worker": "http:7001", "requests": 1 }],
            "records": [{
                "seq": 1, "arrived_unix_ns": 100, "worker": "http:7001",
                "role": null, "request_id": "", "x_request_id": "e2e-1-burst"
            }],
            "next": 1
        })
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = gateway;
    *metrics_of(&mut bed) = format!("{metrics_url}/metrics");
    with_admin(&mut bed, "a", &admin, "http:7001");

    let loaded = Loaded {
        name: "timeout/seen".to_string(),
        dir: dir.clone(),
        cell: cell::parse(
            "
shows: Seen snapshot is published before checks can time out.
workers: [{ name: a }]
script: [{ send: { as: burst } }]
expect: [{ answers: { of: burst, status: 200 } }]
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };

    use tokio::sync::oneshot;
    let client = http::client().unwrap();
    let (cancel_tx, cancel_rx) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = entered_rx.recv_timeout(Duration::from_secs(5));
        let _ = cancel_tx.send(());
    });
    tokio::select! {
        _ = run_on_bed(&loaded, &mut bed, &dir, &client) => panic!("expected check stall"),
        _ = cancel_rx => {}
    }
    let _ = release_tx.send(());

    let seen_text = fs::read_to_string(dir.join(SEEN_FILE))
        .expect("seen.json written before invariant and explain checks");
    let seen: Value = serde_json::from_str(&seen_text).unwrap();
    assert_eq!(seen["answers"]["burst"][0]["status"], 200);
    assert_eq!(seen["receipts"]["by_id"]["e2e-1-burst"][0]["worker"], "a");
}

#[tokio::test]
async fn script_failure_attaches_seen_write_error_to_original_step_error() {
    use serde_json::json;

    use crate::bed::tests::{
        bed_of, gateway_of, idle_admin, metrics_of, serving, with_admin, writing,
    };

    let root = tempfile::tempdir().unwrap();
    let missing_dir = root.path().join("missing-dir");

    let admin = idle_admin("http:7001", 0);
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = serving(|_| json!({ "ok": true }));
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|_| "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into())
    );
    with_admin(&mut bed, "a", &admin, "http:7001");

    let loaded = Loaded {
        name: "fail/write-seen".to_string(),
        dir: missing_dir.clone(),
        cell: cell::parse(
            "
shows: Script fails and seen.json cannot be written.
workers: [{ name: a }]
script:
  - until: { metric: { name: smg_policy_admission_held, is: 99 }, within_ms: 50 }
expect:
  - received: { a: 0 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };

    let client = http::client().unwrap();
    let err = run_on_bed(&loaded, &mut bed, &missing_dir, &client)
        .await
        .unwrap_err();
    let text = format!("{err:#}");
    assert!(text.contains("step 1"), "{text}");
    assert!(text.contains(SEEN_FILE), "missing write_seen error: {text}");
}

#[tokio::test]
async fn run_until_stops_before_spawning_cells_when_stop_is_ready() {
    let root = tempfile::tempdir().unwrap();
    let cells = cells_under(root.path());
    let only = cell::load(&cells, &cells.join("plans/only")).unwrap();
    let out = root.path().join("out");
    let stopped = run_until(vec![only], &[], stand_ins(out.clone()), ready("SIGINT"))
        .await
        .unwrap();
    assert_eq!(
        stopped,
        Run::Stopped {
            signal: "SIGINT",
            cleanup_errors: vec![],
        }
    );
    let made: Vec<_> = fs::read_dir(out.join("plans/only"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(made, [bed::RUN_MARKER]);
}

#[tokio::test]
async fn join_until_surfaces_a_task_panic_during_stop() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use tokio::sync::{mpsc, oneshot};

    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("boom during teardown");
        }
    }

    struct FlagOnDrop(Arc<AtomicBool>);
    impl Drop for FlagOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let (started_tx, mut started_rx) = mpsc::channel(2);
    let other_dropped = Arc::new(AtomicBool::new(false));
    let mut running = JoinSet::new();

    let tx0 = started_tx.clone();
    running.spawn(async move {
        let _guard = PanicOnDrop;
        tx0.send(()).await.unwrap();
        pending::<(usize, Outcome)>().await
    });

    let flag = Arc::clone(&other_dropped);
    running.spawn(async move {
        let _guard = FlagOnDrop(flag);
        started_tx.send(()).await.unwrap();
        pending::<(usize, Outcome)>().await
    });

    started_rx.recv().await.unwrap();
    started_rx.recv().await.unwrap();

    let (stop_tx, stop_rx) = oneshot::channel();
    stop_tx.send("SIGINT").unwrap();
    let stop = pin!(async move { stop_rx.await.unwrap() });
    let result = join_until(running, stop, Arc::new(Mutex::new(Vec::new()))).await;
    assert!(
        other_dropped.load(Ordering::SeqCst),
        "remaining task did not finish dropping before join_until returned"
    );
    let error = format!("{:#}", result.unwrap_err());
    assert!(
        error.contains("a cell's task ended on its own"),
        "expected task panic to surface, got: {error}"
    );
}

#[tokio::test]
async fn join_until_preserves_signal_alongside_cleanup_errors() {
    use tokio::sync::{mpsc, oneshot};

    struct RecordCleanupError(Arc<Mutex<Vec<String>>>);
    impl Drop for RecordCleanupError {
        fn drop(&mut self) {
            self.0
                .lock()
                .unwrap()
                .push("worker-a (pid 42) did not exit within 5 s".to_string());
        }
    }

    let (started_tx, mut started_rx) = mpsc::channel(1);
    let cleanup_errors = Arc::new(Mutex::new(Vec::new()));
    let mut running = JoinSet::new();
    let sink = Arc::clone(&cleanup_errors);
    running.spawn(async move {
        let _guard = RecordCleanupError(sink);
        started_tx.send(()).await.unwrap();
        pending::<(usize, Outcome)>().await
    });
    started_rx.recv().await.unwrap();

    let (stop_tx, stop_rx) = oneshot::channel();
    stop_tx.send("SIGINT").unwrap();
    let stop = pin!(async move { stop_rx.await.unwrap() });
    let result = join_until(running, stop, cleanup_errors).await.unwrap();
    assert_eq!(
        result,
        Run::Stopped {
            signal: "SIGINT",
            cleanup_errors: vec!["worker-a (pid 42) did not exit within 5 s".to_string()],
        }
    );
}

#[tokio::test]
async fn join_until_preserves_outcomes_when_cleanup_fails() {
    let cleanup_errors = Arc::new(Mutex::new(Vec::new()));
    let mut running = JoinSet::new();
    let sink = Arc::clone(&cleanup_errors);
    let expected = Outcome {
        name: "plans/one".to_string(),
        findings: vec![],
        took: Duration::ZERO,
        dir: PathBuf::from("/tmp/plans/one"),
    };
    let outcome = expected.clone();
    running.spawn(async move {
        sink.lock()
            .unwrap()
            .push("removing worker-a.pid: permission denied".to_string());
        (0, outcome)
    });

    let stop = pin!(pending::<&str>());
    let result = join_until(running, stop, cleanup_errors).await.unwrap();
    assert_eq!(
        result,
        Run::Completed {
            outcomes: vec![expected],
            cleanup_errors: vec!["removing worker-a.pid: permission denied".to_string()],
        }
    );
}

#[tokio::test]
async fn a_spec_step_file_linking_into_the_run_folder_is_refused() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("spec/linked");
    fs::create_dir_all(&dir).unwrap();
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    fs::write(
        out.join("target.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: {}\n",
    )
    .unwrap();
    let cell_yaml = "
shows: A linked spec.
workers: [{ name: only }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    symlink(out.join("target.yaml"), dir.join("spec-2.yaml")).unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let refused = run(vec![loaded], &[], stand_ins(out)).await.unwrap_err();
    let text = format!("{refused:#}");
    assert!(
        text.contains("spec-2.yaml") && text.contains("leads into the run folder"),
        "{text}"
    );
}

#[tokio::test]
async fn a_not_under_spec_linking_into_the_run_folder_is_refused() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/linked");
    fs::create_dir_all(&dir).unwrap();
    let out = root.path().join("out");
    fs::create_dir_all(&out).unwrap();
    fs::write(
        out.join("target.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let cell_yaml = "
shows: A linked not_under spec.
not_under: [{ file: other.yaml }]
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    symlink(out.join("target.yaml"), dir.join("other.yaml")).unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let refused = run(vec![loaded], &[], stand_ins(out)).await.unwrap_err();
    let text = format!("{refused:#}");
    assert!(
        text.contains("other.yaml") && text.contains("leads into the run folder"),
        "{text}"
    );
}

#[tokio::test]
async fn a_not_under_run_folder_symlink_is_refused() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/linked-out");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: A cell with not_under.
not_under: [{ file: other.yaml }]
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    fs::write(
        dir.join("other.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let out = root.path().join("out");
    let cell_out = out.join("scorers/linked-out");
    fs::create_dir_all(&cell_out).unwrap();
    let elsewhere = root.path().join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    symlink(&elsewhere, cell_out.join(NOT_UNDER_DIR)).unwrap();

    let loaded = cell::load(&cells, &dir).unwrap();
    let refused = run(vec![loaded], &[], stand_ins(out)).await.unwrap_err();
    let text = format!("{refused:#}");
    assert!(text.contains("is a link"), "{text}");
}

#[tokio::test]
async fn eval_not_under_requires_expectations_to_fail_and_rejects_passing_neighbor() {
    use crate::bed::tests::{bed_of, gateway_of, idle_admin, metrics_of, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/check");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: Expects worker b to serve the probe.
not_under: [{ file: other.yaml }]
workers: [{ name: a }, { name: b }]
script: [{ send: { as: probe } }]
expect: [{ answers: { of: probe, status: 200, worker: { b: 1 } } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    fs::write(
        dir.join("other.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let neighbor = neighbor_cell(&loaded, "other.yaml").unwrap();
    assert!(neighbor.cell.not_under.is_none());
    assert!(neighbor.specs.is_empty());
    assert_eq!(neighbor.spec_text, loaded.specs["other.yaml"]);

    let client = http::client().unwrap();
    let run_with_routed = |routed_to: &'static str, sub: PathBuf| {
        let neighbor = neighbor.clone();
        let client = client.clone();
        async move {
            bed::own_run_folder(&sub).unwrap();
            let admin_a = idle_admin("a", 0);
            let admin_b = idle_admin("b", 0);
            let mut bed = bed_of(&[
                ("a", "http://127.0.0.1:7101"),
                ("b", "http://127.0.0.1:7102"),
            ]);
            with_admin(&mut bed, "a", &admin_a, "a");
            with_admin(&mut bed, "b", &admin_b, "b");
            let gw_header = format!(
                "http://127.0.0.1:{}",
                if routed_to == "a" { 7101 } else { 7102 }
            );
            *gateway_of(&mut bed) = writing(move |_| {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {gw_header}\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{{}}"
                )
            });
            let body =
                "smg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 1\n";
            *metrics_of(&mut bed) = writing(move |_| {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            });
            eval_not_under_on_bed(&neighbor, "other.yaml", &sub, &mut bed, &client).await
        }
    };

    let fail_dir = root.path().join("out-fail");
    let res = run_with_routed("a", fail_dir.clone()).await.unwrap();
    assert!(res.is_empty(), "{res:?}");
    assert!(fail_dir.join(SEEN_FILE).is_file());
    let recorded: Vec<String> =
        serde_json::from_slice(&fs::read(fail_dir.join(FINDINGS_FILE)).unwrap()).unwrap();
    assert!(
        recorded.iter().any(|line| line.contains("`probe`")),
        "{recorded:?}"
    );

    let pass_dir = root.path().join("out-pass");
    let findings = run_with_routed("b", pass_dir.clone()).await.unwrap();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0]
            .contains("`not_under` `other.yaml`: the cell passed under this neighbouring spec")
            && findings[0].contains(&pass_dir.display().to_string()),
        "{}",
        findings[0]
    );
    assert!(pass_dir.join(SEEN_FILE).is_file());
    assert!(pass_dir.join(FINDINGS_FILE).is_file());

    let err_dir = root.path().join("out-err");
    bed::own_run_folder(&err_dir).unwrap();
    let mut broken_bed = bed_of(&[
        ("a", "http://127.0.0.1:7101"),
        ("b", "http://127.0.0.1:7102"),
    ]);
    let err = eval_not_under_on_bed(&neighbor, "other.yaml", &err_dir, &mut broken_bed, &client)
        .await
        .unwrap_err();
    let err_text = format!("{err:#}");
    assert!(err_text.contains("/admin/ops/all"), "{err_text}");
    assert!(!err_dir.join(SEEN_FILE).exists());
}

#[tokio::test]
async fn eval_not_under_rejects_no_answer_and_checks_invariants_and_evidence() {
    use crate::bed::tests::{
        bed_of, gateway_of, hanging_up, idle_admin, metrics_of, with_admin, writing,
    };

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/check");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: Expects worker b to serve the probe.
not_under: [{ file: other.yaml }]
workers: [{ name: a }, { name: b }]
script: [{ send: { as: probe } }]
expect: [{ answers: { of: probe, status: 200, worker: { b: 1 } } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    fs::write(
        dir.join("other.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let neighbor = neighbor_cell(&loaded, "other.yaml").unwrap();
    let client = http::client().unwrap();

    let no_ans_dir = root.path().join("out-no-ans");
    bed::own_run_folder(&no_ans_dir).unwrap();
    let admin_a = idle_admin("a", 0);
    let admin_b = idle_admin("b", 0);
    let mut bed = bed_of(&[
        ("a", "http://127.0.0.1:7101"),
        ("b", "http://127.0.0.1:7102"),
    ]);
    with_admin(&mut bed, "a", &admin_a, "a");
    with_admin(&mut bed, "b", &admin_b, "b");
    *gateway_of(&mut bed) = hanging_up("");
    *metrics_of(&mut bed) = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 0\r\n\r\n".to_string()
    });
    let err = eval_not_under_on_bed(&neighbor, "other.yaml", &no_ans_dir, &mut bed, &client)
        .await
        .expect_err("no-answer probe must fail neighbor run");
    assert!(format!("{err:#}").contains("got no answer"), "{err:#}");
    assert!(no_ans_dir.join(SEEN_FILE).is_file());
    assert!(!no_ans_dir.join(FINDINGS_FILE).exists());
}

#[tokio::test]
async fn eval_not_under_reports_invariant_findings_on_neighbor() {
    use crate::bed::tests::{bed_of, gateway_of, idle_admin, metrics_of, with_admin, writing};

    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/inv");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: Expects worker b to serve the probe.
not_under: [{ file: other.yaml }]
workers: [{ name: a }, { name: b }]
script: [{ send: { as: probe } }]
expect: [{ answers: { of: probe, status: 200, worker: { b: 1 } } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    fs::write(
        dir.join("other.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let loaded = cell::load(&cells, &dir).unwrap();
    let neighbor = neighbor_cell(&loaded, "other.yaml").unwrap();
    let client = http::client().unwrap();

    let sub = root.path().join("out-inv");
    bed::own_run_folder(&sub).unwrap();
    let admin_a = idle_admin("a", 0);
    let admin_b = idle_admin("b", 0);
    let mut bed = bed_of(&[
        ("a", "http://127.0.0.1:7101"),
        ("b", "http://127.0.0.1:7102"),
    ]);
    with_admin(&mut bed, "a", &admin_a, "a");
    with_admin(&mut bed, "b", &admin_b, "b");
    *gateway_of(&mut bed) = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: http://127.0.0.1:7101\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
            .to_string()
    });
    *metrics_of(&mut bed) = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            .to_string()
    });
    let res = eval_not_under_on_bed(&neighbor, "other.yaml", &sub, &mut bed, &client)
        .await
        .unwrap();
    assert!(
        res.iter()
            .any(|line| line.contains("smg_http_responses_total")
                && line.contains(&sub.display().to_string())),
        "empty metrics page must report an invariant finding naming sub: {res:?}"
    );
}

#[tokio::test]
async fn not_under_clears_stale_files_when_primary_fails() {
    let root = tempfile::tempdir().unwrap();
    let cells = root.path().join("cells");
    let dir = cells.join("scorers/stale");
    fs::create_dir_all(&dir).unwrap();
    let cell_yaml = "
shows: A cell whose primary fails with stand-ins.
not_under: [{ file: other.yaml }]
workers: [{ name: only }]
script: [{ send: { as: one } }]
expect: [{ answers: { of: one, status: 200 } }]
";
    fs::write(dir.join(CELL_FILE), cell_yaml).unwrap();
    fs::write(dir.join(SPEC_FILE), b"apiVersion: smg.policy/v1\n").unwrap();
    fs::write(
        dir.join("other.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles: { default: { pick: round-robin } }\n",
    )
    .unwrap();
    let out = root.path().join("out");
    let cell_out = out.join("scorers/stale");
    let sub = not_under_dir(&cell_out, "other.yaml");
    bed::own_run_folder(&cell_out).unwrap();
    bed::own_run_folder(&sub).unwrap();
    fs::write(sub.join(SEEN_FILE), b"stale").unwrap();
    fs::write(sub.join(FINDINGS_FILE), b"[]").unwrap();

    let loaded = cell::load(&cells, &dir).unwrap();
    let outcomes = run(vec![loaded], &[], stand_ins(out)).await.unwrap();
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].findings.len(), 1, "{:?}", outcomes[0].findings);
    assert!(
        outcomes[0].findings[0].contains("worker-only ended"),
        "{:?}",
        outcomes[0].findings
    );
    assert!(!sub.join(SEEN_FILE).exists());
    assert!(!sub.join(FINDINGS_FILE).exists());
    let entries: Vec<String> = fs::read_dir(&sub)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec![".gateway-e2e-run"]);
}

#[tokio::test]
async fn a_restarted_gateway_preserves_prior_local_decision_evidence() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::bed::tests::{
        bed_of, gateway_of, idle_admin, metrics_of, with_admin, with_controller,
        with_standing_gateway, writing,
    };

    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 0);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let gw_http = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}".to_string()
    });
    let restarted = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&restarted);
    let gw_metrics = writing(move |_| {
        let body = if flag.load(Ordering::SeqCst) {
            "smg_policy_spec_generation 1\nsmg_http_responses_total{path=\"/v1/chat/completions\",status_code=\"200\"} 0\n"
        } else {
            "smg_policy_spec_generation 1\nsmg_policy_placed_without_controller_total{reason=\"late\"} 1\n"
        };
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let ctl_metrics = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    *gateway_of(&mut bed) = gw_http;
    *metrics_of(&mut bed) = format!("{gw_metrics}/metrics");
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:7200",
        &format!("{ctl_metrics}/metrics"),
    );
    with_standing_gateway(&mut bed, root.path()).await;

    let loaded = Loaded {
        name: "controller/local-fallback-before-restart".to_string(),
        dir: root.path().to_path_buf(),
        cell: cell::parse(
            "shows: Local fallback before gateway restart is still caught.\n\
             controller: { replicas: [lead] }\n\
             workers: [{ name: a }]\n\
             script:\n\
               - kill: gateway\n\
               - restart: gateway\n\
               - send: { as: after }\n\
             expect:\n\
               - answers: { of: after, status: 200 }\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };
    let client = http::client().unwrap();
    let kill_only = cell::Cell {
        script: loaded.cell.script[0..1].to_vec(),
        ..loaded.cell.clone()
    };
    let (mut seen, ran) = script::run_to_end(&kill_only, &mut bed, &client).await;
    ran.unwrap();
    restarted.store(true, Ordering::SeqCst);
    let clean_page = vec![];
    let (_, trace_findings) = trace::check_with_stopped(
        &loaded,
        &seen.receipts,
        &seen.stopped_gateways,
        &bed,
        &client,
        &[("gateway", &clean_page)],
        &seen.mark_metrics,
    )
    .await;
    seen.trace = None;
    assert!(
        trace_findings
            .iter()
            .any(|f| f.contains("decision origin: the gateway placed 1 request(s)")),
        "expected prior local fallback finding, got: {trace_findings:?}"
    );
    bed.stop().await;
}

#[tokio::test]
async fn a_restarted_gateway_preserves_prior_explain_records() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicBool, Ordering},
    };

    use crate::bed::tests::{
        bed_of, gateway_of, idle_admin, metrics_of, with_admin, with_controller,
        with_standing_gateway, writing,
    };

    let root = tempfile::tempdir().unwrap();
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let admin = idle_admin("http:7001", 0);
    with_admin(&mut bed, "a", &admin, "http:7001");
    let restarted = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&restarted);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gw_addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut buf = [0_u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or_default();
            let reply = if first.starts_with("GET /policy/explain/") && !flag.load(Ordering::SeqCst)
            {
                let body = r#"{"outcome":"pick"}"#;
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            } else if first.starts_with("GET /policy/explain/") {
                let body = r#"{"error":"missing","code":"DECISION_NOT_KEPT"}"#;
                format!(
                    "HTTP/1.1 404 Not Found\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            } else {
                "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}".to_string()
            };
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    let gw_metrics = writing(|_| {
        let body = "smg_policy_spec_generation 1\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let ctl_metrics = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    *gateway_of(&mut bed) = gw_addr;
    *metrics_of(&mut bed) = format!("{gw_metrics}/metrics");
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:7200",
        &format!("{ctl_metrics}/metrics"),
    );
    bed.explain_sample = true;
    with_standing_gateway(&mut bed, root.path()).await;

    let loaded = Loaded {
        name: "controller/local-explain-before-restart".to_string(),
        dir: root.path().to_path_buf(),
        cell: cell::parse(
            "shows: Explain records before gateway restart are preserved.\n\
             controller: { replicas: [lead] }\n\
             workers: [{ name: a }]\n\
             script:\n\
               - send: { as: before }\n\
               - kill: gateway\n\
               - restart: gateway\n\
             expect:\n\
               - answers: { of: before, status: 200 }\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: Default::default(),
    };
    let client = http::client().unwrap();
    let before_and_kill = cell::Cell {
        script: loaded.cell.script[0..2].to_vec(),
        ..loaded.cell.clone()
    };
    let (seen, ran) = script::run_to_end(&before_and_kill, &mut bed, &client).await;
    ran.unwrap();
    restarted.store(true, Ordering::SeqCst);
    let (_, trace_findings) = trace::check_with_stopped(
        &loaded,
        &seen.receipts,
        &seen.stopped_gateways,
        &bed,
        &client,
        &[("gateway", &[])],
        &seen.mark_metrics,
    )
    .await;
    assert!(
        trace_findings
            .iter()
            .any(|f| f.contains("explain ring holds 1 local decision(s)")),
        "expected prior explain finding, got: {trace_findings:?}"
    );
    bed.stop().await;
}

#[tokio::test]
async fn final_process_metric_expectation_does_not_hide_pre_restart_local_decisions() {
    use crate::{bed::tests::bed_of, metrics::Sample, script::StoppedGateway, trace::Explained};

    let root = tempfile::tempdir().unwrap();
    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let loaded = Loaded {
        name: "controller/pre-restart-hidden".to_string(),
        dir: root.path().to_path_buf(),
        cell: cell::parse(
            "shows: Final expectation does not exempt stopped process local placements.\n\
             controller: { replicas: [lead] }\n\
             workers: [{ name: a }]\n\
             script:\n\
               - kill: gateway\n\
               - restart: gateway\n\
               - send: { as: after }\n\
             expect:\n\
               - answers: { of: after, status: 200 }\n\
               - metric: { name: smg_policy_placed_without_controller_total, labels: { reason: late }, is: 1 }\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };
    let sample_late = |v: f64| Sample {
        name: "smg_policy_placed_without_controller_total".to_string(),
        labels: [("reason".to_string(), "late".to_string())].into(),
        value: v,
    };
    let stopped = vec![StoppedGateway {
        name: "gateway".to_string(),
        step: 0,
        sent_end: 0,
        scraped_at: Duration::ZERO,
        page: vec![sample_late(2.0)],
        explained: Explained {
            locally: std::collections::BTreeSet::from(["req-before".to_string()]),
            ambiguous: std::collections::BTreeSet::new(),
        },
        ..StoppedGateway::default()
    }];
    let final_page = vec![sample_late(1.0)];
    let client = http::client().unwrap();
    let (_, findings) = trace::check_with_stopped(
        &loaded,
        &Default::default(),
        &stopped,
        &bed,
        &client,
        &[("gateway", &final_page)],
        &Default::default(),
    )
    .await;
    assert!(
        findings
            .iter()
            .any(|f| f.contains("placed 2 request(s) without its controller")),
        "expected pre-restart late count finding, got: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("explain ring holds 1 local decision(s)")),
        "expected pre-restart explain finding, got: {findings:?}"
    );
}

#[tokio::test]
async fn stopped_gateway_rate_limit_uses_its_own_lifetime_duration() {
    use crate::{
        bed::tests::{
            bed_of, idle_admin, setup_gateway_restart_bed, with_admin, with_controller,
            with_standing_gateway, writing,
        },
        invariants::rate_limit,
    };

    let root = tempfile::tempdir().unwrap();
    let worker_url = "http://127.0.0.1:7001";
    let admin = idle_admin("http:7001", 0);
    let ok_workers =
        serde_json::json!({ "workers": [{ "url": worker_url, "is_healthy": true }] }).to_string();
    let gw_http = writing(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{ok_workers}",
            ok_workers.len()
        )
    });
    let gw_metrics = writing(|_| {
        let body =
            "smg_policy_spec_generation 1\nsmg_http_rate_limit_total{result=\"allowed\"} 2\n";
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let ctl_metrics = writing(|_| {
        "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    });
    let metrics_port: u16 = gw_metrics.rsplit(':').next().unwrap().parse().unwrap();

    let cell = cell::parse(
        "shows: Stopped gateway uses its own elapsed time for refill.\n\
         controller: { replicas: [lead] }\n\
         gateway: { args: [--max-concurrent-requests, \"1\", --rate-limit-tokens-per-second, \"1\"] }\n\
         workers: [{ name: a }]\n\
         script:\n\
           - kill: gateway\n\
           - restart: gateway\n\
           - wait: { ms: 1500 }\n\
         expect:\n\
           - received: { a: 0 }\n",
    )
    .unwrap();
    let mut bed = bed_of(&[("a", worker_url)]);
    with_admin(&mut bed, "a", &admin, "http:7001");
    with_controller(
        &mut bed,
        "lead",
        "127.0.0.1:7200",
        &format!("{ctl_metrics}/metrics"),
    );
    with_standing_gateway(&mut bed, root.path()).await;
    setup_gateway_restart_bed(
        &mut bed,
        root.path(),
        cell.clone(),
        &gw_http,
        &gw_http,
        metrics_port,
    );

    let client = http::client().unwrap();
    let (seen, ran) = script::run_to_end(&cell, &mut bed, &client).await;
    ran.unwrap();
    let spec = serde_json::json!({
        "profiles": { "default": { "pick": "round-robin" } },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    });
    let fill = |text: &str, _: u32| text.to_string();
    let findings = rate_limit::check(
        &cell,
        &spec,
        &seen,
        &[("gateway", &[])],
        seen.duration,
        Some(("lead", &[])),
        &fill,
    );
    assert!(
        findings.iter().any(|f| f.contains("allowed 2")),
        "expected stopped-process lifetime cap violation, got: {findings:?}"
    );
    bed.stop().await;
}

#[tokio::test]
async fn marked_pre_restart_expectation_exempts_only_its_stopped_process() {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::{bed::tests::bed_of, metrics::Sample, script::StoppedGateway, trace::Explained};

    let root = tempfile::tempdir().unwrap();
    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let loaded = Loaded {
        name: "controller/marked-pre-restart-fallback".to_string(),
        dir: root.path().to_path_buf(),
        cell: cell::parse(
            "shows: Marked pre-restart fallback is exempted on that stopped process only.\n\
             controller: { replicas: [lead] }\n\
             workers: [{ name: a }]\n\
             script:\n\
               - pause: lead\n\
               - send: { as: early }\n\
               - resume: lead\n\
               - mark: before\n\
               - restart: gateway\n\
               - send: { as: after }\n\
             expect:\n\
               - answers: { of: early, status: 200 }\n\
               - answers: { of: after, status: 200 }\n\
               - metric: { name: smg_policy_placed_without_controller_total, labels: { reason: late }, until: before, is: 1 }\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };
    let late = |v: f64| Sample {
        name: "smg_policy_placed_without_controller_total".to_string(),
        labels: [("reason".to_string(), "late".to_string())].into(),
        value: v,
    };
    let marks = BTreeMap::from([(
        "before".to_string(),
        BTreeMap::from([("gateway".to_string(), vec![late(1.0)])]),
    )]);
    let stopped_exact = vec![StoppedGateway {
        name: "gateway".to_string(),
        step: 4,
        page: vec![late(1.0)],
        explained: Explained {
            locally: BTreeSet::from(["req-early".to_string()]),
            ambiguous: BTreeSet::new(),
        },
        local_hits: vec![("req-early".to_string(), "early".to_string())],
        ..StoppedGateway::default()
    }];
    let client = http::client().unwrap();
    let (_, ok_findings) = trace::check_with_stopped(
        &loaded,
        &Default::default(),
        &stopped_exact,
        &bed,
        &client,
        &[("gateway", &[])],
        &marks,
    )
    .await;
    assert!(
        ok_findings.is_empty(),
        "declared until: before fallback on stopped process must pass: {ok_findings:?}"
    );

    // An extra undeclared fallback between `before` and `restart` must still fail.
    let stopped_extra = vec![StoppedGateway {
        name: "gateway".to_string(),
        step: 4,
        page: vec![late(2.0)],
        explained: Explained {
            locally: BTreeSet::from(["req-after-mark".to_string()]),
            ambiguous: BTreeSet::new(),
        },
        ..StoppedGateway::default()
    }];
    let (_, extra_findings) = trace::check_with_stopped(
        &loaded,
        &Default::default(),
        &stopped_extra,
        &bed,
        &client,
        &[("gateway", &[])],
        &marks,
    )
    .await;
    assert!(
        extra_findings
            .iter()
            .any(|f| f.contains("placed 1 request(s) without its controller")),
        "undeclared post-mark pre-restart fallback must fail: {extra_findings:?}"
    );

    // A fallback on the surviving process after restart must NOT be exempted by `until: before`.
    let survivor_late = vec![late(1.0)];
    let (_, survivor_findings) = trace::check_with_stopped(
        &loaded,
        &Default::default(),
        &stopped_exact,
        &bed,
        &client,
        &[("gateway", &survivor_late)],
        &marks,
    )
    .await;
    assert!(
        survivor_findings
            .iter()
            .any(|f| f.contains("placed 1 request(s) without its controller")),
        "post-restart fallback must not be exempted by pre-restart `until: before`: {survivor_findings:?}"
    );
}

#[tokio::test]
async fn post_restart_until_mark_does_not_exempt_stopped_process() {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::{bed::tests::bed_of, metrics::Sample, script::StoppedGateway, trace::Explained};

    let root = tempfile::tempdir().unwrap();
    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let loaded = Loaded {
        name: "controller/post-restart-mark-isolation".to_string(),
        dir: root.path().to_path_buf(),
        cell: cell::parse(
            "shows: A post-restart `until` mark must not exempt a stopped process's fallback or explain hit.\n\
             controller: { replicas: [lead] }\n\
             workers: [{ name: a }]\n\
             script:\n\
               - pause: lead\n\
               - send: { as: early }\n\
               - resume: lead\n\
               - restart: gateway\n\
               - pause: lead\n\
               - send: { as: later, count: 2 }\n\
               - resume: lead\n\
               - mark: m\n\
             expect:\n\
               - answers: { of: early, status: 200 }\n\
               - answers: { of: later, status: 200 }\n\
               - metric: { name: smg_policy_placed_without_controller_total, labels: { reason: late }, until: m, is: 2 }\n",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: Default::default(),
    };
    let late = |v: f64| Sample {
        name: "smg_policy_placed_without_controller_total".to_string(),
        labels: [("reason".to_string(), "late".to_string())].into(),
        value: v,
    };
    let marks = BTreeMap::from([(
        "m".to_string(),
        BTreeMap::from([("gateway".to_string(), vec![late(2.0)])]),
    )]);
    let stopped = vec![StoppedGateway {
        name: "gateway".to_string(),
        step: 3,
        page: vec![late(1.0)],
        explained: Explained {
            locally: BTreeSet::from(["req-early".to_string()]),
            ambiguous: BTreeSet::new(),
        },
        local_hits: vec![("req-early".to_string(), "early".to_string())],
        ..StoppedGateway::default()
    }];
    let final_page = vec![late(2.0)];
    let client = http::client().unwrap();
    let (_, findings) = trace::check_with_stopped(
        &loaded,
        &Default::default(),
        &stopped,
        &bed,
        &client,
        &[("gateway", &final_page)],
        &marks,
    )
    .await;
    assert!(
        findings
            .iter()
            .any(|f| f.contains("placed 1 request(s) without its controller")),
        "post-restart `until: m` must not exempt stopped process's late placement: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|f| f.contains("explain ring holds 1 local decision(s)")),
        "post-restart `until: m` must not exempt stopped process's explain hit: {findings:?}"
    );
}
