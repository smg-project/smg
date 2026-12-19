use std::{cell::Cell, fs::Permissions, os::unix::fs::symlink};

use super::*;
use crate::run::spawn_past_busy_file;

const MESSAGES: &str = r#"{"reason":"compiler-artifact","package_id":"p","target":{"kind":["lib"],"name":"in_process"},"executable":null}
{"reason":"compiler-artifact","package_id":"p","target":{"kind":["bench"],"name":"decision"},"executable":"/t/release/deps/decision-1"}
not a message of cargo
{"reason":"compiler-artifact","package_id":"p","target":{"kind":["bench"],"name":"in_process"},"executable":"/t/release/deps/in_process-2"}
{"reason":"build-finished","success":true}
"#;

#[test]
fn the_executable_of_a_bench_is_read_from_cargos_messages() {
    let built = executable_of(MESSAGES, "in_process");
    assert_eq!(built, Some(PathBuf::from("/t/release/deps/in_process-2")));
    assert_eq!(executable_of(MESSAGES, "asked_answered"), None);
}

#[test]
fn a_side_reads_its_own_table_and_the_harness_own_where_it_has_none() {
    let dir = tempfile::tempdir().unwrap();
    let bare = Side::open("base", dir.path()).unwrap();
    assert_eq!(bare.table, Table::builtin().unwrap());
    assert_eq!(bare.commit, "");
    assert_eq!(bare.text(), dir.path().display().to_string());

    let own = "sizes = [4]\ncounts = [10, 30]\n\
               [program.engine]\npackage = \"p\"\nbench = \"b\"\ncounted = \"decisions\"\n\
               [[cell]]\nname = \"only\"\npart = \"A part.\"\nprogram = \"engine\"\n\
               args = \"--workers {workers} --decisions {count}\"\n";
    fs::write(dir.path().join(table::FILE), own).unwrap();
    fs::write(dir.path().join(COMMIT_FILE), "0123abc\n").unwrap();
    let side = Side::open("pr", dir.path()).unwrap();
    assert_eq!(side.table.sizes, [4]);
    assert!(side.table.cell("only").is_some());
    assert!(side.text().ends_with("(0123abc)"));

    assert!(!side.holds("engine"));
    fs::write(side.program("engine"), "#!/bin/sh\n").unwrap();
    assert!(!side.holds("engine"));
    fs::set_permissions(side.program("engine"), Permissions::from_mode(0o755)).unwrap();
    assert!(side.holds("engine"));

    let absent = Side::open("base", &dir.path().join("absent")).unwrap_err();
    assert!(format!("{absent:#}").contains("no folder of programs for base"));
    fs::write(dir.path().join(table::FILE), "sizes = []\n").unwrap();
    assert!(Side::open("pr", dir.path()).is_err());
}

fn repository(dir: &Path) {
    let write = |path: &str, text: &str| {
        let path = dir.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    };
    write(
        "Cargo.toml",
        "[package]\nname = \"small\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n\n\
         [[bench]]\nname = \"engine\"\nharness = false\n",
    );
    write("src/lib.rs", "");
    write(
        "benches/engine.rs",
        "fn main() {\n    println!(\"cell=small decisions=7\");\n}\n",
    );
    write(
        table::IN_TREE,
        "sizes = [4]\ncounts = [10, 30]\n\
         [program.engine]\npackage = \"small\"\nbench = \"engine\"\ncounted = \"decisions\"\n\
         [[cell]]\nname = \"only\"\npart = \"A part.\"\nprogram = \"engine\"\n\
         args = \"--workers {workers} --decisions {count}\"\n",
    );
    write(".gitignore", "target/\n");
    let locked = Command::new("cargo")
        .args(["generate-lockfile", "--offline"])
        .current_dir(dir)
        .status()
        .unwrap();
    assert!(locked.success());
    git(dir, &["init", "-q"]).unwrap();
    git(dir, &["add", "-A"]).unwrap();
    let identity = [
        "-c",
        "user.name=a test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ];
    let commit = ["commit", "-q", "--no-verify", "-m", "a tree"];
    git(dir, &[&identity[..], &commit[..]].concat()).unwrap();
}

/// What a program prints. A build copied it a moment ago, and a child of another test may
/// still hold the copy open for writing, so it is started as a run starts one.
fn printed(program: &Path) -> String {
    let mut command = Command::new(program);
    // The streams as `Command::output` sets them: no input, both outputs read.
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let (child, _) = spawn_past_busy_file(&mut command).unwrap();
    let said = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&said.stdout).into_owned()
}

#[test]
fn a_side_is_built_from_a_checkout_and_a_base_from_a_worktree_of_a_revision() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    let commit = git(&repo, &["rev-parse", "HEAD"]).unwrap();
    assert_eq!(standing(&repo), commit);
    let says = |side: &Side| printed(&side.program("engine"));

    let moved = "fn main() {\n    println!(\"cell=small decisions=8\");\n}\n";
    fs::write(repo.join("benches/engine.rs"), moved).unwrap();
    assert_eq!(standing(&repo), format!("{commit} with changes"));
    let head = dir.path().join("head");
    let target = dir.path().join("target");
    build_side(&repo, Some(&target), &head, &standing(&repo)).unwrap();
    let side = Side::open("pr", &head).unwrap();
    assert!(side.holds("engine"));
    assert!(side.commit.ends_with("with changes"));
    assert!(side.table.cell("only").is_some());
    assert_eq!(says(&side), "cell=small decisions=8\n");

    // Invalid checkout configuration would break the base build in a nested worktree.
    fs::create_dir(repo.join(".cargo")).unwrap();
    fs::write(repo.join(".cargo/config.toml"), "[build\n").unwrap();
    let base = dir.path().join("base");
    let target = dir.path().join("base-target");
    build_base(&repo, "HEAD", &base, Some(&target)).unwrap();
    let side = Side::open("base", &base).unwrap();
    assert!(side.holds("engine"));
    assert_eq!(side.commit, commit);
    assert!(side.table.cell("only").is_some());
    assert_eq!(says(&side), "cell=small decisions=7\n");
    let beside = beside_checkout(&repo).unwrap();
    assert!(beside.ends_with("repo.grand-central-perf-base"));
    assert!(!beside.starts_with(&repo) && !beside.exists());
    assert!(!git(&repo, &["worktree", "list"])
        .unwrap()
        .contains("grand-central-perf-base"));

    let error = build_base(&repo, "no-such-revision", &base, Some(&target)).unwrap_err();
    assert!(format!("{error:#}").contains("git rev-parse"), "{error:#}");

    let place = repo.join("target/grand-central-perf/base.lock");
    let _held = lock(&place, "the case holds the place").unwrap();
    for from in [repo.clone(), repo.join("benches")] {
        let error = build_base(&from, "HEAD", &base, Some(&target)).unwrap_err();
        assert!(
            format!("{error:#}").contains("another `base` builds"),
            "{error:#}"
        );
    }
}

#[test]
fn a_side_names_a_build_once_it_is_whole_and_an_open_side_keeps_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    let out = dir.path().join("head");
    let target = dir.path().join("target");
    let build = |label: &str| build_side(&repo, Some(&target), &out, label);
    let open = || Side::open("pr", &out).unwrap();
    let says = |side: &Side, program: &str| printed(&side.program(program));
    let builds = || {
        let folders = fs::read_dir(out.join(BUILDS)).unwrap().flatten();
        folders
            .filter(|entry| entry.path().join(HELD).exists())
            .count()
    };
    let others = [out.join("build-logs"), out.join(BUILDS).join("kept")];
    for other in &others {
        fs::create_dir_all(other).unwrap();
        fs::write(other.join("a file"), "kept\n").unwrap();
    }
    // Simulate interruption between creating the lock file and writing the commit.
    let left = out.join(BUILDS).join("left");
    fs::create_dir(&left).unwrap();
    fs::write(left.join(HELD), "").unwrap();
    let error = Side::open("pr", &left).unwrap_err();
    assert!(format!("{error:#}").contains("is not whole"), "{error:#}");
    // The harness must leave `held` and `current` available as program names.
    let table_file = repo.join(table::IN_TREE);
    let alike = ["held", "current"].map(|name| {
        format!(
            "\n[program.{name}]\npackage = \"small\"\nbench = \"engine\"\ncounted = \"decisions\"\n"
        )
    });
    let named = fs::read_to_string(&table_file).unwrap() + &alike.concat();
    fs::write(&table_file, &named).unwrap();

    build("first").unwrap();
    assert!(!left.exists() && builds() == 1);
    let first = open();
    for program in ["engine", "held", "current"] {
        assert_eq!(
            says(&first, program),
            "cell=small decisions=7\n",
            "{program}"
        );
    }
    let direct = Side::open("pr", &first.dir).unwrap();
    assert_eq!((direct.commit.as_str(), &direct.dir), ("first", &first.dir));

    // `zz` sorts last so the build fails after staging the other programs.
    let bench = repo.join("benches/engine.rs");
    let moved = fs::read_to_string(&bench).unwrap().replace("=7", "=8");
    fs::write(&bench, moved).unwrap();
    let resized = named.replace("[4]", "[8]");
    let absent =
        "\n[program.zz]\npackage = \"small\"\nbench = \"absent\"\ncounted = \"decisions\"\n";
    fs::write(&table_file, format!("{resized}{absent}")).unwrap();
    let error = build("second").unwrap_err();
    assert!(
        format!("{error:#}").contains("the build of zz failed"),
        "{error:#}"
    );
    let still = open();
    assert_eq!(still.commit, "first");
    assert_eq!(still.table.sizes, [4]);
    assert_eq!(says(&still, "engine"), "cell=small decisions=7\n");
    assert_eq!(builds(), 1);

    fs::write(&table_file, resized).unwrap();
    build("third").unwrap();
    let third = open();
    assert_eq!(third.commit, "third");
    assert_eq!(third.table.sizes, [8]);
    assert_eq!(says(&third, "engine"), "cell=small decisions=8\n");
    assert_eq!(first.commit, "first");
    assert_eq!(says(&first, "engine"), "cell=small decisions=7\n");
    assert_eq!(builds(), 2);

    // Only the direct path still pins the first build after these drops.
    drop((first, still, third));
    build("fourth").unwrap();
    assert_eq!((open().commit.as_str(), builds()), ("fourth", 2));
    assert_eq!(says(&direct, "held"), "cell=small decisions=7\n");
    drop(direct);
    build("fifth").unwrap();
    assert_eq!((open().commit.as_str(), builds()), ("fifth", 1));
    assert!(open().dir.ends_with("3"), "{}", open().dir.display());
    for other in &others {
        assert_eq!(fs::read_to_string(other.join("a file")).unwrap(), "kept\n");
    }
}

#[test]
fn a_lock_on_a_file_that_left_its_folder_keeps_no_build() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(HELD);
    let made = || fs::write(&path, "").unwrap();
    let opened = || File::open(&path).unwrap();
    made();
    assert!(locked(opened(), &path, false).unwrap().is_some());
    let early = opened();
    fs::remove_file(&path).unwrap();
    assert!(
        locked(early, &path, false).unwrap().is_none(),
        "no file stands there"
    );
    made();
    let early = opened();
    fs::remove_file(&path).unwrap();
    made();
    assert!(
        locked(early, &path, false).unwrap().is_none(),
        "another file stands there"
    );
    assert!(locked(opened(), &path, false).unwrap().is_some());
}

/// After interruption, a commit file permits a direct open once a shared lock is available.
#[test]
fn a_builds_folder_is_no_side_while_its_builder_holds_it() {
    let dir = tempfile::tempdir().unwrap();
    let (stage, held) = staged(dir.path()).unwrap();
    let refused = || format!("{:#}", Side::open("pr", &stage).unwrap_err());
    assert!(refused().contains("is not whole"));
    fs::write(stage.join(COMMIT_FILE), "0123abc\n").unwrap();
    assert!(refused().contains("is not whole"));
    drop(held);
    let _reader = shared(&stage, true).expect("wait for any inherited lock to clear");
    assert_eq!(Side::open("pr", &stage).unwrap().commit, "0123abc");
}

#[test]
fn a_builds_folder_is_a_side_once_its_builder_let_go_while_a_copy_of_its_descriptor_stands() {
    let dir = tempfile::tempdir().unwrap();
    let (stage, held) = staged(dir.path()).unwrap();
    fs::write(stage.join(COMMIT_FILE), "0123abc\n").unwrap();
    let _copy = held.file.try_clone().unwrap();
    drop(held);
    assert_eq!(Side::open("pr", &stage).unwrap().commit, "0123abc");
}

#[test]
fn no_copy_of_a_descriptor_keeps_a_lock_that_was_let_go() {
    type Row = (&'static str, fn(&Path) -> (PathBuf, File));
    let rows: [Row; 4] = [
        ("a build's own folder, by its builder", |dir| {
            let (stage, held) = staged(dir).unwrap();
            (stage.join(HELD), held.file.try_clone().unwrap())
        }),
        ("a process's lock file", |dir| {
            let path = dir.join("run.lock");
            let held = lock(&path, "busy").unwrap();
            (path, held.file.try_clone().unwrap())
        }),
        ("a named build, waited for", |dir| {
            let path = dir.join(HELD);
            fs::write(&path, "").unwrap();
            let held = locked(File::open(&path).unwrap(), &path, true)
                .unwrap()
                .unwrap();
            (path, held.file.try_clone().unwrap())
        }),
        ("a build's own folder, tried", |dir| {
            let path = dir.join(HELD);
            fs::write(&path, "").unwrap();
            let held = locked(File::open(&path).unwrap(), &path, false)
                .unwrap()
                .unwrap();
            (path, held.file.try_clone().unwrap())
        }),
    ];
    for (row, take) in rows {
        let dir = tempfile::tempdir().unwrap();
        let (path, _copy) = take(dir.path());
        let again = OpenOptions::new().write(true).open(&path).unwrap();
        assert!(again.try_lock().is_ok(), "{row}: the copy still holds it");
    }
}

#[test]
fn a_build_whose_lock_file_cannot_be_opened_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let build = dir.path().join(BUILDS).join("0");
    fs::create_dir_all(&build).unwrap();
    symlink(HELD, build.join(HELD)).unwrap();
    fs::write(dir.path().join(CURRENT), format!("{BUILDS}/0\n")).unwrap();
    let error = format!("{:#}", Side::open("pr", dir.path()).unwrap_err());
    assert!(
        error.contains(HELD) && !error.contains("replaced"),
        "{error}"
    );
}

#[test]
fn a_lock_that_fails_returns_the_systems_error() {
    let dir = tempfile::tempdir().unwrap();
    let file = File::create(dir.path().join(HELD)).unwrap();
    let failed = TryLockError::Error(io::Error::from(ErrorKind::PermissionDenied));
    let error = Held::taken(file, Err(failed)).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
}

thread_local! {
    pub(super) static UNLOCK_ERROR: Cell<Option<io::Error>> = const { Cell::new(None) };
}

#[test]
fn a_build_reports_a_failed_unlock_after_publication() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let repo = dir.path().join("repo");
    repository(&repo);
    let out = dir.path().join("head");
    let target = dir.path().join("target");
    UNLOCK_ERROR.set(Some(io::Error::from(ErrorKind::PermissionDenied)));
    let error = build_side(&repo, Some(&target), &out, "first")
        .expect_err("build_side reported success after unlock failed");

    let current = fs::read_to_string(out.join(CURRENT))?;
    let build = out.join(current.trim());
    assert_eq!(fs::read_to_string(build.join(COMMIT_FILE))?, "first\n");
    let lock = build.join(HELD);
    assert_eq!(error.to_string(), format!("unlocking {}", lock.display()));
    let cause = error.downcast::<io::Error>()?;
    assert_eq!(cause.kind(), ErrorKind::PermissionDenied);
    Ok(())
}

#[test]
fn a_build_that_cannot_be_named_leaves_no_folder() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    let out = dir.path().join("head");
    // A folder stands where the side's name goes: no file is renamed onto it.
    fs::create_dir_all(out.join(CURRENT).join("kept")).unwrap();
    let target = dir.path().join("target");
    let error = build_side(&repo, Some(&target), &out, "first").unwrap_err();
    assert!(format!("{error:#}").contains("naming"), "{error:#}");
    assert_eq!(fs::read_dir(out.join(BUILDS)).unwrap().count(), 0);
    assert!(out.join(CURRENT).join("kept").is_dir());
}

#[test]
fn build_and_base_disable_incremental_compilation_even_when_repo_enables_it() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    fs::create_dir_all(repo.join(".cargo")).unwrap();
    fs::write(
        repo.join(".cargo/config.toml"),
        "[build]\nincremental = true\n",
    )
    .unwrap();
    fs::write(
        repo.join("build.rs"),
        "fn main() {\n    println!(\"cargo:rerun-if-env-changed=CARGO_INCREMENTAL\");\n    \
         println!(\"cargo:rustc-env=SEEN_CARGO_INCREMENTAL={}\", \
         std::env::var(\"CARGO_INCREMENTAL\").unwrap_or_default());\n}\n",
    )
    .unwrap();
    fs::write(
        repo.join("benches/engine.rs"),
        "fn main() {\n    println!(\"incremental={}\", env!(\"SEEN_CARGO_INCREMENTAL\"));\n}\n",
    )
    .unwrap();
    git(
        &repo,
        &["add", ".cargo/config.toml", "build.rs", "benches/engine.rs"],
    )
    .unwrap();
    let identity = [
        "-c",
        "user.name=a test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ];
    let commit = [
        "commit",
        "-q",
        "--no-verify",
        "-m",
        "record CARGO_INCREMENTAL",
    ];
    git(&repo, &[&identity[..], &commit[..]].concat()).unwrap();

    let says = |side: &Side| printed(&side.program("engine"));

    let head = dir.path().join("head");
    let head_target = dir.path().join("head-target");
    build_side(&repo, Some(&head_target), &head, &standing(&repo)).unwrap();
    let side = Side::open("pr", &head).unwrap();
    assert_eq!(says(&side), "incremental=0\n");

    let base = dir.path().join("base");
    let base_target = dir.path().join("base-target");
    build_base(&repo, "HEAD", &base, Some(&base_target)).unwrap();
    let side = Side::open("base", &base).unwrap();
    assert_eq!(says(&side), "incremental=0\n");
}
