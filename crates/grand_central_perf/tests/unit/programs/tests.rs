use std::fs::Permissions;

use super::*;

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

    // A program is held where its file runs.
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

/// A small repository at `dir`: one package with one bench target that prints a result
/// line, a cell table that names it, and one commit.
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

/// The two modes that build a side, on a repository of one small bench: the head from
/// the checkout as it stands, the base from a worktree of a revision, each with its
/// tree's table and its commit, and each program its own tree's.
#[test]
fn a_side_is_built_from_a_checkout_and_a_base_from_a_worktree_of_a_revision() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    let commit = git(&repo, &["rev-parse", "HEAD"]).unwrap();
    assert_eq!(standing(&repo), commit);
    let says = |side: &Side| {
        let said = Command::new(side.program("engine")).output().unwrap();
        String::from_utf8_lossy(&said.stdout).into_owned()
    };

    // The checkout moves on from its commit: its bench says another line.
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

    // The base is the revision's tree, whatever the checkout holds. Its worktree stands
    // beside the checkout, so cargo reads no configuration of the checkout for it: one
    // that cargo cannot read, which fails every build under the checkout, fails none
    // of the base.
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
    // The worktree the base was built in is gone, and its record with it.
    let beside = beside_checkout(&repo).unwrap();
    assert!(beside.ends_with("repo.grand-central-perf-base"));
    assert!(!beside.starts_with(&repo) && !beside.exists());
    assert!(!git(&repo, &["worktree", "list"])
        .unwrap()
        .contains("grand-central-perf-base"));

    let error = build_base(&repo, "no-such-revision", &base, Some(&target)).unwrap_err();
    assert!(format!("{error:#}").contains("git rev-parse"), "{error:#}");

    // A second `base` is refused while a first holds the checkout's one worktree place.
    let place = repo.join("target/grand-central-perf/base.lock");
    let _held = lock(&place, "the case holds the place").unwrap();
    let error = build_base(&repo, "HEAD", &base, Some(&target)).unwrap_err();
    assert!(
        format!("{error:#}").contains("another `base` builds"),
        "{error:#}"
    );
}

/// A build is whole or it is not there, and a side that is open keeps its build. A
/// build that fails behind its first program leaves the side as it was. A build that
/// ends whole is what a later open reads, while a side opened before it runs its own
/// program still. A build that no open side holds goes with the next build.
#[test]
fn a_side_names_a_build_once_it_is_whole_and_an_open_side_keeps_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("repo");
    repository(&repo);
    let out = dir.path().join("head");
    let target = dir.path().join("target");
    let build = |label: &str| build_side(&repo, Some(&target), &out, label);
    let open = || Side::open("pr", &out).unwrap();
    let says = |side: &Side| {
        let said = Command::new(side.program("engine")).output().unwrap();
        String::from_utf8_lossy(&said.stdout).into_owned()
    };
    let builds = || {
        let folders = fs::read_dir(&out).unwrap().flatten();
        folders
            .filter(|entry| entry.file_name().to_string_lossy().starts_with("build-"))
            .count()
    };

    build("first").unwrap();
    let first = open();
    assert_eq!(says(&first), "cell=small decisions=7\n");

    // The tree moves on: its bench says another line, its table other sizes, and a
    // second program of the table has no bench. The first program builds, the second
    // fails, and the side is the first build still: its commit, its table, its program.
    let bench = repo.join("benches/engine.rs");
    let moved = fs::read_to_string(&bench).unwrap().replace("=7", "=8");
    fs::write(&bench, moved).unwrap();
    let table_file = repo.join(table::IN_TREE);
    let resized = fs::read_to_string(&table_file)
        .unwrap()
        .replace("[4]", "[8]");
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
    assert_eq!(says(&still), "cell=small decisions=7\n");
    assert_eq!(builds(), 1);

    // A whole build is what a later open reads. The sides opened before it run their
    // own program still: the build they hold stays.
    fs::write(&table_file, resized).unwrap();
    build("third").unwrap();
    let third = open();
    assert_eq!(third.commit, "third");
    assert_eq!(third.table.sizes, [8]);
    assert_eq!(says(&third), "cell=small decisions=8\n");
    assert_eq!(first.commit, "first");
    assert_eq!(says(&first), "cell=small decisions=7\n");
    assert_eq!(builds(), 2);

    // A build that no open side holds goes with the next build.
    drop((first, still, third));
    build("fourth").unwrap();
    assert_eq!((open().commit.as_str(), builds()), ("fourth", 1));
}
