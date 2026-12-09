//! A side of an A/B: a folder that holds a tree's bench programs, each under its name in
//! the cell table, the tree's table (`cells.toml`) and its commit (`commit`).
//!
//! `build` makes the head's folder from the checkout. `base` makes the base's from a
//! detached worktree of a revision, by the SAME cargo lines, into a target directory of
//! its own (default `target/grand-central-perf/base-target`: the head's build serves
//! it nothing). The worktree stands beside the checkout, never under it: cargo reads
//! the configuration of every folder above the one it starts in, and under the checkout
//! the head's `.cargo/config.toml` would build the base too. One `base` runs at a time
//! in a checkout: a second is refused while the first holds the worktree's one place.
//! Each program is built by a cargo line of its own, with its own features: two targets
//! of one line would share their features, and a program would not be the one its
//! bench's page builds.
//!
//! A build is whole or it is not there. Its programs, its table and its commit go into
//! a folder of their own under the side's, and the side's `current` names that folder
//! only when all of it stands. A run reads the build that `current` named when the run
//! opened the side, for all of its life: a later build writes no file of it, and
//! removes it only when no run holds it.

use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::ErrorKind,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::table::{self, Table};

/// The file that holds a side's commit.
pub const COMMIT_FILE: &str = "commit";

/// The file of a side's folder that names its build: the folder, under the side's, of
/// the last build that ended whole.
const CURRENT: &str = "current";

/// The file of a build's folder whose lock says that the build is read: a run shares it
/// for its life, and a later build removes no folder whose lock is held.
const HELD: &str = "held";

/// The file of a side's folder whose lock one build at a time holds.
const BUILD_LOCK: &str = "build.lock";

/// One side of an A/B, opened from its folder.
#[derive(Clone, Debug)]
pub struct Side {
    /// `base` or `pr`.
    pub name: &'static str,
    /// The folder of the build the side was opened on: the side's own folder where it
    /// names no build.
    pub dir: PathBuf,
    /// The side's own cell table; the harness's where the folder holds none.
    pub table: Table,
    /// The commit the programs were built from, where the folder says it.
    pub commit: String,
    /// The build's lock, shared for the side's life.
    _held: Option<Arc<File>>,
}

impl Side {
    pub fn open(name: &'static str, dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            bail!(
                "no folder of programs for {name} at {} (see `grand-central-perf build` and `base`)",
                dir.display()
            );
        }
        let (dir, held) = pinned(dir)?;
        let own = dir.join(table::FILE);
        let table = if own.exists() {
            Table::load(&own)?
        } else {
            Table::builtin()?
        };
        let commit = fs::read_to_string(dir.join(COMMIT_FILE)).unwrap_or_default();
        Ok(Self {
            name,
            dir,
            table,
            commit: commit.trim().to_string(),
            _held: held,
        })
    }

    /// Where the side holds a program of the table.
    pub fn program(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Whether the side holds a program that runs.
    pub fn holds(&self, name: &str) -> bool {
        executable(&self.program(name))
    }

    /// The side in a sentence: its folder and its commit.
    pub fn text(&self) -> String {
        if self.commit.is_empty() {
            self.dir.display().to_string()
        } else {
            format!("{} ({})", self.dir.display(), self.commit)
        }
    }
}

/// The build that a side's folder names ([`CURRENT`]), with the build's lock shared: no
/// later build removes that folder while the lock is held. A folder that names no
/// build is its own, as one filled by hand is.
///
/// A build is taken only where the folder still names it once its lock is shared: one
/// that a later build replaced meanwhile is let go, and the name is read again. A
/// second loss would be a second whole build in that instant.
fn pinned(dir: &Path) -> Result<(PathBuf, Option<Arc<File>>)> {
    let named = || fs::read_to_string(dir.join(CURRENT)).ok();
    for _ in 0..2 {
        let Some(name) = named() else {
            return Ok((dir.to_path_buf(), None));
        };
        let build = dir.join(name.trim());
        let Ok(held) = File::open(build.join(HELD)) else {
            continue;
        };
        if held.try_lock_shared().is_ok() && named().as_deref() == Some(name.as_str()) {
            return Ok((build, Some(Arc::new(held))));
        }
    }
    bail!(
        "the programs at {} were replaced while they were opened: start again",
        dir.display()
    )
}

pub fn executable(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// The executable cargo built for a bench target, read from its JSON messages
/// (`--message-format=json`): the last artifact of that name and kind that has one.
pub fn executable_of(messages: &str, bench: &str) -> Option<PathBuf> {
    messages
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|message| message["reason"] == "compiler-artifact")
        .filter(|message| {
            let target = &message["target"];
            let is_bench = target["kind"]
                .as_array()
                .is_some_and(|kinds| kinds.iter().any(|kind| kind == "bench"));
            is_bench && target["name"] == bench
        })
        .filter_map(|message| message["executable"].as_str().map(PathBuf::from))
        .next_back()
}

fn git(repo: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .context("running git")?;
    if !output.status.success() {
        bail!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The table of a tree: its own, or the harness's where the tree has none (a base from
/// before the harness). The text is what the side's folder keeps.
fn tree_table(tree: &Path) -> Result<(Table, String)> {
    let own = tree.join(table::IN_TREE);
    let text = if own.exists() {
        fs::read_to_string(&own).with_context(|| format!("reading {}", own.display()))?
    } else {
        println!(
            "{} has no cell table: its programs are built and run by this harness's own",
            tree.display()
        );
        table::BUILTIN.to_string()
    };
    let table = Table::parse(&text).map_err(|err| anyhow!("{}: {err:#}", own.display()))?;
    Ok((table, text))
}

/// Builds every program of `tree`'s table into a new folder under `out`, the table and
/// `commit` beside them, and names that folder the side's build once all of it stands,
/// by one rename. A build that fails leaves the side as it was. One build at a time
/// fills a side's folder: a second is refused. `target` is the build's target
/// directory, cargo's own where none is given.
pub fn build_side(tree: &Path, target: Option<&Path>, out: &Path, commit: &str) -> Result<()> {
    let (table, text) = tree_table(tree)?;
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let _one = lock(&out.join(BUILD_LOCK), "another build fills this folder")?;
    let stage = staged(out)?;
    let whole = programs_into(tree, target, &table, &stage)
        .and_then(|()| publish(out, &stage, &text, commit));
    if whole.is_err() {
        // What the build made of its folder goes with it: the side names it nowhere.
        let _ = fs::remove_dir_all(&stage);
        return whole;
    }
    superseded(out, &stage);
    Ok(())
}

/// A new folder for a build under a side's: the first number that no folder has.
fn staged(out: &Path) -> Result<PathBuf> {
    let mut number = 0u32;
    loop {
        let stage = out.join(format!("build-{number}"));
        match fs::create_dir(&stage) {
            Ok(()) => return Ok(stage),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => number += 1,
            Err(err) => return Err(err).with_context(|| format!("creating {}", stage.display())),
        }
    }
}

/// Every program of the table, each built by its own cargo line in `tree` and copied
/// into `stage` under its name.
fn programs_into(tree: &Path, target: Option<&Path>, table: &Table, stage: &Path) -> Result<()> {
    for (name, program) in &table.programs {
        // The tree's own manifest by its path: a tree with none builds nothing, where
        // cargo would else look for one above it.
        let mut cargo = Command::new("cargo");
        cargo
            .args(["bench", "--locked", "-p", &program.package])
            .args(["--bench", &program.bench, "--no-run"])
            .arg("--manifest-path")
            .arg(tree.join("Cargo.toml"))
            .arg("--message-format=json-render-diagnostics");
        if !program.features.is_empty() {
            cargo.args(["--features", &program.features.join(",")]);
        }
        if let Some(target) = target {
            cargo.env("CARGO_TARGET_DIR", target);
        }
        println!(
            "building {name}: -p {} --bench {} [{}]",
            program.package,
            program.bench,
            program.features.join(",")
        );
        let output = cargo
            .current_dir(tree)
            .stdin(Stdio::null())
            .stderr(Stdio::inherit())
            .output()
            .context("running cargo bench --no-run")?;
        if !output.status.success() {
            bail!("the build of {name} failed ({})", output.status);
        }
        let messages = String::from_utf8_lossy(&output.stdout);
        let built = executable_of(&messages, &program.bench)
            .ok_or_else(|| anyhow!("cargo named no executable for the bench {}", program.bench))?;
        let kept = stage.join(name);
        fs::copy(&built, &kept)
            .with_context(|| format!("copying {} to {}", built.display(), kept.display()))?;
        println!(
            "  {} ({} bytes)",
            kept.display(),
            fs::metadata(&kept)?.len()
        );
    }
    Ok(())
}

/// Says that a build stands whole: its table, its commit and its lock's file go in
/// beside its programs, and then the side's folder names it, by one rename. A run that
/// opens the side reads the build before this one or this one, never a part of each.
fn publish(out: &Path, stage: &Path, text: &str, commit: &str) -> Result<()> {
    fs::write(stage.join(table::FILE), text)?;
    fs::write(stage.join(COMMIT_FILE), format!("{commit}\n"))?;
    File::create(stage.join(HELD))?;
    let name = stage.strip_prefix(out).unwrap_or(stage);
    let next = stage.join(CURRENT);
    fs::write(&next, format!("{}\n", name.display()))?;
    let current = out.join(CURRENT);
    fs::rename(&next, &current).with_context(|| format!("naming {}", current.display()))
}

/// Removes the builds of a side's folder but `keep`, each where nothing holds it: a run
/// that still reads a build shares its lock, and the build stays for it. What a build
/// that ended early left has no lock's file, and goes too.
fn superseded(out: &Path, keep: &Path) {
    let Ok(entries) = fs::read_dir(out) else {
        return;
    };
    for entry in entries.flatten() {
        let build = entry.path();
        let numbered = entry.file_name().to_string_lossy().starts_with("build-");
        if !numbered || !build.is_dir() || build == keep {
            continue;
        }
        // The lock is held alone while the folder goes: no run opens a build that leaves.
        let held = OpenOptions::new().write(true).open(build.join(HELD)).ok();
        if held.as_ref().is_some_and(|held| held.try_lock().is_err()) {
            continue;
        }
        let _ = fs::remove_dir_all(&build);
    }
}

/// The commit of a checkout as it stands. A checkout with changes is not its commit,
/// and its word says so.
fn standing(repo: &Path) -> String {
    let commit = git(repo, &["rev-parse", "HEAD"]).unwrap_or_else(|_| "unknown".to_string());
    let changed = git(repo, &["status", "--porcelain"]).is_ok_and(|lines| !lines.is_empty());
    if changed {
        format!("{commit} with changes")
    } else {
        commit
    }
}

/// `build`: the head's side, from the checkout as it stands.
pub fn build_head(repo: &Path, out: &Path) -> Result<()> {
    let commit = standing(repo);
    println!("head: {commit} -> {}", out.display());
    build_side(repo, None, out, &commit)
}

/// A detached worktree whose removal is asked when it is dropped, however the build
/// ended.
struct Worktree {
    repo: PathBuf,
    dir: PathBuf,
}

impl Drop for Worktree {
    fn drop(&mut self) {
        let _ = Command::new("git")
            .arg("-C")
            .arg(&self.repo)
            .args(["worktree", "remove", "--force"])
            .arg(&self.dir)
            .output();
    }
}

/// The lock file at `path`, held by this process: it goes with the process however it
/// ends. The file is opened as it stands, and only held. A lock that another process
/// holds is an error that says what is `busy`; a lock that fails is the system's own
/// error.
pub fn lock(path: &Path, busy: &str) -> Result<File> {
    let mut open = OpenOptions::new();
    let opened = open.create(true).write(true).truncate(false).open(path);
    let held = opened.with_context(|| format!("opening {}", path.display()))?;
    match held.try_lock() {
        Ok(()) => Ok(held),
        Err(TryLockError::WouldBlock) => bail!("{busy} ({} is held)", path.display()),
        Err(TryLockError::Error(error)) => {
            Err(error).with_context(|| format!("locking {}", path.display()))
        }
    }
}

/// Where a base's worktree stands: beside the checkout, under no folder of it. Cargo
/// started in a worktree under the checkout reads the checkout's `.cargo/config.toml`
/// too, and a flag the head adds there would build both sides.
fn beside_checkout(repo: &Path) -> Result<PathBuf> {
    let top = PathBuf::from(git(repo, &["rev-parse", "--show-toplevel"])?);
    let Some(name) = top.file_name() else {
        bail!(
            "{} has no folder beside it for the base's worktree",
            top.display()
        );
    };
    let mut beside = name.to_os_string();
    beside.push(".grand-central-perf-base");
    Ok(top.with_file_name(beside))
}

/// `base`: the side of a revision, built in a detached worktree of it.
pub fn build_base(repo: &Path, rev: &str, out: &Path, target: Option<&Path>) -> Result<()> {
    let home = repo.join("target").join("grand-central-perf");
    let target = target.map_or_else(|| home.join("base-target"), Path::to_path_buf);
    let src = beside_checkout(repo)?;
    let commit = git(
        repo,
        &["rev-parse", "--verify", &format!("{rev}^{{commit}}")],
    )?;
    // One `base` at a time in a checkout, since the worktree's place is one. The lock
    // goes behind the worktree.
    fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let busy = "another `base` builds in this checkout";
    let _held = lock(&home.join("base.lock"), busy)?;
    // A worktree whose folder was deleted leaves its record: without the prune,
    // `worktree add` refuses the registered path.
    git(repo, &["worktree", "prune"])?;
    let src_text = src.display().to_string();
    if src.exists() {
        git(repo, &["worktree", "remove", "--force", &src_text])?;
    }
    git(repo, &["worktree", "add", "--detach", &src_text, &commit])?;
    let worktree = Worktree {
        repo: repo.to_path_buf(),
        dir: src,
    };
    println!(
        "base: {commit} ({rev}) -> {} (target {})",
        out.display(),
        target.display()
    );
    build_side(&worktree.dir, Some(&target), out, &commit)
}

#[cfg(test)]
#[path = "../tests/unit/programs/tests.rs"]
mod tests;
