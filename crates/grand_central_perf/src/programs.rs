//! A side of an A/B: a folder that holds a tree's bench programs, each under its name in
//! the cell table, the tree's table (`cells.toml`) and its commit (`commit`).
//!
//! `build` makes the head's folder from the checkout. `base` makes the base's from a
//! detached worktree of a revision, by the SAME cargo lines, into a target directory of
//! its own (default `target/grand-central-perf/base-target`: the head's build serves
//! it nothing). One `base` runs at a time in a checkout: a second is refused while the
//! first holds the worktree's one place.
//! Each program is built by a cargo line of its own, with its own features: two targets
//! of one line would share their features, and a program would not be the one its
//! bench's page builds.

use std::{
    fs::{self, File, OpenOptions, TryLockError},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::table::{self, Table};

/// The file that holds a side's commit.
pub const COMMIT_FILE: &str = "commit";

/// One side of an A/B, opened from its folder.
#[derive(Clone, Debug)]
pub struct Side {
    /// `base` or `pr`.
    pub name: &'static str,
    pub dir: PathBuf,
    /// The side's own cell table; the harness's where the folder holds none.
    pub table: Table,
    /// The commit the programs were built from, where the folder says it.
    pub commit: String,
}

impl Side {
    pub fn open(name: &'static str, dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            bail!(
                "no folder of programs for {name} at {} (see `grand-central-perf build` and `base`)",
                dir.display()
            );
        }
        let own = dir.join(table::FILE);
        let table = if own.exists() {
            Table::load(&own)?
        } else {
            Table::builtin()?
        };
        let commit = fs::read_to_string(dir.join(COMMIT_FILE)).unwrap_or_default();
        Ok(Self {
            name,
            dir: dir.to_path_buf(),
            table,
            commit: commit.trim().to_string(),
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

/// Builds every program of `tree`'s table into `out`, the table and `commit` beside
/// them. `target` is the build's target directory, cargo's own where none is given.
pub fn build_side(tree: &Path, target: Option<&Path>, out: &Path, commit: &str) -> Result<()> {
    let (table, text) = tree_table(tree)?;
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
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
        let kept = out.join(name);
        fs::copy(&built, &kept)
            .with_context(|| format!("copying {} to {}", built.display(), kept.display()))?;
        println!(
            "  {} ({} bytes)",
            kept.display(),
            fs::metadata(&kept)?.len()
        );
    }
    fs::write(out.join(table::FILE), text)?;
    fs::write(out.join(COMMIT_FILE), format!("{commit}\n"))?;
    Ok(())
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

/// `base`: the side of a revision, built in a detached worktree of it.
pub fn build_base(repo: &Path, rev: &str, out: &Path, target: Option<&Path>) -> Result<()> {
    let home = repo.join("target").join("grand-central-perf");
    let target = target.map_or_else(|| home.join("base-target"), Path::to_path_buf);
    let src = home.join("base-src");
    let commit = git(
        repo,
        &["rev-parse", "--verify", &format!("{rev}^{{commit}}")],
    )?;
    // One `base` at a time in a checkout, since the worktree's place is one. The lock
    // goes behind the worktree.
    fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let busy = "another `base` builds in this checkout";
    let _held = lock(&home.join("base.lock"), busy)?;
    // `cargo clean` deletes the worktree's directory and leaves its record: without the
    // prune, `worktree add` refuses the registered path.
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
