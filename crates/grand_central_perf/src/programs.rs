//! [`build_head`] builds the checkout as it stands. [`build_base`] uses the same Cargo
//! commands for a revision. [`build_side`] publishes the programs under their table names
//! alongside `cells.toml` and `commit` in `.builds/<number>`.
//!
//! Each [`Side`] keeps the build it opened for its lifetime. Later builds leave its files
//! unchanged and may remove the folder only after all readers release it.

use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, ErrorKind},
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use crate::table::{self, Table};

pub const COMMIT_FILE: &str = "commit";

/// Names the last complete build relative to the side's folder.
const CURRENT: &str = "current.build";

const NEXT: &str = "current.next";

const BUILDS: &str = ".builds";

/// Marks a harness build. Readers share its lock for the life of the side so cleanup skips it.
const HELD: &str = "held.lock";

const BUILD_LOCK: &str = "build.lock";

/// Every lock needs an explicit unlock on drop unless already released. Closing the file
/// alone can leave the lock with a child forked by any thread until the child calls exec.
#[derive(Debug)]
pub struct Held {
    file: File,
    locked: bool,
}

impl Held {
    fn new(file: File) -> Self {
        Self { file, locked: true }
    }

    fn alone(file: File) -> io::Result<Option<Self>> {
        let tried = file.try_lock();
        Self::taken(file, tried)
    }

    fn shared(file: File, wait: bool) -> io::Result<Option<Self>> {
        let tried = if wait {
            file.lock_shared().map_err(TryLockError::Error)
        } else {
            file.try_lock_shared()
        };
        Self::taken(file, tried)
    }

    fn taken(file: File, tried: Result<(), TryLockError>) -> io::Result<Option<Self>> {
        match tried {
            Ok(()) => Ok(Some(Self::new(file))),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error),
        }
    }

    fn unlock(&mut self) -> io::Result<()> {
        if !self.locked {
            return Ok(());
        }
        #[cfg(test)]
        if let Some(error) = tests::UNLOCK_ERROR.take() {
            return Err(error);
        }
        self.file.unlock()?;
        self.locked = false;
        Ok(())
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let _ = self.unlock();
    }
}

#[derive(Clone, Debug)]
pub struct Side {
    /// `base` or `pr`.
    pub name: &'static str,
    /// The pinned build folder, or the side's own folder if it names no build.
    pub dir: PathBuf,
    /// Falls back to the original table if the folder has none.
    pub table: Table,
    /// The commit the programs were built from, where the folder says it.
    pub commit: String,
    _held: Option<Arc<Held>>,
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

    pub fn program(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub fn holds(&self, name: &str) -> bool {
        executable(&self.program(name))
    }

    /// The side's commit, or words that say its folder names none.
    pub fn commit_text(&self) -> &str {
        if self.commit.is_empty() {
            "no commit named"
        } else {
            &self.commit
        }
    }

    pub fn text(&self) -> String {
        if self.commit.is_empty() {
            self.dir.display().to_string()
        } else {
            format!("{} ({})", self.dir.display(), self.commit)
        }
    }
}

/// A missing lock file gives `None`. Other open errors must reach the caller.
fn shared(build: &Path, wait: bool) -> Result<Option<Arc<Held>>> {
    let path = build.join(HELD);
    match File::open(&path) {
        Ok(file) => locked(file, &path, wait),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("opening {}", path.display())),
    }
}

/// After taking the shared lock, return `None` if the path no longer names the opened file.
/// A lock on a removed file protects no build. If an exclusive lock blocks the reader,
/// wait when `wait` is set and otherwise return `None`.
fn locked(file: File, path: &Path, wait: bool) -> Result<Option<Arc<Held>>> {
    let locking = || format!("locking {}", path.display());
    let Some(held) = Held::shared(file, wait).with_context(locking)? else {
        return Ok(None);
    };
    let ours = held.file.metadata().with_context(locking)?;
    let stands = match fs::metadata(path) {
        Ok(stands) => stands,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(locking),
    };
    Ok((ours.dev() == stands.dev() && ours.ino() == stands.ino()).then(|| Arc::new(held)))
}

/// Wait for a named build's lock. The builder unlocks after publication and cleanup may
/// lock it during removal. Recheck the name under the shared lock and retry once on loss.
/// A direct path with [`HELD`] needs an immediate shared lock and a commit file. This
/// allows a build interrupted after writing its commit to open once unlocked.
/// Without a build name or marker, accept a hand-filled folder.
fn pinned(dir: &Path) -> Result<(PathBuf, Option<Arc<Held>>)> {
    let named = || fs::read_to_string(dir.join(CURRENT)).ok();
    for _ in 0..2 {
        let Some(name) = named() else {
            if !dir.join(HELD).exists() {
                return Ok((dir.to_path_buf(), None));
            }
            match shared(dir, false)? {
                Some(held) if dir.join(COMMIT_FILE).exists() => {
                    return Ok((dir.to_path_buf(), Some(held)));
                }
                _ => bail!("the build at {} is not whole", dir.display()),
            }
        };
        let build = dir.join(name.trim());
        match shared(&build, true)? {
            Some(held) if named().as_deref() == Some(name.as_str()) => {
                return Ok((build, Some(held)));
            }
            _ => {}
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

/// The last Cargo JSON artifact with the requested bench name, bench kind and an executable.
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

/// Keep the tree's table text with the build, falling back to the frozen original if absent.
fn tree_table(tree: &Path) -> Result<(Table, String)> {
    let own = tree.join(table::IN_TREE);
    let text = if own.exists() {
        fs::read_to_string(&own).with_context(|| format!("reading {}", own.display()))?
    } else {
        println!(
            "{} has no cell table: its programs are built and run by the original table",
            tree.display()
        );
        table::BUILTIN.to_string()
    };
    let table = Table::parse(&text).map_err(|err| anyhow!("{}: {err:#}", own.display()))?;
    Ok((table, text))
}

/// Publish all programs, the table and commit by one rename. A failure up to and including the
/// rename leaves the previous build current. An unlock error leaves the new build published and
/// named current.
/// Concurrent builds of the same side are refused. Without `target`, Cargo chooses its target.
///
/// Hold the new folder's exclusive lock from staging through publication or failed-build
/// cleanup so readers opening it directly cannot lose their programs.
pub fn build_side(tree: &Path, target: Option<&Path>, out: &Path, commit: &str) -> Result<()> {
    let (table, text) = tree_table(tree)?;
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let _one = lock(&out.join(BUILD_LOCK), "another build fills this folder")?;
    let (stage, mut held) = staged(out)?;
    let whole = programs_into(tree, target, &table, &stage)
        .and_then(|()| publish(out, &stage, &text, commit));
    if whole.is_err() {
        let _ = fs::remove_dir_all(&stage);
        return whole;
    }
    held.unlock()
        .with_context(|| format!("unlocking {}", stage.join(HELD).display()))?;
    superseded(out, &stage);
    Ok(())
}

/// Choose a number above the largest present. The current build stays until its successor
/// is named, so a reader of a published name cannot wait on a different build's lock.
/// Create [`HELD`] when staging so [`superseded`] can recognize an interrupted build.
fn staged(out: &Path) -> Result<(PathBuf, Held)> {
    let builds = out.join(BUILDS);
    fs::create_dir_all(&builds).with_context(|| format!("creating {}", builds.display()))?;
    let listed = fs::read_dir(&builds).with_context(|| format!("reading {}", builds.display()))?;
    let numbered = |entry: fs::DirEntry| entry.file_name().to_str()?.parse::<u32>().ok();
    let last = listed.flatten().filter_map(numbered).max();
    // The sum is made in 64 bits: no folder's number takes it over the top.
    let mut number = last.map_or(0, |last| u64::from(last) + 1);
    loop {
        let stage = builds.join(number.to_string());
        match fs::create_dir(&stage) {
            Ok(()) => {
                let path = stage.join(HELD);
                let made =
                    File::create(&path).and_then(|file| file.lock().map(|()| Held::new(file)));
                let held = made.with_context(|| format!("holding {}", path.display()))?;
                return Ok((stage, held));
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => number += 1,
            Err(err) => return Err(err).with_context(|| format!("creating {}", stage.display())),
        }
    }
}

/// Separate Cargo commands keep each bench's features from being unified with another's.
fn programs_into(tree: &Path, target: Option<&Path>, table: &Table, stage: &Path) -> Result<()> {
    for (name, program) in &table.programs {
        // An explicit manifest stops Cargo searching parent folders if the tree has none.
        // Disable incremental compilation so `[build] incremental = true` or a caller's env
        // cannot override `[profile.bench]` and skew instruction counts.
        let mut cargo = Command::new("cargo");
        cargo
            .args(["bench", "--locked", "-p", &program.package])
            .args(["--bench", &program.bench, "--no-run"])
            .arg("--manifest-path")
            .arg(tree.join("Cargo.toml"))
            .arg("--message-format=json-render-diagnostics")
            .env("CARGO_INCREMENTAL", "0");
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

/// Write the commit last among the build contents so [`pinned`] can recognize a complete build.
/// Harness files beside programs must contain a dot or be `commit`. The table rejects both
/// as program names.
fn publish(out: &Path, stage: &Path, text: &str, commit: &str) -> Result<()> {
    fs::write(stage.join(table::FILE), text)?;
    fs::write(stage.join(COMMIT_FILE), format!("{commit}\n"))?;
    let name = stage.strip_prefix(out).unwrap_or(stage);
    let next = stage.join(NEXT);
    fs::write(&next, format!("{}\n", name.display()))?;
    let current = out.join(CURRENT);
    fs::rename(&next, &current).with_context(|| format!("naming {}", current.display()))
}

/// Try to remove only folders under [`BUILDS`] with a [`HELD`] marker, except `keep`.
/// Hold the lock exclusively through removal to exclude readers.
fn superseded(out: &Path, keep: &Path) {
    let Ok(entries) = fs::read_dir(out.join(BUILDS)) else {
        return;
    };
    for entry in entries.flatten() {
        let build = entry.path();
        if build == keep {
            continue;
        }
        let Ok(file) = OpenOptions::new().write(true).open(build.join(HELD)) else {
            continue;
        };
        if let Ok(Some(_held)) = Held::alone(file) {
            let _ = fs::remove_dir_all(&build);
        }
    }
}

fn standing(repo: &Path) -> String {
    let commit = git(repo, &["rev-parse", "HEAD"]).unwrap_or_else(|_| "unknown".to_string());
    let changed = git(repo, &["status", "--porcelain"]).is_ok_and(|lines| !lines.is_empty());
    if changed {
        format!("{commit} with changes")
    } else {
        commit
    }
}

pub fn build_head(repo: &Path, out: &Path) -> Result<()> {
    let commit = standing(repo);
    println!("head: {commit} -> {}", out.display());
    build_side(repo, None, out, &commit)
}

/// Drop requests removal of the detached worktree even if the build failed.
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

/// Take an exclusive process lock without truncating the file. The lock ends at process exit
/// even on failure. Contention reports `busy`. Other failures preserve the system error.
pub fn lock(path: &Path, busy: &str) -> Result<Held> {
    let mut open = OpenOptions::new();
    let opened = open.create(true).write(true).truncate(false).open(path);
    let file = opened.with_context(|| format!("opening {}", path.display()))?;
    match Held::alone(file).with_context(|| format!("locking {}", path.display()))? {
        Some(held) => Ok(held),
        None => bail!("{busy} ({} is held)", path.display()),
    }
}

/// Keep the worktree beside the checkout. Cargo reads ancestor configuration, so nesting
/// it would let the head's `.cargo/config.toml` affect the base.
fn beside_checkout(top: &Path) -> Result<PathBuf> {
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

/// Build `rev` in a detached worktree. Default target is `target/grand-central-perf/base-target`.
pub fn build_base(repo: &Path, rev: &str, out: &Path, target: Option<&Path>) -> Result<()> {
    // Use the checkout root even from subfolders. Its lock rejects a second base build
    // through cleanup so neither build can remove the other's worktree.
    let top = PathBuf::from(git(repo, &["rev-parse", "--show-toplevel"])?);
    let home = top.join("target").join("grand-central-perf");
    let target = target.map_or_else(|| home.join("base-target"), Path::to_path_buf);
    let src = beside_checkout(&top)?;
    let commit = git(
        repo,
        &["rev-parse", "--verify", &format!("{rev}^{{commit}}")],
    )?;
    fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let busy = "another `base` builds in this checkout";
    let _held = lock(&home.join("base.lock"), busy)?;
    // Git refuses to reuse a deleted worktree's path while it remains registered.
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
