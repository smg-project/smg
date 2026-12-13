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
//! a folder of their own among the side's builds (`.builds/<number>`), and the side's
//! `current.build` names that folder only when all of it stands. A run reads the build
//! that was named when the run opened the side, for all of its life: a later build
//! writes no file of it, and removes it only when no run holds it. A later build
//! removes no folder but a build's own, known by the file the harness writes into it.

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

/// The file that holds a side's commit.
pub const COMMIT_FILE: &str = "commit";

/// The file of a side's folder that names its build: the folder, under the side's, of
/// the last build that ended whole. Each name the harness keeps beside programs holds
/// a dot, which no program's name in a table does: no program stands under one.
const CURRENT: &str = "current.build";

/// The name that file is written under in a build's folder, ahead of its rename.
const NEXT: &str = "current.next";

/// The folder of a side's folder that holds its builds, each in a folder of its own.
const BUILDS: &str = ".builds";

/// The file of a build's folder that says the folder is the harness's own, written as
/// the folder is made. Its lock says that the build is read: a run shares it for its
/// life, and a later build removes no folder whose lock is held.
const HELD: &str = "held.lock";

/// The file of a side's folder whose lock one build at a time holds.
const BUILD_LOCK: &str = "build.lock";

/// A file under its lock, unlocked on drop unless already released. Closing the
/// file is not enough: a child that any thread forks holds a copy of the descriptor
/// until its exec, and the lock stays with that copy. Every lock here is held by one.
#[derive(Debug)]
pub struct Held {
    file: File,
    locked: bool,
}

impl Held {
    fn new(file: File) -> Self {
        Self { file, locked: true }
    }

    /// `file` under its lock, held alone: none where another holds it.
    fn alone(file: File) -> io::Result<Option<Self>> {
        let tried = file.try_lock();
        Self::taken(file, tried)
    }

    /// `file` under its lock, shared: none where it is held alone and `wait` is not set.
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

    /// Lets the lock go. A failure leaves it marked held, so the drop tries again.
    fn unlock(&mut self) -> io::Result<()> {
        if self.locked {
            release(&self.file)?;
            self.locked = false;
        }
        Ok(())
    }
}

/// The unlock of `file`, which a test makes fail once.
fn release(file: &File) -> io::Result<()> {
    #[cfg(test)]
    if let Some(error) = tests::UNLOCK_ERROR.take() {
        return Err(error);
    }
    file.unlock()
}

impl Drop for Held {
    fn drop(&mut self) {
        let _ = self.unlock();
    }
}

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

    /// Where the side holds a program of the table.
    pub fn program(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Whether the side holds a program that runs.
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

    /// The side in a sentence: its folder and its commit.
    pub fn text(&self) -> String {
        if self.commit.is_empty() {
            self.dir.display().to_string()
        } else {
            format!("{} ({})", self.dir.display(), self.commit)
        }
    }
}

/// The lock of a build's folder, shared ([`locked`]): none where the folder holds no
/// such file.
fn shared(build: &Path, wait: bool) -> Result<Option<Arc<Held>>> {
    let path = build.join(HELD);
    match File::open(&path) {
        Ok(file) => locked(file, &path, wait),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("opening {}", path.display())),
    }
}

/// `file`, as it was opened at `path`, under its lock, shared: none where the file
/// stands at the path no more. A build that was removed between the open and the lock
/// leaves a file that no folder holds: its lock keeps no build.
///
/// A lock that is held alone is waited for where `wait` says so, and else gives none.
/// A build that a side's folder names is waited for: its builder lets the lock go
/// behind the name, and a later build holds it only while it removes the folder. A
/// build's own folder is not: its builder holds it alone for as long as it builds.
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

/// The build that a side's folder names ([`CURRENT`]), with the build's lock shared: no
/// later build removes that folder while the lock is held. A folder that names no
/// build is its own, as one filled by hand is. A build's own folder, given by its
/// path, is held as a named build is, and is a side only once it stands whole. Its
/// builder holds its lock alone until the side's folder names it ([`build_side`]), so
/// no side opens a folder its builder may remove. A build interrupted before it
/// writes its commit, the last file ahead of the name, is no side either.
///
/// A build is taken only where the folder still names it once its lock is shared: one
/// that a later build replaced meanwhile is let go, and the name is read again. A
/// second loss would be a second whole build in that instant.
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
/// by one rename. Failure before the rename leaves the side as it was. Failure to
/// unlock leaves the new build in place. A concurrent build of the same side is refused.
/// `target` is the build's target directory, cargo's own where none is given.
///
/// The build holds its folder's lock alone from the folder's making until the side
/// names it, or until what a failed build made is gone. So no run opens the folder by
/// its own path ahead of the name, and none loses programs to a build that fails.
pub fn build_side(tree: &Path, target: Option<&Path>, out: &Path, commit: &str) -> Result<()> {
    let (table, text) = tree_table(tree)?;
    fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    let _one = lock(&out.join(BUILD_LOCK), "another build fills this folder")?;
    let (stage, mut held) = staged(out)?;
    let whole = programs_into(tree, target, &table, &stage)
        .and_then(|()| publish(out, &stage, &text, commit));
    if whole.is_err() {
        // What the build made of its folder goes with it: the side names it nowhere.
        let _ = fs::remove_dir_all(&stage);
        return whole;
    }
    let unlocked = held
        .unlock()
        .with_context(|| format!("unlocking {}", stage.join(HELD).display()));
    superseded(out, &stage);
    unlocked
}

/// A new folder for a build among a side's builds ([`BUILDS`]): one number over the
/// largest that a folder there has. The newest build stands until a later one is
/// named, so a number that a side's folder named is given to no later build: a run
/// that read the name finds that build or none, and waits on no other build's lock.
/// The file that says the folder is the harness's own goes in as it is made
/// ([`HELD`]): a later build removes no folder without one. The file comes back under
/// its lock, held alone: the build's, until the folder is named or gone.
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

/// Says that a build stands whole: its table and its commit go in beside its programs,
/// and then the side's folder names it, by one rename. A run that opens the side reads
/// the build before this one or this one, never a part of each. No file written here
/// stands under a program's name: each holds a dot, or is the commit's, which a table
/// refuses as a program's.
fn publish(out: &Path, stage: &Path, text: &str, commit: &str) -> Result<()> {
    fs::write(stage.join(table::FILE), text)?;
    fs::write(stage.join(COMMIT_FILE), format!("{commit}\n"))?;
    let name = stage.strip_prefix(out).unwrap_or(stage);
    let next = stage.join(NEXT);
    fs::write(&next, format!("{}\n", name.display()))?;
    let current = out.join(CURRENT);
    fs::rename(&next, &current).with_context(|| format!("naming {}", current.display()))
}

/// Removes the builds of a side's folder but `keep`, each where nothing holds it. A
/// folder is a build's only where it stands among the side's builds and holds the
/// harness's own file ([`HELD`]): no other folder is touched, whatever its name. A run
/// that still reads a build shares that file's lock, and the build stays for it. What
/// a build that ended early left holds the file too, and goes.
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
        // The lock is held alone while the folder goes: no run opens a build that leaves.
        if let Ok(Some(_held)) = Held::alone(file) {
            let _ = fs::remove_dir_all(&build);
        }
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
pub fn lock(path: &Path, busy: &str) -> Result<Held> {
    let mut open = OpenOptions::new();
    let opened = open.create(true).write(true).truncate(false).open(path);
    let file = opened.with_context(|| format!("opening {}", path.display()))?;
    match Held::alone(file).with_context(|| format!("locking {}", path.display()))? {
        Some(held) => Ok(held),
        None => bail!("{busy} ({} is held)", path.display()),
    }
}

/// Where a base's worktree stands: beside the checkout's top folder `top`, under no
/// folder of it. Cargo started in a worktree under the checkout reads the checkout's
/// `.cargo/config.toml` too, and a flag the head adds there would build both sides.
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

/// `base`: the side of a revision, built in a detached worktree of it.
pub fn build_base(repo: &Path, rev: &str, out: &Path, target: Option<&Path>) -> Result<()> {
    // The checkout's top folder says where the worktree stands and where its lock is,
    // whatever folder of the checkout `repo` names: every `base` of one checkout meets
    // the others at that lock, and none removes a worktree that another builds in.
    let top = PathBuf::from(git(repo, &["rev-parse", "--show-toplevel"])?);
    let home = top.join("target").join("grand-central-perf");
    let target = target.map_or_else(|| home.join("base-target"), Path::to_path_buf);
    let src = beside_checkout(&top)?;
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
