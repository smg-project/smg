//! The base revision's gateway is built with the same cargo line as the head (`-p smg --bin smg`),
//! since building with other packages changes the binary through feature unification.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{bail, Context, Result};

struct Worktree {
    repo: PathBuf,
    dir: PathBuf,
}

impl Drop for Worktree {
    fn drop(&mut self) {
        let _ = Command::new("git")
            .args(["-C"])
            .arg(&self.repo)
            .args(["worktree", "remove", "--force"])
            .arg(&self.dir)
            .output();
    }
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

fn absolute(repo: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        repo.join(path)
    }
}

pub fn build_base(repo: &Path, rev: &str, out: &Path, target: Option<&Path>) -> Result<()> {
    let out = absolute(repo, out);
    let target = absolute(
        repo,
        target.unwrap_or_else(|| Path::new("target/gateway-perf/base-target")),
    );
    let src = repo.join("target").join("gateway-perf").join("base-src");
    let commit = git(
        repo,
        &["rev-parse", "--verify", &format!("{rev}^{{commit}}")],
    )?;
    // `cargo clean` deletes the worktree's directory and leaves its record: without the
    // prune, `worktree add` refuses the registered path.
    git(repo, &["worktree", "prune"])?;
    if src.exists() {
        git(
            repo,
            &["worktree", "remove", "--force", &src.display().to_string()],
        )?;
    }
    git(
        repo,
        &[
            "worktree",
            "add",
            "--detach",
            &src.display().to_string(),
            &commit,
        ],
    )?;
    let worktree = Worktree {
        repo: repo.to_path_buf(),
        dir: src.clone(),
    };
    println!(
        "base: {commit} ({rev}) -> {} (target {})",
        out.display(),
        target.display()
    );
    let status = Command::new("cargo")
        .args(["build", "--release", "-p", "smg", "--bin", "smg"])
        .current_dir(&worktree.dir)
        .env("CARGO_TARGET_DIR", &target)
        .status()
        .context("running cargo build")?;
    if !status.success() {
        bail!("cargo build of the base failed ({status})");
    }
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(target.join("release").join("smg"), &out)?;
    fs::write(
        PathBuf::from(format!("{}.commit", out.display())),
        format!("{commit}\n"),
    )?;
    let size = fs::metadata(&out)?.len();
    println!("base: done ({size} bytes)");
    drop(worktree);
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/base/tests.rs"]
mod tests;
