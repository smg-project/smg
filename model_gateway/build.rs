use std::{
    env, fs,
    path::PathBuf,
    process::{Command, ExitCode},
    time::{SystemTime, UNIX_EPOCH},
};

mod build_time;

const DEFAULT_PROJECT_NAME: &str = "smg";
/// Set (non-empty) by a local or self-hosted pipeline that builds consecutive commits in one warm
/// target directory (the repository's CI checks out fresh): the baked version follows HEAD.
const VERSION_FOLLOWS_HEAD: &str = "SMG_VERSION_FOLLOWS_HEAD";

macro_rules! set_env {
    ($name:expr, $value:expr) => {
        println!("cargo:rustc-env=SMG_{}={}", $name, $value);
    };
}

fn main() -> ExitCode {
    // The git rebuild triggers are opt-in: a `git stash` or `git reset --hard` moves the HEAD
    // reflog and would recompile the gateway's targets.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_time.rs");
    println!("cargo:rerun-if-env-changed={VERSION_FOLLOWS_HEAD}");
    println!(
        "cargo:rerun-if-env-changed={}",
        build_time::SOURCE_DATE_EPOCH
    );
    if env::var_os(VERSION_FOLLOWS_HEAD).is_some_and(|value| !value.is_empty()) {
        for file in git_state_files() {
            println!("cargo:rerun-if-changed={}", file.display());
        }
    }

    let timestamp = match build_time::resolve_build_time(
        env::var(build_time::SOURCE_DATE_EPOCH),
        current_unix_secs,
    ) {
        Ok(timestamp) => timestamp,
        Err(err) => {
            println!("cargo::error={err}");
            return ExitCode::FAILURE;
        }
    };

    let version = env!("CARGO_PKG_VERSION");
    let target = env::var("TARGET").unwrap_or_else(|_| get_rustc_host().unwrap_or_default());
    let profile = env::var("PROFILE").unwrap_or_default();

    set_env!("PROJECT_NAME", DEFAULT_PROJECT_NAME);
    set_env!("VERSION", version);
    set_env!("BUILD_TIME", timestamp);
    set_env!(
        "BUILD_MODE",
        if profile == "release" {
            "release"
        } else {
            "debug"
        }
    );
    set_env!("TARGET_TRIPLE", target);
    set_env!(
        "GIT_BRANCH",
        git_branch().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_COMMIT",
        git_commit().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "GIT_STATUS",
        git_status().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "RUSTC_VERSION",
        rustc_version().unwrap_or_else(|| "unknown".into())
    );
    set_env!(
        "CARGO_VERSION",
        cargo_version().unwrap_or_else(|| "unknown".into())
    );
    ExitCode::SUCCESS
}

/// Only existing files: cargo treats a missing trigger as always stale. Index and working tree are
/// unwatched, so the dirty flag is as fresh as the last re-run.
fn git_state_files() -> Vec<PathBuf> {
    let mut files = Vec::new();
    let Some(head) = git_path("HEAD") else {
        return files;
    };
    files.push(head);
    if let Some(reference) = run_cmd("git", &["symbolic-ref", "-q", "HEAD"]) {
        match git_path(&reference) {
            Some(loose) => files.push(loose),
            None => files.extend(git_path("packed-refs")),
        }
    }
    files.extend(git_path("logs/HEAD"));
    files.extend(git_path("reftable/tables.list"));
    files
}

fn git_path(name: &str) -> Option<PathBuf> {
    let path = run_cmd("git", &["rev-parse", "--git-path", name])?;
    fs::canonicalize(path).ok()
}

/// Returns the current Unix timestamp in seconds (or `0` if the system clock predates the epoch).
fn current_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
}

fn git_branch() -> Option<String> {
    run_cmd("git", &["rev-parse", "--abbrev-ref", "HEAD"])
}

fn git_commit() -> Option<String> {
    run_cmd("git", &["rev-parse", "--short", "HEAD"])
}

fn git_status() -> Option<String> {
    run_cmd("git", &["status", "--porcelain"])
        .map(|s| if s.is_empty() { "clean" } else { "dirty" }.into())
}

fn rustc_version() -> Option<String> {
    run_cmd("rustc", &["--version"])
}

fn cargo_version() -> Option<String> {
    run_cmd("cargo", &["--version"])
}

fn get_rustc_host() -> Option<String> {
    run_cmd("rustc", &["-vV"])?
        .lines()
        .find(|l| l.starts_with("host: "))
        .and_then(|l| l.strip_prefix("host: "))
        .map(|s| s.trim().to_string())
}
