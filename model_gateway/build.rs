use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const DEFAULT_VERSION: &str = "0.0.0";
const DEFAULT_PROJECT_NAME: &str = "smg";
/// Set (non-empty) by a local or self-hosted pipeline that builds consecutive commits in one warm
/// target directory (the repository's CI checks out fresh): the baked version follows HEAD.
const VERSION_FOLLOWS_HEAD: &str = "SMG_VERSION_FOLLOWS_HEAD";
const SOURCE_DATE_EPOCH: &str = "SOURCE_DATE_EPOCH";

macro_rules! set_env {
    ($name:expr, $value:expr) => {
        println!("cargo:rustc-env=SMG_{}={}", $name, $value);
    };
}

fn main() {
    // The git rebuild triggers are opt-in: a `git stash` or `git reset --hard` moves the HEAD
    // reflog and would recompile the gateway's targets.
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-env-changed={VERSION_FOLLOWS_HEAD}");
    println!("cargo:rerun-if-env-changed={SOURCE_DATE_EPOCH}");
    if env::var_os(VERSION_FOLLOWS_HEAD).is_some_and(|value| !value.is_empty()) {
        for file in git_state_files() {
            println!("cargo:rerun-if-changed={}", file.display());
        }
    }

    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| DEFAULT_VERSION.to_string());
    let target = env::var("TARGET").unwrap_or_else(|_| get_rustc_host().unwrap_or_default());
    let profile = env::var("PROFILE").unwrap_or_default();

    set_env!("PROJECT_NAME", DEFAULT_PROJECT_NAME);
    set_env!("VERSION", version);
    set_env!("BUILD_TIME", build_time());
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

/// Returns the build timestamp in `YYYY-MM-DD HH:MM:SS UTC`, honoring `SOURCE_DATE_EPOCH` when set.
fn build_time() -> String {
    let secs = env::var(SOURCE_DATE_EPOCH)
        .ok()
        .and_then(|value| value.trim().parse::<i64>().ok())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
        });
    format_utc_timestamp(secs)
}

/// Formats a Unix timestamp in seconds as `YYYY-MM-DD HH:MM:SS UTC` using Howard Hinnant's
/// proleptic Gregorian civil-from-days algorithm.
fn format_utc_timestamp(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400);
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;

    let z = days.saturating_add(719_468);
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} UTC")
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
