//! Short-lived policy checks and flag conversions by the gateway binary.

use std::{
    collections::BTreeMap,
    fs, io,
    num::NonZeroU8,
    path::{Path, PathBuf},
    process::Stdio,
    thread,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_yaml::Value;
use tokio::{process::Command, task::JoinSet, time::timeout};

use crate::{
    bed, files,
    suite::{self, Outcome, RunFolder},
};

const DOCUMENTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/documents");
const CHECK: &str = "--check-policy-spec";
const PRINT: &str = "--print-policy-spec";
const PRINTED: &str = "printed.yaml";

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum CaseFile {
    Refused {
        command: String,
        spec: PathBuf,
        exit: NonZeroU8,
        contains: Vec<String>,
    },
    Printed {
        flags: Vec<String>,
        expected: PathBuf,
    },
}

enum Case {
    Refused {
        input: &'static str,
        bytes: Vec<u8>,
        exit: u8,
        contains: Vec<String>,
    },
    Printed {
        flags: Vec<String>,
        expected: Value,
    },
}

fn read_case(dir: &Path) -> Result<Case> {
    let read = |name: &Path| {
        ensure!(
            name.file_name() == Some(name.as_os_str()),
            "expected a file name, got {}",
            name.display()
        );
        files::read_document(&dir.join(name))
    };
    match serde_yaml::from_slice(&read(Path::new("case.yaml"))?)? {
        CaseFile::Refused {
            command,
            spec,
            exit,
            contains,
        } => {
            ensure!(
                command == format!("smg {CHECK}"),
                "unknown command `{command}`"
            );
            ensure!(
                !contains.is_empty() && contains.iter().all(|text| !text.trim().is_empty()),
                "`contains` needs one or more nonblank texts"
            );
            // Parse errors quote the filename. Keep only the format so even a
            // custom extension cannot supply a phrase in `contains`.
            let json = spec
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
            Ok(Case::Refused {
                input: if json { "input.json" } else { "input.yaml" },
                bytes: read(&spec)?,
                exit: exit.get(),
                contains,
            })
        }
        CaseFile::Printed { flags, expected } => {
            let expected = serde_yaml::from_slice(&read(&expected)?)
                .with_context(|| format!("reading {}", expected.display()))?;
            Ok(Case::Printed { flags, expected })
        }
    }
}

fn folders(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if fs::metadata(&path)
            .with_context(|| format!("reading {}", path.display()))?
            .is_dir()
        {
            found.push(path);
        }
    }
    Ok(found)
}

fn load(names: &[String]) -> Result<BTreeMap<String, Case>> {
    let root = Path::new(DOCUMENTS);
    let mut cases = BTreeMap::new();
    for group in folders(root)? {
        for dir in folders(&group)? {
            let name = dir
                .strip_prefix(root)?
                .to_str()
                .context("non-UTF-8 case name")?;
            let case = read_case(&dir).with_context(|| format!("document case {name}"))?;
            cases.insert(name.to_owned(), case);
        }
    }
    ensure!(!cases.is_empty(), "no document case under {DOCUMENTS}");
    for name in names {
        ensure!(
            cases.contains_key(name),
            "no document case is named `{name}`"
        );
    }
    cases.retain(|name, _| names.is_empty() || names.contains(name));
    Ok(cases)
}

/// Runs the named cases, or all, in `out` or a new private folder, whose handle
/// it returns. A named folder must be separate from the fixtures and either new or empty.
pub async fn run(
    gateway: &Path,
    names: &[String],
    out: Option<&Path>,
    jobs: Option<usize>,
) -> Result<(PathBuf, Option<RunFolder>, Vec<Outcome>)> {
    let cases = load(names)?;
    // Each check starts in its case's folder, where a relative path leads elsewhere.
    let gateway = bed::program(gateway)?;
    let jobs = jobs.unwrap_or_else(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        (cores / 2).clamp(1, 8)
    });
    let (out, made) = match out {
        Some(out) => (new_or_empty(out, Path::new(DOCUMENTS))?, None),
        None => {
            let (out, folder) = suite::new_run_folder()?;
            (out, Some(folder))
        }
    };
    let outcomes = run_cases(cases, &gateway, &out, jobs)
        .await
        .with_context(|| format!("document run in {}", out.display()))?;
    Ok((out, made, outcomes))
}

fn new_or_empty(out: &Path, fixtures: &Path) -> Result<PathBuf> {
    let out = suite::whole(out)?;
    suite::apart(&out, fixtures)?;
    files::own_folders()
        .recursive(true)
        .create(&out)
        .with_context(|| format!("creating {}", out.display()))?;
    require_empty(&out, fs::read_dir(&out))?;
    Ok(out)
}

fn require_empty<T>(
    out: &Path,
    entries: io::Result<impl Iterator<Item = io::Result<T>>>,
) -> Result<()> {
    let first = entries
        .and_then(|mut entries| entries.next().transpose())
        .with_context(|| format!("reading {}", out.display()))?;
    ensure!(
        first.is_none(),
        "the run folder {} is not empty: name a new or empty folder",
        out.display()
    );
    Ok(())
}

async fn run_cases(
    cases: BTreeMap<String, Case>,
    gateway: &Path,
    out: &Path,
    jobs: usize,
) -> Result<Vec<Outcome>> {
    let mut folders = files::own_folders();
    folders.recursive(true);
    for name in cases.keys() {
        let dir = out.join(name);
        folders
            .create(&dir)
            .with_context(|| format!("creating {}", dir.display()))?;
    }
    let mut outcomes = Vec::with_capacity(cases.len());
    let mut running = JoinSet::new();
    let mut pending = cases.into_iter();
    loop {
        while running.len() < jobs.max(1) {
            let Some((name, case)) = pending.next() else {
                break;
            };
            let dir = out.join(&name);
            running.spawn(case.run(name, gateway.to_path_buf(), dir));
        }
        let Some(joined) = running.join_next().await else {
            break;
        };
        outcomes.push(joined.context("a document case ended unexpectedly")??);
    }
    outcomes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Ok(outcomes)
}

impl Case {
    async fn run(self, name: String, gateway: PathBuf, dir: PathBuf) -> Result<Outcome> {
        let start = Instant::now();
        let findings = match self.check(&gateway, &dir).await {
            Ok(()) => Vec::new(),
            Err(error) if error.is::<io::Error>() => {
                return Err(error).with_context(|| format!("document case {name}"));
            }
            Err(error) => vec![format!("{error:#}")],
        };
        Ok(Outcome {
            name,
            findings,
            took: start.elapsed(),
            dir,
        })
    }

    async fn check(&self, gateway: &Path, dir: &Path) -> Result<()> {
        let (spec, exit, required) = match self {
            Self::Refused {
                input,
                bytes,
                exit,
                contains,
            } => {
                files::publish(&dir.join(input), bytes)?;
                (*input, *exit, contains.as_slice())
            }
            Self::Printed { flags, expected } => {
                print_spec(gateway, dir, flags, expected).await?;
                (PRINTED, 0, &[][..])
            }
        };
        let stderr = dir.join("check.stderr");
        let mut check = Command::new(gateway);
        // Pass a relative path to keep the case name out of diagnostics too.
        check
            .current_dir(dir)
            .args([CHECK, "--grand-central", "on", "--policy-spec"])
            .arg(spec);
        invoke(&mut check, &dir.join("check.stdout"), &stderr, exit)
            .await
            .context(CHECK)?;
        for text in required {
            ensure!(
                files::try_log_holds(&stderr, text)
                    .with_context(|| format!("reading {}", stderr.display()))?,
                "{CHECK} stderr did not contain {text:?}: {}",
                files::log_end(&stderr).trim()
            );
        }
        Ok(())
    }
}

async fn print_spec(gateway: &Path, dir: &Path, flags: &[String], expected: &Value) -> Result<()> {
    let path = dir.join(PRINTED);
    let mut print = Command::new(gateway);
    print.arg(PRINT).args(flags);
    invoke(&mut print, &path, &dir.join("print.stderr"), 0)
        .await
        .context(PRINT)?;
    let printed: Value = serde_yaml::from_slice(&files::read_document(&path)?)
        .context("parsing --print-policy-spec output")?;
    if printed != *expected {
        files::publish(
            &dir.join("expected.yaml"),
            serde_yaml::to_string(expected)?.as_bytes(),
        )?;
        bail!("{PRINT} produced different YAML, compare expected.yaml and printed.yaml");
    }
    Ok(())
}

async fn invoke(command: &mut Command, stdout: &Path, stderr: &Path, exit: u8) -> Result<()> {
    let log = |path: &Path| {
        files::create_own_file(path).with_context(|| format!("creating {}", path.display()))
    };
    // The startup check would otherwise read the caller's configured secret files.
    let mut child = command
        .env_clear()
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .stdout(log(stdout)?)
        .stderr(log(stderr)?)
        .spawn()
        .context("starting smg")?;
    let status = timeout(Duration::from_secs(30), child.wait())
        .await
        .context("smg did not exit within 30 s")?
        .context("waiting for smg")?;
    ensure!(
        status.code() == Some(i32::from(exit)),
        "expected exit {exit}, got {status}: {}",
        files::log_end(stderr).trim()
    );
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/documents/tests.rs"]
mod tests;
