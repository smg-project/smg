//! Short-lived policy checks, controller refusals, and flag conversions.

mod parity;

use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroU8,
    path::{Path, PathBuf},
    process::Stdio,
    thread,
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_yaml::Value;
use tokio::{
    process::Command,
    task::JoinSet,
    time::{sleep, timeout},
};

use self::parity::Decisions;
use crate::{
    bed, files,
    suite::{self, Outcome, RunFolder},
};

const DOCUMENTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/documents");
const CHECK: &str = "--check-policy-spec";
const PRINT: &str = "--print-policy-spec";
const CONTROLLER_SPEC: &str = "--spec-file";
const PRINTED: &str = "printed.yaml";
const APPLIED_LOG: &str = "policy spec applied";
const CONTROLLER_POLL: Duration = Duration::from_millis(25);

/// The programs a document run may invoke.
#[derive(Debug, Clone)]
pub struct Programs {
    /// The gateway binary (`smg`).
    pub gateway: PathBuf,
    /// The controller binary (`smg-grand-central`), used when a case checks controller refusals.
    pub controller: Option<PathBuf>,
    /// The mock worker binary (`mock-worker`), used when a flag case checks decision parity.
    pub mock_worker: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum CaseFile {
    Refused {
        command: String,
        #[serde(default)]
        spec: Option<PathBuf>,
        #[serde(default)]
        flags: Option<Vec<String>>,
        exit: NonZeroU8,
        contains: Vec<String>,
    },
    Printed {
        flags: Vec<String>,
        expected: PathBuf,
        #[serde(default)]
        decisions: Option<Decisions>,
    },
}

enum RefusalTarget {
    GatewayCheck { input: &'static str, bytes: Vec<u8> },
    ControllerStart { input: &'static str, bytes: Vec<u8> },
    GatewayPrint { flags: Vec<String> },
}

enum Case {
    Refused {
        target: RefusalTarget,
        exit: u8,
        contains: Vec<String>,
    },
    Printed {
        flags: Vec<String>,
        expected: Value,
        decisions: Option<Decisions>,
    },
}

impl Case {
    fn needs_controller(&self) -> bool {
        matches!(
            self,
            Self::Refused {
                target: RefusalTarget::ControllerStart { .. },
                ..
            }
        )
    }

    fn needs_mock_worker(&self) -> bool {
        matches!(
            self,
            Self::Printed {
                decisions: Some(_),
                ..
            }
        )
    }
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
    let read_spec =
        |spec: Option<PathBuf>, flags: &Option<Vec<String>>| -> Result<(&'static str, Vec<u8>)> {
            ensure!(flags.is_none(), "`flags` is not accepted for this command");
            let spec = spec.context("`spec` is required for this command")?;
            // Parse errors quote the filename. Keep only the format so even a
            // custom extension cannot supply a phrase in `contains`.
            let json = spec
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
            let input = if json { "input.json" } else { "input.yaml" };
            Ok((input, read(&spec)?))
        };
    match serde_yaml::from_slice(&read(Path::new("case.yaml"))?)? {
        CaseFile::Refused {
            command,
            spec,
            flags,
            exit,
            contains,
        } => {
            ensure!(
                !contains.is_empty() && contains.iter().all(|text| !text.trim().is_empty()),
                "`contains` needs one or more nonblank texts"
            );
            let target = match command.as_str() {
                "smg --check-policy-spec" => {
                    let (input, bytes) = read_spec(spec, &flags)?;
                    RefusalTarget::GatewayCheck { input, bytes }
                }
                "smg-grand-central --spec-file" => {
                    let (input, bytes) = read_spec(spec, &flags)?;
                    RefusalTarget::ControllerStart { input, bytes }
                }
                "smg --print-policy-spec" => {
                    ensure!(spec.is_none(), "`spec` is not accepted for `smg {PRINT}`");
                    let flags =
                        flags.context("`flags` is required for `smg --print-policy-spec`")?;
                    ensure!(!flags.is_empty(), "`flags` needs one or more arguments");
                    RefusalTarget::GatewayPrint { flags }
                }
                _ => bail!("unknown command `{command}`"),
            };
            Ok(Case::Refused {
                target,
                exit: exit.get(),
                contains,
            })
        }
        CaseFile::Printed {
            flags,
            expected,
            decisions,
        } => {
            let expected = serde_yaml::from_slice(&read(&expected)?)
                .with_context(|| format!("reading {}", expected.display()))?;
            let decisions = decisions.map(Decisions::validate).transpose()?;
            Ok(Case::Printed {
                flags,
                expected,
                decisions,
            })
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

/// Runs the named cases, or all, in `out` or else a new private folder, whose handle
/// it returns. Each case creates its files anew, so `out` must be new or empty.
pub async fn run(
    gateway: &Path,
    names: &[String],
    out: Option<&Path>,
    jobs: Option<usize>,
) -> Result<(PathBuf, Option<RunFolder>, Vec<Outcome>)> {
    let programs = Programs {
        gateway: gateway.to_path_buf(),
        controller: None,
        mock_worker: None,
    };
    run_with(&programs, names, out, jobs).await
}

/// Like [`run`], with explicit paths for the controller and mock worker binaries.
pub async fn run_with(
    programs: &Programs,
    names: &[String],
    out: Option<&Path>,
    jobs: Option<usize>,
) -> Result<(PathBuf, Option<RunFolder>, Vec<Outcome>)> {
    let cases = load(names)?;
    let resolved = resolve_programs(programs, &cases)?;
    let jobs = jobs.unwrap_or_else(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        (cores / 2).clamp(1, 8)
    });
    let (out, made) = match out {
        Some(out) => {
            new_or_empty(out)?;
            (out.to_path_buf(), None)
        }
        None => {
            let (out, folder) = suite::new_run_folder()?;
            (out, Some(folder))
        }
    };
    let outcomes = run_cases(cases, &resolved, &out, jobs).await?;
    Ok((out, made, outcomes))
}

fn resolve_programs(programs: &Programs, cases: &BTreeMap<String, Case>) -> Result<Programs> {
    // Each check starts in its case's folder, where a relative path leads elsewhere.
    let gateway = bed::program(&programs.gateway)?;
    let resolve =
        |needed: bool, explicit: Option<&Path>, fallback: &str| -> Result<Option<PathBuf>> {
            needed
                .then(|| {
                    let path = explicit
                        .map_or_else(|| gateway.with_file_name(fallback), Path::to_path_buf);
                    bed::program(&path)
                })
                .transpose()
        };
    Ok(Programs {
        controller: resolve(
            cases.values().any(Case::needs_controller),
            programs.controller.as_deref(),
            "smg-grand-central",
        )?,
        mock_worker: resolve(
            cases.values().any(Case::needs_mock_worker),
            programs.mock_worker.as_deref(),
            "mock-worker",
        )?,
        gateway,
    })
}

fn new_or_empty(out: &Path) -> Result<()> {
    files::own_folders()
        .recursive(true)
        .create(out)
        .with_context(|| format!("creating {}", out.display()))?;
    let mut entries = fs::read_dir(out).with_context(|| format!("reading {}", out.display()))?;
    ensure!(
        entries.next().is_none(),
        "the run folder {} is not empty: name a new or empty folder",
        out.display()
    );
    Ok(())
}

async fn run_cases(
    cases: BTreeMap<String, Case>,
    programs: &Programs,
    out: &Path,
    jobs: usize,
) -> Result<Vec<Outcome>> {
    let mut outcomes = Vec::with_capacity(cases.len());
    let mut running = JoinSet::new();
    let mut pending = cases.into_iter();
    loop {
        while running.len() < jobs.max(1) {
            let Some((name, case)) = pending.next() else {
                break;
            };
            let dir = out.join(&name);
            running.spawn(case.run(name, programs.clone(), dir));
        }
        let Some(joined) = running.join_next().await else {
            break;
        };
        outcomes.push(joined.context("a document case ended unexpectedly")?);
    }
    outcomes.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Ok(outcomes)
}

impl Case {
    async fn run(self, name: String, programs: Programs, dir: PathBuf) -> Outcome {
        let start = Instant::now();
        let findings = match self.check(&programs, &dir).await {
            Ok(()) => Vec::new(),
            Err(error) => vec![format!("{error:#}")],
        };
        Outcome {
            name,
            findings,
            took: start.elapsed(),
            dir,
        }
    }

    async fn check(&self, programs: &Programs, dir: &Path) -> Result<()> {
        files::own_folders().recursive(true).create(dir)?;
        match self {
            Self::Refused {
                target: RefusalTarget::GatewayCheck { input, bytes },
                exit,
                contains,
            } => {
                files::publish(&dir.join(input), bytes)?;
                check_gateway_spec(&programs.gateway, dir, input, *exit, contains).await
            }
            Self::Refused {
                target: RefusalTarget::ControllerStart { input, bytes },
                exit,
                contains,
            } => {
                let controller = programs
                    .controller
                    .as_deref()
                    .context("no controller binary is configured")?;
                files::publish(&dir.join(input), bytes)?;
                // A controller-only refusal is one the gateway accepts.
                check_gateway_spec(&programs.gateway, dir, input, 0, &[]).await?;
                check_controller_spec(controller, dir, input, *exit, contains).await
            }
            Self::Refused {
                target: RefusalTarget::GatewayPrint { flags },
                exit,
                contains,
            } => check_refused_print(&programs.gateway, dir, flags, *exit, contains).await,
            Self::Printed {
                flags,
                expected,
                decisions,
            } => {
                print_spec(&programs.gateway, dir, flags, expected).await?;
                check_gateway_spec(&programs.gateway, dir, PRINTED, 0, &[]).await?;
                if let Some(decisions) = decisions {
                    let mock_worker = programs
                        .mock_worker
                        .as_deref()
                        .context("no mock-worker binary is configured")?;
                    parity::check(
                        &programs.gateway,
                        mock_worker,
                        dir,
                        flags,
                        &dir.join(PRINTED),
                        decisions,
                    )
                    .await?;
                }
                Ok(())
            }
        }
    }
}

async fn check_gateway_spec(
    gateway: &Path,
    dir: &Path,
    spec: &str,
    exit: u8,
    contains: &[String],
) -> Result<()> {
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
    require_phrases(&stderr, "stderr", CHECK, contains)
}

async fn check_refused_print(
    gateway: &Path,
    dir: &Path,
    flags: &[String],
    exit: u8,
    contains: &[String],
) -> Result<()> {
    let stderr = dir.join("print.stderr");
    let mut print = Command::new(gateway);
    print.arg(PRINT).args(flags);
    invoke(&mut print, &dir.join("print.stdout"), &stderr, exit)
        .await
        .context(PRINT)?;
    require_phrases(&stderr, "stderr", PRINT, contains)
}

async fn check_controller_spec(
    controller: &Path,
    dir: &Path,
    spec: &str,
    exit: u8,
    contains: &[String],
) -> Result<()> {
    let stdout = dir.join("controller.stdout");
    let stderr = dir.join("controller.stderr");
    let mut command = Command::new(controller);
    command
        .current_dir(dir)
        .args([
            "--controller-id",
            "check",
            "--gateway-listen",
            "127.0.0.1:0",
            "--control-listen",
            "127.0.0.1:0",
            "--replication-listen",
            "127.0.0.1:0",
            "--admin-listen",
            "127.0.0.1:0",
            CONTROLLER_SPEC,
        ])
        .arg(spec)
        .env_clear()
        .env("TOKIO_WORKER_THREADS", bed::RUNTIME_THREADS)
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .stdout(files::create_own_file(&stdout)?)
        .stderr(files::create_own_file(&stderr)?);
    let mut child = bed::spawn_past_busy_file(&mut command)
        .await
        .context("starting smg-grand-central")?;
    let status = timeout(Duration::from_secs(30), async {
        let accepted = async {
            loop {
                if files::log_holds(&stdout, APPLIED_LOG) {
                    return;
                }
                sleep(CONTROLLER_POLL).await;
            }
        };
        tokio::select! {
            status = child.wait() => Ok(Some(status?)),
            () = accepted => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                Ok::<_, anyhow::Error>(None)
            }
        }
    })
    .await
    .context("smg-grand-central did not exit within 30 s")??;
    let Some(status) = status else {
        bail!("smg-grand-central accepted the spec, expected exit {exit}");
    };
    ensure!(
        !files::log_holds(&stdout, APPLIED_LOG),
        "smg-grand-central applied the spec before it exited with {status}"
    );
    ensure!(
        status.code() == Some(i32::from(exit)),
        "expected exit {exit}, got {status}: stdout={} stderr={}",
        files::log_end(&stdout).trim(),
        files::log_end(&stderr).trim()
    );
    require_phrases(&stdout, "stdout", "smg-grand-central", contains)
}

fn require_phrases(log: &Path, stream: &str, command: &str, contains: &[String]) -> Result<()> {
    for text in contains {
        ensure!(
            files::log_holds(log, text),
            "{command} {stream} did not contain {text:?}: {}",
            files::log_end(log).trim()
        );
    }
    Ok(())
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
    // The startup check would otherwise read the caller's configured secret files.
    command
        .env_clear()
        .stdin(Stdio::null())
        .kill_on_drop(true)
        .stdout(files::create_own_file(stdout)?)
        .stderr(files::create_own_file(stderr)?);
    let mut child = bed::spawn_past_busy_file(command).await?;
    let status = timeout(Duration::from_secs(30), child.wait())
        .await
        .context("smg did not exit within 30 s")??;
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
