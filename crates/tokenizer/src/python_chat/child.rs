//! The renderer process: python3 with the environment [`child_env`] builds, the error stream of the
//! caller and a working directory of its own; on unix it leads a process group of its own, which
//! ends with it.

#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::{
    env,
    ffi::{OsStr, OsString},
    io,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

#[cfg(unix)]
use rustix::process::{kill_process_group, Pid, Signal};
use tempfile::TempDir;

use super::{Channel, Launch};

const SCRIPT: &str = include_str!("../python_chat_worker.py");

/// The variables of the caller a child keeps beside the locale ones (`LANG`, `LANGUAGE`, `LC_*`):
/// those Python and its libraries start by. Every other one is cleared.
const KEPT_VARIABLES: [&str; 7] = [
    "PATH",
    "HOME",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "TMPDIR",
];

/// Starts renderer processes for one checkpoint directory.
pub(super) struct PythonLaunch {
    checkpoint: PathBuf,
}

impl PythonLaunch {
    pub(super) fn new(checkpoint: &Path) -> Self {
        Self {
            checkpoint: checkpoint.to_path_buf(),
        }
    }
}

/// The first `python3` file of a `PATH` value that may run (on unix, one with an execute bit, as
/// the system's own search skips the others), made absolute against the caller's directory: the
/// child starts in a work directory of its own, where a relative entry names another file.
pub(super) fn interpreter_on(path: Option<&OsStr>) -> io::Result<PathBuf> {
    let found = path
        .into_iter()
        .flat_map(env::split_paths)
        .map(|dir| dir.join("python3"))
        .find(|path| may_run(path))
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "python3 is not on PATH"))?;
    std::path::absolute(found)
}

#[cfg(unix)]
fn may_run(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn may_run(path: &Path) -> bool {
    path.is_file()
}

impl Launch for PythonLaunch {
    /// Resolves `python3` on the caller's `PATH` at each start, so a start that found none is
    /// tried again as any other failed start is.
    fn launch(&self) -> io::Result<Channel> {
        let interpreter = interpreter_on(env::var_os("PATH").as_deref())?;
        tracing::info!(interpreter = %interpreter.display(), checkpoint = %self.checkpoint.display(), "starting a Python chat renderer");
        let workdir = tempfile::tempdir()?;
        let child = command(&interpreter, &self.checkpoint, workdir.path()).spawn()?;
        let mut guard = ProcessGuard {
            child,
            _workdir: workdir,
        };
        let missing = || io::Error::other("renderer pipe missing");
        let writer = guard.child.stdin.take().ok_or_else(missing)?;
        let reader = guard.child.stdout.take().ok_or_else(missing)?;
        Ok(Channel {
            writer: Box::new(writer),
            reader: Box::new(reader),
            guard: Box::new(guard),
        })
    }
}

fn command(interpreter: &Path, checkpoint: &Path, workdir: &Path) -> Command {
    let mut command = Command::new(interpreter);
    command
        .args(["-c", SCRIPT])
        .arg(checkpoint)
        .arg(workdir)
        .env_clear()
        .envs(child_env(env::vars_os(), workdir))
        .current_dir(workdir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    #[cfg(unix)]
    command.process_group(0);
    command
}

/// The environment of a child from that of the caller: the variables Python starts by
/// ([`KEPT_VARIABLES`] and the locale ones) and no other, so no token of the caller reaches the
/// code of a checkpoint. The hub and Transformers are read offline, and the module cache sits in
/// the working directory.
pub(super) fn child_env(
    caller: impl IntoIterator<Item = (OsString, OsString)>,
    workdir: &Path,
) -> Vec<(OsString, OsString)> {
    let kept = |name: &OsString| {
        name.to_str().is_some_and(|name| {
            KEPT_VARIABLES.contains(&name)
                || name == "LANG"
                || name == "LANGUAGE"
                || name.starts_with("LC_")
        })
    };
    let mut vars: Vec<_> = caller.into_iter().filter(|(name, _)| kept(name)).collect();
    vars.extend([
        ("HF_HUB_OFFLINE".into(), "1".into()),
        ("TRANSFORMERS_OFFLINE".into(), "1".into()),
        ("HF_MODULES_CACHE".into(), workdir.join("modules").into()),
    ]);
    vars
}

/// Ends the process when the renderer lets it go, and on unix every process it started.
pub(super) struct ProcessGuard {
    pub(super) child: Child,
    pub(super) _workdir: TempDir,
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        // The child leads its own group (`process_group(0)`), so its id names the group.
        #[cfg(unix)]
        if let Some(group) = i32::try_from(self.child.id()).ok().and_then(Pid::from_raw) {
            let _ = kill_process_group(group, Signal::KILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
