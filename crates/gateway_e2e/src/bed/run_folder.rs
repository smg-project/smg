//! The run folder of a cell: where its programs' logs and its spec's copy
//! are written, and only once the harness owns it.

use std::{
    fs,
    io::{self, ErrorKind},
    path::Path,
};

use anyhow::{anyhow, bail, Context, Result};

use crate::files;

/// The file that marks a run folder as one the harness made.
pub(crate) const RUN_MARKER: &str = ".gateway-e2e-run";
/// The one line the marker file holds.
const RUN_MARKER_TEXT: &str =
    "a run folder of gateway-e2e: each run removes and writes its files\n";
/// Maximum size of a `<name>.pid` file read when checking for live survivors.
const PID_FILE_BYTES: u64 = 64;

/// Makes sure the harness owns the run folder `dir` before it removes or
/// writes any file there. The harness owns a folder it makes here, an
/// empty folder, and a folder that holds the marker file `RUN_MARKER` as a
/// plain file, which an earlier run wrote. It writes the marker into a
/// folder it made or found empty. Any other folder is refused, whatever
/// path leads to it: a cell's folder, a folder a link leads to, or a mount
/// of either holds files and no marker. A reused folder is also refused
/// while any `.pid` file there names a live process.
pub(crate) fn own_run_folder(dir: &Path) -> Result<()> {
    let marker = dir.join(RUN_MARKER);
    let refused = || {
        anyhow!(
            "the run folder {} holds files that no run of the harness made: name an empty \
             folder, or one that an earlier run made",
            dir.display()
        )
    };
    match fs::symlink_metadata(&marker) {
        Ok(is) if is.is_file() && files::read_document(&marker)? == RUN_MARKER_TEXT.as_bytes() => {
            ensure_no_live_pids(dir)?;
            return Ok(());
        }
        Ok(_) => return Err(refused()),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("reading {}", marker.display())),
    }
    files::own_folders()
        .recursive(true)
        .create(dir)
        .with_context(|| format!("creating {}", dir.display()))?;
    let mut entries = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?;
    if entries
        .next()
        .transpose()
        .with_context(|| format!("reading {}", dir.display()))?
        .is_some()
    {
        return Err(refused());
    }
    files::publish(&marker, RUN_MARKER_TEXT.as_bytes())
}

/// Removes `path` only after verifying that any regular `.pid` file standing
/// there names no live process. Symlinks are unlinked without following them.
pub(crate) fn clear_stale_pid(path: &Path) -> Result<()> {
    ensure_pid_not_live(path)?;
    files::make_way(path)
}

fn ensure_no_live_pids(dir: &Path) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry.with_context(|| format!("reading {}", dir.display()))?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("pid") {
            ensure_pid_not_live(&path)?;
        }
    }
    Ok(())
}

fn ensure_pid_not_live(path: &Path) -> Result<()> {
    let Some(bytes) = files::read_regular_nofollow(path, PID_FILE_BYTES)? else {
        return Ok(());
    };
    let text = std::str::from_utf8(&bytes)
        .with_context(|| format!("{} does not hold a valid process id", path.display()))?;
    let pid: libc::pid_t = text
        .trim()
        .parse()
        .ok()
        .filter(|&pid: &libc::pid_t| pid > 0)
        .with_context(|| {
            format!(
                "{} does not hold a valid process id; inspect and remove it before reusing the run folder",
                path.display()
            )
        })?;
    if process_exists(pid)
        .with_context(|| format!("checking process {pid} recorded in {}", path.display()))?
    {
        bail!(
            "{} records live process {pid}: check its command line (ps -o args= -p {pid}) and stop it before reusing the run folder",
            path.display()
        );
    }
    Ok(())
}

#[expect(
    unsafe_code,
    reason = "Unix checks whether a recorded process id is still live with kill(pid, 0)"
)]
fn process_exists(pid: libc::pid_t) -> io::Result<bool> {
    debug_assert!(pid > 0);
    // SAFETY: kill(pid, 0) sends no signal and checks existence of the single process `pid > 0`.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::ESRCH) => Ok(false),
        Some(libc::EPERM) => Ok(true),
        _ => Err(error),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/bed/run_folder/tests.rs"]
mod tests;
