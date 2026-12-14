//! The run folder of a cell: where its programs' logs and its spec's copy
//! are written, and only once the harness owns it.

use std::{fs, io::ErrorKind, path::Path};

use anyhow::{anyhow, Context, Result};

use crate::files;

/// The file that marks a run folder as one the harness made.
pub(crate) const RUN_MARKER: &str = ".gateway-e2e-run";
/// The one line the marker file holds.
const RUN_MARKER_TEXT: &str =
    "a run folder of gateway-e2e: each run removes and writes its files\n";

/// Makes sure the harness owns the run folder `dir` before it removes or
/// writes any file there. The harness owns a folder it makes here, an
/// empty folder, and a folder that holds the marker file `RUN_MARKER` as a
/// plain file, which an earlier run wrote. It writes the marker into a
/// folder it made or found empty. Any other folder is refused, whatever
/// path leads to it: a cell's folder, a folder a link leads to, or a mount
/// of either holds files and no marker.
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
            return Ok(())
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

#[cfg(test)]
#[path = "../../tests/unit/bed/run_folder/tests.rs"]
mod tests;
