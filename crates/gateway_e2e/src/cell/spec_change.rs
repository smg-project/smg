//! The `spec` step's words in `cell.yaml`, their check, and loading its files.

use std::{collections::BTreeMap, ffi::OsStr, path::Path};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use super::{Cell, Step, CELL_FILE, SPEC_FILE};
use crate::files;

/// The policy spec replaced by another file of the cell's folder.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecChange {
    pub file: String,
    #[serde(default)]
    pub refused: bool,
}

impl SpecChange {
    pub(super) fn check(&self) -> Result<()> {
        let path = Path::new(&self.file);
        ensure!(
            path.file_name() == Some(OsStr::new(&self.file)) && !self.file.contains('\0'),
            "`spec.file` must be a plain file name, got `{}`",
            self.file
        );
        ensure!(
            self.file != CELL_FILE,
            "`spec.file` cannot name `{CELL_FILE}`"
        );
        Ok(())
    }
}

pub(super) fn read_specs(
    dir: &Path,
    cell: &Cell,
    name: &str,
    spec_text: &[u8],
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut specs = BTreeMap::new();
    for step in &cell.script {
        let Step::Spec(change) = step else {
            continue;
        };
        if specs.contains_key(&change.file) {
            continue;
        }
        let bytes = if change.file == SPEC_FILE {
            spec_text.to_vec()
        } else {
            files::read_document(&dir.join(&change.file))
                .with_context(|| format!("the `{}` of the cell {name}", change.file))?
        };
        specs.insert(change.file.clone(), bytes);
    }
    Ok(specs)
}
