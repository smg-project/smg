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
    /// A plain file name in the cell's folder, other than `cell.yaml`, read at load.
    pub file: String,
    /// Whether the new spec is to be refused, and the old one kept.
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

/// Reads every file named by a `spec` step of `cell` from `dir`, refusing any
/// step whose bytes already match the spec in force.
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
    check_loaded(cell, spec_text, &specs)?;
    Ok(specs)
}

/// Checks that every `spec` step's file is in `specs` and differs from the spec
/// in force at that point in the script.
pub(super) fn check_loaded(
    cell: &Cell,
    spec_text: &[u8],
    specs: &BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let mut in_force = spec_text;
    for (index, step) in cell.script.iter().enumerate() {
        let Step::Spec(change) = step else {
            continue;
        };
        let bytes = specs.get(&change.file).with_context(|| {
            format!(
                "step {} of the script: the cell loaded no spec file `{}`",
                index + 1,
                change.file
            )
        })?;
        ensure!(
            bytes.as_slice() != in_force,
            "step {} of the script: `{}` is the spec in force: the gateway neither applies nor \
             refuses it",
            index + 1,
            change.file
        );
        if !change.refused {
            in_force = bytes.as_slice();
        }
    }
    Ok(())
}
