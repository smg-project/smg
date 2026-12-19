//! The `spec` step's words in `cell.yaml`, their check, and loading its files.

use std::{collections::BTreeMap, ffi::OsStr, path::Path};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{read_spec, Cell, Step, CELL_FILE, SPEC_FILE};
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
        check_plain_file(&self.file, "`spec.file`")
    }
}

fn check_plain_file(file: &str, field: &str) -> Result<()> {
    let path = Path::new(file);
    ensure!(
        path.file_name() == Some(OsStr::new(file)) && !file.contains('\0'),
        "{field} must be a plain file name, got `{file}`"
    );
    ensure!(file != CELL_FILE, "{field} cannot name `{CELL_FILE}`");
    Ok(())
}

pub(super) fn check_not_under_file(file: &str) -> Result<()> {
    check_plain_file(file, "`not_under.file`")?;
    ensure!(
        file != SPEC_FILE,
        "`not_under.file` cannot name `{SPEC_FILE}`"
    );
    Ok(())
}

/// Reads every file named by a `spec` step or `not_under` entry of `cell` from
/// `dir`, refusing any entry that repeats the spec in force.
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
    for file in cell.not_under_files() {
        let bytes = files::read_document(&dir.join(file))
            .with_context(|| format!("the `{file}` of the cell {name}"))?;
        specs.insert(file.to_owned(), bytes);
    }
    check_loaded(cell, spec_text, &specs).with_context(|| format!("the cell {name}"))?;
    Ok(specs)
}

/// Checks that every `spec` step and `not_under` file is in `specs` and
/// differs from the spec in force.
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
            !same_spec(bytes, in_force),
            "step {} of the script: `{}` is the spec in force: the gateway neither applies nor \
             refuses it",
            index + 1,
            change.file
        );
        if !change.refused {
            in_force = bytes.as_slice();
        }
    }
    for (index, file) in cell.not_under_files().enumerate() {
        let at = || format!("entry {} of `not_under`", index + 1);
        let bytes = specs
            .get(file)
            .with_context(|| format!("{}: the cell loaded no spec file `{file}`", at()))?;
        read_spec(bytes).with_context(|| format!("{}: `{file}` is not a valid YAML spec", at()))?;
        ensure!(
            !same_spec(bytes, spec_text),
            "{}: `{file}` matches `{SPEC_FILE}`: a neighbouring spec must differ from the \
             cell's own spec",
            at()
        );
    }
    Ok(())
}

/// Optional top-level spec sections whose empty map `{}` serializes identically
/// to omitting the section in Grand Central's canonical digest.
const EMPTY_DEFAULT_SECTIONS: &[&str] = &[
    "view",
    "index",
    "signals",
    "plugins",
    "sessions",
    "admissions",
    "tenants",
    "plans",
    "explain",
];

/// Whether `candidate` matches `standing` closely enough that the gateway treats
/// it as unchanged: identical bytes, or valid YAML values equal once comments,
/// key order, valid `generation` integers, empty optional top-level sections,
/// and the `view.engines` alias for `view.runtimes` are normalized. Malformed
/// fixtures (including locally tagged keys or values and invalid `generation`
/// types) fall back to byte equality so `refused: true` tests stay allowed.
fn same_spec(candidate: &[u8], standing: &[u8]) -> bool {
    if candidate == standing {
        return true;
    }
    let (Ok(mut left), Ok(mut right)) = (read_spec(candidate), read_spec(standing)) else {
        return false;
    };
    if !normalize_for_compare(&mut left) || !normalize_for_compare(&mut right) {
        return false;
    }
    left == right
}

fn normalize_for_compare(value: &mut Value) -> bool {
    let Some(map) = value.as_object_mut() else {
        return true;
    };
    match map.get("generation") {
        None => {}
        Some(v) if v.as_u64().is_some() => {
            map.remove("generation");
        }
        Some(_) => return false,
    }
    if let Some(view) = map.get_mut("view").and_then(Value::as_object_mut) {
        if !view.contains_key("runtimes") {
            if let Some(engines) = view.remove("engines") {
                view.insert("runtimes".to_owned(), engines);
            }
        }
    }
    for key in EMPTY_DEFAULT_SECTIONS {
        if map
            .get(*key)
            .and_then(Value::as_object)
            .is_some_and(Map::is_empty)
        {
            map.remove(*key);
        }
    }
    if map
        .get("bindings")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        map.remove("bindings");
    }
    true
}
