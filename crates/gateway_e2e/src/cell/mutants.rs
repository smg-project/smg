//! Deliberate breaks of a cell: the `mutants` key of `cell.yaml` and its
//! patch to `spec.yaml`.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Context, Result};
use serde::{
    de::{self, Deserializer},
    Deserialize,
};
use serde_json::{Map, Value};

use super::{is_plain_name, spec_yaml, SPEC_FILE};
use crate::files::DOCUMENT_BYTES;

/// One deliberate break of a cell, under which the cell must fail.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mutant {
    /// The mutant's own name: small letters, digits and dashes.
    pub name: String,
    /// A merge patch applied to the cell's `spec.yaml`.
    #[serde(deserialize_with = "patch_map")]
    pub spec: Map<String, Value>,
}

pub(super) fn check(mutants: Option<Option<&[Mutant]>>) -> Result<()> {
    let Some(mutants) = mutants else {
        return Ok(());
    };
    let Some(mutants) = mutants else {
        bail!("`mutants` is null: list its mutants, or leave the key out");
    };
    ensure!(
        !mutants.is_empty(),
        "`mutants` names no mutant: list at least one, or leave the key out"
    );
    let mut names = BTreeSet::new();
    for mutant in mutants {
        let name = mutant.name.as_str();
        ensure!(
            is_plain_name(name),
            "the mutant name `{name}` is not small letters, digits and dashes"
        );
        ensure!(names.insert(name), "two mutants are named `{name}`");
        ensure!(
            !mutant.spec.is_empty(),
            "the mutant `{name}`: `spec` changes nothing"
        );
    }
    Ok(())
}

impl Mutant {
    /// Applies this mutant's merge patch to `spec_text` and returns the
    /// patched YAML bytes.
    pub fn patch_spec(&self, spec_text: &[u8]) -> Result<Vec<u8>> {
        let mut root = parse_spec(spec_text)?;
        let original = root.clone();
        apply_patch(&mut root, &self.spec, "")
            .with_context(|| format!("the mutant `{}`", self.name))?;
        ensure!(
            root != original,
            "the mutant `{}` leaves `{SPEC_FILE}` unchanged",
            self.name
        );
        let text = serde_yaml::to_string(&Value::Object(root))
            .with_context(|| format!("writing patched `{SPEC_FILE}` for mutant `{}`", self.name))?;
        let bytes = text.into_bytes();
        ensure!(
            bytes.len() <= DOCUMENT_BYTES,
            "the mutant `{}` writes a `{SPEC_FILE}` over {DOCUMENT_BYTES} bytes",
            self.name
        );
        Ok(bytes)
    }
}

fn apply_patch(
    target: &mut Map<String, Value>,
    patch: &Map<String, Value>,
    path: &str,
) -> Result<()> {
    for (key, value) in patch {
        let here = if path.is_empty() {
            key.clone()
        } else {
            format!("{path}.{key}")
        };
        match value {
            Value::Null => {
                ensure!(
                    target.remove(key).is_some(),
                    "`spec.{here}` is null, and `{SPEC_FILE}` has no such key"
                );
            }
            Value::Object(nested) => {
                if let Some(Value::Object(existing)) = target.get_mut(key) {
                    ensure!(
                        !nested.is_empty(),
                        "`spec.{here}` is an empty map and changes nothing"
                    );
                    apply_patch(existing, nested, &here)?;
                } else {
                    check_no_nulls(nested, &here)?;
                    target.insert(key.clone(), Value::Object(nested.clone()));
                }
            }
            other => {
                target.insert(key.clone(), other.clone());
            }
        }
    }
    Ok(())
}

fn check_no_nulls(map: &Map<String, Value>, path: &str) -> Result<()> {
    for (key, value) in map {
        let here = format!("{path}.{key}");
        match value {
            Value::Null => bail!("`spec.{here}` is null, and `{SPEC_FILE}` has no such key"),
            Value::Object(nested) => check_no_nulls(nested, &here)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_spec(spec_text: &[u8]) -> Result<Map<String, Value>> {
    match spec_yaml::read_spec(spec_text)? {
        Value::Object(root) => Ok(root),
        _ => bail!("`{SPEC_FILE}` is no mapping"),
    }
}

fn patch_map<'de, D: Deserializer<'de>>(from: D) -> Result<Map<String, Value>, D::Error> {
    match spec_yaml::deserialize_value(from)? {
        Value::Object(map) => Ok(map),
        _ => Err(de::Error::custom("expected a map")),
    }
}
