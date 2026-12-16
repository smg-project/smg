//! Deliberate breaks of a cell: the `mutants` key of `cell.yaml` and its
//! patch to `spec.yaml`.

use std::{collections::BTreeSet, fmt};

use anyhow::{bail, ensure, Context, Result};
use serde::{
    de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor},
    Deserialize,
};
use serde_json::{Map, Number, Value};

use super::{is_plain_name, SPEC_FILE};

const SPEC_BYTES: usize = 128 * 1024;
const SPEC_BUILT_BYTES: usize = 80 * SPEC_BYTES;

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
            bytes.len() <= SPEC_BYTES,
            "the mutant `{}` writes a `{SPEC_FILE}` over {SPEC_BYTES} bytes",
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
    let yaml = serde_yaml::Deserializer::from_slice(spec_text);
    let mut left = SPEC_BUILT_BYTES;
    match StrictValue(&mut left).deserialize(yaml)? {
        Value::Object(root) => Ok(root),
        _ => bail!("`{SPEC_FILE}` is no mapping"),
    }
}

fn patch_map<'de, D: Deserializer<'de>>(from: D) -> Result<Map<String, Value>, D::Error> {
    let mut left = SPEC_BUILT_BYTES;
    match StrictValue(&mut left).deserialize(from)? {
        Value::Object(map) => Ok(map),
        _ => Err(de::Error::custom("expected a map")),
    }
}

struct StrictValue<'a>(&'a mut usize);

impl StrictValue<'_> {
    fn hold<E: de::Error>(&mut self, bytes: usize) -> Result<(), E> {
        *self.0 = self.0.checked_sub(bytes).ok_or_else(|| {
            E::custom(format_args!(
                "the YAML builds more than {SPEC_BUILT_BYTES} bytes"
            ))
        })?;
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for StrictValue<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(mut self, deserializer: D) -> Result<Value, D::Error> {
        self.hold(size_of::<Value>())?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StrictValue<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a value JSON writes")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_i128<E: de::Error>(self, value: i128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_u128<E: de::Error>(self, value: u128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom(format_args!("the number {value} is none JSON writes")))
    }

    fn visit_str<E: de::Error>(mut self, text: &str) -> Result<Value, E> {
        self.hold(text.len())?;
        Ok(Value::from(text))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(StrictValue(&mut *self.0))? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.hold(size_of::<String>() + key.len())?;
            if fields.contains_key(&key) {
                let refusal = format_args!("the key `{key}` is written twice");
                return Err(de::Error::custom(refusal));
            }
            fields.insert(key, map.next_value_seed(StrictValue(&mut *self.0))?);
        }
        Ok(Value::Object(fields))
    }
}
