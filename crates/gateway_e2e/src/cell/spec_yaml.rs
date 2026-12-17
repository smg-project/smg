//! Policy spec YAML read into JSON values under the gateway's structural rules.

use std::fmt;

use anyhow::Result;
use serde::de::{self, DeserializeSeed, Deserializer, EnumAccess, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::files::DOCUMENT_BYTES;

/// What reading a spec may build, at the gateway's figure: 80 bytes a byte of 128 KiB.
const SPEC_BUILT_BYTES: usize = 80 * DOCUMENT_BYTES;

/// Reads a policy spec's YAML bytes into JSON values for `cell::spec_change::same_spec`,
/// `cell::mutants`, `invariants`, and `coverage`.
///
/// Soundness rule for `same_spec`: this reader must never accept a file that
/// the gateway's YAML reader (`crates/grand_central/src/document/operator/reader.rs`,
/// `read_yaml`) refuses and produce a value equal to a valid spec; otherwise
/// load-time no-op checks would reject a legitimate `refused: true` fixture.
/// Keys keep their written text (so `1` and `0x10` stay distinct), and duplicate
/// keys, non-JSON numbers, local YAML tags (on keys or values) and alias
/// expansion past [`SPEC_BUILT_BYTES`] are all refused.
pub(crate) fn read_spec(bytes: &[u8]) -> Result<Value> {
    let yaml = serde_yaml::Deserializer::from_slice(bytes);
    Ok(deserialize_value(yaml)?)
}

/// Deserializes a strict JSON-compatible YAML value within [`SPEC_BUILT_BYTES`].
pub(crate) fn deserialize_value<'de, D: Deserializer<'de>>(from: D) -> Result<Value, D::Error> {
    let mut left = SPEC_BUILT_BYTES;
    SpecValue(&mut left).deserialize(from)
}

fn hold<E: de::Error>(left: &mut usize, bytes: usize) -> Result<(), E> {
    *left = left.checked_sub(bytes).ok_or_else(|| {
        E::custom(format_args!(
            "the spec builds more than {SPEC_BUILT_BYTES} bytes: an alias reads as its anchor's value at each use"
        ))
    })?;
    Ok(())
}

fn local_tag<E: de::Error>(tag: &str) -> E {
    E::custom(format_args!(
        "the tag `!{}` is none JSON writes: take the tag out",
        tag.trim_start_matches('!')
    ))
}

struct SpecValue<'a>(&'a mut usize);

impl<'de> DeserializeSeed<'de> for SpecValue<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        hold(self.0, size_of::<Value>())?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for SpecValue<'_> {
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

    /// A whole number past 64 bits reads as a fraction, as the gateway reads it.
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

    fn visit_str<E: de::Error>(self, text: &str) -> Result<Value, E> {
        hold(self.0, text.len())?;
        Ok(Value::from(text))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, tagged: A) -> Result<Value, A::Error> {
        let (tag, _) = tagged.variant::<String>()?;
        Err(local_tag(&tag))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(SpecValue(&mut *self.0))? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key_seed(SpecKey(&mut *self.0))? {
            if fields.contains_key(&key) {
                let refusal = format_args!("the key `{key}` is written twice");
                return Err(de::Error::custom(refusal));
            }
            fields.insert(key, map.next_value_seed(SpecValue(&mut *self.0))?);
        }
        Ok(Value::Object(fields))
    }
}

/// Reads a map key as text while refusing local YAML tags (`deserialize_str`
/// alone would silently discard a tag).
struct SpecKey<'a>(&'a mut usize);

impl<'de> DeserializeSeed<'de> for SpecKey<'_> {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_enum("", &[], self)
    }
}

impl<'de> Visitor<'de> for SpecKey<'_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a key of text")
    }

    fn visit_enum<A: EnumAccess<'de>>(self, key: A) -> Result<String, A::Error> {
        key.variant_seed(SpecKeyVariant(self.0))
            .map(|(text, _)| text)
    }

    fn visit_str<E: de::Error>(self, text: &str) -> Result<String, E> {
        hold(self.0, size_of::<String>() + text.len())?;
        Ok(text.to_owned())
    }
}

struct SpecKeyVariant<'a>(&'a mut usize);

impl<'de> DeserializeSeed<'de> for SpecKeyVariant<'_> {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_newtype_struct("", self)
    }
}

impl<'de> Visitor<'de> for SpecKeyVariant<'_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a key of text")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<String, D::Error> {
        deserializer.deserialize_str(SpecKey(self.0))
    }

    fn visit_str<E: de::Error>(self, tag: &str) -> Result<String, E> {
        Err(local_tag(tag))
    }
}
