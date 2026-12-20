//! Read the source's bytes and name a refusal by the field it came from.

use std::{cell::Cell, fmt, path::Path};

use serde::de::{self, DeserializeSeed, Deserializer, EnumAccess, MapAccess, SeqAccess, Visitor};
use serde_json::{map::Entry, Map, Number, Value};
use serde_path_to_error::Segment;

use crate::document::{
    spec::{PolicySpec, DOCUMENT_BYTES},
    MapStructs,
};

/// 128 KiB per source document, sized for a controller's 64 MiB budget per apply beyond the input.
/// A host using separate turns allows one apply at a time alongside one dry run.
pub const MAX_DOCUMENT_BYTES: u64 = DOCUMENT_BYTES;

pub(crate) fn over_bound(document: &[u8]) -> Option<u64> {
    let len = u64::try_from(document.len()).unwrap_or(u64::MAX);
    (len > MAX_DOCUMENT_BYTES).then_some(len)
}

/// Bytes of value storage per byte of the input limit. Without aliases even the densest
/// YAML flow maps (one-letter keys with null values) need only 65 bytes per input byte.
const BUILT_A_BYTE: usize = 80;

/// Decoded text bytes, including keys, per byte of the input limit. Without aliases YAML
/// expands text at most 1.5 times because a two-byte escape can yield three bytes.
const TEXT_A_BYTE: usize = 2;

const MULTIPLIED: &str = "an alias reads as its anchor's value at each use";

const NODE: usize = size_of::<Value>();

/// Include the hash and map index slot. Key text counts separately.
const KEY: usize = size_of::<String>() + 4 * size_of::<usize>();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Format {
    Yaml,
    Json,
}

impl Format {
    /// Hosts starting from a file use JSON for a `json` extension (ignoring ASCII case), else YAML.
    /// A file named just `.json` has no extension.
    pub fn of(path: &Path) -> Self {
        let json = path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
        if json {
            Self::Json
        } else {
            Self::Yaml
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Json => "json",
        }
    }

    /// Only exact [`Format::as_str`] names count in the contract's `format` field.
    pub fn named(name: &str) -> Option<Self> {
        [Self::Yaml, Self::Json]
            .into_iter()
            .find(|format| format.as_str() == name)
    }

    /// Use [`Format::read`] for source bytes because `parse` skips the input size check.
    /// Both formats parse once into values for the same typed read. In YAML text fields,
    /// quote words that read as numbers or booleans. Typed field errors carry paths
    /// and YAML may add advice for plain words ([`cured`]).
    ///
    /// Integers fitting `i64` or `u64` stay exact. Other numbers, including larger integers,
    /// round to the nearest `f64` in every build. Casting to `f32` can yield infinity, which
    /// spec validation rejects at the field. Three numeric cases differ between formats.
    /// - YAML reads `-0` as integer zero. JSON reads a float, rejected by integer fields.
    /// - Beyond `f64` range, JSON reports overflow. YAML reads text, rejected by numeric fields.
    /// - Only YAML accepts hexadecimal, octal and binary integers.
    pub(super) fn parse(self, document: &[u8]) -> Result<PolicySpec, Refused> {
        match self {
            Self::Yaml => {
                placed(read_yaml(document).map_err(Refused::whole)?).map_err(|refused| Refused {
                    message: cured(refused.message, refused.item),
                    ..refused
                })
            }
            Self::Json => placed(read_json(document).map_err(Refused::whole)?),
        }
    }
}

const TWO_KEYS: &str =
    "the first name of `view.runtimes`, which the document writes too: take this key out";

/// Check for both runtime keys first so the error can name both. The typed read treats
/// them as one field and would name only one.
fn placed(values: Value) -> Result<PolicySpec, Refused> {
    let view = values.get("view").and_then(Value::as_object);
    if view.is_some_and(|view| view.contains_key("runtimes") && view.contains_key("engines")) {
        return Err(Refused {
            path: "view.engines".to_owned(),
            message: TWO_KEYS.to_owned(),
            item: false,
        });
    }
    serde_path_to_error::deserialize(MapStructs(values)).map_err(|refused| {
        let item = matches!(refused.path().iter().next_back(), Some(Segment::Seq { .. }));
        let renamed = renamed(refused.path());
        let path = refused.path().to_string();
        let message = refused.into_inner().to_string();
        let message = match renamed {
            Some((old, new)) if message.starts_with("unknown field") => {
                format!("the key `{old}` is written `{new}`")
            }
            _ => message,
        };
        let path = if path == "." { String::new() } else { path };
        Refused {
            path: wanted(path, &message),
            message,
            item,
        }
    })
}

/// For YAML type errors, distinguish an empty list item from an empty key value.
/// Both read as null but require different advice.
fn cured(message: String, item: bool) -> String {
    let cure = message
        .strip_prefix("invalid type: ")
        .and_then(|rest| rest.split_once(", expected "))
        .and_then(|(found, expected)| {
            let word = found.split([' ', '`']).next().unwrap_or(found);
            let text = expected == "a string";
            let holds =
                ["a sequence", "a map"].contains(&expected) || expected.starts_with("struct ");
            match word {
                "integer" | "floating" | "boolean" if text => {
                    Some("text that reads as a number, a boolean or a null is written in quotes")
                }
                "null" if text && item => Some(
                    "a list item with nothing in it is a null: take the item out, or write its text in quotes",
                ),
                "null" if text => Some(
                    "a key with nothing under it is a null: take the key out, or write its text in quotes",
                ),
                "null" if holds && item => Some(
                    "a list item with nothing in it is a null: take the item out, or write [] or {}",
                ),
                "null" if holds => Some(
                    "a key with nothing under it is a null: take the key out, or write [] or {}",
                ),
                _ => None,
            }
        });
    match cure {
        Some(cure) => format!("{message}: {cure}"),
        None => message,
    }
}

/// A missing field's path ends at its map (empty at the root). Only the message names
/// the field. An unknown field already has its own path.
fn wanted(mut path: String, message: &str) -> String {
    let missing = message
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split_once('`'));
    if let Some((key, _)) = missing {
        if !path.is_empty() {
            path.push('.');
        }
        path.push_str(key);
    }
    path
}

const RENAMED: [(&str, &str); 2] = [("lines", "load_limits"), ("limits", "rate_limits")];

/// Only suggest a renamed key for an unknown field directly under an admission.
fn renamed(path: &serde_path_to_error::Path) -> Option<(&'static str, &'static str)> {
    let mut keys = path.iter().map(|segment| match segment {
        Segment::Map { key } => Some(key.as_str()),
        _ => None,
    });
    let place = [keys.next(), keys.next(), keys.next(), keys.next()];
    let [Some(Some("admissions")), Some(Some(_)), Some(Some(key)), None] = place else {
        return None;
    };
    RENAMED.iter().copied().find(|(old, _)| *old == key)
}

/// An empty path denotes the whole document. A list item has no key for [`cured`] to name.
pub(super) struct Refused {
    pub(super) path: String,
    pub(super) message: String,
    item: bool,
}

impl Refused {
    fn whole(message: impl fmt::Display) -> Self {
        Self {
            path: String::new(),
            message: message.to_string(),
            item: false,
        }
    }
}

/// Aliases repeat anchor values, so [`Left`] limits expanded values and text.
/// The parser may reject nested aliases first. It follows at most 100 aliases per input node.
/// Lists nest 128 deep, maps with keys 127 because reading a key takes one level.
///
/// JSON has no local tags, so reject them by name on both keys and values. The parser
/// handles global tags first. Four (`!!int`, `!!float`, `!!bool`, `!!null`) type scalars
/// or reject invalid text. Others leave scalars as text. None change lists, maps or keys.
///
/// `Left` excludes the nodes buffered before this read and the larger typed bindings.
/// Measure peak memory beyond the file with `what_a_file_at_the_bound_holds`. Its search
/// found at most 283 bytes per byte of the size limit, below its ceiling of 448 (56 MiB).
/// On Linux a test also checks one of the heaviest files found against the apply budget.
pub(super) fn read_yaml(document: &[u8]) -> Result<Value, String> {
    let left = Left::whole();
    Weighed(&left)
        .deserialize(serde_yaml::Deserializer::from_slice(document))
        .map_err(|error| worded(error.to_string()))
}

/// The enum entry for [`Key`] asks for a tag on list and map keys, but a tag would
/// also fail. Replacement affects even quoted input containing the exact phrase.
fn worded(refusal: String) -> String {
    ["sequence", "map"].iter().fold(refusal, |refusal, kind| {
        refusal.replace(
            &format!("invalid type: {kind}, expected a YAML tag starting with '!'"),
            &format!("invalid type: {kind}, expected a key of text"),
        )
    })
}

/// Reads through `Value`, as YAML is read, not directly into `f32`: direct parsing rejects
/// single-precision overflow and rounds long numbers straight to `f32` only with
/// `float_roundtrip`. The manifest enables it so intermediate values round to the nearest
/// `f64`. The parser rejects nesting at depth 128.
/// JSON has no aliases and fits both budgets in [`Left`] within the input limit. Even a
/// dense array of single digits builds one value per two bytes.
fn read_json(document: &[u8]) -> Result<Value, serde_json::Error> {
    let left = Left::whole();
    let mut reader = serde_json::Deserializer::from_slice(document);
    let values = Weighed(&left).deserialize(&mut reader)?;
    reader.end()?;
    Ok(values)
}

/// Both budgets use [`MAX_DOCUMENT_BYTES`] even for small files, so they can share profiles
/// by alias. Charge values and keys for storage, and their text against both budgets.
/// Size maps and shrink lists to avoid retaining uncounted capacity.
struct Left {
    built: Cell<usize>,
    text: Cell<usize>,
}

impl Left {
    fn whole() -> Self {
        let bytes = usize::try_from(MAX_DOCUMENT_BYTES).unwrap_or(usize::MAX);
        Self {
            // The document itself is a value, an empty one too.
            built: Cell::new(bytes.saturating_mul(BUILT_A_BYTE).saturating_add(NODE)),
            text: Cell::new(bytes.saturating_mul(TEXT_A_BYTE)),
        }
    }

    fn hold<E: de::Error>(&self, bytes: usize) -> Result<(), E> {
        let Some(left) = self.built.get().checked_sub(bytes) else {
            return Err(E::custom(format_args!(
                "the document builds more than {BUILT_A_BYTE} bytes for each byte of the size bound ({MAX_DOCUMENT_BYTES}): {MULTIPLIED}"
            )));
        };
        self.built.set(left);
        Ok(())
    }

    fn read<E: de::Error>(&self, bytes: usize) -> Result<(), E> {
        let Some(left) = self.text.get().checked_sub(bytes) else {
            return Err(E::custom(format_args!(
                "the document reads as more than {TEXT_A_BYTE} bytes of text for each byte of the size bound ({MAX_DOCUMENT_BYTES}): {MULTIPLIED}"
            )));
        };
        self.text.set(left);
        self.hold(bytes)
    }
}

/// The shared visitor rejects nonfinite numbers by value and duplicate keys by name.
/// In JSON the duplicate's location is the end of its map.
struct Weighed<'a>(&'a Left);

impl Weighed<'_> {
    fn weigh<E: de::Error>(&self, text: usize) -> Result<(), E> {
        self.0.hold(NODE)?;
        self.0.read(text)
    }
}

impl<'de> DeserializeSeed<'de> for Weighed<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Weighed<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a value JSON writes")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        self.weigh(0)?;
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        self.weigh(0)?;
        Ok(Value::from(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        self.weigh(0)?;
        Ok(Value::from(value))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        self.weigh(0)?;
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom(format_args!("the number {value} is none JSON writes")))
    }

    fn visit_i128<E: de::Error>(self, value: i128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_u128<E: de::Error>(self, value: u128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_str<E: de::Error>(self, text: &str) -> Result<Value, E> {
        self.weigh(text.len())?;
        Ok(Value::String(text.to_owned()))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, tagged: A) -> Result<Value, A::Error> {
        let (tag, _) = tagged.variant::<String>()?;
        Err(local_tag(&tag))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        self.weigh(0)?;
        Ok(Value::Null)
    }

    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        self.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        self.weigh(0)?;
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(Weighed(self.0))? {
            items.push(item);
        }
        items.shrink_to_fit();
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        self.weigh(0)?;
        let mut read = Vec::new();
        while let Some(key) = map.next_key_seed(Key(self.0))? {
            read.push((key, map.next_value_seed(Weighed(self.0))?));
        }
        let mut fields = Map::with_capacity(read.len());
        for (key, value) in read {
            match fields.entry(key) {
                Entry::Vacant(place) => {
                    place.insert(value);
                }
                Entry::Occupied(first) => {
                    return Err(de::Error::custom(format_args!(
                        "the key `{}` is written twice",
                        first.key()
                    )));
                }
            }
        }
        Ok(Value::Object(fields))
    }
}

fn local_tag<E: de::Error>(tag: &str) -> E {
    E::custom(format_args!(
        "the tag `!{}` is none JSON writes: take the tag out",
        tag.trim_start_matches('!')
    ))
}

/// Keep keys as text, even numeric keys. Only the enum entry exposes local tags so
/// [`KeyVariant`] can reject them. The string entry would silently discard the tag.
struct Key<'a>(&'a Left);

impl<'de> DeserializeSeed<'de> for Key<'_> {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_enum("", &[], self)
    }
}

impl<'de> Visitor<'de> for Key<'_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a key of text")
    }

    fn visit_enum<A: EnumAccess<'de>>(self, key: A) -> Result<String, A::Error> {
        key.variant_seed(KeyVariant(self.0)).map(|(text, _)| text)
    }

    fn visit_str<E: de::Error>(self, text: &str) -> Result<String, E> {
        self.0.hold(KEY)?;
        self.0.read(text.len())?;
        Ok(text.to_owned())
    }
}

/// Request a newtype to distinguish keys without a local tag (the reader is still at
/// the key) from locally tagged keys (the string is the tag name to reject).
struct KeyVariant<'a>(&'a Left);

impl<'de> DeserializeSeed<'de> for KeyVariant<'_> {
    type Value = String;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_newtype_struct("", self)
    }
}

impl<'de> Visitor<'de> for KeyVariant<'_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a key of text")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<String, D::Error> {
        deserializer.deserialize_str(Key(self.0))
    }

    fn visit_str<E: de::Error>(self, tag: &str) -> Result<String, E> {
        Err(local_tag(tag))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/operator/reader/tests.rs"]
mod tests;
