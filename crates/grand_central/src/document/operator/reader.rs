use std::{cell::Cell, fmt, path::Path};

use serde::de::{self, DeserializeSeed, Deserializer, EnumAccess, MapAccess, SeqAccess, Visitor};
use serde_json::{map::Entry, Map, Number, Value};
use serde_path_to_error::Segment;

use crate::document::{
    spec::{PolicySpec, DOCUMENT_BYTES},
    MapStructs,
};

/// Sized for a controller's 64 MiB budget per apply beyond the input.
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
    /// The format of the file at `path`: JSON for a `json` extension in any ASCII case, else YAML.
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

    /// The format whose [`Format::as_str`] name is exactly `name`, or `None`.
    pub fn named(name: &str) -> Option<Self> {
        [Self::Yaml, Self::Json]
            .into_iter()
            .find(|format| format.as_str() == name)
    }

    /// Use [`Format::read`] for source bytes because `parse` skips the input size check.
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
            Some(hint)
                if message.starts_with("unknown field")
                    || message.starts_with("invalid type: string")
                    || message.starts_with("invalid type: map") =>
            {
                hint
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

fn cured(message: String, item: bool) -> String {
    let cure = message
        .strip_prefix("invalid type: ")
        .and_then(|rest| rest.split_once(", expected "))
        .and_then(|(found, expected)| {
            let word = found.split([' ', '`']).next().unwrap_or(found);
            let text = expected == "a string";
            let seq = expected == "a sequence";
            let map = expected == "a map" || expected.starts_with("struct ");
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
                "null" if seq && item => Some(
                    "a list item with nothing in it is a null: take the item out, or write []",
                ),
                "null" if seq => {
                    Some("a key with nothing under it is a null: take the key out, or write []")
                }
                "null" if map && item => Some(
                    "a list item with nothing in it is a null: take the item out, or write {}",
                ),
                "null" if map => {
                    Some("a key with nothing under it is a null: take the key out, or write {}")
                }
                _ => None,
            }
        });
    match cure {
        Some(cure) => format!("{message}: {cure}"),
        None => message,
    }
}

/// A missing field's path ends at its map (empty at the root); only the message names the field.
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

fn renamed(path: &serde_path_to_error::Path) -> Option<String> {
    let mut keys = path.iter().map(|segment| match segment {
        Segment::Map { key } => Some(key.as_str()),
        _ => None,
    });
    match [
        keys.next(),
        keys.next(),
        keys.next(),
        keys.next(),
        keys.next(),
    ] {
        [Some(Some("admissions")), Some(Some(_)), Some(Some(key)), None, None] => RENAMED
            .iter()
            .find(|(old, _)| *old == key)
            .map(|(old, new)| format!("the key `{old}` is written `{new}`")),
        [Some(Some("admissions")), Some(Some(_)), Some(Some("scheduler")), Some(Some("mode")), None] => {
            Some("the key `mode` was removed: a written `scheduler` always enforces".to_owned())
        }
        [Some(Some("bindings")), Some(None), Some(Some("shadow")), None, None] => Some(
            "`shadow` lists the sets of workers that get a copy of each request, as `shadow: [{ labels: [lane=trial] }]`: where it names a second profile, or one for each side, write this value under `compare`"
                .to_owned(),
        ),
        [Some(Some("sessions")), Some(Some(_)), Some(Some(key @ ("sticky_header" | "headers"))), None, None] => {
            Some(format!(
                "the key `{key}` moved to `view.routing_key.sources`"
            ))
        }
        _ => None,
    }
}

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

pub(super) fn read_yaml(document: &[u8]) -> Result<Value, String> {
    let left = Left::whole();
    Weighed(&left)
        .deserialize(serde_yaml::Deserializer::from_slice(document))
        .map_err(|error| worded(error.to_string()))
}

fn worded(refusal: String) -> String {
    ["sequence", "map"].iter().fold(refusal, |refusal, kind| {
        refusal.replace(
            &format!("invalid type: {kind}, expected a YAML tag starting with '!'"),
            &format!("invalid type: {kind}, expected a key of text"),
        )
    })
}

/// Reads through `Value`, not directly into `f32`: direct parsing rejects single-precision
/// overflow, and the manifest enables `float_roundtrip` so values round to the nearest `f64`.
fn read_json(document: &[u8]) -> Result<Value, serde_json::Error> {
    let left = Left::whole();
    let mut reader = serde_json::Deserializer::from_slice(document);
    let values = Weighed(&left).deserialize(&mut reader)?;
    reader.end()?;
    Ok(values)
}

/// Size maps and shrink lists to avoid retaining uncounted capacity.
struct Left {
    built: Cell<usize>,
    text: Cell<usize>,
}

impl Left {
    /// The whole bound even for a small file, so its profiles can share values by alias.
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
