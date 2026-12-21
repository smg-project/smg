//! A JSON value read with every repeated key refused, since [`Value`]'s own reader keeps the last
//! of a repeated key and so hides the repeat from a later typed read.

use std::{collections::HashSet, fmt};

use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{map::Entry, Map, Number, Value};

#[cold]
#[inline(never)]
fn duplicate_field_error<E: Error>(key: &str) -> E {
    Error::custom(format_args!("duplicate field `{key}`"))
}

/// The entries of an object, each value read by [`StrictValue`]: the read
/// costs what the plain value read costs.
#[inline(never)]
pub(crate) fn strict_entries<'de, A: MapAccess<'de>>(
    entries: &mut A,
) -> Result<Map<String, Value>, A::Error> {
    let Some(first_key) = entries.next_key::<String>()? else {
        return Ok(Map::new());
    };
    let first_value = entries.next_value_seed(StrictValue)?;
    let mut fields = Map::new();
    fields.insert(first_key, first_value);
    while let Some(key) = entries.next_key::<String>()? {
        let slot = match fields.entry(key) {
            Entry::Occupied(slot) => return Err(duplicate_field_error(slot.key())),
            Entry::Vacant(slot) => slot,
        };
        let value = entries.next_value_seed(StrictValue)?;
        slot.insert(value);
    }
    Ok(fields)
}

/// The entries of an object, each value read by `read`, which is given the
/// value's key. A repeated key is refused when it is met, before its value is read.
#[cfg(feature = "axum")]
#[inline]
pub(crate) fn entries_with<'de, A, F>(
    entries: &mut A,
    mut read: F,
) -> Result<Map<String, Value>, A::Error>
where
    A: MapAccess<'de>,
    F: FnMut(&str, &mut A) -> Result<Value, A::Error>,
{
    let mut fields = Map::new();
    while let Some(key) = entries.next_key::<String>()? {
        let slot = match fields.entry(key) {
            Entry::Occupied(slot) => return Err(duplicate_field_error(slot.key())),
            Entry::Vacant(slot) => slot,
        };
        let value = read(slot.key().as_str(), entries)?;
        slot.insert(value);
    }
    Ok(fields)
}

#[inline(never)]
fn strict_fields_hashed<'de, A: MapAccess<'de>>(
    entries: &mut A,
    mut fields: Vec<(String, Value)>,
    mut key: String,
) -> Result<Vec<(String, Value)>, A::Error> {
    let mut hashed: HashSet<String> = HashSet::with_capacity(fields.len() + 1);
    for (known, _) in &fields {
        hashed.insert(known.clone());
    }
    loop {
        if !hashed.insert(key.clone()) {
            return Err(duplicate_field_error(&key));
        }
        fields.push((key, entries.next_value_seed(StrictValue)?));
        let Some(next) = entries.next_key::<String>()? else {
            return Ok(fields);
        };
        key = next;
    }
}

pub(crate) fn strict_fields<'de, A: MapAccess<'de>>(
    entries: &mut A,
) -> Result<Vec<(String, Value)>, A::Error> {
    let Some(first_key) = entries.next_key::<String>()? else {
        return Ok(Vec::new());
    };
    let first_value = entries.next_value_seed(StrictValue)?;
    let mut fields: Vec<(String, Value)> = Vec::with_capacity(8);
    fields.push((first_key, first_value));
    while let Some(key) = entries.next_key::<String>()? {
        if fields.len() == WALKED_KEYS {
            return strict_fields_hashed(entries, fields, key);
        }
        if fields.iter().any(|(known, _)| *known == key) {
            return Err(duplicate_field_error(&key));
        }
        fields.push((key, entries.next_value_seed(StrictValue)?));
    }
    Ok(fields)
}

/// More keys than any object read by [`strict_fields`] has by its shape; past it a hashed set
/// finds a repeat, so a client's object of many keys cannot make the check quadratic.
const WALKED_KEYS: usize = 16;

pub(crate) struct StrictValue;

impl<'de> DeserializeSeed<'de> for StrictValue {
    type Value = Value;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StrictValue {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    #[inline]
    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    #[inline]
    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    #[inline]
    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    #[inline]
    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(Number::from_f64(value).map_or(Value::Null, Value::Number))
    }

    #[inline]
    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    #[inline]
    fn visit_borrowed_str<E>(self, value: &'de str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    #[inline]
    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    #[inline]
    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    #[inline]
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }

    #[inline]
    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut elements: A) -> Result<Value, A::Error> {
        const MAX_PREALLOC: usize = 1usize << (4096 / size_of::<Value>()).ilog2();
        let mut values = match elements.size_hint() {
            Some(hint) => Vec::with_capacity(hint.min(MAX_PREALLOC)),
            None => Vec::new(),
        };
        while let Some(value) = elements.next_element_seed(StrictValue)? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
        strict_entries(&mut entries).map(Value::Object)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strict_value_reader_builds_an_accepted_value_as_the_plain_reader_does() {
        let text = r#"{"z":1,"a":[true,null,-2,3.5,1e3,"s",{"y":{"x":[[]]},"b":{}}],"m":18446744073709551615}"#;
        let plain: Value = serde_json::from_str(text).expect("the plain reader accepts it");
        let mut deserializer = serde_json::Deserializer::from_str(text);
        let strict = DeserializeSeed::deserialize(StrictValue, &mut deserializer)
            .expect("the strict reader accepts it");
        assert_eq!(strict, plain);
        assert_eq!(strict.to_string(), plain.to_string());
    }

    #[test]
    fn the_ordered_reader_keeps_arrival_order_and_refuses_a_repeated_key() {
        struct Fields;

        impl<'de> Visitor<'de> for Fields {
            type Value = Vec<(String, Value)>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
                strict_fields(&mut entries)
            }
        }

        let read = |text: &str| {
            let mut deserializer = serde_json::Deserializer::from_str(text);
            deserializer.deserialize_map(Fields)
        };
        let last = 2 * WALKED_KEYS - 1;
        let many: String = (0..=last)
            .map(|key| format!(r#""k{key}":{key},"#))
            .collect();
        let fields = read(&format!(r#"{{{many}"z":{{"a":1}}}}"#)).expect("no key is repeated");
        let names: Vec<&str> = fields.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names.len(), last + 2);
        assert_eq!((names[0], names[last + 1]), ("k0", "z"));
        assert_eq!(names[last], format!("k{last}"));
        for (text, key) in [
            (r#"{"a":1,"b":2,"a":3}"#.to_string(), "a".to_string()),
            (format!(r#"{{{many}"k1":0}}"#), "k1".to_string()),
            (format!(r#"{{{many}"k{last}":0}}"#), format!("k{last}")),
            (r#"{"a":{"b":1,"b":2}}"#.to_string(), "b".to_string()),
        ] {
            let error = read(&text).expect_err("a repeated key");
            assert!(
                error
                    .to_string()
                    .starts_with(&format!("duplicate field `{key}`")),
                "{error}"
            );
        }
    }

    #[test]
    fn strict_fields_and_entries_handle_empty_boundary_and_duplicate_before_value() {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Vec<(String, Value)>;
            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
                strict_fields(&mut entries)
            }
        }
        let read_fields = |text: &str| {
            let mut de = serde_json::Deserializer::from_str(text);
            de.deserialize_map(Fields)
        };
        let read_value = |text: &str| {
            let mut de = serde_json::Deserializer::from_str(text);
            DeserializeSeed::deserialize(StrictValue, &mut de)
        };

        assert!(read_fields("{}").unwrap().is_empty());
        assert_eq!(read_value("{}").unwrap(), Value::Object(Map::new()));
        assert_eq!(read_value("[]").unwrap(), Value::Array(Vec::new()));

        let sixteen: String = (0..WALKED_KEYS)
            .map(|i| format!(r#""k{i}":{i}"#))
            .collect::<Vec<_>>()
            .join(",");
        let ok16 = read_fields(&format!("{{{sixteen}}}")).unwrap();
        assert_eq!(ok16.len(), WALKED_KEYS);
        let ok17 = read_fields(&format!(r#"{{{sixteen},"k16":16}}"#)).unwrap();
        assert_eq!(ok17.len(), WALKED_KEYS + 1);

        let dup17 = read_fields(&format!(r#"{{{sixteen},"k0":99}}"#)).unwrap_err();
        assert!(
            dup17.to_string().starts_with("duplicate field `k0`"),
            "{dup17}"
        );

        let dup_before_bad_val_fields = read_fields(r#"{"a":1,"a":@}"#).unwrap_err();
        assert!(
            dup_before_bad_val_fields
                .to_string()
                .starts_with("duplicate field `a`"),
            "{dup_before_bad_val_fields}"
        );
        let dup_before_bad_val_entries = read_value(r#"{"a":1,"a":@}"#).unwrap_err();
        assert!(
            dup_before_bad_val_entries
                .to_string()
                .starts_with("duplicate field `a`"),
            "{dup_before_bad_val_entries}"
        );

        for len in [0usize, 1, 16, 32, 33, 64, 225, 256] {
            let input = Value::Array((0..len).map(|i| Value::from(i as u64)).collect());
            let parsed = DeserializeSeed::deserialize(StrictValue, input).unwrap();
            let Value::Array(items) = parsed else {
                panic!("expected array");
            };
            assert_eq!(items.len(), len);
            let want_cap = if len <= 32 {
                len
            } else {
                len.next_power_of_two()
            };
            assert_eq!(items.capacity(), want_cap, "len={len}");
        }
    }
}
