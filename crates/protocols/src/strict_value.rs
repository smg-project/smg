//! A JSON value read with every repeated key refused, since [`Value`]'s own reader keeps the last
//! of a repeated key and so hides the repeat from a later typed read.

use std::{borrow::Cow, collections::HashSet, fmt};

use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::{map::Entry, Map, Number, Value};

#[cold]
#[inline(never)]
fn duplicate_field_error<E: Error>(key: &str) -> E {
    Error::custom(format_args!("duplicate field `{key}`"))
}

#[inline(never)]
pub(crate) fn build_small_map(
    e0: (String, Value),
    e1: Option<(String, Value)>,
    e2: Option<(String, Value)>,
) -> Map<String, Value> {
    let cap = 1 + usize::from(e1.is_some()) + usize::from(e2.is_some());
    let mut fields = Map::with_capacity(cap);
    fields.insert(e0.0, e0.1);
    if let Some((k, v)) = e1 {
        fields.insert(k, v);
    }
    if let Some((k, v)) = e2 {
        fields.insert(k, v);
    }
    fields
}

#[cold]
#[inline(never)]
fn strict_entries_more<'de, A: MapAccess<'de>>(
    entries: &mut A,
    staged: [(String, Value); 3],
    k3: String,
) -> Result<Map<String, Value>, A::Error> {
    if staged.iter().any(|(k, _)| *k == k3) {
        return Err(duplicate_field_error(&k3));
    }
    let v3 = entries.next_value_seed(StrictValue)?;
    let next = entries.next_key::<String>()?;
    let mut fields = Map::with_capacity(if next.is_some() { 8 } else { 4 });
    for (k, v) in staged {
        fields.insert(k, v);
    }
    fields.insert(k3, v3);
    let mut key = match next {
        Some(k) => k,
        None => return Ok(fields),
    };
    loop {
        let slot = match fields.entry(key) {
            Entry::Occupied(slot) => return Err(duplicate_field_error(slot.key())),
            Entry::Vacant(slot) => slot,
        };
        let value = entries.next_value_seed(StrictValue)?;
        slot.insert(value);
        match entries.next_key::<String>()? {
            Some(k) => key = k,
            None => return Ok(fields),
        }
    }
}

/// The entries of an object, each value read by [`StrictValue`]: the read
/// costs what the plain value read costs.
#[inline(never)]
pub(crate) fn strict_entries<'de, A: MapAccess<'de>>(
    entries: &mut A,
) -> Result<Map<String, Value>, A::Error> {
    let Some(k0) = entries.next_key::<String>()? else {
        return Ok(Map::new());
    };
    let v0 = entries.next_value_seed(StrictValue)?;
    let Some(k1) = entries.next_key::<String>()? else {
        return Ok(build_small_map((k0, v0), None, None));
    };
    if k1 == k0 {
        return Err(duplicate_field_error(&k1));
    }
    let v1 = entries.next_value_seed(StrictValue)?;
    let Some(k2) = entries.next_key::<String>()? else {
        return Ok(build_small_map((k0, v0), Some((k1, v1)), None));
    };
    if k2 == k0 || k2 == k1 {
        return Err(duplicate_field_error(&k2));
    }
    let v2 = entries.next_value_seed(StrictValue)?;
    if let Some(k3) = entries.next_key::<String>()? {
        return strict_entries_more(entries, [(k0, v0), (k1, v1), (k2, v2)], k3);
    }
    Ok(build_small_map((k0, v0), Some((k1, v1)), Some((k2, v2))))
}

#[inline(never)]
fn strict_fields_hashed<'de, V, A: MapAccess<'de>>(
    entries: &mut A,
    mut fields: Vec<(Cow<'de, str>, V)>,
    mut key: Cow<'de, str>,
    read_val: &mut impl FnMut(&str, &mut A) -> Result<V, A::Error>,
) -> Result<Vec<(Cow<'de, str>, V)>, A::Error> {
    let mut hashed: HashSet<Cow<'de, str>> = HashSet::with_capacity(fields.len() + 1);
    for (known, _) in &fields {
        hashed.insert(known.clone());
    }
    loop {
        if !hashed.insert(key.clone()) {
            return Err(duplicate_field_error(&key));
        }
        let val = read_val(&key, entries)?;
        fields.push((key, val));
        let Some(next) = entries.next_key_seed(crate::kind_read::KEY)? else {
            return Ok(fields);
        };
        key = next;
    }
}

pub(crate) fn strict_fields_with<'de, V, A: MapAccess<'de>>(
    entries: &mut A,
    cap: usize,
    mut read_val: impl FnMut(&str, &mut A) -> Result<V, A::Error>,
) -> Result<Vec<(Cow<'de, str>, V)>, A::Error> {
    let Some(first_key) = entries.next_key_seed(crate::kind_read::KEY)? else {
        return Ok(Vec::new());
    };
    let first_value = read_val(&first_key, entries)?;
    let mut fields = Vec::with_capacity(cap);
    fields.push((first_key, first_value));
    while let Some(key) = entries.next_key_seed(crate::kind_read::KEY)? {
        if fields.len() == WALKED_KEYS {
            return strict_fields_hashed(entries, fields, key, &mut read_val);
        }
        if fields.iter().any(|(known, _)| *known == key) {
            return Err(duplicate_field_error(&key));
        }
        let val = read_val(&key, entries)?;
        fields.push((key, val));
    }
    Ok(fields)
}

/// More keys than any object read by [`strict_fields_with`] has by its shape; past it a hashed set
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
            None => {
                let Some(v0) = elements.next_element_seed(StrictValue)? else {
                    return Ok(Value::Array(Vec::new()));
                };
                let Some(v1) = elements.next_element_seed(StrictValue)? else {
                    return Ok(Value::Array(vec![v0]));
                };
                let Some(v2) = elements.next_element_seed(StrictValue)? else {
                    return Ok(Value::Array(vec![v0, v1]));
                };
                let mut v = Vec::with_capacity(4);
                v.push(v0);
                v.push(v1);
                v.push(v2);
                v
            }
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
                strict_fields_with(&mut entries, 8, |_, e| e.next_value_seed(StrictValue))
                    .map(|v| v.into_iter().map(|(k, v)| (k.into_owned(), v)).collect())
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
                strict_fields_with(&mut entries, 8, |_, e| e.next_value_seed(StrictValue))
                    .map(|v| v.into_iter().map(|(k, v)| (k.into_owned(), v)).collect())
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

    #[test]
    fn strict_entries_preserves_order_and_refuses_duplicates_across_all_staging_boundaries() {
        let read_value = |text: &str| {
            let mut de = serde_json::Deserializer::from_str(text);
            DeserializeSeed::deserialize(StrictValue, &mut de)
        };
        for count in 0usize..=10 {
            let body: String = (0..count)
                .map(|i| format!(r#""k\u005f{i}\u00e9":{i}"#))
                .collect::<Vec<_>>()
                .join(",");
            let json = format!("{{{body}}}");
            let strict = read_value(&json).expect("unique keys accepted");
            let plain: Value = serde_json::from_str(&json).expect("valid JSON");
            assert_eq!(strict.to_string(), plain.to_string(), "count={count}");
        }
        for (raw, dup_key) in [
            (r#"{"a":1,"a":@}"#, "a"),
            (r#"{"a":1,"b":2,"a":@}"#, "a"),
            (r#"{"a":1,"b":2,"b":@}"#, "b"),
            (r#"{"a":1,"b":2,"c":3,"c":@}"#, "c"),
            (r#"{"a":1,"b":2,"c":3,"d":4,"a":@}"#, "a"),
            (r#"{"a":1,"b":2,"c":3,"d":4,"d":@}"#, "d"),
            (r#"{"a":1,"b":2,"c":3,"d":4,"e":5,"b":@}"#, "b"),
            (r#"{"k\u00e9":1,"ké":@}"#, "ké"),
        ] {
            let err = read_value(raw).unwrap_err().to_string();
            assert!(
                err.starts_with(&format!("duplicate field `{dup_key}`")),
                "raw={raw} err={err}"
            );
        }
    }
}
