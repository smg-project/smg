//! What a cell file writes: a key written as `null`, and a map's names once each.

use std::{collections::BTreeMap, fmt, marker::PhantomData};

use serde::{de, Deserialize, Deserializer};

/// `None`: the key is not written. `Some(None)`: written as `null`. Only `key_written` reads it so.
pub type Written<T> = Option<Option<T>>;

pub(crate) fn key_written<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    from: D,
) -> Result<Written<T>, D::Error> {
    Option::<T>::deserialize(from).map(Some)
}

/// Compare names as the reader looks them up. Serde alone keeps the later value.
pub(crate) fn each_key_once<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    from: D,
    normalize: fn(String) -> String,
) -> Result<BTreeMap<String, T>, D::Error> {
    struct Once<T> {
        normalize: fn(String) -> String,
        value: PhantomData<T>,
    }

    impl<'de, T: Deserialize<'de>> de::Visitor<'de> for Once<T> {
        type Value = BTreeMap<String, T>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map")
        }

        fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut read = BTreeMap::new();
            while let Some(name) = map.next_key()? {
                let name = (self.normalize)(name);
                if read.contains_key(&name) {
                    return Err(de::Error::custom(format_args!("`{name}` is written twice")));
                }
                read.insert(name, map.next_value()?);
            }
            Ok(read)
        }
    }

    from.deserialize_map(Once {
        normalize,
        value: PhantomData,
    })
}
