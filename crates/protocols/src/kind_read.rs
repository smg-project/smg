//! The read of a list whose items are objects of several kinds, the kind named
//! by one key (`role` on chat `messages`; `type` on `InputContent` and
//! `DocumentContent`). Inside [`direct`] an object item reads straight into
//! its variant (keeping pre-tag values until the kind is known), and a
//! sequence item reads its leading tag directly. Every other JSON type and
//! reads outside [`direct`] take the derived read. Both produce the same value
//! and refuse the same bodies: ignored values are parsed before being dropped,
//! and every refusal is worded by the derived read.

use std::{borrow::Cow, cell::Cell, fmt, marker::PhantomData};

use serde::{
    de::{
        self,
        value::{
            BorrowedStrDeserializer, MapAccessDeserializer, MapDeserializer, SeqAccessDeserializer,
            SeqDeserializer, StrDeserializer,
        },
        DeserializeSeed, EnumAccess, IntoDeserializer, MapAccess, SeqAccess, VariantAccess,
        Visitor,
    },
    Deserialize, Deserializer,
};

thread_local! {
    static DIRECT: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the direct read on when `T` is `ChatCompletionRequest`,
/// `CreateMessageRequest`, or `CountMessageTokensRequest`. The caller parses
/// again outside when `f` refuses a body, so the refusal keeps the derived
/// path and wording. Any of these requests nested in another body type keeps
/// the derived read: every other type turns the switch off.
#[cfg(feature = "axum")]
pub(crate) fn direct<T: 'static, R>(f: impl FnOnce() -> R) -> R {
    /// Puts the switch back when the direct read ends, also by a panic.
    struct Restore(bool);

    impl Drop for Restore {
        fn drop(&mut self) {
            DIRECT.set(self.0);
        }
    }

    let id = std::any::TypeId::of::<T>();
    let on = id == std::any::TypeId::of::<crate::chat::ChatCompletionRequest>()
        || id == std::any::TypeId::of::<crate::messages::CreateMessageRequest>()
        || id == std::any::TypeId::of::<crate::messages::CountMessageTokensRequest>();
    let _restore = Restore(DIRECT.replace(on));
    f()
}

pub(crate) fn is_direct() -> bool {
    DIRECT.get()
}

pub(crate) fn list<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    if DIRECT.get() {
        Strict(deserializer).deserialize_seq(List::<T, false>(PhantomData))
    } else {
        Vec::<T>::deserialize(deserializer)
    }
}

pub(crate) fn list_nested<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    if DIRECT.get() {
        deserializer.deserialize_seq(List::<T, true>(PhantomData))
    } else {
        Vec::<T>::deserialize(deserializer)
    }
}

/// A type whose kind is named by one key of its object: the key, the kind as
/// the derived read words it, and the read of one kind from the other keys.
/// `by_kind!` writes it from the type's own definition.
pub(crate) trait ByKind: Sized {
    /// The key that names the kind.
    const KEY: &'static str;
    /// What the derived read says it expects.
    const EXPECTING: &'static str;
    /// The kind, read from the value of the key.
    type Kind: for<'de> Deserialize<'de>;
    /// The value of that kind from the other keys of the object.
    fn of_kind<'de, D: Deserializer<'de>>(kind: Self::Kind, rest: D) -> Result<Self, D::Error>;
}

/// What stands before the kind key in an item: each key and its value.
type Entry<'de> = Option<(Cow<'de, str>, Held<'de>)>;
type Before<'de> = Vec<Entry<'de>>;

struct List<T, const FIT: bool>(PhantomData<T>);

impl<'de, T: ByKind + Deserialize<'de>, const FIT: bool> Visitor<'de> for List<T, FIT> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let cap = seq
            .size_hint()
            .unwrap_or(0)
            .min((1 << 20) / size_of::<T>().max(1));
        let mut items = Vec::with_capacity(cap);
        let mut before = Vec::new();
        while let Some(item) = seq.next_element_seed(Item::<T, FIT>(&mut before, PhantomData))? {
            if FIT && items.is_empty() {
                items.reserve_exact(1);
            }
            items.push(item);
        }
        if FIT {
            items.shrink_to_fit();
        }
        Ok(items)
    }
}

struct Tag<T, const NESTED: bool>(PhantomData<T>);

impl<'de, T: ByKind, const NESTED: bool> DeserializeSeed<'de> for Tag<T, NESTED> {
    type Value = T::Kind;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<T::Kind, D::Error> {
        if NESTED {
            T::Kind::deserialize(d)
        } else {
            T::Kind::deserialize(StrDeserializer::new(&Key.deserialize(d)?))
        }
    }
}

struct Item<'a, 'de, T, const NESTED: bool>(&'a mut Before<'de>, PhantomData<T>);

impl<'de, T: ByKind + Deserialize<'de>, const NESTED: bool> DeserializeSeed<'de>
    for Item<'_, 'de, T, NESTED>
{
    type Value = T;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T, D::Error> {
        // What the item before this one kept is dropped here.
        self.0.clear();
        deserializer.deserialize_newtype_struct(T::KEY, self)
    }
}

impl<'de, T: ByKind + Deserialize<'de>, const NESTED: bool> Visitor<'de>
    for Item<'_, 'de, T, NESTED>
{
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(T::EXPECTING)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, deserializer: D) -> Result<T, D::Error> {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<T, A::Error> {
        let kind = seq
            .next_element_seed(Tag::<T, NESTED>(PhantomData))?
            .ok_or_else(|| de::Error::missing_field(T::KEY))?;
        T::of_kind(kind, SeqAccessDeserializer::new(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<T, A::Error> {
        let mut key = map.next_key_seed(Key)?;
        let mut inline: Option<[Entry<'de>; 3]> = None;
        let before: &mut [Entry<'de>] = if key.as_deref() == Some(T::KEY) {
            &mut []
        } else {
            let slots = inline.insert([None, None, None]);
            let mut n = 0usize;
            loop {
                match key {
                    None => return Err(de::Error::missing_field(T::KEY)),
                    Some(key) if key == T::KEY => break,
                    Some(key) => {
                        let entry = Some((key, map.next_value_seed(Hold)?));
                        if n < slots.len() {
                            slots[n] = entry;
                        } else {
                            if n == slots.len() {
                                self.0.extend(slots.iter_mut().map(Option::take));
                            }
                            self.0.push(entry);
                        }
                        n += 1;
                    }
                }
                key = map.next_key_seed(Key)?;
            }
            if n > slots.len() {
                self.0.as_mut_slice()
            } else {
                &mut slots[..n]
            }
        };
        let kind = map.next_value_seed(Tag::<T, NESTED>(PhantomData))?;
        T::of_kind(
            kind,
            MapAccessDeserializer::new(Rest {
                before,
                at: 0,
                held: false,
                of: PhantomData::<T>,
                map,
            }),
        )
    }
}

/// A key of an item, borrowed from the body where it holds no escape.
pub(crate) struct Key;

impl<'de> DeserializeSeed<'de> for Key {
    type Value = Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for Key {
    type Value = Cow<'de, str>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        Ok(Cow::Borrowed(v))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(match v {
            "type" => Cow::Borrowed("type"),
            "role" => Cow::Borrowed("role"),
            _ => Cow::Owned(v.to_owned()),
        })
    }
}

fn hand_key<'de, K: DeserializeSeed<'de>, E: de::Error>(
    seed: K,
    key: Cow<'de, str>,
) -> Result<K::Value, E> {
    match key {
        Cow::Borrowed(key) => seed.deserialize(BorrowedStrDeserializer::new(key)),
        Cow::Owned(key) => seed.deserialize(key.into_deserializer()),
    }
}

/// The keys of an item but the one that names its kind: what stood before it,
/// then what follows. A second such key is refused as the derived read refuses it.
struct Rest<'a, 'de, A, T> {
    before: &'a mut [Entry<'de>],
    at: usize,
    held: bool,
    of: PhantomData<T>,
    map: A,
}

impl<'de, A: MapAccess<'de>, T: ByKind> MapAccess<'de> for Rest<'_, 'de, A, T> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        if let Some((key, _)) = self.before.get(self.at).and_then(Option::as_ref) {
            self.held = true;
            return match *key {
                Cow::Borrowed(key) => seed.deserialize(BorrowedStrDeserializer::new(key)),
                Cow::Owned(ref key) => seed.deserialize(StrDeserializer::new(key)),
            }
            .map(Some);
        }
        match self.map.next_key_seed(Key)? {
            None => Ok(None),
            Some(key) if key == T::KEY => Err(de::Error::duplicate_field(T::KEY)),
            Some(key) => hand_key(seed, key).map(Some),
        }
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        if !self.held {
            return self.map.next_value_seed(seed);
        }
        self.held = false;
        let value = self
            .before
            .get_mut(self.at)
            .and_then(Option::take)
            .map(|(_, value)| value);
        self.at += 1;
        seed.deserialize(Replayed(value.unwrap_or_default(), PhantomData))
    }
}

/// A value that stood before the kind key, kept as it was parsed until the kind
/// is known.
#[derive(Default)]
pub(crate) enum Held<'de> {
    #[default]
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    Str(Cow<'de, str>),
    Seq(Vec<Held<'de>>),
    Map(Vec<(Cow<'de, str>, Held<'de>)>),
}

pub(crate) struct Hold;

impl<'de> DeserializeSeed<'de> for Hold {
    type Value = Held<'de>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Held<'de>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Hold {
    type Value = Held<'de>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<Held<'de>, E> {
        Ok(Held::Null)
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Held<'de>, E> {
        Ok(Held::Bool(v))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Held<'de>, E> {
        Ok(Held::U64(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Held<'de>, E> {
        Ok(Held::I64(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Held<'de>, E> {
        Ok(Held::F64(v))
    }

    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Borrowed(v)))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Owned(v.to_owned())))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Held<'de>, A::Error> {
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1024));
        while let Some(item) = seq.next_element_seed(Hold)? {
            items.push(item);
        }
        Ok(Held::Seq(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Held<'de>, A::Error> {
        let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0).min(1024));
        while let Some(key) = map.next_key_seed(Key)? {
            entries.push((key, map.next_value_seed(Hold)?));
        }
        Ok(Held::Map(entries))
    }
}

/// A kept value as a source for the hints the fields of an item ask for: each
/// takes the kinds the JSON parser takes for it. Every other hint and every
/// other kind is refused, and a refused body is read again by the derived read.
pub(crate) struct Replayed<'de, E>(Held<'de>, PhantomData<E>);

impl<'de, E: de::Error> IntoDeserializer<'de, E> for Held<'de> {
    type Deserializer = Replayed<'de, E>;

    fn into_deserializer(self) -> Replayed<'de, E> {
        Replayed(self, PhantomData)
    }
}

fn other_kind<E: de::Error>() -> E {
    E::custom("a value of another kind")
}

macro_rules! kinds {
    ($($method:ident: $($kind:ident)|+;)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
            match self.0 {
                $(Held::$kind { .. })|+ => self.deserialize_any(visitor),
                _ => Err(other_kind()),
            }
        }
    )*};
}

macro_rules! refused {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, _: V) -> Result<V::Value, E> {
            Err(other_kind())
        }
    )*};
}

impl<'de, E: de::Error> Deserializer<'de> for Replayed<'de, E> {
    type Error = E;

    kinds! {
        deserialize_bool: Bool;
        deserialize_i8: U64 | I64 | F64;
        deserialize_i16: U64 | I64 | F64;
        deserialize_i32: U64 | I64 | F64;
        deserialize_i64: U64 | I64 | F64;
        deserialize_u8: U64 | I64 | F64;
        deserialize_u16: U64 | I64 | F64;
        deserialize_u32: U64 | I64 | F64;
        deserialize_u64: U64 | I64 | F64;
        deserialize_f32: U64 | I64 | F64;
        deserialize_f64: U64 | I64 | F64;
        deserialize_str: Str;
        deserialize_string: Str;
        deserialize_identifier: Str | U64;
        deserialize_unit: Null;
        deserialize_seq: Seq;
        deserialize_map: Map;
    }

    // No field of an item asks for these: they are refused, not modelled.
    refused! {
        deserialize_i128 deserialize_u128 deserialize_char deserialize_bytes
        deserialize_byte_buf
    }

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            Held::Bool(v) => visitor.visit_bool(v),
            Held::U64(v) => visitor.visit_u64(v),
            Held::I64(v) => visitor.visit_i64(v),
            Held::F64(v) => visitor.visit_f64(v),
            Held::Str(Cow::Borrowed(v)) => visitor.visit_borrowed_str(v),
            Held::Str(Cow::Owned(v)) => visitor.visit_string(v),
            Held::Seq(items) => {
                let mut items = SeqDeserializer::<_, E>::new(items.into_iter());
                let value = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(value)
            }
            Held::Map(entries) => {
                // Hand keys through `Held::Str` so borrowed keys keep `'de`
                // (`CowStrDeserializer` calls `visit_str`, copying every key).
                let mut entries = MapDeserializer::<_, E>::new(
                    entries.into_iter().map(|(k, v)| (Held::Str(k), v)),
                );
                let value = visitor.visit_map(&mut entries)?;
                entries.end()?;
                Ok(value)
            }
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_none(),
            _ => visitor.visit_some(self),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, E> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        mut self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, E> {
        if let (true, Held::Map(entries)) = (matches!(name, "type" | "role"), &mut self.0) {
            if let Some(i) = entries.iter().position(|(k, _)| k == name) {
                if i > 0 && !entries[i + 1..].iter().any(|(k, _)| k == name) {
                    entries[..=i].rotate_right(1);
                }
            }
        }
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _: usize, _: V) -> Result<V::Value, E> {
        Err(other_kind())
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: usize,
        _: V,
    ) -> Result<V::Value, E> {
        Err(other_kind())
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, E> {
        match self.0 {
            Held::Seq(_) | Held::Map(_) => self.deserialize_any(visitor),
            _ => Err(other_kind()),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, E> {
        match self.0 {
            Held::Str(Cow::Borrowed(v)) => visitor.visit_enum(BorrowedStrDeserializer::new(v)),
            Held::Str(Cow::Owned(v)) => visitor.visit_enum(v.into_deserializer()),
            Held::Map(entries) if entries.len() == 1 => {
                let mut entries = MapDeserializer::<_, E>::new(
                    entries.into_iter().map(|(k, v)| (Held::Str(k), v)),
                );
                let value = visitor.visit_enum(MapAccessDeserializer::new(&mut entries))?;
                entries.end()?;
                Ok(value)
            }
            _ => Err(other_kind()),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        visitor.visit_unit()
    }
}

/// Hands a value on as it is. A value the reader ignores is parsed before it
/// is dropped, as the derived read parses it, where the JSON parser skips it.
struct Strict<T>(T);

impl<'de, T: DeserializeSeed<'de>> DeserializeSeed<'de> for Strict<T> {
    type Value = T::Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T::Value, D::Error> {
        self.0.deserialize(Strict(deserializer))
    }
}

macro_rules! hints {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
            self.0.$method(Strict(visitor))
        }
    )*};
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Strict<D> {
    type Error = D::Error;

    hints! {
        deserialize_any deserialize_bool deserialize_i8 deserialize_i16 deserialize_i32
        deserialize_i64 deserialize_i128 deserialize_u8 deserialize_u16 deserialize_u32
        deserialize_u64 deserialize_u128 deserialize_f32 deserialize_f64 deserialize_char
        deserialize_str deserialize_string deserialize_bytes deserialize_byte_buf
        deserialize_option deserialize_unit deserialize_seq deserialize_map
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(Strict(visitor))
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_unit_struct(name, Strict(visitor))
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_newtype_struct(name, Strict(visitor))
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple(len, Strict(visitor))
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple_struct(name, len, Strict(visitor))
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_struct(name, fields, Strict(visitor))
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_enum(name, variants, Strict(visitor))
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(Checked)?;
        visitor.visit_unit()
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! visits {
    ($($method:ident: $kind:ty;)*) => {$(
        fn $method<E: de::Error>(self, v: $kind) -> Result<V::Value, E> {
            self.0.$method(v)
        }
    )*};
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Strict<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    visits! {
        visit_bool: bool;
        visit_i8: i8;
        visit_i16: i16;
        visit_i32: i32;
        visit_i64: i64;
        visit_i128: i128;
        visit_u8: u8;
        visit_u16: u16;
        visit_u32: u32;
        visit_u64: u64;
        visit_u128: u128;
        visit_f32: f32;
        visit_f64: f64;
        visit_char: char;
        visit_str: &str;
        visit_borrowed_str: &'de str;
        visit_string: String;
        visit_bytes: &[u8];
        visit_borrowed_bytes: &'de [u8];
        visit_byte_buf: Vec<u8>;
    }

    fn visit_none<E: de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_none()
    }

    fn visit_unit<E: de::Error>(self) -> Result<V::Value, E> {
        self.0.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<V::Value, D::Error> {
        self.0.visit_some(Strict(deserializer))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<V::Value, D::Error> {
        self.0.visit_newtype_struct(Strict(deserializer))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<V::Value, A::Error> {
        self.0.visit_seq(Strict(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.0.visit_map(Strict(map))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<V::Value, A::Error> {
        self.0.visit_enum(Strict(data))
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        self.0.next_element_seed(Strict(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.0.next_key_seed(seed)
    }

    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, A::Error> {
        self.0.next_value_seed(Strict(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for Strict<A> {
    type Error = A::Error;
    type Variant = Strict<A::Variant>;

    fn variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<(T::Value, Self::Variant), A::Error> {
        let (value, variant) = self.0.variant_seed(seed)?;
        Ok((value, Strict(variant)))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Strict<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, A::Error> {
        self.0.newtype_variant_seed(Strict(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, Strict(visitor))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        self.0.struct_variant(fields, Strict(visitor))
    }
}

/// A value that is parsed and dropped.
pub(crate) struct Checked;

impl<'de> DeserializeSeed<'de> for Checked {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Checked {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a value")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Checked)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key_seed(Checked)?.is_some() {
            map.next_value_seed(Checked)?;
        }
        Ok(())
    }
}

/// A list that may be absent, in the room its items take. Read from the text
/// a list grows by doubling, where the derived read sizes it from its tree: a
/// list of one item would hold room for four.
struct Fitted<T>(PhantomData<T>);

pub(crate) fn fitted<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<T>>, D::Error> {
    deserializer.deserialize_option(Fitted(PhantomData))
}

pub(crate) fn fitted_vec<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    deserializer
        .deserialize_seq(Fitted(PhantomData))
        .map(Option::unwrap_or_default)
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for Fitted<T> {
    type Value = Option<Vec<T>>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(self)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        // A replayed list names its length, the text of a body names none. The
        // hint is a claim of the source: room for a mebibyte of items at most.
        let bound = 1024 * 1024 / size_of::<T>().max(1);
        let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(bound));
        while let Some(item) = seq.next_element()? {
            if items.is_empty() {
                items.reserve_exact(1);
            }
            items.push(item);
        }
        items.shrink_to_fit();
        Ok(Some(items))
    }
}

/// Wraps an internally tagged enum (`#[serde(tag = "...")]`, optional
/// `rename_all`), derives `Deserialize`, and writes [`ByKind`] for either
/// named-field variants (generated fields struct, unattributed `Option<Vec<T>>`
/// via [`fitted`], compile-time `@known`/`cfg`/`cfg_attr` checks, name enum not
/// `Self`) or single-field tuple variants (`Variant(Inner)`).
macro_rules! by_kind {
    (@key #[serde(tag = $key:literal $(, rename_all = $rename_all:literal)?)] $($more:tt)*) => { $key };
    (@key #[$($other:tt)*] $($more:tt)*) => { $crate::kind_read::by_kind!(@key $($more)*) };
    (@known #[doc = $doc:literal] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[derive($($derive:tt)*)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde_with::skip_serializing_none] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(tag = $key:literal $(, rename_all = $rename_all:literal)?)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(rename = $name:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known) => {};
    (@kind_enum [$($k:tt)*] [#[serde(tag = $t:literal, rename_all = $r:literal)] $($m:tt)*] $v:tt) => { $crate::kind_read::by_kind!(@kind_enum [$($k)* #[serde(rename_all = $r)]] [$($m)*] $v); };
    (@kind_enum [$($k:tt)*] [#[$($o:tt)*] $($m:tt)*] $v:tt) => { $crate::kind_read::by_kind!(@kind_enum [$($k)*] [$($m)*] $v); };
    (@kind_enum [$($k:tt)*] [] { $($v:tt)* }) => { #[derive(serde::Deserialize)] #[serde(variant_identifier)] $($k)* pub(crate) enum __ByKindKind { $($v)* } };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[serde $s:tt] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)*] [$($names)*] [$($keep)* #[serde $s]] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[cfg_attr $($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field attribute behind cfg_attr")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[cfg $($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field behind cfg")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[$attr:ident $($args:tt)*] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)*] [$($names)*] [$($keep)*] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] #[$($no:tt)*] $($more:tt)*) => {
        compile_error!("by_kind! does not read a field attribute whose name it cannot see")
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [] $field:ident : Option<Vec<$item:ty>>, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx
            [$($done)* #[serde(default, deserialize_with = "crate::kind_read::fitted")] $field: Option<Vec<$item>>,]
            [$($names)* $field] [] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] $field:ident : $fty:ty, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)* $($keep)* $field: $fty,] [$($names)* $field] [] $($more)*)
    };
    (@f ($name:ident $variant:ident $rest:ident) [$($done:tt)*] [$($names:ident)*] []) => {{
        #[derive(serde::Deserialize)]
        struct __ByKindFields {
            $($done)*
        }
        let fields = <__ByKindFields as serde::Deserialize>::deserialize($rest)?;
        Ok($name::$variant { $($names: fields.$names),* })
    }};
    (
        $(#[$($emeta:tt)*])*
        $vis:vis enum $name:ident {
            $( $(#[$($vmeta:tt)*])* $variant:ident { $($body:tt)* } ),* $(,)?
        }
    ) => {
        #[derive(serde::Deserialize)]
        $(#[$($emeta)*])*
        $vis enum $name {
            $( $(#[$($vmeta)*])* $variant { $($body)* } ),*
        }

        const _: () = {
            $crate::kind_read::by_kind!(@known $(#[$($emeta)*])*);
            $( $crate::kind_read::by_kind!(@known $(#[$($vmeta)*])*); )*

            // A field's type is named again inside `of_kind`, where these items
            // are in scope too: they carry names no type of a caller has.
            $crate::kind_read::by_kind!(@kind_enum [] [$(#[$($emeta)*])*] { $( $(#[$($vmeta)*])* $variant ),* });

            impl $crate::kind_read::ByKind for $name {
                const KEY: &'static str = $crate::kind_read::by_kind!(@key $(#[$($emeta)*])*);
                const EXPECTING: &'static str = concat!("internally tagged enum ", stringify!($name));
                type Kind = __ByKindKind;

                fn of_kind<'de, __D: serde::Deserializer<'de>>(
                    kind: __ByKindKind,
                    rest: __D,
                ) -> ::std::result::Result<Self, __D::Error> {
                    match kind {
                        $( __ByKindKind::$variant => $crate::kind_read::by_kind!(@f ($name $variant rest) [] [] [] $($body)*), )*
                    }
                }
            }
        };
    };
    ($(#[$($emeta:tt)*])* $vis:vis enum $name:ident { $( $(#[$($vmeta:tt)*])* $variant:ident ( $inner:ty ) ),* $(,)? }) => {
        #[derive(serde::Deserialize)] $(#[$($emeta)*])* $vis enum $name { $( $(#[$($vmeta)*])* $variant($inner) ),* }
        const _: () = {
            $crate::kind_read::by_kind!(@known $(#[$($emeta)*])*);
            $( $crate::kind_read::by_kind!(@known $(#[$($vmeta)*])*); )*
            $crate::kind_read::by_kind!(@kind_enum [] [$(#[$($emeta)*])*] { $( $(#[$($vmeta)*])* $variant ),* });
            impl $crate::kind_read::ByKind for $name {
                const KEY: &'static str = $crate::kind_read::by_kind!(@key $(#[$($emeta)*])*);
                const EXPECTING: &'static str = concat!("internally tagged enum ", stringify!($name));
                type Kind = __ByKindKind;
                fn of_kind<'de, __D: serde::Deserializer<'de>>(kind: __ByKindKind, rest: __D) -> ::std::result::Result<Self, __D::Error> {
                    match kind { $( __ByKindKind::$variant => <$inner as serde::Deserialize>::deserialize(rest).map($name::$variant), )* }
                }
            }
        };
    };
}
pub(crate) use by_kind;

#[cfg(all(test, feature = "axum"))]
mod tests {
    use super::direct;
    use crate::chat::ChatCompletionRequest;

    /// Every message shape, read by both roads: the same value or a refusal by
    /// both. The texts of two refusals may differ in place: the parse that
    /// words a refusal for a client runs the derived road.
    #[test]
    fn a_message_is_read_as_the_derive_reads_it() {
        let good = [
            r#"{"role":"user","content":[{"type":"nothing"}]}"#,
            r#"{"role":"system","content":"x","tools":7}"#,
            r#"{"role":"\u0075ser","content":"an escaped role"}"#,
            r#"{ "role" : "user" , "content" : "spaces" }"#,
            r#"{"role":"user","content":"x","zz":1,"zz":2}"#,
            r#"{"role":"user","content":"x","tools":[{"type":"function"}]}"#,
            r#"{"role":"assistant","content":"a","reasoning":"why","reasoning_content":"why"}"#,
            r#"{"role":"assistant","content":null,"audio":{"id":"a1"},"function_call":{"name":"f","arguments":"{}"},"tools":{"k":1}}"#,
            r#"{"role":"developer","content":"rules","name":"d","zz":null}"#,
            r#"{"role":"tool","content":[{"type":"text","text":"part"}],"tool_call_id":"c1","extra":true}"#,
            r#"{"role":"system","content":"be brief"}"#,
            r#"{"role":"system"}"#,
            r#"{"role":"system","name":null,"content":"x","partial":true,"zz":[1,{"a":2}]}"#,
            r#"{"role":"user","content":"hello \"there\"\n"}"#,
            r#"{"content":"role last","role":"user"}"#,
            r#"{"tools":7,"role":"system","content":"x"}"#,
            r#"{"tools":[{"type":"function"}],"role":"user","content":"x"}"#,
            r#"{"reasoning":"why","reasoning_content":"why","role":"assistant","content":"a"}"#,
            r#"{"audio":{"id":"a1"},"content":null,"role":"assistant"}"#,
            r#"{"name":"n","role":"user","content":"role in the middle"}"#,
            r#"{"\u0072ole":"user","content":"an escaped key"}"#,
            r#"{"content":"x","\u006eame":"n","role":"user"}"#,
            r#"{"content":[{"type":"text","text":"a part"}],"name":"n","role":"user"}"#,
            r#"{"content":null,"refusal":null,"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#,
            r#"{"zz":{"a":[1,{"b":null}]},"content":"x","role":"tool","tool_call_id":"c1"}"#,
            r#"{"partial":true,"zz":1.5,"content":"x","role":"assistant"}"#,
            r#"{"function_call":{"name":"f","arguments":"{}"},"content":null,"role":"assistant"}"#,
            r#"{"content":"a \"quoted\" text","refusal":"no","role":"assistant"}"#,
            r#"{"role":"user","content":[{"type":"text","text":"a part"}],"name":"n"}"#,
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}],"reasoning_content":"why","other":1.5}"#,
            r#"{"role":"assistant","content":"answer","refusal":null,"name":"a"}"#,
            r#"{"role":"assistant"}"#,
            r#"{"role":"tool","content":"result","tool_call_id":"c1"}"#,
            r#"{"tool_call_id":"c1","content":"result","role":"tool"}"#,
            r#"{"role":"function","content":null,"name":"f"}"#,
            r#"{"role":"developer","content":"rules"}"#,
            r#"{"role":"root","content":"r","name":null}"#,
            r#"{"role":"assistant","tool_calls":null}"#,
            r#"{"tool_calls":[],"role":"assistant"}"#,
            r#"{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"},"zz":1}]}"#,
            r#"{"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}],"content":null,"role":"assistant"}"#,
            r#"["tool","result","c1"]"#,
            r#"["function","text","f"]"#,
            r#"["root","r","n"]"#,
        ];
        let bad = [
            r#"{"role":"nobody","content":"x"}"#,
            r#"{"content":"x","role":"nobody"}"#,
            r#"{"content":"x"}"#,
            r"{}",
            r#"{"role":1,"content":"x"}"#,
            r#"{"role":null,"content":"x"}"#,
            r#"{"role":"user"}"#,
            r#"{"role":"user","content":5}"#,
            r#"{"role":"user","content":"a","content":"b"}"#,
            r#"{"role":"user","role":"user","content":"x"}"#,
            r#"{"role":"user","content":"x","role":"user"}"#,
            r#"{"content":"x","role":"user","role":"user"}"#,
            r#"{"content":"a","content":"b","role":"user"}"#,
            r#"{"content":5,"role":"user"}"#,
            r#"{"content":"x" "role":"user"}"#,
            r#"{"tool_calls":"none","role":"assistant"}"#,
            r#"{"audio":{},"content":null,"role":"assistant"}"#,
            r#"{"name":5,"content":"x","role":"user"}"#,
            r#"{"role":"tool","content":"x"}"#,
            r#"{"role":"tool","content":"x","tool_call_id":7}"#,
            r#"{"role":"function","content":"x"}"#,
            r#"{"role":"assistant","tool_calls":"none"}"#,
            r#"{"role":"assistant","audio":{}}"#,
            r#"{"role":"user","content":"x""#,
            r#""user""#,
            r"7",
            r#"["nobody","x"]"#,
            r#"["user","x"]"#,
            r"[]",
            r"null",
            r#"{"role":"assistant","reasoning":"a","reasoning_content":"b"}"#,
            r#"{"reasoning":"a","reasoning_content":"b","role":"assistant"}"#,
            r#"{"role":"tool","content":"a","content":"b","tool_call_id":"c"}"#,
            r#"{"role":"user","content":"x","name":5}"#,
            r#"{"role":"assistant","tool_calls":[{}]}"#,
            r#"["tool","result"]"#,
            r#"["tool","result","c1","more"]"#,
            r#"{"role":"user","content":"x",}"#,
            r#"{"role":"user" "content":"x"}"#,
            r#"{"role":"us\u0000er","content":"x"}"#,
            r#"{"role":"tool","content":"x","tool_call_id":"c1","zz":"\udc00"}"#,
            r#"{"role":"assistant","tool_calls":{"a":1}}"#,
            r#"{"role":"assistant","tool_calls":[],"tool_calls":[]}"#,
            r#"{"tool_calls":5,"role":"assistant"}"#,
            r#"{"tool_calls":[7],"role":"assistant"}"#,
        ];
        let read = |message: &str, direct_road: bool| {
            let body = format!(
                r#"{{"model":"m","messages":[{message},{{"role":"user","content":"end"}}]}}"#
            );
            let parse = || serde_json::from_str::<ChatCompletionRequest>(&body);
            let parsed = if direct_road {
                direct::<ChatCompletionRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| format!("{:?}", request.messages))
                .map_err(|e| e.to_string())
        };
        let mut misplaced = Vec::new();
        for message in good {
            let (direct, derived) = (read(message, true), read(message, false));
            if derived.is_err() {
                misplaced.push(format!("the derive refuses {message}: {derived:?}"));
            }
            assert_eq!(direct, derived, "{message}");
        }
        for message in bad {
            let (direct, derived) = (read(message, true), read(message, false));
            if derived.is_ok() {
                misplaced.push(format!("the derive accepts {message}"));
            }
            assert_eq!(direct.is_ok(), derived.is_ok(), "{message}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");
    }

    /// `InputContentBlock` variants and malformed shapes, read by both roads:
    /// the same serialized value or a refusal by both. Refusals for clients
    /// are worded by the derived road when `ValidatedJson` retries outside
    /// [`direct`].
    #[test]
    fn a_messages_content_block_is_read_as_the_derive_reads_it() {
        use crate::messages::CreateMessageRequest;

        let good = [
            // text: leading, middle, trailing type, escapes, spaces, ignored keys, cache_control, citations
            r#"{"type":"text","text":"hello"}"#,
            r#"{"text":"type last","type":"text"}"#,
            r#"{ "type" : "text" , "text" : "spaces" }"#,
            r#"{"type":"\u0074ext","text":"escaped value"}"#,
            r#"{"\u0074ype":"text","text":"escaped tag key"}"#,
            r#"{"\u0074ext":"escaped key","type":"text"}"#,
            r#"{"type":"text","text":"x","zz":1,"zz":2}"#,
            r#"{"zz":{"a":[1,{"b":null}]},"text":"x","type":"text"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"text":"cached","type":"text"}"#,
            r#"{"type":"text","text":"numeric nested cache","cache_control":{"type":0}}"#,
            r#"{"cache_control":{"type":0},"text":"numeric nested cache sorted","type":"text"}"#,
            r#"{"type":"image","source":{"type":1,"url":"https://example.com/a.png"}}"#,
            r#"{"type":"document","source":{"type":1,"data":"plain"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":0}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":1,"tool_id":"t1"}}"#,
            r#"{"type":"text","text":"cited","citations":[{"type":"char_location","cited_text":"c","document_index":0,"document_title":null,"start_char_index":0,"end_char_index":1}]}"#,
            r#"{"citations":[{"cited_text":"c","document_index":0,"document_title":"doc","end_page_number":2,"start_page_number":1,"type":"page_location"}],"text":"cited","type":"text"}"#,
            // image: base64, url, file
            r#"{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}"#,
            r#"{"source":{"type":"url","url":"https://example.com/a.png"},"type":"image"}"#,
            r#"{"cache_control":null,"source":{"file_id":"file_1","type":"file"},"type":"image"}"#,
            // document: base64, text, url, file, string content, nested InputContentBlock array
            r#"{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"AA=="},"title":"t","context":"c","citations":{"enabled":true}}"#,
            r#"{"citations":{"enabled":false},"context":"c","source":{"data":"plain","type":"text"},"title":"t","type":"document"}"#,
            r#"{"type":"document","source":{"type":"url","url":"https://example.com/a.pdf"}}"#,
            r#"{"type":"document","source":{"type":"file","file_id":"file_2"}}"#,
            r#"{"type":"document","source":{"type":"content","content":"doc text"}}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"text","text":"nested"},{"text":"nested last","type":"text"}]}}"#,
            r#"{"source":{"content":[{"text":"nested sorted","type":"text"}],"type":"content"},"type":"document"}"#,
            // tool_use, server_tool_use, mcp_tool_use
            r#"{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"location":"Boston","n":1,"neg":-2,"f":1.5,"ok":true,"nil":null,"arr":[1,{"k":"v"}]}}"#,
            r#"{"id":"toolu_1","input":{"a":1,"a":2},"name":"get_weather","type":"tool_use"}"#,
            r#"{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"weather"}}"#,
            r#"{"id":"srvtoolu_1","input":{},"name":"web_search","type":"server_tool_use"}"#,
            r#"{"type":"mcp_tool_use","id":"mcptoolu_1","name":"list","server_name":"srv","input":{"k":"v"}}"#,
            r#"{"id":"mcptoolu_1","input":{},"name":"list","server_name":"srv","type":"mcp_tool_use"}"#,
            // tool_result, mcp_tool_result
            r#"{"type":"tool_result","tool_use_id":"toolu_1","content":"ok","is_error":false}"#,
            r#"{"content":[{"type":"text","text":"r"},{"type":"tool_reference","tool_name":"calc"}],"is_error":true,"tool_use_id":"toolu_1","type":"tool_result"}"#,
            r#"{"type":"tool_result","tool_use_id":"toolu_1"}"#,
            r#"{"content":null,"type":"tool_result","tool_use_id":"toolu_1"}"#,
            r#"{"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","content":"ok"}"#,
            r#"{"content":[{"type":"text","text":"m"}],"is_error":false,"tool_use_id":"mcptoolu_1","type":"mcp_tool_result"}"#,
            // thinking, redacted_thinking
            r#"{"type":"thinking","thinking":"step 1","signature":"sig"}"#,
            r#"{"thinking":"no sig","type":"thinking"}"#,
            r#"{"signature":null,"thinking":"null sig","type":"thinking"}"#,
            r#"{"type":"thinking","thinking":"null sig after","signature":null}"#,
            r#"{"type":"redacted_thinking","data":"enc"}"#,
            r#"{"data":"enc","type":"redacted_thinking"}"#,
            // search_result
            r#"{"type":"search_result","source":"https://example.com","title":"T","content":[{"type":"text","text":"body"}]}"#,
            r#"{"content":[{"text":"body","type":"text"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":"\u0074ext"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":{"text":null}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"untyped"}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            // web_search_tool_result, tool_search_tool_result
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":[{"type":"web_search_result","title":"T","url":"https://example.com","encrypted_content":"e","page_age":null}]}"#,
            r#"{"content":{"error_code":"unavailable","type":"web_search_tool_result_error"},"tool_use_id":"s1","type":"web_search_tool_result"}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","tool_references":[{"type":"tool_reference","tool_name":"f","cache_control":{"type":"ephemeral"}}]}}"#,
            r#"{"content":{"error_code":"too_many_requests","error_message":"slow down","type":"tool_search_tool_result_error"},"tool_use_id":"s2","type":"tool_search_tool_result"}"#,
            // server tool results (all four variants + caller shapes)
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":{"url":"https://example.com"},"caller":{"type":"direct"}}"#,
            r#"{"caller":{"tool_id":"t1","type":"code_execution_20250825"},"content":"ok","tool_use_id":"s3","type":"web_fetch_tool_result"}"#,
            r#"{"caller":{"extra":1,"type":"future_caller"},"content":null,"tool_use_id":"s3","type":"code_execution_tool_result"}"#,
            r#"{"caller":null,"content":[1,2],"tool_use_id":"s4","type":"bash_code_execution_tool_result"}"#,
            r#"{"type":"text_editor_code_execution_tool_result","tool_use_id":"s5","content":"done"}"#,
            // container_upload
            r#"{"type":"container_upload","file_id":"file_3"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"file_id":"file_3","type":"container_upload"}"#,
            // sequence form read directly through Item::visit_seq
            r#"["text","seq text",null,null]"#,
            r#"["tool_reference","tool_reference","get_weather",null,null]"#,
            // adversarial ToolUseCaller / DocumentSource / ToolSearch / WebSearch shapes
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"a":1,"type":"code_execution_20250825","tool_id":"t1"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":{"type":"code_execution_20250825"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":42}"#,
            r#"{"type":"document","source":{"url":123,"type":"text","data":"hello"}}"#,
            r#"{"type":"document","source":{"content":[123],"type":"text","data":"hello"}}"#,
            r#"{"type":"document","source":{"content":[{"bad":1}],"type":"url","url":"https://example.com/a.pdf"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_search_result","error_code":"bad","tool_references":[]}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":"bad","error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[123],"error_code":"unavailable"}}"#,
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","tool_references":[{"type":"tool_reference"}],"error_code":"unavailable"}}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":["direct"]}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":["code_execution_20250825","t1"]}"#,
            r#"{"type":"web_fetch_tool_result","tool_use_id":"s3","content":"ok","caller":[1,"x",{"a":2}]}"#,
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":["web_search_tool_result_error","unavailable"]}"#,
        ];
        let bad = [
            r#"{"type":"unknown","text":"x"}"#,
            r#"{"text":"x","type":"unknown"}"#,
            r#"{"text":"x"}"#,
            r"{}",
            r#"{"type":1,"text":"x"}"#,
            r#"{"type":null,"text":"x"}"#,
            r#"{"type":{},"text":"x"}"#,
            r#"{"type":"text"}"#,
            r#"{"type":"text","text":5}"#,
            r#"{"text":5,"type":"text"}"#,
            r#"{"type":"text","text":"a","text":"b"}"#,
            r#"{"text":"a","text":"b","type":"text"}"#,
            r#"{"text":"a","type":"text","text":"b"}"#,
            r#"{"type":"text","type":"text","text":"x"}"#,
            r#"{"type":"text","text":"x","type":"text"}"#,
            r#"{"text":"x","type":"text","type":"text"}"#,
            r#"{"type":"tool_use","id":"1","name":"f"}"#,
            r#"{"type":"tool_result"}"#,
            r#"{"type":"image","source":{"type":"unknown"}}"#,
            r#"{"type":"tool_reference","tool_name":"get_weather"}"#,
            r#"{"type":"text","text":"x","zz":"\udc00"}"#,
            r#"{"zz":"\udc00","text":"x","type":"text"}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"unknown"}]}}"#,
            r#"{"content":[{"text":"body","type":{"text":null,"extra":1}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"content":[{"text":"body","type":{}}],"source":"https://example.com","title":"T","type":"search_result"}"#,
            r#"{"type":"text","text":"x""#,
            r#"{"type":"text","text":"x",}"#,
            r#"{"text":"x" "type":"text"}"#,
            r#""text""#,
            r"7",
            r"true",
            r"null",
            r"[]",
            r#"["unknown","x"]"#,
            r#"["text"]"#,
            r#"["text","hello",null]"#,
        ];
        let read = |block: &str, direct_road: bool| {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block},{{"type":"text","text":"end"}}]}}]}}"#
            );
            let parse = || serde_json::from_str::<CreateMessageRequest>(&body);
            let parsed = if direct_road {
                direct::<CreateMessageRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| serde_json::to_value(&request).expect("request serializes"))
                .map_err(|e| e.to_string())
        };
        let mut misplaced = Vec::new();
        for block in good {
            let (direct, derived) = (read(block, true), read(block, false));
            if derived.is_err() {
                misplaced.push(format!("the derive refuses {block}: {derived:?}"));
            }
            assert_eq!(direct, derived, "{block}");
        }
        for block in bad {
            let (direct, derived) = (read(block, true), read(block, false));
            if derived.is_ok() {
                misplaced.push(format!("the derive accepts {block}"));
            }
            assert_eq!(direct.is_ok(), derived.is_ok(), "{block}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");
    }

    /// Through `ValidatedJson`, accepted and refused `InputContentBlock` bodies
    /// produce the same answer under `application/json` (the direct road) as
    /// under `application/vnd.api+json` (the derived road): same serialized
    /// value when accepted, same status, `RejectionCode`, error type, code,
    /// param and message when refused.
    #[tokio::test]
    async fn a_messages_entry_check_answer_matches_the_derived_read() {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use serde_json::Value;

        use crate::{
            messages::CreateMessageRequest,
            validated::{RejectionCode, ValidatedJson},
        };

        async fn extract(
            content_type: &str,
            body: Vec<u8>,
        ) -> Result<Value, (StatusCode, Option<RejectionCode>, Value)> {
            let req = Request::builder()
                .method("POST")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<CreateMessageRequest>::from_request(req, &()).await {
                Ok(ValidatedJson(parsed)) => Ok(serde_json::to_value(&parsed).expect("serializes")),
                Err(resp) => {
                    let status = resp.status();
                    let code = resp.extensions().get::<RejectionCode>().cloned();
                    let bytes = to_bytes(resp.into_body(), usize::MAX)
                        .await
                        .expect("refusal body reads");
                    let envelope: Value =
                        serde_json::from_slice(&bytes).expect("refusal is JSON envelope");
                    Err((status, code, envelope))
                }
            }
        }

        let accepted = [
            r#"{"type":"text","text":"hello"}"#,
            r#"{"cache_control":{"type":"ephemeral"},"text":"sorted","type":"text"}"#,
            r#"{"\u0074ype":"text","\u0074ext":"escaped"}"#,
            // Derived ContentDeserializer accepts a numeric variant index on nested
            // internally tagged enums; the direct road accepts it in one pass too.
            r#"{"type":"text","text":"numeric nested tag","cache_control":{"type":0}}"#,
            r#"{"cache_control":{"type":0},"text":"numeric nested tag sorted","type":"text"}"#,
            r#"{"type":"image","source":{"type":1,"url":"https://example.com/a.png"}}"#,
        ];
        for block in accepted {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block}]}}]}}"#
            )
            .into_bytes();
            let direct = extract("application/json", body.clone()).await;
            let derived = extract("application/vnd.api+json", body).await;
            assert!(direct.is_ok(), "expected accepted: {block}: {direct:?}");
            assert_eq!(direct, derived, "{block}");
        }

        // Non-UTF-8 byte inside an ignored field falls back to the derived read.
        let non_utf8 = b"{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"ok\",\"extra\":\"\xff\"}]}]}".to_vec();
        let direct = extract("application/json", non_utf8.clone()).await;
        let derived = extract("application/vnd.api+json", non_utf8).await;
        assert_eq!(direct, derived, "non-UTF-8 ignored field");

        let refused = [
            r#"{"text":"missing type"}"#,
            r#"{"type":"bogus","text":"x"}"#,
            r#"{"type":1,"text":"x"}"#,
            r#"{"type":"text","type":"text","text":"x"}"#,
            r#"{"type":"text"}"#,
            r#"{"type":"text","text":5}"#,
            r#"{"text":5,"type":"text"}"#,
            r#"{"text":"a","text":"b","type":"text"}"#,
            r#"{"type":"text","text":"x","zz":"\udc00"}"#,
            r#"{"type":"tool_reference","tool_name":"get_weather"}"#,
            r#"{"type":"document","source":{"type":"content","content":[{"type":"bogus"}]}}"#,
            r"7",
            r#"{"type":"text","text":"unterminated""#,
        ];
        for block in refused {
            let body = format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":[{block}]}}]}}"#
            )
            .into_bytes();
            let direct = extract("application/json", body.clone()).await;
            let derived = extract("application/vnd.api+json", body).await;
            let Err((status, ref code, ref envelope)) = direct else {
                panic!("expected refusal for {block}");
            };
            assert_eq!(status, StatusCode::BAD_REQUEST, "{block}: {envelope}");
            assert!(code.is_some(), "expected RejectionCode for {block}");
            assert_eq!(direct, derived, "{block}");
        }
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind")]
    enum Wrapped {
        #[serde(rename = "numbers")]
        Numbers {
            #[serde{alias = "ids"}]
            list: Vec<u32>,
        },
    }
    }

    /// A type other than a chat message is read by its kind. Small numbers held
    /// before the kind key reach their field, and a serde attribute reaches the
    /// struct of the fields whatever its brackets: serde reads braces too.
    #[test]
    fn a_wrapped_type_is_read_by_its_kind() {
        use serde::de::DeserializeSeed;

        let body = r#"{"ids":[1,2],"kind":"numbers"}"#;
        let read: Result<Wrapped, _> =
            super::Item::<_, false>(&mut Vec::new(), std::marker::PhantomData)
                .deserialize(&mut serde_json::Deserializer::from_str(body));
        assert_eq!(read.ok(), Some(Wrapped::Numbers { list: vec![1, 2] }));
    }

    #[derive(Debug, PartialEq, serde::Deserialize)]
    struct WrappedPayload {
        value: u32,
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum WrappedNewtype {
        NumberValue(WrappedPayload),
    }
    }

    /// A newtype-variant enum wrapped in `by_kind!` applies `rename_all` to
    /// its kind tag and reads the inner type directly with keys before or
    /// after the tag.
    #[test]
    fn a_wrapped_newtype_enum_is_read_by_its_kind() {
        use serde::de::DeserializeSeed;

        for body in [
            r#"{"kind":"number_value","value":7}"#,
            r#"{"value":7,"kind":"number_value"}"#,
        ] {
            let read: Result<WrappedNewtype, _> =
                super::Item::<_, false>(&mut Vec::new(), std::marker::PhantomData)
                    .deserialize(&mut serde_json::Deserializer::from_str(body));
            assert_eq!(
                read.ok(),
                Some(WrappedNewtype::NumberValue(WrappedPayload { value: 7 })),
                "{body}"
            );
        }
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    enum WrappedNamed {
        NumberValue {
            value: u32,
        },
    }
    }

    /// A named-field enum wrapped in `by_kind!` applies `rename_all` to its
    /// kind tag just as the derived read does.
    #[test]
    fn a_wrapped_named_enum_applies_rename_all() {
        use serde::de::DeserializeSeed;

        for body in [
            r#"{"kind":"number_value","value":7}"#,
            r#"{"value":7,"kind":"number_value"}"#,
        ] {
            let direct_read: Result<WrappedNamed, _> =
                super::Item::<_, false>(&mut Vec::new(), std::marker::PhantomData)
                    .deserialize(&mut serde_json::Deserializer::from_str(body));
            assert_eq!(
                direct_read.ok(),
                Some(WrappedNamed::NumberValue { value: 7 }),
                "{body}"
            );
            assert_eq!(
                serde_json::from_str::<WrappedNamed>(body).ok(),
                Some(WrappedNamed::NumberValue { value: 7 }),
                "{body}"
            );
        }

        let wrong_case = r#"{"kind":"NumberValue","value":7}"#;
        let direct_wrong: Result<WrappedNamed, _> =
            super::Item::<_, false>(&mut Vec::new(), std::marker::PhantomData)
                .deserialize(&mut serde_json::Deserializer::from_str(wrong_case));
        assert!(direct_wrong.is_err());
        assert!(serde_json::from_str::<WrappedNamed>(wrong_case).is_err());
    }
}
