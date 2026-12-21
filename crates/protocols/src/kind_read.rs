//! Direct reads of tagged object lists: `ChatCompletionRequest` messages by
//! `role`, and `ResponsesRequest` content parts and reasoning elements by
//! `type`. While a [`DirectGuard`] from [`enter_direct`] is live, object items
//! are read straight into the variant their kind names, buffering values that
//! precede the kind key. Every read outside such a guard uses the derived read,
//! which buffers into a generic tree. Both read the same values and refuse the
//! same bodies: ignored values are parsed before they are dropped, and every
//! refusal is worded by the derived read.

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

/// Restores the direct-read switch on drop, including on unwind. Not `Send`:
/// the switch is per thread, so the guard drops on the thread that set it.
#[cfg(feature = "axum")]
#[must_use = "the direct read is switched back as soon as the guard drops"]
pub(crate) struct DirectGuard(bool, PhantomData<*const ()>);

#[cfg(feature = "axum")]
impl Drop for DirectGuard {
    #[inline]
    fn drop(&mut self) {
        DIRECT.set(self.0);
    }
}

/// Enables direct reading for `ChatCompletionRequest` and `ResponsesRequest`
/// (off for other types), restoring the prior state on drop without moving `T`
/// across a closure. On refusal, re-parse outside the guard for full error
/// paths; other types disable it because nested requests may not retry.
#[cfg(feature = "axum")]
#[inline]
pub(crate) fn enter_direct<T: 'static>() -> DirectGuard {
    let on = std::any::TypeId::of::<T>()
        == std::any::TypeId::of::<crate::chat::ChatCompletionRequest>()
        || std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<crate::responses::ResponsesRequest>();
    DirectGuard(DIRECT.replace(on), PhantomData)
}

/// The closure form of [`enter_direct`], for the tests that compare the two reads.
#[cfg(all(feature = "axum", test))]
fn direct<T: 'static, R>(f: impl FnOnce() -> R) -> R {
    let _restore = enter_direct::<T>();
    f()
}

pub(crate) fn is_direct() -> bool {
    DIRECT.get()
}

pub(crate) fn list<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    if DIRECT.get() {
        deserializer.deserialize_seq(List(PhantomData))
    } else {
        Vec::deserialize(deserializer)
    }
}

pub(crate) fn list_or_null<'de, T: ByKind + Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    struct Wrap<T>(Vec<T>);
    impl<'de, T: ByKind + Deserialize<'de>> Deserialize<'de> for Wrap<T> {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            list(deserializer).map(Self)
        }
    }
    Ok(Option::<Wrap<T>>::deserialize(deserializer)?.map_or_else(Vec::new, |w| w.0))
}

/// Reads an already-parsed slice through [`ByKind`] with one shared pre-tag
/// scratch buffer, reserving the output vector only after element 0 succeeds.
pub(crate) fn slice<'de, T, I, E>(items: &'de [I]) -> Result<Vec<T>, E>
where
    T: ByKind + Deserialize<'de>,
    &'de I: Deserializer<'de, Error = E>,
    E: de::Error,
{
    let Some((first, rest)) = items.split_first() else {
        return Ok(Vec::new());
    };
    let mut before: Option<Before<'de>> = None;
    let mut first_slot = FirstSlot(None);
    Item {
        items: &mut first_slot,
        before: &mut before,
        of: PhantomData,
    }
    .deserialize(first)?;
    let mut read = Vec::with_capacity(cautious_capacity::<T>(Some(items.len())));
    if let Some(first_item) = first_slot.0 {
        read.push(first_item);
    }
    for item in rest {
        Item {
            items: &mut read,
            before: &mut before,
            of: PhantomData,
        }
        .deserialize(item)?;
    }
    Ok(read)
}

pub(crate) trait Sink<T> {
    fn push(&mut self, value: T);
}

impl<T> Sink<T> for Vec<T> {
    #[inline]
    fn push(&mut self, value: T) {
        Vec::push(self, value);
    }
}

struct FirstSlot<T>(Option<T>);

impl<T> Sink<T> for FirstSlot<T> {
    #[inline]
    fn push(&mut self, value: T) {
        self.0 = Some(value);
    }
}

pub(crate) trait ByKind: Sized {
    const KEY: &'static str;
    const EXPECTING: &'static str;
    type Kind: for<'de> Deserialize<'de>;
    fn push_of_kind<'de, D: Deserializer<'de>, S: Sink<Self>>(
        kind: Self::Kind,
        rest: D,
        out: &mut S,
    ) -> Result<(), D::Error>;
}

type Before<'de> = Vec<(Cow<'de, str>, Held<'de>)>;

/// Bounds capacity preallocation from an untrusted `size_hint` at 1 MiB,
/// matching serde's cautious preallocation cap.
const MAX_PREALLOC_BYTES: usize = 1024 * 1024;

fn cautious_capacity<T>(hint: Option<usize>) -> usize {
    if size_of::<T>() == 0 {
        0
    } else {
        hint.unwrap_or(0).min(MAX_PREALLOC_BYTES / size_of::<T>())
    }
}

struct List<T>(PhantomData<T>);

impl<'de, T: ByKind + Deserialize<'de>> Visitor<'de> for List<T> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a sequence")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::with_capacity(cautious_capacity::<T>(seq.size_hint()));
        let mut before: Option<Before<'de>> = None;
        while seq
            .next_element_seed(Item {
                items: &mut items,
                before: &mut before,
                of: PhantomData,
            })?
            .is_some()
        {}
        Ok(items)
    }
}

struct Item<'a, 'de, T, S = Vec<T>> {
    items: &'a mut S,
    before: &'a mut Option<Before<'de>>,
    of: PhantomData<T>,
}

impl<'de, T: ByKind + Deserialize<'de>, S: Sink<T>> DeserializeSeed<'de> for Item<'_, 'de, T, S> {
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if let Some(before) = self.before.as_mut() {
            before.clear();
        }
        deserializer.deserialize_any(self)
    }
}

/// Stashes a non-kind first key with a temporary `Held::Null` placeholder;
/// `collect_before` replaces that slot with the key's real value before reading
/// the next key.
#[cold]
#[inline(never)]
fn push_first_before<'de>(slot: &mut Option<Before<'de>>, key: Cow<'de, str>) {
    slot.get_or_insert_with(Vec::new).push((key, Held::Null));
}

#[cold]
#[inline(never)]
fn collect_before<'a, 'de, A: MapAccess<'de>, T: ByKind>(
    has_first: bool,
    before_slot: &'a mut Option<Before<'de>>,
    map: &mut A,
) -> Result<&'a mut [(Cow<'de, str>, Held<'de>)], A::Error> {
    if !has_first {
        return Err(de::Error::missing_field(T::KEY));
    }
    let before = before_slot.get_or_insert_with(Vec::new);
    if let Some(hint) = map.size_hint() {
        let want = cautious_capacity::<(Cow<'de, str>, Held<'de>)>(Some(hint.max(1)));
        if before.capacity() < want {
            before.reserve_exact(want.saturating_sub(before.len()));
        }
    }
    // `FirstKey` kept the first key with a temporary `Held::Null` placeholder;
    // its real value is read here before advancing to the next key.
    if let Some((_, slot)) = before.last_mut() {
        *slot = map.next_value_seed(Hold)?;
    }
    loop {
        match map.next_key_seed(Key)? {
            None => return Err(de::Error::missing_field(T::KEY)),
            Some(key) if key == T::KEY => return Ok(before.as_mut_slice()),
            Some(key) => before.push((key, map.next_value_seed(Hold)?)),
        }
    }
}

impl<'de, T: ByKind + Deserialize<'de>, S: Sink<T>> Visitor<'de> for Item<'_, 'de, T, S> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(T::EXPECTING)
    }

    // Sequence-form items are rare; keeping this arm cold keeps the map fast
    // path inlined, and reading the tag through `TagSeed` avoids adding a
    // second caller to `T::Kind::deserialize` while preserving tag strictness.
    #[cold]
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let kind = seq
            .next_element_seed(TagSeed::<T::Kind>(PhantomData))?
            .ok_or_else(|| de::Error::missing_field(T::KEY))?;
        let mut slot = FirstSlot(None);
        T::push_of_kind(
            kind,
            Strict(SeqAccessDeserializer::new(&mut seq)),
            &mut slot,
        )?;
        if seq.next_element_seed(Checked)?.is_some() {
            return Err(other_kind());
        }
        if let Some(item) = slot.0 {
            self.items.push(item);
        }
        Ok(())
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let first = map.next_key_seed(FirstKey::<T> {
            before: self.before,
            of: PhantomData,
        })?;
        let before: &mut [(Cow<'de, str>, Held<'de>)] = if first == Some(true) {
            &mut []
        } else {
            collect_before::<A, T>(first.is_some(), self.before, &mut map)?
        };
        let kind = map.next_value_seed(PhantomData::<T::Kind>)?;
        T::push_of_kind(
            kind,
            MapAccessDeserializer::new(Rest {
                before,
                at: 0,
                held: false,
                of: PhantomData::<T>,
                map,
            }),
            self.items,
        )
    }
}

/// Checks whether an item's first key is `T::KEY` without returning a `Cow` on
/// the common kind-first path; any other key is stashed in `before`.
struct FirstKey<'a, 'de, T> {
    before: &'a mut Option<Before<'de>>,
    of: PhantomData<T>,
}

impl<'de, T: ByKind> DeserializeSeed<'de> for FirstKey<'_, 'de, T> {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, T: ByKind> Visitor<'de> for FirstKey<'_, 'de, T> {
    type Value = bool;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<bool, E> {
        if v == T::KEY {
            Ok(true)
        } else {
            push_first_before(self.before, Cow::Borrowed(v));
            Ok(false)
        }
    }

    #[inline]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<bool, E> {
        if v == T::KEY {
            Ok(true)
        } else {
            push_first_before(self.before, Cow::Owned(v.to_owned()));
            Ok(false)
        }
    }

    #[inline]
    fn visit_string<E: de::Error>(self, v: String) -> Result<bool, E> {
        if v == T::KEY {
            Ok(true)
        } else {
            push_first_before(self.before, Cow::Owned(v));
            Ok(false)
        }
    }
}

/// Rejects a duplicate `T::KEY` and hands every other key straight to `K`
/// without allocating or wrapping in `Cow`.
struct RejectKey<K, T>(K, PhantomData<T>);

impl<'de, K: DeserializeSeed<'de>, T: ByKind> DeserializeSeed<'de> for RejectKey<K, T> {
    type Value = K::Value;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<K::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de, K: DeserializeSeed<'de>, T: ByKind> Visitor<'de> for RejectKey<K, T> {
    type Value = K::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a string key")
    }

    #[inline]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<K::Value, E> {
        if v == T::KEY {
            return Err(de::Error::duplicate_field(T::KEY));
        }
        self.0.deserialize(BorrowedStrDeserializer::new(v))
    }

    #[inline]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<K::Value, E> {
        if v == T::KEY {
            return Err(de::Error::duplicate_field(T::KEY));
        }
        self.0.deserialize(StrDeserializer::new(v))
    }
}

/// Reads an outer sequence-form kind tag without relaxing `deserialize_identifier`
/// and with a distinct `Deserializer` type so `Item::visit_map` keeps its
/// single-caller inline of `T::Kind::deserialize`.
struct TagSeed<K>(PhantomData<K>);

impl<'de, K: Deserialize<'de>> DeserializeSeed<'de> for TagSeed<K> {
    type Value = K;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<K, D::Error> {
        K::deserialize(TagOnly(deserializer))
    }
}

struct TagOnly<D>(D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for TagOnly<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(visitor)
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_identifier(Strict(visitor))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum ignored_any
    }
}

/// A key of an item, borrowed from the body where it holds no escape.
struct Key;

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
        Ok(Cow::Owned(v.to_owned()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Cow::Owned(v))
    }
}

/// A second kind key is refused as the derived read refuses it.
struct Rest<'a, 'de, A, T> {
    before: &'a mut [(Cow<'de, str>, Held<'de>)],
    at: usize,
    held: bool,
    of: PhantomData<T>,
    map: A,
}

impl<'de, A: MapAccess<'de>, T: ByKind> Rest<'_, 'de, A, T> {
    #[cold]
    #[inline(never)]
    fn next_before_key<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.held = true;
        match self.before[self.at].0 {
            Cow::Borrowed(key) => seed.deserialize(BorrowedStrDeserializer::new(key)),
            Cow::Owned(ref key) => seed.deserialize(StrDeserializer::new(key)),
        }
        .map(Some)
    }

    #[cold]
    #[inline(never)]
    fn next_before_value<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, A::Error> {
        self.held = false;
        let value = self
            .before
            .get_mut(self.at)
            .map(|(_, value)| std::mem::take(value));
        self.at += 1;
        seed.deserialize(Replayed(value.unwrap_or_default(), PhantomData))
    }
}

impl<'de, A: MapAccess<'de>, T: ByKind> MapAccess<'de> for Rest<'_, 'de, A, T> {
    type Error = A::Error;

    #[inline]
    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        if self.at < self.before.len() {
            return self.next_before_key(seed);
        }
        self.map.next_key_seed(RejectKey::<K, T>(seed, PhantomData))
    }

    #[inline]
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, A::Error> {
        if !self.held {
            return self.map.next_value_seed(Strict(seed));
        }
        self.next_before_value(seed)
    }
}

#[derive(Default)]
enum Held<'de> {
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

struct Hold;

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

    fn visit_string<E: de::Error>(self, v: String) -> Result<Held<'de>, E> {
        Ok(Held::Str(Cow::Owned(v)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Held<'de>, A::Error> {
        let mut items = Vec::with_capacity(cautious_capacity::<Held<'de>>(seq.size_hint()));
        while let Some(item) = seq.next_element_seed(Hold)? {
            items.push(item);
        }
        Ok(Held::Seq(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Held<'de>, A::Error> {
        let mut entries = Vec::with_capacity(cautious_capacity::<(Cow<'de, str>, Held<'de>)>(
            map.size_hint(),
        ));
        while let Some(key) = map.next_key_seed(Key)? {
            entries.push((key, map.next_value_seed(Hold)?));
        }
        Ok(Held::Map(entries))
    }
}

/// Each hint takes the kinds the JSON parser takes for it; every other hint and kind is refused,
/// and a refused body is read again by the derived read.
struct Replayed<'de, E>(Held<'de>, PhantomData<E>);

impl<'de, E: de::Error> IntoDeserializer<'de, E> for Held<'de> {
    type Deserializer = Replayed<'de, E>;

    fn into_deserializer(self) -> Replayed<'de, E> {
        Replayed(self, PhantomData)
    }
}

fn other_kind<E: de::Error>() -> E {
    E::custom("a value of a different kind")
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
        deserialize_seq: Seq;
        deserialize_map: Map;
    }

    refused! {
        deserialize_i128 deserialize_u128 deserialize_char deserialize_bytes
        deserialize_byte_buf
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            Held::Map(ref entries) if entries.is_empty() => visitor.visit_unit(),
            _ => Err(other_kind()),
        }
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
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, E> {
        if name == HELD_LOGPROBS_TOKEN {
            return visitor.visit_seq(TwoShot(Some(self.0), false, PhantomData));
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

/// Borrowed view of a [`Held`] tree for [`TwoShot`]'s first attempt so a
/// structured variant can be tried without cloning or double-buffering.
struct RefHeld<'a, 'de, E>(&'a Held<'de>, PhantomData<E>);

impl<'a, 'de, E: de::Error> IntoDeserializer<'de, E> for &'a Held<'de> {
    type Deserializer = RefHeld<'a, 'de, E>;

    fn into_deserializer(self) -> Self::Deserializer {
        RefHeld(self, PhantomData)
    }
}

impl<'de, E: de::Error> Deserializer<'de> for RefHeld<'_, 'de, E> {
    type Error = E;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        match self.0 {
            Held::Null => visitor.visit_unit(),
            &Held::Bool(v) => visitor.visit_bool(v),
            &Held::U64(v) => visitor.visit_u64(v),
            &Held::I64(v) => visitor.visit_i64(v),
            &Held::F64(v) => visitor.visit_f64(v),
            &Held::Str(Cow::Borrowed(v)) => visitor.visit_borrowed_str(v),
            Held::Str(Cow::Owned(v)) => visitor.visit_str(v),
            Held::Seq(items) => {
                let mut items = SeqDeserializer::<_, E>::new(items.iter());
                let value = visitor.visit_seq(&mut items)?;
                items.end()?;
                Ok(value)
            }
            Held::Map(entries) => {
                let mut entries =
                    MapDeserializer::<_, E>::new(entries.iter().map(|(k, v)| (k.as_ref(), v)));
                let value = visitor.visit_map(&mut entries)?;
                entries.end()?;
                Ok(value)
            }
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        if matches!(self.0, Held::Null) {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, E> {
        visitor.visit_unit()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct seq tuple tuple_struct
        map struct enum identifier
    }
}

const HELD_LOGPROBS_TOKEN: &str = "$kind_read::held_logprobs";

/// Keeps `Option`'s missing-field and sequence-length rules for
/// `Option<ChatLogProbs>` while avoiding double-buffering pre-tag [`Held`].
pub(crate) struct DirectLogProbs(pub(crate) crate::common::ChatLogProbs);

impl<'de> Deserialize<'de> for DirectLogProbs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_newtype_struct(HELD_LOGPROBS_TOKEN, LogProbsVisitor)
    }
}

pub(crate) trait UnwrapField<T> {
    fn unwrap_field(self) -> T;
}

impl<T> UnwrapField<T> for T {
    fn unwrap_field(self) -> T {
        self
    }
}

impl UnwrapField<Option<crate::common::ChatLogProbs>> for Option<DirectLogProbs> {
    fn unwrap_field(self) -> Option<crate::common::ChatLogProbs> {
        self.map(|v| v.0)
    }
}

/// `ChatLogProbs::Detailed`'s fields and serde attributes, read from a held
/// map; an attribute change on either side must be made on both.
#[derive(Deserialize)]
struct DetailedLogProbs {
    #[serde(default)]
    content: Option<Vec<crate::common::ChatLogProbsContent>>,
    #[serde(default)]
    refusal: Option<Vec<crate::common::ChatLogProbsContent>>,
}

struct LogProbsVisitor;

impl<'de> Visitor<'de> for LogProbsVisitor {
    type Value = DirectLogProbs;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("chat logprobs")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        crate::common::ChatLogProbs::deserialize(d).map(DirectLogProbs)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        if let Some(d) = seq.next_element::<DetailedLogProbs>()? {
            return Ok(DirectLogProbs(crate::common::ChatLogProbs::Detailed {
                content: d.content,
                refusal: d.refusal,
            }));
        }
        let raw = seq
            .next_element::<serde_json::Value>()?
            .ok_or_else(other_kind)?;
        Ok(DirectLogProbs(crate::common::ChatLogProbs::Raw(raw)))
    }
}

struct TwoShot<'de, E>(Option<Held<'de>>, bool, PhantomData<E>);

impl<'de, E: de::Error> SeqAccess<'de> for TwoShot<'de, E> {
    type Error = E;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, E> {
        let Some(held) = self.0.as_ref() else {
            return Ok(None);
        };
        if !self.1 {
            self.1 = true;
            // `ChatLogProbs::Detailed` is an untagged struct variant, which
            // serde matches only on maps (arrays fall through to `Raw`).
            if !matches!(held, Held::Map(_)) {
                return Ok(None);
            }
            return match seed.deserialize(RefHeld(held, PhantomData::<E>)) {
                Ok(value) => {
                    self.0 = None;
                    Ok(Some(value))
                }
                Err(_) => Ok(None),
            };
        }
        seed.deserialize(Replayed(self.0.take().unwrap_or_default(), PhantomData))
            .map(Some)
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
        deserialize_option deserialize_seq deserialize_map
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(UnitOrEmptyMap)?;
        visitor.visit_unit()
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(StrictIdentifier(Strict(visitor)))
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
        _: &'static str,
        _: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(StrictEnum(visitor))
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

/// Accepts string or `u64` identifiers inside an internally tagged variant,
/// matching serde's `ContentDeserializer::deserialize_identifier`.
struct StrictIdentifier<V>(V);

impl<'de, V: Visitor<'de>> Visitor<'de> for StrictIdentifier<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<V::Value, E> {
        self.0.visit_str(v)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<V::Value, E> {
        self.0.visit_u64(v)
    }
}

/// Reads an externally tagged enum from strings or single-entry maps, accepting
/// `{}` beside `null` for a unit variant as serde's `ContentDeserializer` does.
struct StrictEnum<V>(V);

impl<'de, V: Visitor<'de>> Visitor<'de> for StrictEnum<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<V::Value, E> {
        self.0.visit_enum(StrDeserializer::new(v))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<V::Value, A::Error> {
        let value = self
            .0
            .visit_enum(MapAccessDeserializer::new(Strict(&mut map)))?;
        if map.next_key::<de::IgnoredAny>()?.is_some() {
            return Err(other_kind());
        }
        Ok(value)
    }
}

/// Accepts `null` or `{}` for a unit variant inside an internally tagged enum.
struct UnitOrEmptyMap;

impl<'de> Visitor<'de> for UnitOrEmptyMap {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("unit")
    }

    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        if map.next_key::<de::IgnoredAny>()?.is_some() {
            return Err(de::Error::invalid_type(de::Unexpected::Map, &self));
        }
        Ok(())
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

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<(), E> {
        Ok(())
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<(), E> {
        Ok(())
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<(), E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(Checked)
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(Checked)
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

/// Read from the text a list grows by doubling, where the derived read sizes it from its tree.
struct Fitted<T>(PhantomData<T>);

pub(crate) fn fitted<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Vec<T>>, D::Error> {
    deserializer.deserialize_option(Fitted(PhantomData))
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
        let mut items = Vec::with_capacity(cautious_capacity::<T>(seq.size_hint()));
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

pub(crate) struct MapOnly<T>(pub(crate) T);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for MapOnly<D> {
    type Error = D::Error;

    #[inline]
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(MapOnly(visitor))
    }

    #[inline]
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

impl<'de, V: Visitor<'de>> Visitor<'de> for MapOnly<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.0.expecting(f)
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.0.visit_map(map)
    }
}

/// Field attributes may not stand behind `cfg_attr` or come from another macro as a fragment, since
/// either could hide a serde attribute; `Self` in a field's type would mean the per-variant struct.
/// A variant carrying `#[kind_read(via = <fn>)]` (at most one) skips the generated struct and
/// dispatches [`ByKind::push_of_kind`] through `<fn>(MapOnly(rest))` (map form only), leaving
/// field parity and [`fitted`] to `<fn>`.
macro_rules! by_kind {
    (@key #[serde(tag = $key:literal)] $($more:tt)*) => { $key };
    (@key #[$($other:tt)*] $($more:tt)*) => { $crate::kind_read::by_kind!(@key $($more)*) };
    (@known #[doc = $doc:literal] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[derive($($derive:tt)*)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde_with::skip_serializing_none] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(tag = $key:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(rename_all = $case:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known #[serde(rename = $name:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@known $($more)*); };
    (@known) => {};
    (@vknown #[doc = $doc:literal] $($more:tt)*) => { $crate::kind_read::by_kind!(@vknown $($more)*); };
    (@vknown #[serde(rename = $name:literal)] $($more:tt)*) => { $crate::kind_read::by_kind!(@vknown $($more)*); };
    (@vknown) => {};
    (@kind [$($kattr:tt)*] [$($variants:tt)*] #[serde(rename_all = $case:literal)] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@kind [$($kattr)* #[serde(rename_all = $case)]] [$($variants)*] $($more)*);
    };
    (@kind [$($kattr:tt)*] [$($variants:tt)*] #[$($other:tt)*] $($more:tt)*) => {
        $crate::kind_read::by_kind!(@kind [$($kattr)*] [$($variants)*] $($more)*);
    };
    (@kind [$($kattr:tt)*] [$($variants:tt)*]) => {
        #[derive(serde::Deserialize)]
        #[serde(variant_identifier)]
        $($kattr)*
        pub(crate) enum __ByKindKind {
            $($variants)*
        }
    };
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
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] $field:ident : Option<ChatLogProbs>, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx
            [$($done)* $($keep)* $field: Option<crate::kind_read::DirectLogProbs>,]
            [$($names)* $field] [] $($more)*)
    };
    (@f $ctx:tt [$($done:tt)*] [$($names:ident)*] [$($keep:tt)*] $field:ident : $fty:ty, $($more:tt)*) => {
        $crate::kind_read::by_kind!(@f $ctx [$($done)* $($keep)* $field: $fty,] [$($names)* $field] [] $($more)*)
    };
    (@f ($name:ident $variant:ident $rest:ident $out:ident) [$($done:tt)*] [$($names:ident)*] []) => {{
        #[derive(serde::Deserialize)]
        struct __ByKindFields {
            $($done)*
        }
        let fields = <__ByKindFields as serde::Deserialize>::deserialize($rest)?;
        $crate::kind_read::Sink::push($out, $name::$variant { $($names: $crate::kind_read::UnwrapField::unwrap_field(fields.$names)),* });
        Ok(())
    }};
    (@v $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@emit $emeta $vis $name [$($ev)*] [$($kv)*] [$($vcheck)*] [$($arms)*]);
    };
    (@v $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $(#[$($vmeta:tt)*])* $variant:ident { $($body:tt)* } $(, $($more:tt)*)?
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            [$($ev)*] [$($kv)*] [$($vcheck)*] [$($arms)*]
            $variant { $($body)* } [] [] [$(#[$($vmeta)*])*] [$($($more)*)?]
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        $ev:tt $kv:tt $vcheck:tt $arms:tt
        $variant:ident $body:tt [$($kept:tt)*] []
        [#[kind_read(via = $reader:path)] $($rest:tt)*] $more:tt
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            $ev $kv $vcheck $arms
            $variant $body [$($kept)*] [$reader] [$($rest)*] $more
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        $ev:tt $kv:tt $vcheck:tt $arms:tt
        $variant:ident $body:tt [$($kept:tt)*] $via:tt
        [#[$($attr:tt)*] $($rest:tt)*] $more:tt
    ) => {
        $crate::kind_read::by_kind!(@vm $emeta $vis $name
            $ev $kv $vcheck $arms
            $variant $body [$($kept)* #[$($attr)*]] $via [$($rest)*] $more
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $variant:ident { $($body:tt)* } [$($kept:tt)*] [$reader:path] [] [$($more:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@v $emeta $vis $name
            [$($ev)* $($kept)* $variant { $($body)* },]
            [$($kv)* $($kept)* $variant,]
            [$($vcheck)* [$($kept)*]]
            [$($arms)* (via $variant $reader)]
            $($more)*
        );
    };
    (@vm $emeta:tt $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$($vcheck:tt)*] [$($arms:tt)*]
        $variant:ident { $($body:tt)* } [$($kept:tt)*] [] [] [$($more:tt)*]
    ) => {
        $crate::kind_read::by_kind!(@v $emeta $vis $name
            [$($ev)* $($kept)* $variant { $($body)* },]
            [$($kv)* $($kept)* $variant,]
            [$($vcheck)* [$($kept)*]]
            [$($arms)* (gen $variant { $($body)* })]
            $($more)*
        );
    };
    (@arm $name:ident $rest:ident $out:ident (via $variant:ident $reader:path)) => {{
        let item = $reader($crate::kind_read::MapOnly($rest))?;
        $crate::kind_read::Sink::push($out, item);
        Ok(())
    }};
    (@arm $name:ident $rest:ident $out:ident (gen $variant:ident { $($body:tt)* })) => {
        $crate::kind_read::by_kind!(@f ($name $variant $rest $out) [] [] [] $($body)*)
    };
    (@emit [$(#[$($emeta:tt)*])*] $vis:vis $name:ident
        [$($ev:tt)*] [$($kv:tt)*] [$([$($vcheck:tt)*])*] [$(($kind:ident $av:ident $($adata:tt)*))*]
    ) => {
        #[derive(serde::Deserialize)]
        $(#[$($emeta)*])*
        $vis enum $name {
            $($ev)*
        }

        const _: () = {
            $crate::kind_read::by_kind!(@known $(#[$($emeta)*])*);
            $( $crate::kind_read::by_kind!(@vknown $($vcheck)*); )*

            // A field's type is named again inside `push_of_kind`, where these items
            // are in scope too: they carry names no type of a caller has.
            $crate::kind_read::by_kind!(@kind [] [$($kv)*] $(#[$($emeta)*])*);

            impl $crate::kind_read::ByKind for $name {
                const KEY: &'static str = $crate::kind_read::by_kind!(@key $(#[$($emeta)*])*);
                const EXPECTING: &'static str = concat!("internally tagged enum ", stringify!($name));
                type Kind = __ByKindKind;

                fn push_of_kind<'de, __D: serde::Deserializer<'de>, __S: $crate::kind_read::Sink<Self>>(
                    kind: __ByKindKind,
                    rest: __D,
                    out: &mut __S,
                ) -> ::std::result::Result<(), __D::Error> {
                    match kind {
                        $( __ByKindKind::$av => $crate::kind_read::by_kind!(@arm $name rest out ($kind $av $($adata)*)), )*
                    }
                }
            }
        };
    };
    (
        $(#[$($emeta:tt)*])*
        $vis:vis enum $name:ident {
            $($variants:tt)*
        }
    ) => {
        $crate::kind_read::by_kind!(@v [$(#[$($emeta)*])*] $vis $name [] [] [] [] $($variants)*);
    };
}
pub(crate) use by_kind;

#[cfg(all(test, feature = "axum"))]
mod tests {
    use super::direct;
    use crate::chat::ChatCompletionRequest;

    /// The texts of two refusals may differ in place: the parse that words a refusal for a client
    /// runs the derived road.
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
            r#"{"role":"system","content":"x","tools":[{"type":"function","function":{"name":"f"}}],"zz":1}"#,
            r#"{"tools":[{"type":"function","function":{"name":"f"}}],"role":"system","content":"x"}"#,
            r#"{"role":"system","content":"x","tools":null}"#,
            r#"{"role":"user","content":"x","tools":null,"zz":1}"#,
            r#"{"role":"developer","content":"rules","tools":[{"type":"function","function":{"name":"f"}}]}"#,
            r#"{"tools":7,"role":"developer","content":"rules"}"#,
            r#"{"role":"developer","content":"rules","tools":null}"#,
            r#"{"role":"assistant","reasoning_content":"why"}"#,
            r#"{"role":"assistant","reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"","reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"why","reasoning":""}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning":"why"}"#,
            r#"{"role":"assistant","reasoning_content":"why","reasoning":null}"#,
            r#"{"role":"assistant","reasoning_content":"","reasoning":""}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning":null,"tools":null}"#,
            r#"{"reasoning_content":"why","tools":{"k":1},"zz":2,"role":"assistant","content":"a"}"#,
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
            r#"{"role":"system","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"user","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"user","content":"x","tools":null,"tools":1}"#,
            r#"{"role":"developer","content":"x","tools":1,"tools":2}"#,
            r#"{"role":"assistant","tools":1,"tools":2}"#,
            r#"{"role":"assistant","reasoning_content":"a","reasoning_content":"a"}"#,
            r#"{"role":"assistant","reasoning_content":null,"reasoning_content":"a"}"#,
            r#"{"role":"assistant","reasoning":"a","reasoning":"a"}"#,
            r#"{"role":"assistant","reasoning_content":5}"#,
            r#"{"role":"assistant","reasoning":5}"#,
            r#"{"role":"user","content":"x","zz":"\udc00"}"#,
            r#"{"role":"system","content":"x","zz":"\udc00"}"#,
            r#"{"role":"assistant","content":"x","zz":"\udc00"}"#,
            r#"["system","x"]"#,
            r#"["system","hi",null]"#,
            r#"["system","hi",null,null]"#,
            r#"["system","",null,[{"type":"function","function":{"name":"f"}}]]"#,
            r#"["user","hi",null,null]"#,
            r#"["assistant","x"]"#,
            r#"["assistant","hi",null,null,null,null]"#,
            r#"["assistant","hi",null,null,null,null,null,null,null,null]"#,
            r#"["developer","x"]"#,
            r#"["developer","hi",null]"#,
            r#"["developer","hi",null,null]"#,
            r#"{"role":"assistant","content":"a","content":"b"}"#,
            r#"{"role":"assistant","refusal":"a","refusal":null}"#,
            r#"{"name":"a","role":"assistant","name":"b"}"#,
            r#"{"role":"assistant","audio":{"id":"a"},"audio":{"id":"b"}}"#,
            r#"{"function_call":{"name":"f","arguments":"{}"},"role":"assistant","function_call":null}"#,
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

    #[tokio::test]
    async fn chat_via_array_forms_are_refused_as_the_derive_refuses_them() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::validated::ValidatedJson;

        let array_messages = [
            r#"["system","hi",null]"#,
            r#"["system","hi",null,null]"#,
            r#"["system","",null,[{"type":"function","function":{"name":"f"}}]]"#,
            r#"["user","hi",null,null]"#,
            r#"["developer","hi",null]"#,
            r#"["developer","hi",null,null]"#,
            r#"["assistant","hi",null,null,null,null]"#,
            r#"["assistant","hi",null,null,null,null,null,null,null,null]"#,
        ];

        let extract = |body: String, content_type: &'static str| async move {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<ChatCompletionRequest>::from_request(request, &()).await {
                Ok(_) => Ok(()),
                Err(response) => {
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .expect("error body reads");
                    Err((status, bytes.to_vec()))
                }
            }
        };

        for message in array_messages {
            let body = format!(r#"{{"model":"m","messages":[{message}]}}"#);
            assert!(
                serde_json::from_str::<ChatCompletionRequest>(&body).is_err(),
                "derived ChatMessage should refuse {message}"
            );
            assert!(
                direct::<ChatCompletionRequest, _>(|| {
                    serde_json::from_str::<ChatCompletionRequest>(&body)
                })
                .is_err(),
                "direct road should refuse {message}"
            );
            let via_direct = extract(body.clone(), "application/json").await;
            let via_stock = extract(body.clone(), "application/problem+json").await;
            assert!(via_stock.is_err(), "stock road should refuse {message}");
            assert_eq!(
                via_direct, via_stock,
                "entry-check refusal differs: {message}"
            );
        }
    }

    crate::kind_read::by_kind! {
    #[derive(Debug, PartialEq)]
    #[serde(tag = "kind")]
    #[serde(rename_all = "snake_case")]
    enum Wrapped {
        #[serde(rename = "numbers")]
        Numbers {
            #[serde{alias = "ids"}]
            list: Vec<u32>,
        },
        SnakeCase {
            value: String,
        },
    }
    }

    #[test]
    fn a_wrapped_type_is_read_by_its_kind() {
        use serde::de::DeserializeSeed;

        let body = r#"{"ids":[1,2],"kind":"numbers"}"#;
        let mut items: Vec<Wrapped> = Vec::new();
        let mut before = None;
        let read = super::Item {
            items: &mut items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(body));
        assert!(read.is_ok());
        assert_eq!(items, vec![Wrapped::Numbers { list: vec![1, 2] }]);

        let snake = r#"{"value":"ok","kind":"snake_case"}"#;
        let mut snake_items: Vec<Wrapped> = Vec::new();
        let read = super::Item {
            items: &mut snake_items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .deserialize(&mut serde_json::Deserializer::from_str(snake));
        assert!(read.is_ok());
        assert_eq!(
            snake_items,
            vec![Wrapped::SnakeCase {
                value: "ok".to_string()
            }]
        );
    }

    /// Mixed kind-first, kind-late, escaped-key, and empty lists match the
    /// derived read when the lazy `before` buffer is reused across items.
    #[test]
    fn mixed_order_and_escaped_keys_match_derived_read() {
        let cases = [
            (r#"{"model":"m","messages":[]}"#, true),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"a"},{"content":"b","role":"assistant"},{"role":"user","\u0063ontent":"c"},{"\u0063ontent":"d","\u0072ole":"user"}]}"#,
                true,
            ),
            (
                r#"{"model":"m","messages":[{"\u0072ole":"user","content":"a"},{"role":"user","content":"b","\u0072ole":"user"}]}"#,
                false,
            ),
            (
                r#"{"model":"m","messages":[{"content":"a","role":"user","role":"user"}]}"#,
                false,
            ),
        ];
        for (body, accepted) in cases {
            let direct_res = direct::<ChatCompletionRequest, _>(|| {
                serde_json::from_str::<ChatCompletionRequest>(body)
            });
            let derived_res = serde_json::from_str::<ChatCompletionRequest>(body);
            assert_eq!(derived_res.is_ok(), accepted, "{body}");
            assert_eq!(direct_res.is_ok(), accepted, "{body}");
            if let (Ok(d), Ok(s)) = (direct_res, derived_res) {
                assert_eq!(format!("{:?}", d.messages), format!("{:?}", s.messages));
            }
        }
    }

    /// Responses content-part and reasoning-element shapes, read by both
    /// roads: the same value in one direct pass on accepted bodies, and the
    /// same entry-check status and error envelope on every refused body.
    #[tokio::test]
    async fn responses_parts_and_reasoning_read_as_the_derive_reads_them() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::{responses::ResponsesRequest, validated::ValidatedJson};

        let good_parts = [
            r#"{"type":"input_text","text":"hi"}"#,
            r#"{"text":"hi","type":"input_text"}"#,
            r#"{"\u0074ype":"\u0069nput_text","\u0074ext":"hi"}"#,
            r#"{"type":"input_text","text":"hi","extra":[1,{"k":true}]}"#,
            r#"{"extra":{"a":null},"text":"hi","type":"input_text"}"#,
            r#"["input_text","hi"]"#,
            r#"{"type":"output_text","text":"done"}"#,
            r#"{"type":"output_text","text":"done","annotations":[{"type":"file_citation","file_id":"f1","filename":"a.txt","index":0},{"type":"url_citation","url":"https://example.com","title":"t","start_index":0,"end_index":4},{"type":"container_file_citation","container_id":"c1","file_id":"f2","filename":"b.txt","start_index":0,"end_index":1},{"type":"file_path","file_id":"f3","index":2}],"logprobs":{"content":[{"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[{"token":"a","logprob":-0.5,"bytes":null}]}]}}"#,
            r#"{"annotations":[{"type":"file_path","file_id":"f3","index":2}],"logprobs":{"content":[{"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[]}]},"text":"done","type":"output_text"}"#,
            r#"{"type":"output_text","text":"done","annotations":[{"type":0,"file_id":"f1","filename":"a.txt","index":0},{"type":1,"url":"https://example.com","title":"t","start_index":0,"end_index":4},{"type":2,"container_id":"c1","file_id":"f2","filename":"b.txt","start_index":0,"end_index":1},{"type":3,"file_id":"f3","index":2}]}"#,
            r#"{"annotations":[{"file_id":"f1","filename":"a.txt","index":0,"type":0},{"file_id":"f3","index":2,"type":3}],"text":"done","type":"output_text"}"#,
            r#"{"type":"output_text","text":"done","annotations":[[3,"f1",2]]}"#,
            r#"{"annotations":[[3,"f1",2]],"text":"done","type":"output_text"}"#,
            r#"["output_text","done",[{"type":3,"file_id":"f1","index":2}],null]"#,
            r#"{"logprobs":{"content":[["a",-0.5,null,[]]]},"text":"seq_lp","type":"output_text"}"#,
            r#"{"logprobs":{"content":"not_a_list","n":18446744073709551615,"neg":-9223372036854775808,"f":-0.0},"text":"raw_obj","type":"output_text"}"#,
            r#"{"logprobs":{"\u0063ontent":[]},"text":"esc_lp","type":"output_text"}"#,
            r#"{"logprobs":[1,2,3],"text":"raw","type":"output_text"}"#,
            r#"{"logprobs":[],"text":"raw_empty","type":"output_text"}"#,
            r#"{"logprobs":[null],"text":"raw_null","type":"output_text"}"#,
            r#"{"logprobs":[null,null],"text":"raw_nulls","type":"output_text"}"#,
            r#"{"logprobs":[[],[]],"text":"raw_nested","type":"output_text"}"#,
            r#"{"logprobs":[[["a",-0.5,[97],[["b",-1.0,null]]]],null],"text":"raw_tuple","type":"output_text"}"#,
            r#"{"logprobs":null,"text":"none","type":"output_text"}"#,
            r#"["output_text","done",[],null]"#,
            r#"{"type":"input_image"}"#,
            r#"{"type":"input_image","image_url":"https://example.com/a.png","detail":"auto"}"#,
            r#"{"detail":"original","file_id":"file_1","image_url":null,"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"low":null}}"#,
            r#"{"detail":{"high":null},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":{}}}"#,
            r#"{"detail":{"\u0061uto":{}},"type":"input_image"}"#,
            r#"{"detail":null,"type":"input_image"}"#,
            r#"["input_image","low",null,"https://example.com/a.png"]"#,
            r#"{"type":"input_file"}"#,
            r#"{"type":"input_file","detail":"high","file_data":"AA==","file_id":"f1","file_url":"https://example.com/f.pdf","filename":"f.pdf"}"#,
            r#"{"detail":"low","filename":"f.pdf","type":"input_file"}"#,
            r#"{"type":"input_file","detail":{"auto":{}}}"#,
            r#"{"detail":{"high":{}},"type":"input_file"}"#,
            r#"{"detail":null,"type":"input_file"}"#,
            r#"{"type":"refusal","refusal":"cannot comply"}"#,
            r#"{"refusal":"cannot comply","type":"refusal"}"#,
            r#"["refusal","cannot comply"]"#,
        ];
        let bad_parts = [
            r"{}",
            r#"{"text":"hi"}"#,
            r#"{"type":"input_video","text":"hi"}"#,
            r#"{"text":"hi","type":"input_video"}"#,
            r#"{"type":null,"text":"hi"}"#,
            r#"{"type":7,"text":"hi"}"#,
            r#"{"type":"input_text"}"#,
            r#"{"type":"input_text","text":5}"#,
            r#"{"text":5,"type":"input_text"}"#,
            r#"{"type":"input_text","text":"a","text":"b"}"#,
            r#"{"type":"input_text","type":"input_image","text":"a"}"#,
            r#"{"type":"output_text"}"#,
            r#"{"type":"output_text","text":"hi","annotations":null}"#,
            r#"{"annotations":null,"text":"hi","type":"output_text"}"#,
            r#"{"type":"output_text","text":"hi","annotations":[{"type":"file_citation","index":0}]}"#,
            r#"{"annotations":[{"type":"file_citation","index":0}],"text":"hi","type":"output_text"}"#,
            r#"{"type":"input_image","detail":"LOW"}"#,
            r#"{"detail":"LOW","type":"input_image"}"#,
            r#"{"type":"input_image","detail":0}"#,
            r#"{"detail":0,"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{}}"#,
            r#"{"detail":{},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":{"x":1}}}"#,
            r#"{"detail":{"auto":{"x":1}},"type":"input_image"}"#,
            r#"{"type":"input_image","detail":{"auto":null,"low":null}}"#,
            r#"{"detail":{"auto":null,"low":null},"type":"input_image"}"#,
            r#"{"type":"input_file","detail":"original"}"#,
            r#"{"detail":"original","type":"input_file"}"#,
            r#"{"type":"refusal"}"#,
            r#"{"type":"refusal","refusal":5}"#,
            r"5",
            r#""hi""#,
            r"null",
            r"[]",
            r#"["input_text"]"#,
            r#"["output_text","done"]"#,
        ];

        let mut good_bodies: Vec<String> = Vec::new();
        let mut bad_bodies: Vec<String> = Vec::new();
        for part in good_parts {
            // SimpleInputMessage (content_parts), TaggedItem::Message (list),
            // untagged fallback SimpleInputMessage and FunctionCallOutput (StringOrContentParts).
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":"msg_1","role":"assistant","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":1,"role":"user","content":[{part}]}}]}}"#
            ));
            good_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"function_call_output","call_id":"c1","output":[{part}]}}]}}"#
            ));
        }
        for part in bad_parts {
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{part}]}}]}}"#
            ));
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"message","id":"msg_1","role":"assistant","content":[{part}]}}]}}"#
            ));
            bad_bodies.push(format!(
                r#"{{"model":"m","input":[{{"type":"function_call_output","call_id":"c1","output":[{part}]}}]}}"#
            ));
        }
        for item in [
            r#"{"type":"reasoning","summary":[{"type":"summary_text","text":"s"}],"content":[{"type":"reasoning_text","text":"r"}]}"#,
            r#"{"type":"reasoning","summary":[{"text":"s","type":"summary_text","extra":1}],"content":[{"text":"r","type":"reasoning_text","extra":2}]}"#,
            r#"{"type":"reasoning","summary":[["summary_text","s"]],"content":[["reasoning_text","r"]]}"#,
            r#"{"type":"reasoning","summary":null,"content":null}"#,
            r#"{"type":"reasoning","summary":[],"content":[]}"#,
            r#"{"type":"reasoning"}"#,
            // Items that fall through into serde's Content buffer accept variant index 0.
            r#"{"type":"function_call_output","call_id":"c1","output":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"function_call_output","call_id":"c1","output":[{"text":"ok","type":0}]}"#,
            r#"{"type":"message","id":"msg_1","role":"assistant","content":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"message","id":1,"role":"user","content":[{"type":0,"text":"ok"}]}"#,
        ] {
            good_bodies.push(format!(r#"{{"model":"m","input":[{item}]}}"#));
        }
        for item in [
            r#"{"type":"message","role":"user","content":[{"type":0,"text":"ok"}]}"#,
            r#"{"type":"message","role":"user","content":[[0,"ok",[],null]]}"#,
            r#"{"type":"message","role":"user","content":[["input_text"]]}"#,
            r#"{"type":"reasoning","summary":[["summary_text"]]}"#,
            r#"{"type":"reasoning","content":[["reasoning_text"]]}"#,
            r#"{"type":"message","role":"user","content":[{"type":"output_text","text":"hi","annotations":[{"type":9,"file_id":"f1","index":0}]}]}"#,
            r#"{"type":"reasoning","summary":[{}]}"#,
            r#"{"type":"reasoning","summary":[{"type":"other","text":"s"}]}"#,
            r#"{"type":"reasoning","summary":[{"type":"summary_text"}]}"#,
            r#"{"type":"reasoning","summary":[{"text":5,"type":"summary_text"}]}"#,
            r#"{"type":"reasoning","summary":"bad"}"#,
            r#"{"type":"reasoning","content":[{}]}"#,
            r#"{"type":"reasoning","content":[{"type":"other","text":"r"}]}"#,
            r#"{"type":"reasoning","content":[{"type":"reasoning_text"}]}"#,
            r#"{"type":"reasoning","content":[{"text":5,"type":"reasoning_text"}]}"#,
            r#"{"type":"reasoning","content":5}"#,
        ] {
            bad_bodies.push(format!(r#"{{"model":"m","input":[{item}]}}"#));
        }

        let read = |body: &str, direct_road: bool| {
            let parse = || serde_json::from_str::<ResponsesRequest>(body);
            let parsed = if direct_road {
                direct::<ResponsesRequest, _>(parse)
            } else {
                parse()
            };
            parsed
                .map(|request| format!("{:?}", request.input))
                .map_err(|e| e.to_string())
        };
        let extract = |body: String, content_type: &'static str| async move {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", content_type)
                .body(Body::from(body))
                .expect("request builds");
            match ValidatedJson::<ResponsesRequest>::from_request(request, &()).await {
                Ok(ValidatedJson(req)) => Ok(format!("{:?}", req.input)),
                Err(response) => {
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .expect("error body reads");
                    Err((status, bytes.to_vec()))
                }
            }
        };

        let mut misplaced = Vec::new();
        for body in &good_bodies {
            let (direct_res, derived_res) = (read(body, true), read(body, false));
            if derived_res.is_err() {
                misplaced.push(format!("the derive refuses {body}: {derived_res:?}"));
            }
            assert_eq!(direct_res, derived_res, "{body}");
        }
        for body in &bad_bodies {
            let (direct_res, derived_res) = (read(body, true), read(body, false));
            if derived_res.is_ok() {
                misplaced.push(format!("the derive accepts {body}"));
            }
            assert_eq!(direct_res.is_ok(), derived_res.is_ok(), "{body}");
            let via_direct = extract(body.clone(), "application/json").await;
            let via_stock = extract(body.clone(), "application/problem+json").await;
            assert_eq!(via_direct, via_stock, "entry-check refusal differs: {body}");
        }
        assert!(misplaced.is_empty(), "in the wrong list: {misplaced:#?}");
    }

    #[tokio::test]
    async fn slice_preallocates_exact_capacity_for_short_and_multi_part_inputs() {
        use axum::{body::Body, extract::FromRequest, http::Request};

        use crate::{
            responses::{
                ResponseContentPart, ResponseInput, ResponseInputOutputItem, ResponsesRequest,
                StringOrContentParts,
            },
            validated::ValidatedJson,
        };

        for count in [1usize, 2, 3, 5, 16, 128] {
            let values: Vec<serde_json::Value> = (0..count)
                .map(|i| serde_json::json!({"type": "input_text", "text": format!("p{i}")}))
                .collect();
            let direct_parts: Vec<ResponseContentPart> =
                super::slice(&values).expect("slice parses");
            assert_eq!(direct_parts.len(), count);
            assert_eq!(
                direct_parts.capacity(),
                count,
                "slice capacity should be exact for {count} parts"
            );

            let parts_json = serde_json::to_string(&values).expect("parts serialize");
            let body = format!(
                r#"{{"model":"m","input":[{{"type":"message","role":"user","content":{parts_json}}}]}}"#
            );
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request builds");
            let ValidatedJson(req) = ValidatedJson::<ResponsesRequest>::from_request(request, &())
                .await
                .expect("validated request parses");
            let ResponseInput::Items(items) = req.input else {
                panic!("expected items");
            };
            let [ResponseInputOutputItem::SimpleInputMessage {
                content: StringOrContentParts::Array(parts),
                ..
            }] = items.as_slice()
            else {
                panic!("expected SimpleInputMessage::Array");
            };
            assert_eq!(parts.len(), count);
            assert_eq!(
                parts.capacity(),
                count,
                "ValidatedJson SimpleInputMessage capacity should be exact for {count} parts"
            );
        }
    }

    #[test]
    fn collect_before_caps_preallocation_at_cautious_capacity() {
        use std::borrow::Cow;

        use serde::de::{
            value::{Error as ValError, StrDeserializer},
            DeserializeSeed, MapAccess, Visitor,
        };

        struct OversizedHintMap {
            step: u8,
        }

        impl<'de> MapAccess<'de> for OversizedHintMap {
            type Error = ValError;

            fn size_hint(&self) -> Option<usize> {
                Some(usize::MAX)
            }

            fn next_key_seed<K: DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                let key = match self.step {
                    0 => "value",
                    1 => "kind",
                    _ => return Ok(None),
                };
                self.step += 1;
                seed.deserialize(StrDeserializer::new(key)).map(Some)
            }

            fn next_value_seed<V: DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                let value = match self.step {
                    1 => "ok",
                    2 => "snake_case",
                    _ => return Err(serde::de::Error::custom("unexpected value step")),
                };
                seed.deserialize(StrDeserializer::new(value))
            }
        }

        let mut items: Vec<Wrapped> = Vec::new();
        let mut before = None;
        super::Item {
            items: &mut items,
            before: &mut before,
            of: std::marker::PhantomData,
        }
        .visit_map(OversizedHintMap { step: 0 })
        .expect("map parses");
        assert_eq!(
            items,
            vec![Wrapped::SnakeCase {
                value: "ok".to_string()
            }]
        );
        let cap = before.expect("before buffer allocated").capacity();
        let max_cap = super::cautious_capacity::<(Cow<'_, str>, super::Held<'_>)>(Some(usize::MAX));
        assert_eq!(
            cap, max_cap,
            "collect_before must cap preallocation at cautious_capacity, not want + 1"
        );
    }

    /// `DirectGuard` turns direct reading on for `ChatCompletionRequest` and
    /// `ResponsesRequest`, turns it off for nested other types, and restores
    /// the prior setting on both normal drop and panic unwind.
    #[test]
    fn direct_guard_restores_switch_on_drop_nesting_and_unwind() {
        assert!(!super::DIRECT.get());
        {
            let guard = super::enter_direct::<crate::responses::ResponsesRequest>();
            assert!(super::DIRECT.get());
            drop(guard);
        }
        assert!(!super::DIRECT.get());
        {
            let outer = super::enter_direct::<ChatCompletionRequest>();
            assert!(super::DIRECT.get());
            {
                let inner = super::enter_direct::<String>();
                assert!(!super::DIRECT.get());
                drop(inner);
            }
            assert!(super::DIRECT.get());
            let nested_unwind = std::panic::catch_unwind(|| {
                let _inner = super::enter_direct::<String>();
                assert!(!super::DIRECT.get());
                panic!("unwind inside nested guard");
            });
            let Err(payload) = nested_unwind;
            assert_eq!(
                payload.downcast_ref::<&str>(),
                Some(&"unwind inside nested guard"),
                "closure must reach its planned panic so the inner assertion held"
            );
            assert!(super::DIRECT.get());
            drop(outer);
        }
        assert!(!super::DIRECT.get());

        let unwind = std::panic::catch_unwind(|| {
            let _guard = super::enter_direct::<ChatCompletionRequest>();
            assert!(super::DIRECT.get());
            panic!("unwind inside chat guard");
        });
        let Err(payload) = unwind;
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"unwind inside chat guard"),
            "closure must reach its planned panic so the inner assertion held"
        );
        assert!(!super::DIRECT.get());
    }

    #[test]
    fn rejected_sequence_item_with_trailing_elements_does_not_grow_output_vec() {
        use std::marker::PhantomData;

        use serde::de::DeserializeSeed;

        use crate::chat::ChatMessage;

        let mut items: Vec<ChatMessage> = Vec::new();
        let mut before = None;
        let mut de = serde_json::Deserializer::from_str(r#"["tool","result","c1","more"]"#);
        let err = super::Item {
            items: &mut items,
            before: &mut before,
            of: PhantomData,
        }
        .deserialize(&mut de)
        .expect_err("trailing sequence element must be refused");
        assert!(!err.to_string().is_empty());
        assert!(items.is_empty());
        assert_eq!(items.capacity(), 0);
    }
}
