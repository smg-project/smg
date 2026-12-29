use std::{
    borrow::Cow,
    cell::Cell,
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock},
};

use indexmap::IndexMap;
use serde::{
    de::{
        self,
        value::{MapDeserializer, SeqAccessDeserializer},
        DeserializeSeed, SeqAccess, Visitor,
    },
    ser::SerializeStruct,
    Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Value};
use validator;

use crate::{
    kind_read::{is_direct, Held, Hold, KEY as Key},
    strict_value::StrictValue,
};

/// A typed request as a `Value` whose `f32` fields print as the shortest
/// decimal that round-trips the parsed value. `serde_json::to_value` stores
/// an `f32` widened to `f64`, so a client's `"top_p": 0.95` would go
/// upstream as `0.949999988079071`; the writer prints the `f32` itself, so
/// encode with it and parse that back. This restores what the parsed `f32`
/// holds, not the client's original token: precision the parse discarded
/// (`0.950000001` is the same `f32` as `0.95`) is gone, and numbers kept
/// as `Value` (an `other` map, nested values) were normalized at parse time
/// (`1e2` is `100.0`, `-0` is `-0.0`).
pub fn to_value_exact<T: Serialize>(value: &T) -> serde_json::Result<Value> {
    serde_json::from_slice(&serde_json::to_vec(value)?)
}

/// The routing text of a JSON `input`: the string itself, an array's string
/// members joined on spaces, nothing for any other shape.
pub(crate) fn routing_text_of_input(input: &Value) -> String {
    match input {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    }
}

/// Default model for endpoints where model is optional (e.g., /generate).
/// Uses UNKNOWN_MODEL_ID so routers treat it as "any available worker."
pub fn default_unknown_model() -> String {
    super::UNKNOWN_MODEL_ID.to_string()
}

/// Serde skip predicate: the wildcard model id is a gateway-internal
/// placeholder for "the request named no model", never a value to forward.
/// A model-less SGLang-native `/generate` (slime, verl) must reach the
/// engine without a `model` key, exactly as the client sent it; a
/// model-aware upstream (a sidecar in front of another gateway) would
/// otherwise look up a model called "unknown" and answer 404.
pub fn is_unknown_model(model: &str) -> bool {
    model == super::UNKNOWN_MODEL_ID
}

/// Helper function for serde default value (returns true)
pub fn default_true() -> bool {
    true
}

/// Helper for `#[serde(skip_serializing_if = "is_false")]` on default-`false` flags.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes &T"
)]
pub fn is_false(v: &bool) -> bool {
    !*v
}

/// Helper for `#[serde(skip_serializing_if = "is_true")]` on default-`true` flags.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes &T"
)]
pub fn is_true(v: &bool) -> bool {
    *v
}

/// Serializes a request's map with its keys sorted. A standard map iterates in an order of its
/// own for every map built, so two equal requests would go upstream as two different bodies.
/// Every `HashMap` field of a request type the typed route writes upstream must name this.
#[expect(
    clippy::ref_option,
    reason = "serde's `serialize_with` hands the field to its serializer by reference"
)]
pub(crate) fn serialize_with_sorted_keys<K, V, S>(
    map: &Option<HashMap<K, V>>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    K: Ord + Serialize,
    V: Serialize,
    S: serde::Serializer,
{
    let Some(map) = map else {
        return serializer.serialize_none();
    };
    let mut entries: Vec<(&K, &V)> = map.iter().collect();
    entries.sort_unstable_by_key(|&(key, _)| key);
    serializer.collect_map(entries)
}

/// Deserialize a bool that also accepts JSON `null` (mapped to `false`).
///
/// Use with `#[serde(default, deserialize_with = "deserialize_null_as_false")]`
/// on fields that the OpenAI spec defines as `Optional[bool]` defaulting to `false`.
pub fn deserialize_null_as_false<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<bool>::deserialize(deserializer).map(|opt| opt.unwrap_or(false))
}

#[inline]
pub(crate) fn cautious_arc_slice_capacity<T>(
    size_hint: Option<usize>,
    already_read: usize,
) -> usize {
    const MAX_PREALLOC_BYTES: usize = 4096;
    let cap_limit = (MAX_PREALLOC_BYTES / size_of::<T>().max(1)).max(already_read);
    match size_hint {
        Some(hint) => hint.saturating_add(already_read).min(cap_limit),
        None => 4.min(cap_limit),
    }
}

#[inline]
fn deserialize_arc_slice_seq<'de, T: Deserialize<'de>, A: SeqAccess<'de>>(
    mut seq: A,
) -> Result<Arc<[T]>, A::Error> {
    if const { size_of::<T>() <= 16 } {
        let Some(first) = seq.next_element::<T>()? else {
            return Ok(Arc::from([]));
        };
        let Some(second) = seq.next_element::<T>()? else {
            return Ok(Arc::from([first]));
        };
        let Some(third) = seq.next_element::<T>()? else {
            return Ok(Arc::from([first, second]));
        };
        let cap = cautious_arc_slice_capacity::<T>(seq.size_hint(), 3);
        let mut items = Vec::with_capacity(cap);
        items.push(first);
        items.push(second);
        items.push(third);
        while let Some(item) = seq.next_element::<T>()? {
            items.push(item);
        }
        return Ok(Arc::from(items));
    }

    struct PushArcSliceItem<'a, T> {
        single: &'a mut Option<T>,
        items: &'a mut Option<Vec<T>>,
        remaining_after_two: Option<usize>,
    }

    impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for PushArcSliceItem<'_, T> {
        type Value = ();

        #[inline]
        fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
            let item = T::deserialize(deserializer)?;
            if let Some(items) = self.items.as_mut() {
                items.push(item);
            } else if self.single.is_some() {
                let cap = cautious_arc_slice_capacity::<T>(self.remaining_after_two, 2);
                let mut items = Vec::with_capacity(cap);
                if let Some(first) = self.single.take() {
                    items.push(first);
                }
                items.push(item);
                *self.items = Some(items);
            } else {
                *self.single = Some(item);
            }
            Ok(())
        }
    }

    let remaining_after_two = seq.size_hint().map(|hint| hint.saturating_sub(2));
    let mut single: Option<T> = None;
    let mut items: Option<Vec<T>> = None;
    while seq
        .next_element_seed(PushArcSliceItem {
            single: &mut single,
            items: &mut items,
            remaining_after_two,
        })?
        .is_some()
    {}
    if let Some(items) = items {
        Ok(Arc::from(items))
    } else if let Some(first) = single {
        Ok(Arc::from([first]))
    } else {
        Ok(Arc::from([]))
    }
}

/// Deserialize an `Option<Arc<[T]>>` without serde's `Vec` -> `Box<[T]>` shrink realloc.
///
/// Use with `#[serde(default, deserialize_with = "deserialize_optional_arc_slice")]`
/// on derived structs; without `default`, serde rejects missing keys instead of reading `None`.
#[inline]
pub(crate) fn deserialize_optional_arc_slice<'de, T, D>(
    deserializer: D,
) -> Result<Option<Arc<[T]>>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    struct ArcSlice<T>(Arc<[T]>);

    impl<'de, T: Deserialize<'de>> Deserialize<'de> for ArcSlice<T> {
        #[inline]
        fn deserialize<D2: Deserializer<'de>>(deserializer: D2) -> Result<Self, D2::Error> {
            struct ArcSliceVisitor<T>(std::marker::PhantomData<T>);

            impl<'de, T: Deserialize<'de>> Visitor<'de> for ArcSliceVisitor<T> {
                type Value = ArcSlice<T>;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("a sequence")
                }

                #[inline]
                fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                    deserialize_arc_slice_seq(seq).map(ArcSlice)
                }
            }

            deserializer.deserialize_seq(ArcSliceVisitor(std::marker::PhantomData))
        }
    }

    Option::<ArcSlice<T>>::deserialize(deserializer).map(|opt| opt.map(|v| v.0))
}

/// Deserialize a list that also accepts JSON `null` (mapped to the empty list).
///
/// Use with `#[serde(default, deserialize_with = "deserialize_null_as_empty_vec")]`
/// on always-present lists an upstream may write as `null`.
pub fn deserialize_null_as_empty_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<Vec<T>>::deserialize(deserializer).map(Option::unwrap_or_default)
}

/// Deserialize a map that also accepts JSON `null` (mapped to the empty map).
///
/// Use with `#[serde(default, deserialize_with = "deserialize_null_as_empty_map")]`
/// on always-present maps an upstream may write as `null`.
pub fn deserialize_null_as_empty_map<'de, D, K, V>(
    deserializer: D,
) -> Result<HashMap<K, V>, D::Error>
where
    D: Deserializer<'de>,
    K: Deserialize<'de> + Eq + std::hash::Hash,
    V: Deserialize<'de>,
{
    Option::<HashMap<K, V>>::deserialize(deserializer).map(Option::unwrap_or_default)
}

/// Deserialize an `Option<bool>` where JSON `null` means the default `true`.
///
/// Use with `#[serde(default = "default_true", deserialize_with = "deserialize_null_as_true")]`
/// on extension fields that default to `true`, so a client that serializes an
/// unset option as `null` gets the default instead of a rejected request.
pub fn deserialize_null_as_true<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<bool>::deserialize(deserializer).map(|opt| opt.unwrap_or(true))
}

/// The request fields that partition a backend's prefix cache.
///
/// Engines namespace their prefix (KV) caches by client-supplied values: a
/// cache salt, an extra classification key, and the LoRA adapter. Two
/// requests that share a prompt but differ in any of these can never share
/// cached blocks on the engine, so routing derives its cache namespace from
/// this projection. All fields absent means the request is unpartitioned.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CachePartition<'a> {
    pub cache_salt: Option<&'a str>,
    pub extra_key: Option<&'a str>,
    pub lora_path: Option<&'a str>,
}

impl CachePartition<'_> {
    /// True when no partitioning field is set. An empty string is "unset":
    /// engines treat an empty salt or adapter as absent, so it must not
    /// split the request off from the shared unpartitioned cache.
    pub fn is_empty(&self) -> bool {
        [self.cache_salt, self.extra_key, self.lora_path]
            .iter()
            .all(|field| field.is_none_or(str::is_empty))
    }
}

/// Trait for unified access to generation request properties
/// Implemented by ChatCompletionRequest, CompletionRequest, GenerateRequest,
/// EmbeddingRequest, RerankRequest, and ResponsesRequest
pub trait GenerationRequest: Send + Sync {
    /// Check if the request is for streaming
    fn is_stream(&self) -> bool;

    /// Get the model name if specified
    fn get_model(&self) -> Option<&str>;

    /// Extract text content for routing decisions
    fn extract_text_for_routing(&self) -> String;

    /// The text the routing policies key on: by default the text of
    /// [`Self::extract_text_for_routing`]. A protocol whose content holds
    /// parts that are no text (an image, a clip, a file) writes a marker at
    /// the place of each, so two requests part where a backend's prefix
    /// cache parts them. Every reader of the routing text sees the markers:
    /// a reader of the prompt's size counts each as one word of 256
    /// characters. A reader that must count the words of the text alone
    /// reads `extract_text_for_routing`.
    fn routing_text(&self) -> String {
        self.extract_text_for_routing()
    }

    /// Token IDs for routing when the request is already tokenized.
    /// Some(_) routes on the token radix tree instead of the decimal-string
    /// rendering of the same IDs.
    fn routing_tokens(&self) -> Option<&[i32]> {
        None
    }

    /// Client-provided request id, when the protocol carries one. Routing may
    /// derive a session-affinity key from it; a batch reports its first id.
    fn rid(&self) -> Option<&str> {
        None
    }

    /// Whether the first text of the answer's stream may not be its first token: the reasoning is
    /// held back, or the prompt comes first.
    fn hides_first_token(&self) -> bool {
        false
    }

    /// The most tokens the answer may hold, as the request states the
    /// limit. `None` where the body states none, and for a protocol that
    /// generates no text. A request states one limit, whatever its count of
    /// samples or prompts: the limit of one answer.
    fn max_output_tokens(&self) -> Option<u32> {
        None
    }

    /// The fields that partition the backend's prefix cache for this request.
    /// Protocols without such fields are unpartitioned.
    fn cache_partition(&self) -> CachePartition<'_> {
        CachePartition::default()
    }
}

/// A type that can be either a single string or an array of strings
#[derive(Debug, Clone, PartialEq, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum StringOrArray {
    String(String),
    Array(Vec<String>),
}

pub(crate) trait FromStringOrArray: Sized {
    fn from_string(s: String) -> Self;
    fn from_array(v: Vec<String>) -> Self;
}

#[inline]
pub(crate) fn cautious_capacity<T>(size_hint: Option<usize>, extra: usize) -> usize {
    const MAX_PREALLOC_BYTES: usize = 4096;
    size_hint.map_or(0, |hint| {
        hint.saturating_add(extra)
            .min(MAX_PREALLOC_BYTES / size_of::<T>().max(1))
    })
}

#[cold]
#[inline(never)]
pub(crate) fn untagged_enum_err<E: de::Error>(name: &'static str) -> E {
    E::custom(format_args!(
        "data did not match any variant of untagged enum {name}"
    ))
}

#[cold]
#[inline(never)]
pub(crate) fn drain_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
    while seq.next_element_seed(crate::kind_read::Checked)?.is_some() {}
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn drain_map<'de, A: de::MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
    while map.next_key_seed(crate::kind_read::Checked)?.is_some() {
        map.next_value_seed(crate::kind_read::Checked)?;
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn drain_seq_and_untagged_err<'de, A: SeqAccess<'de>, T>(
    seq: A,
    name: &'static str,
) -> Result<T, A::Error> {
    drain_seq(seq)?;
    Err(untagged_enum_err(name))
}

macro_rules! untagged_reject_other {
    ($on_other:expr $(, $($kind:ident),+ )?) => {
        #[cold]
        fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
            serde::de::DeserializeSeed::deserialize($crate::kind_read::Checked, d)?;
            $on_other
        }
        #[cold]
        fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
            serde::de::DeserializeSeed::deserialize($crate::kind_read::Checked, d)?;
            $on_other
        }
        #[cold]
        fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            $crate::common::drain_map(map)?;
            $on_other
        }
        $($(untagged_reject_other!(@extra $kind, $on_other);)+)?
    };
    (@extra ints, $on_other:expr) => {
        #[cold]
        fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> { $on_other }
        #[cold]
        fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> { $on_other }
    };
    (@extra str, $on_other:expr) => {
        #[cold]
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { $on_other }
    };
    (@extra seq, $on_other:expr) => {
        #[cold]
        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            $crate::common::drain_seq(seq)?;
            $on_other
        }
    };
}
pub(crate) use untagged_reject_other;

enum StringOrInvalid {
    Str(String),
    Invalid,
}

impl<'de> Deserialize<'de> for StringOrInvalid {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StringOrInvalidVisitor;

        impl<'de> Visitor<'de> for StringOrInvalidVisitor {
            type Value = StringOrInvalid;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string")
            }

            #[inline]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StringOrInvalid::Str(v.to_owned()))
            }

            #[inline]
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StringOrInvalid::Str(v))
            }

            #[cold]
            fn visit_char<E: de::Error>(self, v: char) -> Result<Self::Value, E> {
                Ok(StringOrInvalid::Str(v.to_string()))
            }

            untagged_reject_other!(Ok(StringOrInvalid::Invalid), ints, seq);
        }

        deserializer.deserialize_any(StringOrInvalidVisitor)
    }
}

#[inline(never)]
fn read_string_array<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<Vec<String>, A::Error> {
    let mut items = Vec::with_capacity(cautious_capacity::<String>(seq.size_hint(), 0));
    while let Some(elem) = seq.next_element::<StringOrInvalid>()? {
        match elem {
            StringOrInvalid::Str(s) => items.push(s),
            StringOrInvalid::Invalid => return drain_seq_and_untagged_err(seq, "StringOrArray"),
        }
    }
    Ok(items)
}

#[inline]
pub(crate) fn deserialize_string_or_array<'de, D: Deserializer<'de>, T: FromStringOrArray>(
    deserializer: D,
) -> Result<T, D::Error> {
    struct StringOrArrayVisitor<T>(std::marker::PhantomData<T>);

    impl<'de, T: FromStringOrArray> Visitor<'de> for StringOrArrayVisitor<T> {
        type Value = T;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a string or an array of strings")
        }

        #[inline]
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(T::from_string(v.to_owned()))
        }

        #[inline]
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(T::from_string(v))
        }

        #[cold]
        fn visit_char<E: de::Error>(self, v: char) -> Result<Self::Value, E> {
            Ok(T::from_string(v.to_string()))
        }

        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            read_string_array(seq).map(T::from_array)
        }

        untagged_reject_other!(Err(untagged_enum_err("StringOrArray")), ints);
    }

    deserializer.deserialize_any(StringOrArrayVisitor(std::marker::PhantomData))
}

impl FromStringOrArray for StringOrArray {
    #[inline]
    fn from_string(s: String) -> Self {
        Self::String(s)
    }

    #[inline]
    fn from_array(v: Vec<String>) -> Self {
        Self::Array(v)
    }
}

impl<'de> Deserialize<'de> for StringOrArray {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_string_or_array(deserializer)
    }
}

impl StringOrArray {
    /// Get the number of items in the StringOrArray
    pub fn len(&self) -> usize {
        match self {
            StringOrArray::String(_) => 1,
            StringOrArray::Array(arr) => arr.len(),
        }
    }

    /// Check if the StringOrArray is empty
    pub fn is_empty(&self) -> bool {
        match self {
            StringOrArray::String(s) => s.is_empty(),
            StringOrArray::Array(arr) => arr.is_empty(),
        }
    }

    /// Convert to a vector of strings (clones the data)
    pub fn to_vec(&self) -> Vec<String> {
        match self {
            StringOrArray::String(s) => vec![s.clone()],
            StringOrArray::Array(arr) => arr.clone(),
        }
    }

    /// Returns an iterator over string references without cloning.
    /// Use this instead of `to_vec()` when you only need to iterate.
    pub fn iter(&self) -> StringOrArrayIter<'_> {
        StringOrArrayIter {
            inner: self,
            index: 0,
        }
    }

    /// Returns the first string, or None if empty
    pub fn first(&self) -> Option<&str> {
        match self {
            StringOrArray::String(s) => {
                if s.is_empty() {
                    None
                } else {
                    Some(s)
                }
            }
            StringOrArray::Array(arr) => arr.first().map(|s| s.as_str()),
        }
    }
}

/// Iterator over StringOrArray that yields string references without cloning
pub struct StringOrArrayIter<'a> {
    inner: &'a StringOrArray,
    index: usize,
}

impl<'a> Iterator for StringOrArrayIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        match self.inner {
            StringOrArray::String(s) => {
                if self.index == 0 {
                    self.index = 1;
                    Some(s.as_str())
                } else {
                    None
                }
            }
            StringOrArray::Array(arr) => {
                if self.index < arr.len() {
                    let item = &arr[self.index];
                    self.index += 1;
                    Some(item.as_str())
                } else {
                    None
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = match self.inner {
            StringOrArray::String(_) => 1 - self.index,
            StringOrArray::Array(arr) => arr.len() - self.index,
        };
        (remaining, Some(remaining))
    }
}

impl<'a> ExactSizeIterator for StringOrArrayIter<'a> {}

/// A validation error with the public API's `code` and message.
pub(crate) fn invalid(
    code: &'static str,
    message: impl Into<Cow<'static, str>>,
) -> validator::ValidationError {
    let mut e = validator::ValidationError::new(code);
    e.message = Some(message.into());
    e
}

/// The most prompts one batch may hold: a completion's `prompt`, or the
/// `input` of an embeddings or a classify request, given as an array of
/// prompts, or a generate request's `input_ids` or `input_embeds` given as a
/// batch. Each prompt of a batch is one more prompt the workers serve (on
/// the gRPC router its own request to a worker), so the bound settles how
/// many prompts one batch can ask of the workers. The public API states the
/// same bound for an embedding's input. The questions of a decisions request
/// are held to it too: each is scored as a prompt of its own.
pub(crate) const MAX_BATCH_PROMPTS: usize = 2048;

/// Refuses a batch of more than [`MAX_BATCH_PROMPTS`] prompts; `field` is the
/// request field the message names.
pub(crate) fn validate_batch_len(
    field: &str,
    len: usize,
) -> Result<(), validator::ValidationError> {
    if len > MAX_BATCH_PROMPTS {
        return Err(invalid(
            "array_above_max_length",
            format!(
                "Invalid '{field}': array too long. Expected an array with maximum length \
                 {MAX_BATCH_PROMPTS}, but got an array with length {len} instead."
            ),
        ));
    }
    Ok(())
}

/// The parameter under which a validation error of a rule checked across
/// fields names the field the refusal is about: the error envelope's
/// `param`. The validator crate files such a rule's error under the whole
/// request (`__all__`), a key that names no field.
pub(crate) const FIELD_PARAM: &str = "field";

/// [`invalid`] for a rule checked across fields, naming the field the
/// refusal is about (the envelope's `param`); the message names it too, in
/// the public API's words.
pub(crate) fn invalid_at(
    field: impl Into<String>,
    code: &'static str,
    message: impl Into<Cow<'static, str>>,
) -> validator::ValidationError {
    on_field(invalid(code, message), field)
}

/// `error`, naming `field` as the field it is about (see [`invalid_at`]).
pub(crate) fn on_field(
    mut error: validator::ValidationError,
    field: impl Into<String>,
) -> validator::ValidationError {
    error.add_param(Cow::Borrowed(FIELD_PARAM), &field.into());
    error
}

#[inline]
pub(crate) fn out_of_range<T: PartialOrd + Copy>(value: T, min: Option<T>, max: Option<T>) -> bool {
    min.is_some_and(|m| value < m) || max.is_some_and(|m| value > m)
}

#[cold]
#[inline(never)]
pub(crate) fn push_range_error<T: Serialize + Copy>(
    errors: &mut Option<validator::ValidationErrors>,
    field: &'static str,
    value: T,
    min: Option<T>,
    max: Option<T>,
) {
    let mut err = validator::ValidationError::new("range");
    if let Some(min) = min {
        err.add_param(Cow::Borrowed("min"), &min);
    }
    if let Some(max) = max {
        err.add_param(Cow::Borrowed("max"), &max);
    }
    err.add_param(Cow::Borrowed("value"), &value);
    errors
        .get_or_insert_with(validator::ValidationErrors::new)
        .add(field, err);
}

#[cold]
#[inline(never)]
pub(crate) fn push_min_length_error<T: Serialize + ?Sized>(
    errors: &mut Option<validator::ValidationErrors>,
    field: &'static str,
    value: &T,
    min: u64,
    message: &'static str,
) {
    let mut err = validator::ValidationError::new("length");
    err.message = Some(Cow::Borrowed(message));
    err.add_param(Cow::Borrowed("min"), &min);
    err.add_param(Cow::Borrowed("value"), &value);
    errors
        .get_or_insert_with(validator::ValidationErrors::new)
        .add(field, err);
}

#[cold]
#[inline(never)]
pub(crate) fn push_custom_error<T: Serialize + ?Sized>(
    errors: &mut Option<validator::ValidationErrors>,
    field: &'static str,
    value: &T,
    mut err: validator::ValidationError,
) {
    err.add_param(Cow::Borrowed("value"), &value);
    errors
        .get_or_insert_with(validator::ValidationErrors::new)
        .add(field, err);
}

/// Wraps a schema-level `ValidationError` under `"__all__"` on the cold path.
#[cold]
#[inline(never)]
pub(crate) fn schema_validation_error(
    err: validator::ValidationError,
) -> validator::ValidationErrors {
    let mut errors = validator::ValidationErrors::new();
    errors.add("__all__", err);
    errors
}

/// Generates `Validate` and `ValidateArgs<Args = ()>` using a single-pass
/// `Option<ValidationErrors>` so valid requests skip `ValidationErrors`
/// initialization and drop while each custom validator keeps one call site.
macro_rules! impl_lazy_validate {
    (@step $req:ident, $errs:ident, (custom $field:ident, $key:literal, $func:path)) => {
        if let Err(err) = $func(&$req.$field) {
            crate::common::push_custom_error(&mut $errs, $key, &$req.$field, err);
        }
    };
    (@step $req:ident, $errs:ident, (custom_copy $field:ident, $key:literal, $func:path)) => {
        if let Err(err) = $func($req.$field) {
            crate::common::push_custom_error(&mut $errs, $key, &$req.$field, err);
        }
    };
    (@step $req:ident, $errs:ident, (opt_custom $field:ident, $key:literal, $func:path)) => {
        if let Some(ref v) = $req.$field {
            if let Err(err) = $func(v) {
                crate::common::push_custom_error(&mut $errs, $key, v, err);
            }
        }
    };
    (@step $req:ident, $errs:ident, (opt_custom_copy $field:ident, $key:literal, $func:path)) => {
        if let Some(v) = $req.$field {
            if let Err(err) = $func(v) {
                crate::common::push_custom_error(&mut $errs, $key, &v, err);
            }
        }
    };
    (@step $req:ident, $errs:ident, (range $field:ident, $key:literal, $min:expr, $max:expr)) => {
        if crate::common::out_of_range($req.$field, $min, $max) {
            crate::common::push_range_error(&mut $errs, $key, $req.$field, $min, $max);
        }
    };
    (@step $req:ident, $errs:ident, (opt_range $field:ident, $key:literal, $min:expr, $max:expr)) => {
        if let Some(v) = $req.$field {
            if crate::common::out_of_range(v, $min, $max) {
                crate::common::push_range_error(&mut $errs, $key, v, $min, $max);
            }
        }
    };
    (@step $req:ident, $errs:ident, (non_empty $field:ident, $key:literal, $msg:literal)) => {
        if $req.$field.is_empty() {
            crate::common::push_min_length_error(&mut $errs, $key, &$req.$field, 1, $msg);
        }
    };

    (
        $( #[$attr:meta] )*
        $ty:ty,
        schema = $schema:path,
        fields = [ $( $rule:tt ),* $(,)? ]
    ) => {
        impl validator::Validate for $ty {
            $( #[$attr] )*
            fn validate(&self) -> Result<(), validator::ValidationErrors> {
                let req = self;
                let mut errors: Option<validator::ValidationErrors> = None;
                $( crate::common::impl_lazy_validate!(@step req, errors, $rule); )*
                if let Some(errors) = errors {
                    return Err(errors);
                }
                match $schema(req) {
                    Ok(()) => Ok(()),
                    Err(err) => Err(crate::common::schema_validation_error(err)),
                }
            }
        }

        impl<'v_a> validator::ValidateArgs<'v_a> for $ty {
            type Args = ();

            #[inline]
            fn validate_with_args(&self, (): Self::Args) -> Result<(), validator::ValidationErrors> {
                <Self as validator::Validate>::validate(self)
            }
        }
    };
}

pub(crate) use impl_lazy_validate;

/// The refusal of a tool the model calls by name (a function, a custom tool,
/// a namespace or one of its members) declared with an empty name at `field`,
/// in the public API's words: the model can be made to call such a tool, and
/// the client cannot dispatch a call that names nothing.
pub(crate) fn empty_tool_name(field: &str) -> validator::ValidationError {
    invalid(
        "empty_string",
        format!(
            "Invalid '{field}': empty string. Expected a string with minimum length 1, but got \
             an empty string instead."
        ),
    )
}

/// The JSON type of a value, for validation messages (`a string`, `an array`, ...).
pub fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Validates `logit_bias` as the public API bounds it: every key a
/// non-negative integer token id, no two keys spelling one id (`"5"` and
/// `"05"` would reach an engine as one entry with either bias), every bias
/// within -100..=100 (a bias of -100 bans the token, 100 forces it). Used by
/// the chat and the completion request; the serving path bounds the ids by
/// the model's vocabulary before the map reaches an engine.
pub fn validate_logit_bias(bias: &HashMap<String, f32>) -> Result<(), validator::ValidationError> {
    let mut keys_by_id = HashMap::with_capacity(bias.len());
    for (key, bias) in bias {
        let Some(id) = key.parse::<i32>().ok().filter(|id| *id >= 0) else {
            return Err(invalid(
                "logit_bias_invalid_key",
                format!(
                    "Invalid key in 'logit_bias': '{key}'; keys must be non-negative integer token \
                     ids"
                ),
            ));
        };
        if let Some(other) = keys_by_id.insert(id, key.as_str()) {
            let (first, second) = if other < key.as_str() {
                (other, key.as_str())
            } else {
                (key.as_str(), other)
            };
            return Err(invalid(
                "logit_bias_duplicate_key",
                format!(
                    "Invalid key in 'logit_bias': '{first}' and '{second}' both name token {id}; \
                     each token takes one bias"
                ),
            ));
        }
        let code = match *bias {
            b if b > 100.0 => "integer_above_max_value",
            b if b < -100.0 => "integer_below_min_value",
            _ => continue,
        };
        return Err(invalid(
            code,
            format!(
                "Invalid value for 'logit_bias': token '{key}' has bias {bias}; each bias must be \
                 between -100 and 100."
            ),
        ));
    }
    Ok(())
}

/// The longest stop sequence, in bytes, any form of the API takes. Every
/// stop sequence of a request is compiled into its stop matcher, and the
/// output that may still begin one is matched against it, so the bound
/// settles the memory and the work one stop sequence can ask of that
/// matcher, and with the count bound of a form what one request can ask.
pub(crate) const MAX_STOP_SEQUENCE_BYTES: usize = 1024;

/// Refuses a stop sequence longer than [`MAX_STOP_SEQUENCE_BYTES`]; `field`
/// is the request field the message names. Every form checks its stop
/// sequences here.
pub(crate) fn validate_stop_sequence_len(
    field: &str,
    stop: &str,
) -> Result<(), validator::ValidationError> {
    if stop.len() > MAX_STOP_SEQUENCE_BYTES {
        return Err(invalid(
            "stop_sequence_too_long",
            format!(
                "Invalid '{field}': each stop sequence must be at most \
                 {MAX_STOP_SEQUENCE_BYTES} bytes, but one is {} bytes.",
                stop.len()
            ),
        ));
    }
    Ok(())
}

/// Validates stop sequences (max 4, non-empty strings, each at most
/// `MAX_STOP_SEQUENCE_BYTES` bytes)
/// Used by both ChatCompletionRequest and ResponsesRequest
pub fn validate_stop(stop: &StringOrArray) -> Result<(), validator::ValidationError> {
    match stop {
        StringOrArray::String(s) => {
            if s.is_empty() {
                return Err(validator::ValidationError::new(
                    "stop sequences cannot be empty",
                ));
            }
            validate_stop_sequence_len("stop", s)?;
        }
        StringOrArray::Array(arr) => {
            if arr.len() > 4 {
                return Err(invalid(
                    "array_above_max_length",
                    format!(
                        "Invalid 'stop': array too long. Expected an array with maximum length 4, but got an array with length {} instead.",
                        arr.len()
                    ),
                ));
            }
            for s in arr {
                if s.is_empty() {
                    return Err(validator::ValidationError::new(
                        "stop sequences cannot be empty",
                    ));
                }
                validate_stop_sequence_len("stop", s)?;
            }
        }
    }
    Ok(())
}

/// The keys of a nested object of a request that its type does not model,
/// written back in the client's order beside the modelled ones, as `other` is
/// at the top level.
///
/// It is the last flattened field of its type: a flattened struct takes its
/// own keys, and a flattened map takes every key left. Empty, it holds no
/// allocation, since every message and every part carries one. A request's
/// clones share it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(from = "Map<String, Value>")]
pub struct ExtraFields(Option<Arc<Map<String, Value>>>);

thread_local! {
    static LEFT_OUT: Cell<bool> = const { Cell::new(false) };
}

impl ExtraFields {
    /// Runs `f` with every `ExtraFields` written as no key, and copies nothing
    /// to do it. A chat template is rendered so: the engines' own chat utils
    /// pass it no key a message or a part does not model.
    pub fn left_out<R>(f: impl FnOnce() -> R) -> R {
        /// Puts the switch back when `f` ends, also by a panic.
        struct Restore(bool);

        impl Drop for Restore {
            fn drop(&mut self) {
                LEFT_OUT.set(self.0);
            }
        }

        let _restore = Restore(LEFT_OUT.replace(true));
        f()
    }
}

impl From<Map<String, Value>> for ExtraFields {
    fn from(fields: Map<String, Value>) -> Self {
        Self((!fields.is_empty()).then(|| Arc::new(fields)))
    }
}

impl From<ExtraFields> for Map<String, Value> {
    fn from(extra: ExtraFields) -> Self {
        extra.0.map(Arc::unwrap_or_clone).unwrap_or_default()
    }
}

impl Serialize for ExtraFields {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let fields = self.0.as_deref().filter(|_| !LEFT_OUT.get());
        serializer.collect_map(fields.into_iter().flatten())
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: ImageUrl,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    #[serde(rename = "audio_url")]
    AudioUrl {
        audio_url: AudioUrl,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    #[serde(rename = "input_audio")]
    InputAudio {
        input_audio: InputAudio,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    #[serde(rename = "video_url")]
    VideoUrl {
        video_url: VideoUrl,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    /// An assistant turn's refusal, as the public API returns one and a client
    /// replays it in the history; the renderers read it as the turn's text.
    #[serde(rename = "refusal")]
    Refusal {
        refusal: String,
        #[serde(flatten)]
        #[schemars(skip)]
        extra: ExtraFields,
    },
    /// Pass through unknown content objects to HTTP backends; gRPC backends
    /// reject this variant. A known `type` whose body does not fit it is no
    /// unknown part: it refuses with serde's reason for the field.
    #[serde(untagged)]
    Unknown(Map<String, Value>),
}

/// The parts the gateway knows, read by their `type` as serde reads a tagged
/// enum, so a malformed one carries serde's reason for the field.
#[derive(Deserialize)]
#[serde(tag = "type")]
enum KnownContentPart {
    #[serde(rename = "text")]
    Text {
        text: String,
        #[serde(flatten)]
        extra: ExtraFields,
    },
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: ImageUrl,
        #[serde(flatten)]
        extra: ExtraFields,
    },
    #[serde(rename = "audio_url")]
    AudioUrl {
        audio_url: AudioUrl,
        #[serde(flatten)]
        extra: ExtraFields,
    },
    #[serde(rename = "input_audio")]
    InputAudio {
        input_audio: InputAudio,
        #[serde(flatten)]
        extra: ExtraFields,
    },
    #[serde(rename = "video_url")]
    VideoUrl {
        video_url: VideoUrl,
        #[serde(flatten)]
        extra: ExtraFields,
    },
    #[serde(rename = "refusal")]
    Refusal {
        refusal: String,
        #[serde(flatten)]
        extra: ExtraFields,
    },
}

impl KnownContentPart {
    /// The `type` names a kind the gateway knows.
    fn names(kind: &str) -> bool {
        matches!(
            kind,
            "text" | "image_url" | "audio_url" | "input_audio" | "video_url" | "refusal"
        )
    }
}

impl From<KnownContentPart> for ContentPart {
    fn from(part: KnownContentPart) -> Self {
        match part {
            KnownContentPart::Text { text, extra } => Self::Text { text, extra },
            KnownContentPart::ImageUrl { image_url, extra } => Self::ImageUrl { image_url, extra },
            KnownContentPart::AudioUrl { audio_url, extra } => Self::AudioUrl { audio_url, extra },
            KnownContentPart::InputAudio { input_audio, extra } => {
                Self::InputAudio { input_audio, extra }
            }
            KnownContentPart::VideoUrl { video_url, extra } => Self::VideoUrl { video_url, extra },
            KnownContentPart::Refusal { refusal, extra } => Self::Refusal { refusal, extra },
        }
    }
}

/// A part is an object; one whose `type` the gateway knows must fit that
/// kind (its refusal is serde's, naming the field's reason), any other is
/// kept whole for the backends that read it.
impl<'de> Deserialize<'de> for ContentPart {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = Map::<String, Value>::deserialize(deserializer)?;
        Self::from_fields(fields).map_err(de::Error::custom)
    }
}

/// Serde's reason for a known part's refusal, opening with serde's words so
/// a reader keeps its code: a field missing from the kind's body is named
/// under the kind (`missing field `image_url.url``), any other reason names
/// the body after itself (`..., in `image_url``), since serde's own path
/// stops at the message a tagged enum buffers.
fn known_part_reason(kind: &str, error: &serde_json::Error) -> String {
    let reason = error.to_string();
    let missing = reason
        .strip_prefix("missing field `")
        .and_then(|rest| rest.strip_suffix('`'));
    match missing {
        Some(field) if field != kind => format!("missing field `{kind}.{field}`"),
        Some(_) => reason,
        None => format!("{reason}, in `{kind}`"),
    }
}

impl ContentPart {
    /// The part an object's fields make, for a reader that holds them already.
    pub(crate) fn from_fields(fields: Map<String, Value>) -> Result<Self, serde_json::Error> {
        let kind = match fields.get("type").and_then(Value::as_str) {
            Some(kind) if KnownContentPart::names(kind) => kind.to_string(),
            _ => return Ok(Self::Unknown(fields)),
        };
        serde_json::from_value::<KnownContentPart>(Value::Object(fields))
            .map(Self::from)
            .map_err(|error| de::Error::custom(known_part_reason(&kind, &error)))
    }

    /// The text a renderer reads from the part: a text part's text, a
    /// refusal's text (the engines' own servers render a refusal part as the
    /// turn's text); none for a media or an unknown part.
    pub fn text(&self) -> Option<&str> {
        match self {
            ContentPart::Text { text, .. } | ContentPart::Refusal { refusal: text, .. } => {
                Some(text)
            }
            _ => None,
        }
    }
}

/// Deserializes an `Arc<String>` directly through `Arc::new`, skipping serde's
/// default intermediate `Box<String>` allocation.
pub(crate) fn deserialize_arc_string<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Arc<String>, D::Error> {
    String::deserialize(deserializer).map(Arc::new)
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
pub struct ImageUrl {
    /// The image's URL or `data:` URL, shared with every reader of the
    /// request (the media plan among them) instead of copied.
    #[serde(deserialize_with = "deserialize_arc_string")]
    pub url: Arc<String>,
    /// Detail hint (`"auto"`, `"default"`, `"low"`, or `"high"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// MiniMax-M3 extension: cap the image's long side before preprocessing.
    ///
    /// For M3 router preprocessing, any positive cap is accepted (default 2016).
    /// The image takes the model processor's aligned size: a source under
    /// 168 x 168 in area, or under 168 on its short side, is enlarged; both
    /// sides are rounded up to a multiple of 28; and a side over the cap,
    /// which is first rounded down to a multiple of 28, scales both sides
    /// back, each keeping 28 at least. Where the source or that size passes
    /// an aspect ratio of 200:1, or that size 12,845,056 pixels, branch on
    /// the source size instead: shrink if its long side exceeds the cap;
    /// otherwise raise a short side below 112. Then round both sides to the
    /// nearest multiple of 28, so the aligned long side can exceed the cap.
    /// Outputs above 12,845,056 pixels are rejected; the legacy `max_pixels`
    /// area shrink is not applied a second time. Other families retain their
    /// connector's positive-multiple-of-28 restriction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_long_side_pixel: Option<u32>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: ExtraFields,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
pub struct AudioUrl {
    /// The clip's URL or `data:` URL, shared with its readers.
    #[serde(deserialize_with = "deserialize_arc_string")]
    pub url: Arc<String>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: ExtraFields,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
pub struct InputAudio {
    /// Base64-encoded audio bytes, shared with the readers that decode them.
    #[serde(deserialize_with = "deserialize_arc_string")]
    pub data: Arc<String>,
    /// Encoded audio format. The OpenAI Chat API supports `wav` and `mp3`.
    pub format: String,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: ExtraFields,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, schemars::JsonSchema)]
pub struct VideoUrl {
    /// The clip's URL or `data:` URL, shared with its readers.
    #[serde(deserialize_with = "deserialize_arc_string")]
    pub url: Arc<String>,
    /// Detail hint (`"auto"`, `"default"`, `"low"`, or `"high"`).
    ///
    /// For MiniMax-M3 video clips without an explicit `max_long_side_pixel`,
    /// `"low"` and `"high"` map to per-frame long-side caps of 504 and 1288
    /// respectively. `"auto"` / `"default"` (or unset) defer to request-level
    /// `mm_processor_kwargs` sizing (`request_long_sides`) when configured,
    /// falling back to the 672 modality default otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// MiniMax-M3 extension: frames per second to sample the clip at.
    ///
    /// Valid range is 0.2 to 5.0 inclusive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<f64>,
    /// MiniMax-M3 extension: cap each sampled frame's long side.
    ///
    /// Must be a multiple of the vision patch factor (28) within 150..=3584.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_long_side_pixel: Option<u32>,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: ExtraFields,
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    #[serde(rename = "text")]
    Text,
    #[serde(rename = "json_object")]
    JsonObject,
    // Boxed so a format is two words wherever a request or route task holds one. No `///` here: the
    // variant's doc would become its description in the generated OpenAPI document.
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: Box<JsonSchemaFormat> },
    /// A structural tag: JSON held to a schema between the tags it names, free
    /// text around them. The engines' grammar compilers read the object itself,
    /// in more than one spelling (`structures` with `triggers`, or a `format`),
    /// so it is carried as it arrived and nothing in it is judged here.
    #[serde(rename = "structural_tag")]
    StructuralTag {
        /// Every key but `type`, in the order they arrived; written back the
        /// same.
        #[serde(flatten)]
        spec: Box<Map<String, Value>>,
    },
}

/// The kind a `response_format` object names under `type`, read with the
/// words serde uses for a tag: an unknown name lists the four.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormatKind {
    Text,
    JsonObject,
    JsonSchema,
    StructuralTag,
}

impl ResponseFormatKind {
    const ALL: [ResponseFormatKind; 4] = [
        ResponseFormatKind::Text,
        ResponseFormatKind::JsonObject,
        ResponseFormatKind::JsonSchema,
        ResponseFormatKind::StructuralTag,
    ];

    /// The name under `type`: the variant's rename on [`ResponseFormat`].
    const fn name(self) -> &'static str {
        match self {
            ResponseFormatKind::Text => "text",
            ResponseFormatKind::JsonObject => "json_object",
            ResponseFormatKind::JsonSchema => "json_schema",
            ResponseFormatKind::StructuralTag => "structural_tag",
        }
    }
}

/// The names an unknown kind's error lists, in the variants' order.
const RESPONSE_FORMAT_KINDS: &[&str] = &[
    ResponseFormatKind::Text.name(),
    ResponseFormatKind::JsonObject.name(),
    ResponseFormatKind::JsonSchema.name(),
    ResponseFormatKind::StructuralTag.name(),
];

impl<'de> Deserialize<'de> for ResponseFormatKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KindVisitor;

        impl Visitor<'_> for KindVisitor {
            type Value = ResponseFormatKind;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("variant identifier")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Self::Value, E> {
                ResponseFormatKind::ALL
                    .into_iter()
                    .find(|kind| kind.name() == name)
                    .ok_or_else(|| E::unknown_variant(name, RESPONSE_FORMAT_KINDS))
            }
        }

        deserializer.deserialize_identifier(KindVisitor)
    }
}

/// The object is read field by field. serde's derive for an internally
/// tagged enum buffers the whole object before it picks the variant, so a
/// JSON schema would be built twice (the buffer, then the `Value`); this
/// reads `type` and `json_schema` in whatever order they arrive and builds
/// the schema once: straight into its struct once the kind is known to want
/// it, skipped once the kind is known not to, and kept as it arrived only
/// when it arrives before the kind (a `KeptSchema`: an object as its entries
/// in order, any other shape as a `Value`, for the schema's own derive to
/// read at the end, so a repeated or malformed field is the derive's error
/// in either order and ignored by the two kinds that carry no schema). A
/// structural tag is every other key, so those are kept as `Value`s while
/// the kind is unknown, dropped once it is known not to be a tag, and read
/// into the tag's object once it is (a `json_schema` kept before the kind
/// joins the object as the value it was). The
/// accepted shapes and the errors are the derive's: a missing `type`, an
/// unknown kind, a missing or malformed `json_schema` for the kind that
/// wants it, a duplicate key; a kind that carries no schema ignores a
/// `json_schema` field of any shape, and every other key is ignored by the
/// three kinds that are not a tag. One
/// corner differs in text alone: with `type` first, a malformed schema
/// followed by a repeated `type` reads the schema's error here, because the
/// schema is read the moment the kind is known (the point of this reader),
/// where the derive, still buffering, reads a duplicate `type`; both refuse
/// the body.
impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        enum Field {
            Kind,
            JsonSchema,
            /// A key no kind of the three reads, which a structural tag keeps.
            Other(String),
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                        formatter.write_str("field identifier")
                    }

                    fn visit_str<E: de::Error>(self, name: &str) -> Result<Self::Value, E> {
                        Ok(match name {
                            "type" => Field::Kind,
                            "json_schema" => Field::JsonSchema,
                            other => Field::Other(other.to_owned()),
                        })
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        /// What was read under `json_schema` before the end of the object.
        enum Schema {
            /// Read straight into its struct: the kind was known to want it.
            Read(JsonSchemaFormat),
            /// Kept as read: the kind was not known yet.
            Kept(KeptSchema),
            /// Skipped: the kind was known not to want it.
            Skipped,
        }

        struct FormatVisitor;

        impl<'de> Visitor<'de> for FormatVisitor {
            type Value = ResponseFormat;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("internally tagged enum ResponseFormat")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                // serde's derive also reads the kind and then the content
                // from a sequence; the shape and its errors are kept
                let kind: ResponseFormatKind = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::missing_field("type"))?;
                let (format, read) = match kind {
                    ResponseFormatKind::Text => (ResponseFormat::Text, 0),
                    ResponseFormatKind::JsonObject => (ResponseFormat::JsonObject, 0),
                    ResponseFormatKind::JsonSchema => {
                        let json_schema = seq.next_element()?.ok_or_else(|| {
                            de::Error::invalid_length(
                                0,
                                &"struct variant ResponseFormat::JsonSchema with 1 element",
                            )
                        })?;
                        (ResponseFormat::JsonSchema { json_schema }, 1)
                    }
                    ResponseFormatKind::StructuralTag => {
                        let spec = seq.next_element()?.ok_or_else(|| {
                            de::Error::invalid_length(
                                0,
                                &"struct variant ResponseFormat::StructuralTag with 1 element",
                            )
                        })?;
                        (ResponseFormat::StructuralTag { spec }, 1)
                    }
                };
                let mut extra = 0;
                while seq.next_element::<de::IgnoredAny>()?.is_some() {
                    extra += 1;
                }
                if extra > 0 {
                    let expected: &dyn de::Expected = if read == 1 {
                        &"1 element in sequence"
                    } else {
                        &"0 elements in sequence"
                    };
                    return Err(de::Error::invalid_length(read + extra, expected));
                }
                Ok(format)
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut kind: Option<ResponseFormatKind> = None;
                let mut schema: Option<Schema> = None;
                let mut schema_twice = false;
                // The other keys, a structural tag's object: kept while the kind may still be one.
                let mut spec = Map::new();
                while let Some(field) = map.next_key::<Field>()? {
                    match field {
                        Field::Kind => {
                            if kind.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            kind = Some(map.next_value()?);
                            if kind != Some(ResponseFormatKind::StructuralTag) {
                                spec.clear();
                            }
                        }
                        Field::JsonSchema if kind == Some(ResponseFormatKind::StructuralTag) => {
                            schema_twice |= schema.is_some();
                            spec.insert("json_schema".to_owned(), map.next_value()?);
                        }
                        Field::JsonSchema => {
                            if schema.is_some() {
                                // The derive reports the duplicate once the object is read,
                                // whatever the second value; a tag keeps the last, in the first
                                // one's place.
                                schema_twice = true;
                                if kind.is_none() {
                                    spec.insert("json_schema".to_owned(), map.next_value()?);
                                } else {
                                    map.next_value::<de::IgnoredAny>()?;
                                }
                                continue;
                            }
                            schema = Some(match kind {
                                Some(ResponseFormatKind::JsonSchema) => {
                                    Schema::Read(map.next_value()?)
                                }
                                Some(_) => {
                                    map.next_value::<de::IgnoredAny>()?;
                                    Schema::Skipped
                                }
                                None => {
                                    // the key's place, kept for a tag; the
                                    // value fills it once the kind is read
                                    spec.insert("json_schema".to_owned(), Value::Null);
                                    Schema::Kept(map.next_value()?)
                                }
                            });
                        }
                        Field::Other(name) => match kind {
                            None | Some(ResponseFormatKind::StructuralTag) => {
                                spec.insert(name, map.next_value()?);
                            }
                            Some(_) => {
                                map.next_value::<de::IgnoredAny>()?;
                            }
                        },
                    }
                }
                let kind = kind.ok_or_else(|| de::Error::missing_field("type"))?;
                Ok(match kind {
                    ResponseFormatKind::Text => ResponseFormat::Text,
                    ResponseFormatKind::JsonObject => ResponseFormat::JsonObject,
                    ResponseFormatKind::StructuralTag => {
                        if let Some(Schema::Kept(kept)) = schema.filter(|_| !schema_twice) {
                            spec.insert("json_schema".to_owned(), Value::from(kept));
                        }
                        ResponseFormat::StructuralTag {
                            spec: Box::new(spec),
                        }
                    }
                    ResponseFormatKind::JsonSchema => {
                        let json_schema = match schema {
                            Some(Schema::Read(json_schema)) => json_schema,
                            Some(Schema::Kept(KeptSchema::Object(entries))) => {
                                // the derive's own visitor reads the entries as they
                                // arrived, duplicates included, and raises its error first
                                JsonSchemaFormat::deserialize(
                                    MapDeserializer::<_, serde_json::Error>::new(
                                        entries.into_iter(),
                                    ),
                                )
                                .map_err(de::Error::custom)?
                            }
                            Some(Schema::Kept(KeptSchema::Other(value))) => {
                                serde_json::from_value(value).map_err(de::Error::custom)?
                            }
                            Some(Schema::Skipped) | None => {
                                return Err(de::Error::missing_field("json_schema"))
                            }
                        };
                        if schema_twice {
                            // the derive reads the first value before it meets the
                            // second key: the value's own error comes first
                            return Err(de::Error::duplicate_field("json_schema"));
                        }
                        ResponseFormat::JsonSchema {
                            json_schema: Box::new(json_schema),
                        }
                    }
                })
            }
        }

        deserializer.deserialize_any(FormatVisitor)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct JsonSchemaFormat {
    pub name: String,
    pub schema: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    /// What the format is for, as the client describes it to the model.
    // Declared last and defaulted, so the derive's positional form keeps
    // reading `[name, schema, strict]` as it did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// A `json_schema` object that arrived before the kind, kept for the end of
/// the enclosing object: an object's entries as they arrived (duplicates
/// included), so that the schema's own derive reads them at the end and raises
/// its own error first, whatever it is, exactly as it does when `type` comes
/// first; any other shape is kept as a `Value`, for the kind to accept or
/// refuse. The two kinds that carry no schema drop it unread.
enum KeptSchema {
    Object(Vec<(String, Value)>),
    Other(Value),
}

/// The kept schema as the value it was, for a structural tag's object.
impl From<KeptSchema> for Value {
    fn from(kept: KeptSchema) -> Self {
        match kept {
            KeptSchema::Object(entries) => Value::Object(entries.into_iter().collect()),
            KeptSchema::Other(value) => value,
        }
    }
}

impl<'de> Deserialize<'de> for KeptSchema {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeptVisitor;

        impl<'de> Visitor<'de> for KeptVisitor {
            type Value = KeptSchema;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_unit<E: de::Error>(self) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::Null))
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::Bool(value)))
            }

            fn visit_i64<E: de::Error>(self, value: i64) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::from(value)))
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::from(value)))
            }

            fn visit_f64<E: de::Error>(self, value: f64) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::from(value)))
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::String(value.to_owned())))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<KeptSchema, E> {
                Ok(KeptSchema::Other(Value::String(value)))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<KeptSchema, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(KeptSchema::Other(Value::Array(items)))
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<KeptSchema, A::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some(key) = map.next_key::<String>()? {
                    let value = map.next_value()?;
                    entries.push((key, value));
                }
                Ok(KeptSchema::Object(entries))
            }
        }

        deserializer.deserialize_any(KeptVisitor)
    }
}

/// Strict structured outputs (`strict: true`) require every object node of the
/// schema to pin `additionalProperties: false`, as the public API enforces.
/// Walks `properties`, `items`, `prefixItems`, `anyOf`/`oneOf`/`allOf`,
/// `$defs`/`definitions` and `not`; returns the JSON-pointer-like path of the
/// first object node that lacks the pin.
///
/// A schema that holds the rule is walked without an allocation: the path is
/// put together on the way back from a miss, a segment a level.
pub fn strict_schema_missing_additional_properties(schema: &Value) -> Option<String> {
    // The path from `node` to the first unpinned object node under it, empty
    // when `node` is that node.
    fn walk(node: &Value) -> Option<String> {
        let obj = node.as_object()?;
        let is_object_node = obj.get("type").and_then(Value::as_str) == Some("object")
            || obj
                .get("type")
                .and_then(Value::as_array)
                .is_some_and(|types| types.iter().any(|t| t.as_str() == Some("object")))
            || (obj.get("type").is_none() && obj.contains_key("properties"));
        if is_object_node && obj.get("additionalProperties") != Some(&Value::Bool(false)) {
            return Some(String::new());
        }
        for key in ["properties", "$defs", "definitions"] {
            if let Some(children) = obj.get(key).and_then(Value::as_object) {
                for (name, child) in children {
                    if let Some(rest) = walk(child) {
                        return Some(format!("/{key}/{name}{rest}"));
                    }
                }
            }
        }
        for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
            if let Some(children) = obj.get(key).and_then(Value::as_array) {
                for (index, child) in children.iter().enumerate() {
                    if let Some(rest) = walk(child) {
                        return Some(format!("/{key}/{index}{rest}"));
                    }
                }
            }
        }
        for key in ["items", "not"] {
            if let Some(child) = obj.get(key) {
                if let Some(rest) = walk(child) {
                    return Some(format!("/{key}{rest}"));
                }
            }
        }
        None
    }
    let path = walk(schema)?;
    Some(if path.is_empty() {
        "()".to_string()
    } else {
        path
    })
}

/// Shared shape rules for a json_schema format: name non-empty, schema a JSON object.
pub fn validate_json_schema_shape(
    name: &str,
    schema: &Value,
) -> Result<(), validator::ValidationError> {
    let (code, message) = if name.is_empty() {
        ("json_schema_name_empty", "JSON schema name cannot be empty")
    } else if !schema.is_object() {
        (
            "json_schema_schema_not_object",
            "JSON schema 'schema' must be a JSON object",
        )
    } else {
        return Ok(());
    };
    Err(invalid(code, message))
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, schemars::JsonSchema)]
pub struct StreamOptions {
    /// Chat Completions / Completions: include usage block at end of stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,

    /// Chat Completions / Completions: emit a usage chunk with every streamed
    /// delta instead of only in the final chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub continuous_usage_stats: Option<bool>,

    /// Responses API: add random chars on `obfuscation` field of delta events
    /// to normalize payload sizes. Defaults to `true` upstream when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_obfuscation: Option<bool>,

    /// Additional fields not explicitly defined above (e.g. engine-specific
    /// streaming options). Without this, the gateway silently drops them while
    /// re-serializing the request for the backend.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ToolCallDelta {
    pub index: u32,
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub tool_type: Option<String>,
    pub function: Option<FunctionCallDelta>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct FunctionCallDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Tool choice value for simple string options
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceValue {
    Auto,
    Required,
    None,
}

/// A Chat Completions `tool_choice`: one of the three words, a named
/// function, or an allowed-tools choice (the Responses API has its own
/// `ResponsesToolChoice`). On the wire the allowed-tools choice is the
/// contract's nested object, `{"type": "allowed_tools", "allowed_tools":
/// {"mode": ..., "tools": [{"type": "function", "function": {"name": ...}}]}}`,
/// read and written in that shape; the flat spelling this route read before
/// it read the contract's is still accepted (by `tool_choice_de` and `wire`).
#[derive(Debug, Clone)]
pub enum ToolChoice {
    Value(ToolChoiceValue),
    Function {
        /// `"function"`.
        tool_type: String,
        function: FunctionChoice,
    },
    AllowedTools {
        /// `"allowed_tools"`.
        tool_type: String,
        /// `"auto"` or `"required"`; the chat validator refuses another word.
        mode: String,
        tools: Vec<ToolReference>,
    },
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        tool_choice_de::deserialize(deserializer)
    }
}

impl Serialize for ToolChoice {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        wire::ToolChoiceView::from(self).serialize(serializer)
    }
}

impl schemars::JsonSchema for ToolChoice {
    fn schema_name() -> Cow<'static, str> {
        "ToolChoice".into()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        wire::ToolChoice::json_schema(generator)
    }
}

impl Default for ToolChoice {
    fn default() -> Self {
        Self::Value(ToolChoiceValue::Auto)
    }
}

impl ToolChoice {
    /// Whether the choice leaves the model no choice but a call: a named
    /// function, `required`, or allowed tools in `required` mode.
    pub fn forces_call(&self) -> bool {
        match self {
            ToolChoice::Function { .. } => true,
            ToolChoice::Value(ToolChoiceValue::Required) => true,
            ToolChoice::AllowedTools { mode, .. } => mode == "required",
            ToolChoice::Value(_) => false,
        }
    }

    /// Serialize tool_choice to string for ResponsesResponse
    ///
    /// Returns the JSON-serialized tool_choice or "auto" as default
    pub fn serialize_to_string(tool_choice: Option<&ToolChoice>) -> String {
        tool_choice
            .map(|tc| serde_json::to_string(tc).unwrap_or_else(|_| "auto".to_string()))
            .unwrap_or_else(|| "auto".to_string())
    }

    /// The subset of `tools` this choice lets the model call, in the original
    /// order: the named function for the function form, the listed functions
    /// for `allowed_tools`. `None` when the choice does not narrow the list
    /// (`auto`, `none`, `required`).
    pub fn narrow_tools(&self, tools: &[Tool]) -> Option<Vec<Tool>> {
        match self {
            ToolChoice::AllowedTools { tools: allowed, .. } => {
                let allowed: HashSet<&str> = allowed
                    .iter()
                    .filter_map(ToolReference::function_name)
                    .collect();
                Some(
                    tools
                        .iter()
                        .filter(|tool| allowed.contains(tool.function.name.as_str()))
                        .cloned()
                        .collect(),
                )
            }
            ToolChoice::Function { function, .. } => Some(
                tools
                    .iter()
                    .filter(|tool| tool.function.name == function.name)
                    .cloned()
                    .collect(),
            ),
            ToolChoice::Value(_) => None,
        }
    }
}

/// The wire spellings of a chat [`ToolChoice`](super::ToolChoice): feeds
/// `schemars::JsonSchema` and the test oracle, while `tool_choice_de`
/// performs runtime reads and emits `UNTAGGED_ERR` on unknown shapes.
mod wire {
    use serde::{Deserialize, Serialize};

    use super::{FunctionChoice, ToolChoiceValue};

    /// The shapes read: the three words; the named function; the contract's
    /// allowed-tools object; the flat allowed-tools object this route read
    /// before it read the contract's.
    // Feeds JSON Schema and the test parity oracle; runtime reads go through
    // `tool_choice_de`.
    #[derive(Deserialize, schemars::JsonSchema)]
    #[serde(untagged)]
    pub(super) enum ToolChoice {
        Value(ToolChoiceValue),
        Function {
            #[serde(rename = "type")]
            tool_type: String,
            function: FunctionChoice,
        },
        AllowedTools {
            #[serde(rename = "type")]
            tool_type: String,
            allowed_tools: AllowedToolsObject,
        },
        FlatAllowedTools {
            #[serde(rename = "type")]
            tool_type: String,
            mode: String,
            tools: Vec<AllowedToolReference>,
        },
    }

    /// The contract's `allowed_tools` object: the mode and the tools.
    #[derive(Deserialize, schemars::JsonSchema)]
    pub(super) struct AllowedToolsObject {
        pub(super) mode: String,
        pub(super) tools: Vec<AllowedToolReference>,
    }

    /// An item of the allowed-tools list: the contract's nested function,
    /// `{"type": "function", "function": {"name": ...}}`, or a flat reference
    /// (`{"type": "function", "name": ...}` and the other kinds).
    #[derive(Deserialize, schemars::JsonSchema)]
    #[serde(untagged)]
    pub(super) enum AllowedToolReference {
        Nested {
            #[serde(rename = "type")]
            tool_type: FunctionTag,
            function: FunctionChoice,
        },
        Flat(super::ToolReference),
    }

    /// The one `type` word of a nested function reference.
    #[derive(Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "snake_case")]
    pub(super) enum FunctionTag {
        Function,
    }

    impl From<AllowedToolReference> for super::ToolReference {
        fn from(reference: AllowedToolReference) -> Self {
            match reference {
                AllowedToolReference::Nested {
                    tool_type: FunctionTag::Function,
                    function,
                } => Self::Function {
                    name: function.name,
                },
                AllowedToolReference::Flat(reference) => reference,
            }
        }
    }

    impl From<ToolChoice> for super::ToolChoice {
        fn from(choice: ToolChoice) -> Self {
            match choice {
                ToolChoice::Value(value) => Self::Value(value),
                ToolChoice::Function {
                    tool_type,
                    function,
                } => Self::Function {
                    tool_type,
                    function,
                },
                ToolChoice::AllowedTools {
                    tool_type,
                    allowed_tools: AllowedToolsObject { mode, tools },
                }
                | ToolChoice::FlatAllowedTools {
                    tool_type,
                    mode,
                    tools,
                } => Self::AllowedTools {
                    tool_type,
                    mode,
                    tools: tools.into_iter().map(Into::into).collect(),
                },
            }
        }
    }

    /// A chat choice as the contract writes it, borrowed from the typed value.
    #[derive(Serialize)]
    #[serde(untagged)]
    pub(super) enum ToolChoiceView<'a> {
        Value(&'a ToolChoiceValue),
        Function {
            #[serde(rename = "type")]
            tool_type: &'a str,
            function: &'a FunctionChoice,
        },
        AllowedTools {
            #[serde(rename = "type")]
            tool_type: &'a str,
            allowed_tools: AllowedToolsView<'a>,
        },
    }

    #[derive(Serialize)]
    pub(super) struct AllowedToolsView<'a> {
        mode: &'a str,
        #[serde(serialize_with = "nested_functions")]
        tools: &'a [super::ToolReference],
    }

    impl<'a> From<&'a super::ToolChoice> for ToolChoiceView<'a> {
        fn from(choice: &'a super::ToolChoice) -> Self {
            match choice {
                super::ToolChoice::Value(value) => Self::Value(value),
                super::ToolChoice::Function {
                    tool_type,
                    function,
                } => Self::Function {
                    tool_type,
                    function,
                },
                super::ToolChoice::AllowedTools {
                    tool_type,
                    mode,
                    tools,
                } => Self::AllowedTools {
                    tool_type,
                    allowed_tools: AllowedToolsView { mode, tools },
                },
            }
        }
    }

    /// The allowed-tools list with each function reference in the contract's
    /// nested spelling; a reference of another kind keeps its own shape.
    fn nested_functions<S: serde::Serializer>(
        tools: &[super::ToolReference],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(tools.iter().map(ToolReferenceView))
    }

    struct ToolReferenceView<'a>(&'a super::ToolReference);

    impl Serialize for ToolReferenceView<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            #[derive(Serialize)]
            struct NestedFunction<'a> {
                #[serde(rename = "type")]
                tool_type: &'a str,
                function: FunctionName<'a>,
            }
            #[derive(Serialize)]
            struct FunctionName<'a> {
                name: &'a str,
            }
            match self.0 {
                super::ToolReference::Function { name } => NestedFunction {
                    tool_type: "function",
                    function: FunctionName { name },
                }
                .serialize(serializer),
                other => other.serialize(serializer),
            }
        }
    }
}

mod tool_choice_de {
    use std::fmt;

    use serde::{
        de::{
            self,
            value::{MapAccessDeserializer, SeqAccessDeserializer},
            DeserializeSeed, MapAccess, SeqAccess, Visitor,
        },
        Deserialize, Deserializer,
    };

    use super::{
        insert_function_extra, wire::AllowedToolReference, FieldKeySeed, FunctionChoice,
        ToolChoice, ToolChoiceValue, ToolReference,
    };

    const UNTAGGED_ERR: &str = "data did not match any variant of untagged enum ToolChoice";

    #[inline]
    fn put<T>(slot: &mut Option<Option<T>>, value: Option<T>) {
        *slot = Some(if slot.is_none() { value } else { None });
    }

    fn drain_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(OptNull)?.is_some() {}
        Ok(())
    }

    fn no_more<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<bool, A::Error> {
        if seq.next_element_seed(OptNull)?.is_none() {
            return Ok(true);
        }
        drain_seq(seq).map(|()| false)
    }

    macro_rules! opt_seed {
        ($name:ident -> $ty:ty, { $($methods:tt)* }) => {
            opt_seed!($name -> $ty, unit = None, { $($methods)* });
        };
        ($name:ident -> $ty:ty, unit = $unit:expr, { $($methods:tt)* }) => {
            struct $name;
            impl<'de> DeserializeSeed<'de> for $name {
                type Value = Option<$ty>;
                #[inline(always)]
                fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> { d.deserialize_any(self) }
            }
            impl<'de> Visitor<'de> for $name {
                type Value = Option<$ty>;
                fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result { f.write_str("a value") }
                fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> { Ok(None) }
                fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> { Ok(None) }
                fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> { Ok(None) }
                fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> { Ok(None) }
                fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> { Ok($unit) }
                $($methods)*
            }
        };
    }

    opt_seed!(OptNull -> (), unit = Some(()), {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) }
        fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<Self::Value, A::Error> { drain_seq(s).map(|()| None) }
        fn visit_map<A: MapAccess<'de>>(self, m: A) -> Result<Self::Value, A::Error> { drain_map(m).map(|()| None) }
    });

    struct KeyFn(fn(&str) -> u8);
    impl<'de> DeserializeSeed<'de> for KeyFn {
        type Value = u8;
        #[inline]
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<u8, D::Error> {
            d.deserialize_str(self)
        }
    }
    impl Visitor<'_> for KeyFn {
        type Value = u8;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a key")
        }
        #[inline]
        fn visit_str<E: de::Error>(self, v: &str) -> Result<u8, E> {
            Ok((self.0)(v))
        }
    }

    struct Track<'a, A>(&'a mut bool, A);
    impl<'de, A: MapAccess<'de>> MapAccess<'de> for Track<'_, A> {
        type Error = A::Error;
        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            s: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            self.1.next_key_seed(s).inspect_err(|_| *self.0 = true)
        }
        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            s: V,
        ) -> Result<V::Value, Self::Error> {
            self.1.next_value_seed(s).inspect_err(|_| *self.0 = true)
        }
        fn size_hint(&self) -> Option<usize> {
            self.1.size_hint()
        }
    }
    impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Track<'_, A> {
        type Error = A::Error;
        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            s: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            self.1.next_element_seed(s).inspect_err(|_| *self.0 = true)
        }
        fn size_hint(&self) -> Option<usize> {
            self.1.size_hint()
        }
    }

    fn drain_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
        while map.next_entry_seed(OptNull, OptNull)?.is_some() {}
        Ok(())
    }

    opt_seed!(OptString -> String, {
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> { Ok(Some(v.to_owned())) }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> { Ok(Some(v)) }
        fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<Self::Value, A::Error> { drain_seq(s).map(|()| None) }
        fn visit_map<A: MapAccess<'de>>(self, m: A) -> Result<Self::Value, A::Error> { drain_map(m).map(|()| None) }
    });

    opt_seed!(OptFunctionChoice -> FunctionChoice, {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let Some(Some(name)) = seq.next_element_seed(OptString)? else {
                return drain_seq(seq).map(|()| None);
            };
            Ok(no_more(seq)?.then_some(FunctionChoice { name, extra: serde_json::Map::new() }))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let (mut name, mut extra, mut unknown_key) = (None, serde_json::Map::new(), None);
            let name_field = |k: &str| (k == "name").then_some(0);
            while let Some(k) = map.next_key_seed(FieldKeySeed(name_field, &mut unknown_key))? {
                if k.is_some() {
                    put(&mut name, map.next_value_seed(OptString)?);
                } else {
                    insert_function_extra(&mut extra, &mut unknown_key, &mut map)?;
                }
            }
            Ok(name.flatten().map(|name| FunctionChoice { name, extra }))
        }
    });

    fn try_tool_ref<'de, D: Deserializer<'de>>(
        err: bool,
        res: Result<AllowedToolReference, D::Error>,
    ) -> Result<Option<ToolReference>, D::Error> {
        match res {
            Ok(r) => Ok(Some(r.into())),
            Err(e) if err => Err(e),
            Err(_) => Ok(None),
        }
    }

    opt_seed!(OptToolRef -> ToolReference, {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) }
        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            let mut err = false;
            let res = AllowedToolReference::deserialize(SeqAccessDeserializer::new(Track(&mut err, seq)));
            try_tool_ref::<SeqAccessDeserializer<Track<'_, A>>>(err, res)
        }
        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            let mut err = false;
            let res = AllowedToolReference::deserialize(MapAccessDeserializer::new(Track(&mut err, map)));
            try_tool_ref::<MapAccessDeserializer<Track<'_, A>>>(err, res)
        }
    });

    opt_seed!(OptToolRefs -> Vec<ToolReference>, {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) }
        fn visit_map<A: MapAccess<'de>>(self, m: A) -> Result<Self::Value, A::Error> { drain_map(m).map(|()| None) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min((1 << 20) / size_of::<ToolReference>().max(1));
            let mut items = Vec::with_capacity(cap);
            while let Some(item) = seq.next_element_seed(OptToolRef)? {
                let Some(item) = item else { return drain_seq(seq).map(|()| None); };
                items.push(item);
            }
            Ok(Some(items))
        }
    });

    opt_seed!(OptAllowedTools -> (String, Vec<ToolReference>), {
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> { Ok(None) }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let Some(Some(mode)) = seq.next_element_seed(OptString)? else {
                return drain_seq(seq).map(|()| None);
            };
            let Some(Some(tools)) = seq.next_element_seed(OptToolRefs)? else {
                return drain_seq(seq).map(|()| None);
            };
            Ok(no_more(seq)?.then_some((mode, tools)))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let (mut mode, mut tools) = (None, None);
            while let Some(k) = map.next_key_seed(KeyFn(|k| match k { "mode" => 0, "tools" => 1, _ => 2 }))? {
                match k {
                    0 => put(&mut mode, map.next_value_seed(OptString)?),
                    1 => put(&mut tools, map.next_value_seed(OptToolRefs)?),
                    _ => { map.next_value_seed(OptNull)?; }
                }
            }
            Ok(mode.flatten().zip(tools.flatten()))
        }
    });

    #[inline(never)]
    fn deserialize_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<Option<ToolChoice>, A::Error> {
        let (mut tool_type, mut function, mut allowed_tools, mut mode, mut tools) =
            (None, None, None, None, None);
        let (mut count, mut unit_choice) = (0usize, None);
        while let Some(k) = map.next_key_seed(KeyFn(|k| match k {
            "type" => 0,
            "function" => 1,
            "allowed_tools" => 2,
            "mode" => 3,
            "tools" => 4,
            "auto" => 5,
            "required" => 6,
            "none" => 7,
            _ => 8,
        }))? {
            count += 1;
            match k {
                0 => put(&mut tool_type, map.next_value_seed(OptString)?),
                1 => put(&mut function, map.next_value_seed(OptFunctionChoice)?),
                2 => put(&mut allowed_tools, map.next_value_seed(OptAllowedTools)?),
                3 => put(&mut mode, map.next_value_seed(OptString)?),
                4 => put(&mut tools, map.next_value_seed(OptToolRefs)?),
                5..=7 if map.next_value_seed(OptNull)?.is_some() && count == 1 => {
                    unit_choice = Some(match k {
                        5 => ToolChoiceValue::Auto,
                        6 => ToolChoiceValue::Required,
                        _ => ToolChoiceValue::None,
                    });
                }
                5..=7 => {}
                _ => {
                    map.next_value_seed(OptNull)?;
                }
            }
        }
        if let (1, Some(v)) = (count, unit_choice) {
            return Ok(Some(ToolChoice::Value(v)));
        }
        let Some(tool_type) = tool_type.flatten() else {
            return Ok(None);
        };
        if let Some(function) = function.flatten() {
            return Ok(Some(ToolChoice::Function {
                tool_type,
                function,
            }));
        }
        let allowed = allowed_tools
            .flatten()
            .or_else(|| mode.flatten().zip(tools.flatten()));
        Ok(allowed.map(|(mode, tools)| ToolChoice::AllowedTools {
            tool_type,
            mode,
            tools,
        }))
    }

    opt_seed!(ToolChoiceOpt -> ToolChoice, {
        #[inline(always)]
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(match v {
                "auto" => Some(ToolChoice::Value(ToolChoiceValue::Auto)),
                "required" => Some(ToolChoice::Value(ToolChoiceValue::Required)),
                "none" => Some(ToolChoice::Value(ToolChoiceValue::None)),
                _ => None,
            })
        }
        fn visit_seq<A: SeqAccess<'de>>(self, s: A) -> Result<Self::Value, A::Error> { drain_seq(s).map(|()| None) }
        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> { deserialize_map(map) }
    });

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<ToolChoice, D::Error> {
        d.deserialize_any(ToolChoiceOpt)?
            .ok_or_else(|| de::Error::custom(UNTAGGED_ERR))
    }
}

/// Fields `S` of an object, with the keys beside them it does not model.
#[derive(Deserialize)]
struct WithExtra<S> {
    #[serde(flatten)]
    fields: S,
    #[serde(flatten)]
    extra: ExtraFields,
}

/// Reads fields `S` from an object, keeping its other keys, or from an array
/// of them in order: the derive reads no array for a struct with a flattened
/// field, and these objects are read from one.
pub(crate) struct MapOrSeq<S>(pub(crate) std::marker::PhantomData<fn() -> S>);

impl<'de, S: Deserialize<'de>> Visitor<'de> for MapOrSeq<S> {
    type Value = (S, ExtraFields);

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an object or an array of its fields")
    }

    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        WithExtra::<S>::deserialize(de::value::MapAccessDeserializer::new(map))
            .map(|read| (read.fields, read.extra))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        S::deserialize(SeqAccessDeserializer::new(seq))
            .map(|fields| (fields, ExtraFields::default()))
    }
}

/// Function choice specification for ToolChoice::Function
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct FunctionChoice {
    pub name: String,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

impl<'de> Deserialize<'de> for FunctionChoice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Name {
            name: String,
        }
        let (Name { name }, extra) = deserializer.deserialize_struct(
            "FunctionChoice",
            &["name"],
            MapOrSeq::<Name>(std::marker::PhantomData),
        )?;
        Ok(Self {
            name,
            extra: extra.into(),
        })
    }
}

/// Tool reference for ToolChoice::AllowedTools
///
/// Represents a reference to a specific tool in the allowed_tools array.
/// Different tool types have different required fields.
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ToolReference {
    /// Reference to a function tool
    #[serde(rename = "function")]
    Function { name: String },

    /// Reference to an MCP tool
    #[serde(rename = "mcp")]
    Mcp {
        server_label: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },

    /// File search hosted tool
    #[serde(rename = "file_search")]
    FileSearch,

    /// Web search preview hosted tool
    #[serde(rename = "web_search_preview")]
    WebSearchPreview,

    /// Computer use preview hosted tool
    #[serde(rename = "computer_use_preview")]
    ComputerUsePreview,

    /// Code interpreter hosted tool
    #[serde(rename = "code_interpreter")]
    CodeInterpreter,

    /// Image generation hosted tool
    #[serde(rename = "image_generation")]
    ImageGeneration,
}

impl ToolReference {
    /// Get a unique identifier for this tool reference
    pub fn identifier(&self) -> String {
        match self {
            ToolReference::Function { name } => format!("function:{name}"),
            ToolReference::Mcp { server_label, name } => {
                if let Some(n) = name {
                    format!("mcp:{server_label}:{n}")
                } else {
                    format!("mcp:{server_label}")
                }
            }
            ToolReference::FileSearch => "file_search".to_string(),
            ToolReference::WebSearchPreview => "web_search_preview".to_string(),
            ToolReference::ComputerUsePreview => "computer_use_preview".to_string(),
            ToolReference::CodeInterpreter => "code_interpreter".to_string(),
            ToolReference::ImageGeneration => "image_generation".to_string(),
        }
    }

    /// Get the tool name if this is a function tool
    pub fn function_name(&self) -> Option<&str> {
        match self {
            ToolReference::Function { name } => Some(name.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String, // "function"
    pub function: Function,
    #[serde(flatten)]
    #[schemars(skip)]
    pub extra: Map<String, Value>,
}

const _: fn(&Tool) = |Tool {
                          tool_type: _,
                          function: _,
                          extra: _,
                      }| {};

#[cold]
#[inline(never)]
fn bytes_str<E: de::Error>(v: &[u8], allow: bool, exp: &dyn de::Expected) -> Result<String, E> {
    if !allow {
        return Err(de::Error::invalid_type(de::Unexpected::Bytes(v), exp));
    }
    std::str::from_utf8(v)
        .map(str::to_owned)
        .map_err(|_| de::Error::invalid_value(de::Unexpected::Bytes(v), exp))
}

struct StrSeed<const BYTES: bool, const SLOT: u8 = 0>;
impl<'de, const BYTES: bool, const SLOT: u8> DeserializeSeed<'de> for StrSeed<BYTES, SLOT> {
    type Value = String;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
        if BYTES {
            d.deserialize_string(self)
        } else {
            d.deserialize_str(self)
        }
    }
}
impl<'de, const BYTES: bool, const SLOT: u8> Visitor<'de> for StrSeed<BYTES, SLOT> {
    type Value = String;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(if BYTES { "a string" } else { "a string key" })
    }
    #[inline(always)]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
        Ok(v.to_owned())
    }
    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<String, E> {
        Ok(v.to_owned())
    }
    #[inline(always)]
    fn visit_string<E: de::Error>(self, v: String) -> Result<String, E> {
        Ok(v)
    }
    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<String, E> {
        bytes_str(v, BYTES, &self)
    }
    fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<String, E> {
        bytes_str(&v, BYTES, &self)
    }
}

struct WriteStringSlot<'a, const SLOT: u8 = 0>(&'a mut String);
impl<'de, const SLOT: u8> DeserializeSeed<'de> for WriteStringSlot<'_, SLOT> {
    type Value = ();
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        write_fresh_slot(self.0, StrSeed::<true, SLOT>.deserialize(d)?);
        Ok(())
    }
}

struct WriteOptSlot<'a, T, S>(&'a mut Option<T>, S);
impl<'de, T, S: DeserializeSeed<'de, Value = T>> DeserializeSeed<'de> for WriteOptSlot<'_, T, S> {
    type Value = ();
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_option(self)
    }
}
impl<'de, T, S: DeserializeSeed<'de, Value = T>> Visitor<'de> for WriteOptSlot<'_, T, S> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("option")
    }
    #[inline(always)]
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    #[inline(always)]
    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    #[inline(always)]
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        write_fresh_slot(self.0, Some(self.1.deserialize(d)?));
        Ok(())
    }
}

#[inline(always)]
fn write_fresh_slot<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

#[cold]
#[inline(never)]
fn missing_required_field<E: de::Error>(seen: u8, fields: &[&'static str]) -> E {
    let idx = seen.trailing_ones() as usize;
    de::Error::missing_field(fields[idx.min(fields.len() - 1)])
}

#[cold]
#[inline(never)]
fn seq_req<'de, A: SeqAccess<'de>, T: Deserialize<'de>>(
    seq: &mut A,
    idx: usize,
    expected: &'static str,
) -> Result<T, A::Error> {
    seq.next_element()?
        .ok_or_else(|| de::Error::invalid_length(idx, &expected))
}

macro_rules! define_struct_field_seed {
    ($field:ident, $seed:ident, [ $( ($var:ident, $name:literal, $idx:literal) ),+ $(,)? ]) => {
        #[repr(u8)]
        #[derive(Clone, Copy)]
        enum $field { $( $var, )+ Ignore }

        struct $seed;
        impl<'de> DeserializeSeed<'de> for $seed {
            type Value = $field;

            #[inline(always)]
            fn deserialize<D2: Deserializer<'de>>(self, d: D2) -> Result<$field, D2::Error> {
                d.deserialize_identifier(self)
            }
        }
        impl<'de> Visitor<'de> for $seed {
            type Value = $field;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("field identifier")
            }

            #[inline(always)]
            fn visit_str<E: de::Error>(self, v: &str) -> Result<$field, E> {
                Ok(match v { $( $name => $field::$var, )+ _ => $field::Ignore })
            }

            #[inline(always)]
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<$field, E> {
                self.visit_str(v)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<$field, E> {
                Ok(match v { $( $idx => $field::$var, )+ _ => $field::Ignore })
            }

            fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<$field, E> {
                std::str::from_utf8(v).map_or(Ok($field::Ignore), |s| self.visit_str(s))
            }
        }
    };
}

macro_rules! set_unique_slot {
    ($seen:expr, $bit:expr, $name:literal, $slot:expr, $val:expr) => {{
        if $seen & ($bit) != 0 {
            return Err(de::Error::duplicate_field($name));
        }
        $seen |= $bit;
        write_fresh_slot(&mut $slot, $val);
    }};
    (seed $seen:expr, $bit:expr, $name:literal, $map:expr, $seed:expr) => {{
        if $seen & ($bit) != 0 {
            return Err(de::Error::duplicate_field($name));
        }
        $seen |= $bit;
        $map.next_value_seed($seed)?;
    }};
}

impl<'de> Deserialize<'de> for Tool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        fn tool_field(v: &str) -> Option<u8> {
            match v {
                "type" => Some(0),
                "function" => Some(1),
                _ => None,
            }
        }

        struct ToolVisitor;
        impl<'de> Visitor<'de> for ToolVisitor {
            type Value = Tool;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("struct Tool")
            }

            #[cold]
            #[inline(never)]
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Tool, A::Error> {
                let exp = "struct Tool with 2 elements";
                let tool_type = seq_req(&mut seq, 0, exp)?;
                let mut function = empty_function();
                seq.next_element_seed(WriteFunction(&mut function))?
                    .ok_or_else(|| de::Error::invalid_length(1, &exp))?;
                Ok(Tool {
                    tool_type,
                    function,
                    extra: Map::new(),
                })
            }

            #[inline]
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Tool, A::Error> {
                let (mut tool_type, mut function, mut seen) =
                    (String::new(), empty_function(), 0u8);
                let (mut extra, mut unknown_key) = (Map::new(), None);
                while let Some(field) =
                    map.next_key_seed(FieldKeySeed(tool_field, &mut unknown_key))?
                {
                    match field {
                        Some(0) => {
                            set_unique_slot!(seed seen, 1, "type", map, WriteStringSlot::<1>(&mut tool_type));
                        }
                        Some(_) => {
                            set_unique_slot!(seed seen, 2, "function", map, WriteFunction(&mut function));
                        }
                        None => insert_function_extra(&mut extra, &mut unknown_key, &mut map)?,
                    }
                }
                if seen != 3 {
                    return Err(missing_required_field(seen, &["type", "function"]));
                }
                Ok(Tool {
                    tool_type,
                    function,
                    extra,
                })
            }
        }

        deserializer.deserialize_struct("Tool", &["type", "function"], ToolVisitor)
    }
}

/// The schema a function declared without `parameters` is read with wherever
/// a schema is needed: per the OpenAI spec, omitting the field defines a
/// function with an empty parameter list.
static EMPTY_PARAMETERS_SCHEMA: LazyLock<Value> = LazyLock::new(|| Value::Object(Map::new()));

struct ParametersValue;
impl<'de> DeserializeSeed<'de> for ParametersValue {
    type Value = Value;
    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        d.deserialize_any(self)
    }
}

struct ParamValSlot<const SLOT: u8>;
impl<'de, const SLOT: u8> DeserializeSeed<'de> for ParamValSlot<SLOT> {
    type Value = Value;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        ParametersValue.deserialize(d)
    }
}

#[inline(always)]
fn param_cap(hint: Option<usize>, extra: usize, min: usize) -> usize {
    hint.unwrap_or(0).min(128).saturating_add(extra).max(min)
}

#[inline(never)]
fn finish_parameters_seq<'de, A: SeqAccess<'de>>(
    first: [Value; 3],
    mut seq: A,
) -> Result<Value, A::Error> {
    let mut out = Vec::with_capacity(param_cap(seq.size_hint(), 3, 4));
    out.extend(first);
    while let Some(v) = seq.next_element_seed(ParamValSlot::<8>)? {
        out.push(v);
    }
    Ok(Value::Array(out))
}

#[cold]
#[inline(never)]
fn reserved_param_map<'de, A: de::MapAccess<'de>>(
    first: String,
    map: A,
) -> Result<Value, A::Error> {
    use de::value::{MapAccessDeserializer, StringDeserializer};
    struct ReplayFirst<A>(Option<String>, A);
    impl<'de, A: de::MapAccess<'de>> de::MapAccess<'de> for ReplayFirst<A> {
        type Error = A::Error;
        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            s: K,
        ) -> Result<Option<K::Value>, A::Error> {
            match self.0.take() {
                Some(k) => s.deserialize(StringDeserializer::new(k)).map(Some),
                None => self.1.next_key_seed(s),
            }
        }
        fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, s: V) -> Result<V::Value, A::Error> {
            self.1.next_value_seed(s)
        }
    }
    Value::deserialize(MapAccessDeserializer::new(ReplayFirst(Some(first), map)))
}

macro_rules! map_of {
    ($n:expr; $($k:expr => $v:expr),+ $(,)?) => {{
        let mut out = Map::with_capacity($n);
        $(out.insert($k, $v);)+
        out
    }};
}

#[inline(never)]
fn finish_parameters_map<'de, A: de::MapAccess<'de>>(
    mut out: Map<String, Value>,
    next_key: String,
    mut map: A,
) -> Result<Value, A::Error> {
    out.insert(next_key, map.next_value_seed(ParamValSlot::<6>)?);
    while let Some(k) = map.next_key_seed(StrSeed::<false, 4>)? {
        out.insert(k, map.next_value_seed(ParamValSlot::<7>)?);
    }
    Ok(Value::Object(out))
}

macro_rules! param_leaf_visitors {
    ($($name:ident($($v:ident: $ty:ty)?) => $body:expr),+ $(,)?) => {
        $( #[inline(always)] fn $name<E: de::Error>(self $(, $v: $ty)?) -> Result<Value, E> { $body } )+
    };
}

impl<'de> Visitor<'de> for ParametersValue {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("any valid JSON value")
    }
    param_leaf_visitors!(
        visit_bool(v: bool) => Ok(Value::Bool(v)),
        visit_i64(v: i64) => Ok(Value::Number(v.into())),
        visit_u64(v: u64) => Ok(Value::Number(v.into())),
        visit_f64(v: f64) => Ok(serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number)),
        visit_i128(v: i128) => serde_json::Number::deserialize(de::value::I128Deserializer::new(v)).map(Value::Number),
        visit_u128(v: u128) => serde_json::Number::deserialize(de::value::U128Deserializer::new(v)).map(Value::Number),
        visit_str(v: &str) => Ok(Value::String(v.to_owned())),
        visit_borrowed_str(v: &'de str) => Ok(Value::String(v.to_owned())),
        visit_string(v: String) => Ok(Value::String(v)),
        visit_none() => Ok(Value::Null),
        visit_unit() => Ok(Value::Null),
    );
    #[inline]
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Value, D::Error> {
        d.deserialize_any(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let Some(v0) = seq.next_element_seed(ParamValSlot::<3>)? else {
            return Ok(Value::Array(Vec::new()));
        };
        let Some(v1) = seq.next_element_seed(ParamValSlot::<4>)? else {
            return Ok(Value::Array(vec![v0]));
        };
        let Some(v2) = seq.next_element_seed(ParamValSlot::<5>)? else {
            return Ok(Value::Array(vec![v0, v1]));
        };
        finish_parameters_seq([v0, v1, v2], seq)
    }
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let Some(k0) = map.next_key_seed(StrSeed::<false, 0>)? else {
            return Ok(Value::Object(Map::new()));
        };
        if k0.starts_with("$serde_json::private::") {
            return reserved_param_map(k0, map);
        }
        let v0 = map.next_value_seed(ParamValSlot::<0>)?;
        let Some(k1) = map.next_key_seed(StrSeed::<false, 1>)? else {
            return Ok(Value::Object(map_of!(1; k0 => v0)));
        };
        let v1 = map.next_value_seed(ParamValSlot::<1>)?;
        let Some(k2) = map.next_key_seed(StrSeed::<false, 2>)? else {
            return Ok(Value::Object(map_of!(2; k0 => v0, k1 => v1)));
        };
        let v2 = map.next_value_seed(ParamValSlot::<2>)?;
        let Some(k3) = map.next_key_seed(StrSeed::<false, 3>)? else {
            return Ok(Value::Object(map_of!(3; k0 => v0, k1 => v1, k2 => v2)));
        };
        let out = map_of!(param_cap(map.size_hint(), 4, 4); k0 => v0, k1 => v1, k2 => v2);
        finish_parameters_map(out, k3, map)
    }
}

/// `parameters` as the client gave it: `None` for an explicit `null` as for
/// an absent field. The serving engine reads both as "no schema" and its own
/// template sees `null` for both, so the two must stay apart from a client's
/// own `{}`, which the template renders as `{}`.
#[inline(always)]
fn deserialize_parameters<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    let value = ParametersValue.deserialize(deserializer)?;
    Ok((!value.is_null()).then_some(value))
}

// `Deserialize` is hand-written in `WriteFunction` below; field
// `#[serde(...)]` attributes here apply only to `Serialize` and `JsonSchema`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct Function {
    pub name: String,
    pub description: Option<String>,
    /// The parameter schema as the client gave it; `None` when it gave none
    /// (the field absent or `null`). Left out of a serialized function then,
    /// as any optional field the client left out (a Responses function tool,
    /// whose reference lists the field as required and nullable, writes `null`
    /// for it: [`crate::responses::FunctionTool`]); the chat template is handed
    /// `null` for it (what the engine's own template reads for such a
    /// function). Read through [`Function::parameters_schema`] where a schema
    /// object is needed.
    #[serde(default, deserialize_with = "deserialize_parameters")]
    pub parameters: Option<Value>, // JSON Schema
    /// Whether to enable strict schema adherence (OpenAI structured outputs)
    pub strict: Option<bool>,
    /// The fields of the function object beyond the ones above, as the request
    /// carried them and in their order: a vendor's extension, such as the
    /// `response` schema some tool corpora describe a tool's result with. The
    /// chat template renders the tool object as given, so they must reach it
    /// as they reach the engine's own template, and a forwarded request keeps
    /// them.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

const _: fn(&Function) = |f| {
    let Function {
        name: _,
        description: _,
        parameters: _,
        strict: _,
        extra: _,
    } = f;
};

#[inline(always)]
fn function_field(v: &str) -> Option<u8> {
    match v {
        "name" => Some(0),
        "description" => Some(1),
        "parameters" => Some(2),
        "strict" => Some(3),
        _ => None,
    }
}

#[inline(never)]
fn store_unknown_key(slot: &mut Option<String>, v: &str) {
    *slot = Some(v.to_owned());
}

/// Reads a key to the id `F` gives it, or to `None` with the key kept in the
/// slot, for an object whose unknown keys are kept.
struct FieldKeySeed<'a, F>(F, &'a mut Option<String>);
impl<'de, F: Fn(&str) -> Option<u8>> DeserializeSeed<'de> for FieldKeySeed<'_, F> {
    type Value = Option<u8>;
    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}
impl<F: Fn(&str) -> Option<u8>> Visitor<'_> for FieldKeySeed<'_, F> {
    type Value = Option<u8>;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a field name")
    }
    #[inline(always)]
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Some(id) = (self.0)(v) {
            return Ok(Some(id));
        }
        store_unknown_key(self.1, v);
        Ok(None)
    }
    #[inline]
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Some(id) = (self.0)(&v) {
            return Ok(Some(id));
        }
        *self.1 = Some(v);
        Ok(None)
    }
}

struct WriteParametersSlot<'a>(&'a mut Option<Value>);
impl<'de> DeserializeSeed<'de> for WriteParametersSlot<'_> {
    type Value = ();
    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if let Some(value) = deserialize_parameters(deserializer)? {
            write_fresh_slot(self.0, Some(value));
        }
        Ok(())
    }
}

struct ExtraValueSeed;
impl<'de> DeserializeSeed<'de> for ExtraValueSeed {
    type Value = Value;
    #[inline(never)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        Value::deserialize(deserializer)
    }
}

#[cold]
#[inline(never)]
fn insert_function_extra<'de, A: de::MapAccess<'de>>(
    extra: &mut Map<String, Value>,
    key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    extra.insert(
        key.take().unwrap_or_default(),
        map.next_value_seed(ExtraValueSeed)?,
    );
    Ok(())
}

#[inline(always)]
fn empty_function() -> Function {
    Function {
        name: String::new(),
        description: None,
        parameters: None,
        strict: None,
        extra: Map::new(),
    }
}

struct WriteFunction<'a>(&'a mut Function);

impl<'de> DeserializeSeed<'de> for WriteFunction<'_> {
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for WriteFunction<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("struct Function")
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        const NAMES: [&str; 4] = ["name", "description", "parameters", "strict"];
        let mut seen = 0u8;
        let mut unknown_key = None;
        while let Some(field) = map.next_key_seed(FieldKeySeed(function_field, &mut unknown_key))? {
            let Some(id) = field else {
                insert_function_extra(&mut self.0.extra, &mut unknown_key, &mut map)?;
                continue;
            };
            let bit = 1u8 << id;
            if seen & bit != 0 {
                return Err(de::Error::duplicate_field(NAMES[usize::from(id)]));
            }
            seen |= bit;
            match id {
                0 => map.next_value_seed(WriteStringSlot::<2>(&mut self.0.name))?,
                1 => {
                    map.next_value_seed(WriteOptSlot(&mut self.0.description, StrSeed::<true, 3>))?;
                }
                2 => map.next_value_seed(WriteParametersSlot(&mut self.0.parameters))?,
                _ => map.next_value_seed(WriteOptSlot(
                    &mut self.0.strict,
                    std::marker::PhantomData::<bool>,
                ))?,
            }
        }
        if seen & 1 == 0 {
            return Err(de::Error::missing_field("name"));
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for Function {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut out = empty_function();
        WriteFunction(&mut out).deserialize(deserializer)?;
        Ok(out)
    }
}

impl Function {
    /// The schema the function is read with: the client's, or the empty
    /// schema when it gave none. The constraint builders, the structural tags
    /// and the parsers read an object; only the template sees the difference.
    pub fn parameters_schema(&self) -> &Value {
        self.parameters.as_ref().unwrap_or(&EMPTY_PARAMETERS_SCHEMA)
    }
}

#[cfg(feature = "axum")]
mod fast_tools {
    use std::{borrow::Cow, sync::Arc};

    use serde_json::{Map, Number, Value};

    use super::{empty_function, Function, Tool};
    use crate::rerank::fast_json::{read_key_slow, read_str};

    #[inline(always)]
    fn ws(s: &str) -> &str {
        if s.as_bytes().first().is_some_and(|&b| b <= b' ') {
            ws_slow(s)
        } else {
            s
        }
    }

    #[cold]
    #[inline(never)]
    fn ws_slow(s: &str) -> &str {
        &s[s.bytes().take_while(|b| b" \t\n\r".contains(b)).count()..]
    }

    #[inline(always)]
    fn read_plain_body(rest: &str) -> Option<(&str, &str)> {
        let bytes = rest.as_bytes();
        for (idx, c) in bytes.as_chunks::<16>().0.iter().enumerate() {
            let mut m = 0u16;
            for (i, &b) in c.iter().enumerate() {
                m |= u16::from(b < 0x20 || b == b'"' || b == b'\\') << i;
            }
            if m != 0 {
                let off = idx * 16 + m.trailing_zeros() as usize;
                if *bytes.get(off)? == b'"' {
                    return Some((&rest[..off], &rest[off + 1..]));
                }
                return None;
            }
        }
        let base = bytes.len() & !15;
        for (i, &b) in bytes.get(base..)?.iter().enumerate() {
            if b == b'"' {
                return Some((&rest[..base + i], &rest[base + i + 1..]));
            }
            if b == b'\\' || b < 0x20 {
                return None;
            }
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn read_str_slow(s: &str) -> Option<(String, &str)> {
        let mut out = String::new();
        let rest = read_str(s, &mut out)?;
        Some((out, rest))
    }

    #[inline(always)]
    fn read_str_val(s: &str) -> Option<(String, &str)> {
        match read_plain_body(s.strip_prefix('"')?) {
            Some((v, r)) => Some((v.to_owned(), r)),
            None => read_str_slow(s),
        }
    }

    #[inline(always)]
    fn read_key_cow(s: &str) -> Option<(Cow<'_, str>, &str)> {
        match read_plain_body(s.strip_prefix('"')?) {
            Some((k, after)) => Some((Cow::Borrowed(k), ws(ws(after).strip_prefix(':')?))),
            None => read_key_slow(s),
        }
    }

    #[cold]
    #[inline(never)]
    fn parse_sentinel_obj(obj_start: &str, rem: u8) -> Option<(Value, &str)> {
        let mut st = serde_json::Deserializer::from_str(obj_start).into_iter::<Value>();
        let val = st.next()?.ok()?;
        let n = st.byte_offset();
        (n < usize::from(rem) * 2).then_some(())?;
        Some((val, obj_start.get(n..)?))
    }

    #[cold]
    #[inline(never)]
    fn parse_num_slow(s: &str) -> Option<(Value, &str)> {
        let mut st = serde_json::Deserializer::from_str(s).into_iter::<Number>();
        Some((Value::Number(st.next()?.ok()?), s.get(st.byte_offset()..)?))
    }

    #[cold]
    #[inline(never)]
    fn parse_num(s: &str) -> Option<(Value, &str)> {
        let (b, neg) = (s.as_bytes(), s.starts_with('-'));
        let (start, &b0) = (usize::from(neg), b.get(usize::from(neg))?);
        if !b0.is_ascii_digit() || (neg && b0 == b'0') {
            return neg.then(|| parse_num_slow(s))?;
        }
        let (mut val, mut i) = (u64::from(b0 - b'0'), start + 1);
        while b0 != b'0' && b.get(i).is_some_and(u8::is_ascii_digit) {
            if i - start >= 18 {
                return parse_num_slow(s);
            }
            val = val * 10 + u64::from(b[i] - b'0');
            i += 1;
        }
        if matches!(b.get(i), Some(b'0'..=b'9' | b'.' | b'e' | b'E')) {
            return parse_num_slow(s);
        }
        let num = if neg {
            (-(val as i64)).into()
        } else {
            val.into()
        };
        Some((Value::Number(num), s.get(i..)?))
    }

    #[inline(never)]
    fn parse_param_arr_rest(mut s: &str, rem: u8, first: [Value; 3]) -> Option<(Value, &str)> {
        let mut out = Vec::with_capacity(4);
        out.extend(first);
        loop {
            let (v, r) = parse_param_val(s, rem)?;
            out.push(v);
            let r = ws(r);
            let Some(next) = r.strip_prefix(',') else {
                return Some((Value::Array(out), r.strip_prefix(']')?));
            };
            s = ws(next);
        }
    }

    #[inline(never)]
    fn parse_param_arr(s: &str, rem: u8) -> Option<(Value, &str)> {
        let (sub, s) = (rem.checked_sub(1).filter(|&d| d > 0)?, ws(s));
        if let Some(r) = s.strip_prefix(']') {
            return Some((Value::Array(Vec::new()), r));
        }
        macro_rules! step {
            ($s:expr; $($prev:expr),*) => {{
                let (v, r) = parse_param_val($s, sub)?;
                let r = ws(r);
                match r.strip_prefix(',') {
                    Some(n) => (v, ws(n)),
                    None => return Some((Value::Array(vec![$($prev,)* v]), r.strip_prefix(']')?)),
                }
            }};
        }
        let (v0, s) = step!(s;);
        let (v1, s) = step!(s; v0);
        let (v2, s) = step!(s; v0, v1);
        parse_param_arr_rest(s, sub, [v0, v1, v2])
    }

    #[inline(never)]
    fn parse_param_obj_rest(
        mut s: &str,
        sub: u8,
        first: [(String, Value); 3],
    ) -> Option<(Value, &str)> {
        let mut out = Map::with_capacity(4);
        out.extend(first);
        loop {
            let (k, r) = read_str_val(s)?;
            let (v, r) = parse_param_val(ws(ws(r).strip_prefix(':')?), sub)?;
            out.insert(k, v);
            let r = ws(r);
            let Some(next) = r.strip_prefix(',') else {
                return Some((Value::Object(out), r.strip_prefix('}')?));
            };
            s = ws(next);
        }
    }

    #[inline(never)]
    fn parse_param_obj(obj_start: &str, rem: u8) -> Option<(Value, &str)> {
        let (sub, s) = (
            rem.checked_sub(1).filter(|&d| d > 0)?,
            ws(obj_start.get(1..)?),
        );
        if let Some(r) = s.strip_prefix('}') {
            return Some((Value::Object(Map::new()), r));
        }
        macro_rules! step {
            ($s:expr, $n:expr, $chk:expr; $($pk:expr => $pv:expr),*) => {{
                let (k, r) = read_str_val($s)?;
                if $chk && k.starts_with("$serde_json::private::") { return parse_sentinel_obj(obj_start, rem); }
                let (v, r) = parse_param_val(ws(ws(r).strip_prefix(':')?), sub)?;
                let r = ws(r);
                match r.strip_prefix(',') {
                    Some(n) => ((k, v), ws(n)),
                    None => return Some((Value::Object(map_of!($n; $($pk => $pv,)* k => v)), r.strip_prefix('}')?)),
                }
            }};
        }
        let (e0, s) = step!(s, 1, true;);
        let (e1, s) = step!(s, 2, false; e0.0 => e0.1);
        let (e2, s) = step!(s, 3, false; e0.0 => e0.1, e1.0 => e1.1);
        parse_param_obj_rest(s, sub, [e0, e1, e2])
    }

    #[inline(always)]
    fn parse_param_val(s: &str, rem: u8) -> Option<(Value, &str)> {
        match *s.as_bytes().first()? {
            b'"' => read_str_val(s).map(|(v, r)| (Value::String(v), r)),
            b'{' => parse_param_obj(s, rem),
            b'[' => parse_param_arr(s.get(1..)?, rem),
            b't' => Some((Value::Bool(true), s.strip_prefix("true")?)),
            b'f' => Some((Value::Bool(false), s.strip_prefix("false")?)),
            b'n' => Some((Value::Null, s.strip_prefix("null")?)),
            b'-' | b'0'..=b'9' => parse_num(s),
            _ => None,
        }
    }

    #[cold]
    #[inline(never)]
    fn parse_function_extra<'a>(
        k: Cow<'a, str>,
        r: &'a str,
        extra: &mut Map<String, Value>,
        rem: u8,
    ) -> Option<&'a str> {
        let (v, rest) = parse_param_val(r, rem)?;
        extra.insert(k.into_owned(), v);
        Some(rest)
    }

    #[inline(never)]
    fn parse_function(s: &str) -> Option<(Function, &str)> {
        let mut s = ws(s.strip_prefix('{')?);
        (!s.starts_with('}')).then_some(())?;
        let (mut f, mut seen) = (empty_function(), 0u8);
        loop {
            let (k, r) = [
                ("\"name\":", "name"),
                ("\"description\":", "description"),
                ("\"parameters\":", "parameters"),
                ("\"strict\":", "strict"),
            ]
            .into_iter()
            .find_map(|(p, n)| s.strip_prefix(p).map(|x| (Cow::Borrowed(n), ws(x))))
            .or_else(|| read_key_cow(s))?;
            match super::function_field(&k) {
                Some(0) if seen & 1 == 0 => {
                    seen |= 1;
                    (f.name, s) = read_str_val(r)?;
                }
                Some(1) if seen & 2 == 0 => {
                    seen |= 2;
                    if let Some(x) = r.strip_prefix("null") {
                        s = x;
                    } else {
                        let (v, x) = read_str_val(r)?;
                        (f.description, s) = (Some(v), x);
                    }
                }
                Some(2) if seen & 4 == 0 => {
                    seen |= 4;
                    let (v, x) = parse_param_val(r, 124)?;
                    (f.parameters, s) = ((!v.is_null()).then_some(v), x);
                }
                Some(3) if seen & 8 == 0 => {
                    seen |= 8;
                    (f.strict, s) = r
                        .strip_prefix("true")
                        .map(|x| (Some(true), x))
                        .or_else(|| r.strip_prefix("false").map(|x| (Some(false), x)))
                        .or_else(|| r.strip_prefix("null").map(|x| (None, x)))?;
                }
                Some(_) => return None,
                None => s = parse_function_extra(k, r, &mut f.extra, 124)?,
            }
            s = ws(s);
            let Some(next) = s.strip_prefix(',') else {
                s = s.strip_prefix('}')?;
                break;
            };
            s = ws(next);
        }
        (seen & 1 != 0).then_some((f, s))
    }

    #[inline(always)]
    fn mk_tool(tool_type: String, function: Function, extra: Map<String, Value>) -> Tool {
        Tool {
            tool_type,
            function,
            extra,
        }
    }

    #[cold]
    #[inline(never)]
    fn parse_tool_general(
        mut s: &str,
        mut t: String,
        mut f: Function,
        mut m: u8,
    ) -> Option<(Tool, &str)> {
        if m == 0 {
            if let Some(a) = s.strip_prefix('[') {
                let (t0, a) = read_str_val(ws(a))?;
                let (f0, a) = parse_function(ws(ws(a).strip_prefix(',')?))?;
                return Some((mk_tool(t0, f0, Map::new()), ws(a).strip_prefix(']')?));
            }
            s = ws(s.strip_prefix('{')?);
            (!s.starts_with('}')).then_some(())?;
        }
        let mut extra = Map::new();
        loop {
            let (k, r) = read_key_cow(s)?;
            match &*k {
                "type" if m & 1 == 0 => {
                    m |= 1;
                    (t, s) = read_str_val(r)?;
                }
                "function" if m & 2 == 0 => {
                    m |= 2;
                    (f, s) = parse_function(r)?;
                }
                "type" | "function" => return None,
                // A tool's key is one level above a function's.
                _ => s = parse_function_extra(k, r, &mut extra, 125)?,
            }
            s = ws(s);
            let Some(next) = s.strip_prefix(',') else {
                s = s.strip_prefix('}')?;
                break;
            };
            s = ws(next);
        }
        (m == 3).then_some((mk_tool(t, f, extra), s))
    }

    #[inline(always)]
    fn parse_tool(s: &str) -> Option<(Tool, &str)> {
        if let Some(r) = s.strip_prefix(r#"{"type":"function","function":"#) {
            let (f, rest) = parse_function(ws(r))?;
            let (rest, t) = (ws(rest), String::from("function"));
            if let Some(after) = rest.strip_prefix('}') {
                return Some((mk_tool(t, f, Map::new()), after));
            }
            return parse_tool_general(ws(rest.strip_prefix(',')?), t, f, 3);
        }
        parse_tool_general(s, String::new(), empty_function(), 0)
    }

    /// Reads top-level `"tools"` (`Option<Arc<[Tool]>>`), enforcing depth-128 from the root and
    /// delegating first-key `$serde_json::private::` objects under `2 * rem` bytes to
    /// `serde_json::Value`.
    ///
    /// `None` covers errors and declined valid shapes, so callers must fall back to `serde_json`.
    #[inline(never)]
    pub(crate) fn parse_arc_tools_str(text: &str) -> Option<(Option<Arc<[Tool]>>, &str)> {
        let s = ws(text);
        if let Some(r) = s.strip_prefix("null") {
            return Some((None, r));
        }
        let s = ws(s.strip_prefix('[')?);
        if let Some(r) = s.strip_prefix(']') {
            return Some((Some(Arc::from([])), r));
        }
        let (t0, r) = parse_tool(s)?;
        let r = ws(r);
        let Some(next) = r.strip_prefix(',') else {
            return Some((Some(Arc::from([t0])), r.strip_prefix(']')?));
        };
        let (mut s, mut tools) = (ws(next), Vec::with_capacity(4));
        tools.push(t0);
        loop {
            let (t, r) = parse_tool(s)?;
            tools.push(t);
            let r = ws(r);
            let Some(next) = r.strip_prefix(',') else {
                return Some((Some(Arc::from(tools)), r.strip_prefix(']')?));
            };
            s = ws(next);
        }
    }
}

#[cfg(feature = "axum")]
pub(crate) use fast_tools::parse_arc_tools_str;

#[derive(Debug, Clone, schemars::JsonSchema)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String, // "function"
    pub function: FunctionCallResponse,
}

impl<'de> Deserialize<'de> for ToolCall {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        define_struct_field_seed!(
            Field,
            FieldSeed,
            [(Id, "id", 0), (Type, "type", 1), (Function, "function", 2)]
        );

        struct ToolCallVisitor;
        impl<'de> Visitor<'de> for ToolCallVisitor {
            type Value = ToolCall;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("struct ToolCall")
            }

            #[cold]
            #[inline(never)]
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ToolCall, A::Error> {
                let expected = "struct ToolCall with 3 elements";
                let id = seq_req(&mut seq, 0, expected)?;
                let tool_type = seq_req(&mut seq, 1, expected)?;
                let mut function = FunctionCallResponse {
                    name: String::new(),
                    arguments: None,
                };
                if seq
                    .next_element_seed(WriteFunctionCallResponse(&mut function))?
                    .is_none()
                {
                    return Err(de::Error::invalid_length(2, &expected));
                }
                Ok(ToolCall {
                    id,
                    tool_type,
                    function,
                })
            }

            #[inline(never)]
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<ToolCall, A::Error> {
                let mut id = String::new();
                let mut tool_type = String::new();
                let mut function = FunctionCallResponse {
                    name: String::new(),
                    arguments: None,
                };
                let mut seen: u8 = 0;
                while let Some(field) = map.next_key_seed(FieldSeed)? {
                    match field {
                        Field::Id => set_unique_slot!(seen, 1, "id", id, map.next_value()?),
                        Field::Type => {
                            set_unique_slot!(seen, 2, "type", tool_type, map.next_value()?);
                        }
                        Field::Function => set_unique_slot!(
                            seed seen,
                            4,
                            "function",
                            map,
                            WriteFunctionCallResponse(&mut function)
                        ),
                        Field::Ignore => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                if seen != 7 {
                    return Err(missing_required_field(seen, &["id", "type", "function"]));
                }
                Ok(ToolCall {
                    id,
                    tool_type,
                    function,
                })
            }
        }

        deserializer.deserialize_struct("ToolCall", &["id", "type", "function"], ToolCallVisitor)
    }
}

/// Deprecated `function_call` field from the OpenAI API.
/// Can be `"none"`, `"auto"`, or `{"name": "function_name"}`.
#[derive(Debug, Clone)]
pub enum FunctionCall {
    None,
    Auto,
    Function { name: String },
}

impl Serialize for FunctionCall {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            FunctionCall::None => serializer.serialize_str("none"),
            FunctionCall::Auto => serializer.serialize_str("auto"),
            FunctionCall::Function { name } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("name", name)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for FunctionCall {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Buffered strictly: the plain value reader keeps the last of a repeated `name`.
        let value = StrictValue.deserialize(deserializer)?;
        match &value {
            Value::String(s) => match s.as_str() {
                "none" => Ok(FunctionCall::None),
                "auto" => Ok(FunctionCall::Auto),
                other => Err(de::Error::custom(format!(
                    "unknown function_call value: \"{other}\""
                ))),
            },
            Value::Object(map) => {
                if let Some(Value::String(name)) = map.get("name") {
                    Ok(FunctionCall::Function { name: name.clone() })
                } else {
                    Err(de::Error::custom(
                        "function_call object must have a \"name\" string field",
                    ))
                }
            }
            _ => Err(de::Error::custom(
                "function_call must be a string or object",
            )),
        }
    }
}

impl schemars::JsonSchema for FunctionCall {
    fn schema_name() -> Cow<'static, str> {
        "FunctionCall".into()
    }
    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let name_schema = generator.subschema_for::<String>();
        schemars::json_schema!({
            "anyOf": [
                {
                    "type": "string",
                    "enum": ["none", "auto"]
                },
                {
                    "type": "object",
                    "properties": { "name": name_schema },
                    "required": ["name"]
                }
            ]
        })
    }
}

#[derive(Debug, Clone, schemars::JsonSchema)]
pub struct FunctionCallResponse {
    pub name: String,
    /// The call's arguments as JSON text, the shape the API documents and a
    /// response carries. A request's history may carry a call's arguments as
    /// the JSON object itself (a client that replays the parsed call rather
    /// than the text it received); the engines accept both shapes and hand
    /// their template an object either way, so both are read here, an
    /// object kept as its JSON text.
    #[serde(default)]
    pub arguments: Option<String>, // JSON string
}

const _: fn(&ToolCall, &FunctionCallResponse) = |c, f| {
    let ToolCall {
        id: _,
        tool_type: _,
        function: _,
    } = c;
    let FunctionCallResponse {
        name: _,
        arguments: _,
    } = f;
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArgOutcome {
    Ok,
    Seq,
    Bool(bool),
    Number,
}

#[cold]
#[inline(never)]
fn arguments_type_error<E: de::Error>(outcome: ArgOutcome) -> Result<(), E> {
    Err(de::Error::invalid_type(
        match outcome {
            ArgOutcome::Seq => de::Unexpected::Seq,
            ArgOutcome::Bool(flag) => de::Unexpected::Bool(flag),
            ArgOutcome::Number | ArgOutcome::Ok => de::Unexpected::Other("a number"),
        },
        &"a JSON string or an object",
    ))
}

struct WriteArgumentsText<'a>(&'a mut Option<String>);

impl<'de> DeserializeSeed<'de> for WriteArgumentsText<'_> {
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        let outcome = deserializer.deserialize_any(self)?;
        if outcome != ArgOutcome::Ok {
            return arguments_type_error(outcome);
        }
        Ok(())
    }
}

fn serialize_small_entries(entries: [Option<(String, Value)>; 4], len: usize) -> String {
    if len == 0 {
        return "{}".to_owned();
    }
    let mut cap = len + 1;
    for (k, v) in entries[..len].iter().flatten() {
        let vlen = match v {
            Value::String(s) => s.len() + 2,
            _ => 4,
        };
        cap += k.len() + 3 + vlen;
    }
    let mut out = String::with_capacity(cap);
    out.push('{');
    for (i, (k, v)) in entries.into_iter().take(len).flatten().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{}:{v}", Value::String(k)));
    }
    out.push('}');
    out
}

macro_rules! arg_num_visitors {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        $( #[cold] fn $name<E: de::Error>(self, _: $ty) -> Result<ArgOutcome, E> { Ok(ArgOutcome::Number) } )+
    };
}

impl<'de> Visitor<'de> for WriteArgumentsText<'_> {
    type Value = ArgOutcome;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON string or an object")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<ArgOutcome, E> {
        write_fresh_slot(self.0, Some(value.to_owned()));
        Ok(ArgOutcome::Ok)
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<ArgOutcome, E> {
        self.visit_str(value)
    }

    #[inline(always)]
    fn visit_string<E: de::Error>(self, value: String) -> Result<ArgOutcome, E> {
        write_fresh_slot(self.0, Some(value));
        Ok(ArgOutcome::Ok)
    }

    fn visit_unit<E: de::Error>(self) -> Result<ArgOutcome, E> {
        Ok(ArgOutcome::Ok)
    }
    fn visit_none<E: de::Error>(self) -> Result<ArgOutcome, E> {
        Ok(ArgOutcome::Ok)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<ArgOutcome, D::Error> {
        deserializer.deserialize_any(self)
    }

    #[inline(never)]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<ArgOutcome, A::Error> {
        let mut small: [Option<(String, Value)>; 4] = [None, None, None, None];
        let mut len = 0usize;
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            if let Some((_, existing)) = small[..len].iter_mut().flatten().find(|(k, _)| *k == key)
            {
                *existing = value;
            } else if len < small.len() {
                small[len] = Some((key, value));
                len += 1;
            } else {
                let mut object: Map<String, Value> = small.into_iter().flatten().collect();
                object.insert(key, value);
                while let Some((k, v)) = map.next_entry::<String, Value>()? {
                    object.insert(k, v);
                }
                write_fresh_slot(self.0, Some(Value::Object(object).to_string()));
                return Ok(ArgOutcome::Ok);
            }
        }
        write_fresh_slot(self.0, Some(serialize_small_entries(small, len)));
        Ok(ArgOutcome::Ok)
    }

    #[cold]
    #[inline(never)]
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<ArgOutcome, A::Error> {
        while seq.next_element::<Value>()?.is_some() {}
        Ok(ArgOutcome::Seq)
    }

    #[cold]
    fn visit_bool<E: de::Error>(self, flag: bool) -> Result<ArgOutcome, E> {
        Ok(ArgOutcome::Bool(flag))
    }

    arg_num_visitors!(
        visit_i64: i64,
        visit_u64: u64,
        visit_f64: f64,
        visit_i128: i128,
        visit_u128: u128,
    );
}

struct WriteFunctionCallResponse<'a>(&'a mut FunctionCallResponse);

impl<'de> DeserializeSeed<'de> for WriteFunctionCallResponse<'_> {
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_struct("FunctionCallResponse", &["name", "arguments"], self)
    }
}

impl<'de> Visitor<'de> for WriteFunctionCallResponse<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("struct FunctionCallResponse")
    }

    #[cold]
    #[inline(never)]
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let name = seq_req(&mut seq, 0, "struct FunctionCallResponse with 2 elements")?;
        write_fresh_slot(&mut self.0.name, name);
        let _ = seq.next_element_seed(WriteArgumentsText(&mut self.0.arguments))?;
        Ok(())
    }

    #[inline]
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        define_struct_field_seed!(
            Field,
            FieldSeed,
            [(Name, "name", 0), (Arguments, "arguments", 1)]
        );

        let mut seen: u8 = 0;
        while let Some(field) = map.next_key_seed(FieldSeed)? {
            match field {
                Field::Name => {
                    set_unique_slot!(seen, 1, "name", self.0.name, map.next_value()?);
                }
                Field::Arguments => set_unique_slot!(
                    seed seen,
                    2,
                    "arguments",
                    map,
                    WriteArgumentsText(&mut self.0.arguments)
                ),
                Field::Ignore => {
                    map.next_value::<de::IgnoredAny>()?;
                }
            }
        }
        if seen & 1 == 0 {
            return Err(de::Error::missing_field("name"));
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for FunctionCallResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut out = FunctionCallResponse {
            name: String::new(),
            arguments: None,
        };
        WriteFunctionCallResponse(&mut out).deserialize(deserializer)?;
        Ok(out)
    }
}

// Distinct `(CALLER, SLOT)` pairs give each hot `u32` field a single monomorphized
// `SerializeStruct::serialize_field` site so LLVM inlines the field write and
// folds `State::First`/`State::Rest` away without changing serialized output.
#[repr(transparent)]
struct InlineU32<const CALLER: u8, const SLOT: u8>(u32);

impl<const CALLER: u8, const SLOT: u8> Serialize for InlineU32<CALLER, SLOT> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0)
    }
}

// Preserves `serialize_some` for formats that encode `Option` tags explicitly
// while keeping each optional field's `serialize_field` monomorphization unique.
#[repr(transparent)]
struct InlineSome<const CALLER: u8, const SLOT: u8, T>(T);

impl<const CALLER: u8, const SLOT: u8, T: Serialize> Serialize for InlineSome<CALLER, SLOT, T> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(&self.0)
    }
}

#[repr(transparent)]
struct InlinePromptDetails<
    'a,
    const CALLER: u8,
    const CACHED: u8,
    const AUDIO: u8,
    const TEXT: u8,
    const IMAGE: u8,
    const CACHE_WRITE: u8,
>(&'a PromptTokenUsageInfo);

impl<
        const CALLER: u8,
        const CACHED: u8,
        const AUDIO: u8,
        const TEXT: u8,
        const IMAGE: u8,
        const CACHE_WRITE: u8,
    > Serialize for InlinePromptDetails<'_, CALLER, CACHED, AUDIO, TEXT, IMAGE, CACHE_WRITE>
{
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0
            .serialize_fields::<CALLER, CACHED, AUDIO, TEXT, IMAGE, CACHE_WRITE, _>(serializer)
    }
}

#[repr(transparent)]
struct InlineCompletionDetails<'a, const CALLER: u8>(&'a CompletionTokensDetails);

impl<const CALLER: u8> Serialize for InlineCompletionDetails<'_, CALLER> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize_fields::<CALLER, _>(serializer)
    }
}

/// Caller-keyed wrapper that inlines `Usage` serialization into one response
/// `to_writer` without sharing field-slot monomorphizations across callers.
#[repr(transparent)]
pub(crate) struct UsageSlot<'a, const CALLER: u8>(pub &'a Usage);

impl<const CALLER: u8> Serialize for UsageSlot<'_, CALLER> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Zero-sized value-tree serializers (e.g. serde_json::value::ser::Serializer) keep
        // Usage out-of-line so outer to_value frames stay compact without extra stack spills.
        if size_of::<S>() == 0 {
            self.0.serialize(serializer)
        } else {
            self.0.serialize_fields::<CALLER, _>(serializer)
        }
    }
}

/// Caller-keyed `Option::Some(&Usage)` wrapper preserving `serialize_some`.
#[repr(transparent)]
pub(crate) struct SomeUsageSlot<'a, const CALLER: u8>(pub &'a Usage);

impl<const CALLER: u8> Serialize for SomeUsageSlot<'_, CALLER> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if size_of::<S>() == 0 {
            serializer.serialize_some(self.0)
        } else {
            serializer.serialize_some(&UsageSlot::<CALLER>(self.0))
        }
    }
}

/// Caller-keyed wrapper that inlines `UsageInfo` serialization into one
/// response `to_writer` without sharing field-slot monomorphizations across callers.
#[repr(transparent)]
pub(crate) struct UsageInfoSlot<'a, const CALLER: u8>(pub &'a UsageInfo);

impl<const CALLER: u8> Serialize for UsageInfoSlot<'_, CALLER> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if size_of::<S>() == 0 {
            self.0.serialize(serializer)
        } else {
            self.0.serialize_fields::<CALLER, _>(serializer)
        }
    }
}

/// Caller-keyed `Option<&UsageInfo>` wrapper preserving `serialize_some`/`serialize_none`.
#[repr(transparent)]
pub(crate) struct OptUsageInfoSlot<'a, const CALLER: u8>(pub Option<&'a UsageInfo>);

impl<const CALLER: u8> Serialize for OptUsageInfoSlot<'_, CALLER> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if size_of::<S>() == 0 {
            self.0.serialize(serializer)
        } else {
            match self.0 {
                Some(info) => serializer.serialize_some(&UsageInfoSlot::<CALLER>(info)),
                None => serializer.serialize_none(),
            }
        }
    }
}

#[serde_with::skip_serializing_none]
// `Serialize` is hand-written below to inline hot field writes while preserving
// Serde `Some`/`skip_field` events, wire JSON, and `JsonSchema` (not `///`).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: Option<PromptTokenUsageInfo>,
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

impl Usage {
    #[inline(always)]
    fn serialize_fields<const CALLER: u8, S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            prompt_tokens_details,
            completion_tokens_details,
        } = self;
        let len = 3
            + usize::from(prompt_tokens_details.is_some())
            + usize::from(completion_tokens_details.is_some());
        let mut s = serializer.serialize_struct("Usage", len)?;
        s.serialize_field("prompt_tokens", &InlineU32::<CALLER, 0>(*prompt_tokens))?;
        s.serialize_field(
            "completion_tokens",
            &InlineU32::<CALLER, 1>(*completion_tokens),
        )?;
        s.serialize_field("total_tokens", &InlineU32::<CALLER, 2>(*total_tokens))?;
        if let Some(details) = prompt_tokens_details {
            s.serialize_field(
                "prompt_tokens_details",
                &InlineSome::<CALLER, 22, _>(InlinePromptDetails::<CALLER, 3, 4, 5, 6, 7>(details)),
            )?;
        } else {
            s.skip_field("prompt_tokens_details")?;
        }
        if let Some(details) = completion_tokens_details {
            s.serialize_field(
                "completion_tokens_details",
                &InlineSome::<CALLER, 23, _>(InlineCompletionDetails::<CALLER>(details)),
            )?;
        } else {
            s.skip_field("completion_tokens_details")?;
        }
        s.end()
    }
}

impl Serialize for Usage {
    #[inline(never)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_fields::<0, _>(serializer)
    }
}

impl Usage {
    /// Create a Usage from prompt and completion token counts
    pub fn from_counts(prompt_tokens: u32, completion_tokens: u32) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }
    }

    /// Add cached token details to this Usage
    pub fn with_cached_tokens(mut self, cached_tokens: u32) -> Self {
        // Zero is evidence of a cold miss, not absence of support, and must remain distinguishable
        // from `prompt_tokens_details: None`.
        self.prompt_tokens_details = Some(PromptTokenUsageInfo {
            cached_tokens,
            audio_tokens: None,
            text_tokens: None,
            image_tokens: None,
            cache_write_tokens: None,
        });
        self
    }

    /// Add reasoning token details to this Usage
    pub fn with_reasoning_tokens(mut self, reasoning_tokens: u32) -> Self {
        if reasoning_tokens > 0 {
            self.completion_tokens_details
                .get_or_insert_default()
                .reasoning_tokens = Some(reasoning_tokens);
        }
        self
    }

    /// Add speculative decoding details to this Usage.
    pub fn with_speculative_tokens(mut self, accepted: u32, drafted: u32) -> Self {
        if accepted > 0 || drafted > 0 {
            let details = self.completion_tokens_details.get_or_insert_default();
            details.accepted_prediction_tokens = Some(accepted);
            // A zero draft count can mean unavailable, not zero proposals.
            details.rejected_prediction_tokens =
                (drafted > 0 && drafted >= accepted).then(|| drafted - accepted);
        }
        self
    }

    /// Drop prompt tokens the provider does not bill (the rendered generation stub).
    pub fn with_unbilled_prompt_tokens(mut self, unbilled: u32) -> Self {
        self.prompt_tokens = self.prompt_tokens.saturating_sub(unbilled);
        self.total_tokens = self.prompt_tokens + self.completion_tokens;
        if let Some(details) = &mut self.prompt_tokens_details {
            details.cached_tokens = details.cached_tokens.min(self.prompt_tokens);
        }
        self
    }

    /// Report the prompt's image tokens: the tokens the gateway's multimodal
    /// expansion wrote into the prompt for the request's images, as
    /// `prompt_tokens_details.image_tokens`. `None` leaves the details as they
    /// are: a request without an image the gateway expanded reports no image
    /// count, as before. The count is kept within `prompt_tokens`, the total
    /// the details break down.
    pub fn with_image_tokens(mut self, image_tokens: Option<u32>) -> Self {
        if let Some(image_tokens) = image_tokens {
            self.prompt_tokens_details
                .get_or_insert(PromptTokenUsageInfo {
                    cached_tokens: 0,
                    audio_tokens: None,
                    text_tokens: None,
                    image_tokens: None,
                    cache_write_tokens: None,
                })
                .image_tokens = Some(image_tokens.min(self.prompt_tokens));
        }
        self
    }

    /// Default detail counters to zero, except unknown speculative rejections.
    /// With explicit accepted tokens, unavailable/inconsistent drafts leave rejected
    /// absent. Default zeros for non-speculative usage are schema defaults, not
    /// measurements of speculative rejection. Otherwise this preserves the
    /// shape the OpenAI API sends on every chat completion
    /// (`prompt_tokens_details.{cached_tokens,audio_tokens}` and
    /// `completion_tokens_details.{reasoning_tokens,audio_tokens,
    /// accepted_prediction_tokens,rejected_prediction_tokens}`), which typed
    /// clients read without a presence check. Counters already set are kept.
    pub fn with_complete_details(mut self) -> Self {
        let prompt = self
            .prompt_tokens_details
            .get_or_insert(PromptTokenUsageInfo {
                cached_tokens: 0,
                audio_tokens: None,
                text_tokens: None,
                image_tokens: None,
                cache_write_tokens: None,
            });
        prompt.audio_tokens.get_or_insert(0);
        let completion = self.completion_tokens_details.get_or_insert_default();
        completion.reasoning_tokens.get_or_insert(0);
        completion.audio_tokens.get_or_insert(0);
        // Explicit accepted (including measured zero) with absent rejected marks
        // unavailable proposals. Preserve it before inserting legacy schema defaults.
        let unknown_rejected = completion.accepted_prediction_tokens.is_some()
            && completion.rejected_prediction_tokens.is_none();
        completion.accepted_prediction_tokens.get_or_insert(0);
        if !unknown_rejected {
            completion.rejected_prediction_tokens.get_or_insert(0);
        }
        self
    }
}

#[serde_with::skip_serializing_none]
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Default, Deserialize, schemars::JsonSchema)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: Option<u32>,
    pub audio_tokens: Option<u32>,
    pub accepted_prediction_tokens: Option<u32>,
    pub rejected_prediction_tokens: Option<u32>,
    pub text_tokens: Option<u32>,
}

impl CompletionTokensDetails {
    #[inline(always)]
    fn serialize_fields<const CALLER: u8, S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            reasoning_tokens,
            audio_tokens,
            accepted_prediction_tokens,
            rejected_prediction_tokens,
            text_tokens,
        } = self;
        let len = usize::from(reasoning_tokens.is_some())
            + usize::from(audio_tokens.is_some())
            + usize::from(accepted_prediction_tokens.is_some())
            + usize::from(rejected_prediction_tokens.is_some())
            + usize::from(text_tokens.is_some());
        let mut s = serializer.serialize_struct("CompletionTokensDetails", len)?;
        if let Some(v) = *reasoning_tokens {
            s.serialize_field("reasoning_tokens", &InlineSome::<CALLER, 8, _>(v))?;
        } else {
            s.skip_field("reasoning_tokens")?;
        }
        if let Some(v) = *audio_tokens {
            s.serialize_field("audio_tokens", &InlineSome::<CALLER, 9, _>(v))?;
        } else {
            s.skip_field("audio_tokens")?;
        }
        if let Some(v) = *accepted_prediction_tokens {
            s.serialize_field(
                "accepted_prediction_tokens",
                &InlineSome::<CALLER, 10, _>(v),
            )?;
        } else {
            s.skip_field("accepted_prediction_tokens")?;
        }
        if let Some(v) = *rejected_prediction_tokens {
            s.serialize_field(
                "rejected_prediction_tokens",
                &InlineSome::<CALLER, 11, _>(v),
            )?;
        } else {
            s.skip_field("rejected_prediction_tokens")?;
        }
        if let Some(v) = *text_tokens {
            s.serialize_field("text_tokens", &InlineSome::<CALLER, 12, _>(v))?;
        } else {
            s.skip_field("text_tokens")?;
        }
        s.end()
    }
}

impl Serialize for CompletionTokensDetails {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_fields::<0, _>(serializer)
    }
}

/// Usage information (used by rerank and other endpoints)
#[serde_with::skip_serializing_none]
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    /// Generated tokens. The public API's embeddings usage has no such key
    /// (only `prompt_tokens` and `total_tokens`), so a usage written without
    /// it reads as none generated.
    #[serde(default)]
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub reasoning_tokens: Option<u32>,
    pub prompt_tokens_details: Option<PromptTokenUsageInfo>,
}

impl UsageInfo {
    #[inline(always)]
    fn serialize_fields<const CALLER: u8, S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            reasoning_tokens,
            prompt_tokens_details,
        } = self;
        let len = 3
            + usize::from(reasoning_tokens.is_some())
            + usize::from(prompt_tokens_details.is_some());
        let mut s = serializer.serialize_struct("UsageInfo", len)?;
        s.serialize_field("prompt_tokens", &InlineU32::<CALLER, 13>(*prompt_tokens))?;
        s.serialize_field(
            "completion_tokens",
            &InlineU32::<CALLER, 14>(*completion_tokens),
        )?;
        s.serialize_field("total_tokens", &InlineU32::<CALLER, 15>(*total_tokens))?;
        if let Some(v) = *reasoning_tokens {
            s.serialize_field("reasoning_tokens", &InlineSome::<CALLER, 16, _>(v))?;
        } else {
            s.skip_field("reasoning_tokens")?;
        }
        if let Some(details) = prompt_tokens_details {
            s.serialize_field(
                "prompt_tokens_details",
                &InlineSome::<CALLER, 24, _>(InlinePromptDetails::<CALLER, 17, 18, 19, 20, 21>(
                    details,
                )),
            )?;
        } else {
            s.skip_field("prompt_tokens_details")?;
        }
        s.end()
    }
}

impl Serialize for UsageInfo {
    #[inline(never)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_fields::<10, _>(serializer)
    }
}

#[serde_with::skip_serializing_none]
// `Serialize` is hand-written below (kept out of `///` for OpenAPI schema).
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct PromptTokenUsageInfo {
    /// Prompt tokens read from the cache. The public API defaults the key to
    /// zero, so details an upstream writes without it read as none cached.
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub audio_tokens: Option<u32>,
    pub text_tokens: Option<u32>,
    pub image_tokens: Option<u32>,
    pub cache_write_tokens: Option<u32>,
}

impl PromptTokenUsageInfo {
    #[inline(always)]
    fn serialize_fields<
        const CALLER: u8,
        const CACHED: u8,
        const AUDIO: u8,
        const TEXT: u8,
        const IMAGE: u8,
        const CACHE_WRITE: u8,
        S: serde::Serializer,
    >(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let Self {
            cached_tokens,
            audio_tokens,
            text_tokens,
            image_tokens,
            cache_write_tokens,
        } = self;
        let len = 1
            + usize::from(audio_tokens.is_some())
            + usize::from(text_tokens.is_some())
            + usize::from(image_tokens.is_some())
            + usize::from(cache_write_tokens.is_some());
        let mut s = serializer.serialize_struct("PromptTokenUsageInfo", len)?;
        s.serialize_field(
            "cached_tokens",
            &InlineU32::<CALLER, CACHED>(*cached_tokens),
        )?;
        if let Some(v) = *audio_tokens {
            s.serialize_field("audio_tokens", &InlineSome::<CALLER, AUDIO, _>(v))?;
        } else {
            s.skip_field("audio_tokens")?;
        }
        if let Some(v) = *text_tokens {
            s.serialize_field("text_tokens", &InlineSome::<CALLER, TEXT, _>(v))?;
        } else {
            s.skip_field("text_tokens")?;
        }
        if let Some(v) = *image_tokens {
            s.serialize_field("image_tokens", &InlineSome::<CALLER, IMAGE, _>(v))?;
        } else {
            s.skip_field("image_tokens")?;
        }
        if let Some(v) = *cache_write_tokens {
            s.serialize_field(
                "cache_write_tokens",
                &InlineSome::<CALLER, CACHE_WRITE, _>(v),
            )?;
        } else {
            s.skip_field("cache_write_tokens")?;
        }
        s.end()
    }
}

impl Serialize for PromptTokenUsageInfo {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.serialize_fields::<0, 17, 18, 19, 20, 21, _>(serializer)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct LogProbs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<Option<f32>>,
    pub top_logprobs: Vec<Option<HashMap<String, f32>>>,
    pub text_offset: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ChatLogProbs {
    /// The public API's object: `content` and `refusal` are both always
    /// present (`null` when there is none); the gateway produces no refusals,
    /// so `refusal` is `null`.
    Detailed {
        #[serde(default)]
        content: Option<Vec<ChatLogProbsContent>>,
        #[serde(default)]
        refusal: Option<Vec<ChatLogProbsContent>>,
    },
    Raw(Value),
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ChatLogProbsContent {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogProb>,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct TopLogProb {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

// Single-caller `const SLOT` wrappers give each hot `SerializeStruct::serialize_field`
// call its own monomorphization so LLVM inlines field framing without changing Serde events.
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

struct SomeSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SomeSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(self.0)
    }
}

impl Serialize for ErrorResponse {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self { error } = self;
        let mut s = serializer.serialize_struct("ErrorResponse", 1)?;
        s.serialize_field("error", error)?;
        s.end()
    }
}

impl Serialize for ErrorDetail {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            message,
            error_type,
            param,
            code,
        } = self;
        let len = 2 + usize::from(param.is_some()) + usize::from(code.is_some());
        let mut s = serializer.serialize_struct("ErrorDetail", len)?;
        s.serialize_field("message", &SerSlot::<0, _>(message))?;
        s.serialize_field("type", &SerSlot::<1, _>(error_type))?;
        if let Some(p) = param {
            s.serialize_field("param", &SomeSlot::<2, _>(p))?;
        } else {
            s.skip_field("param")?;
        }
        if let Some(c) = code {
            s.serialize_field("code", &SomeSlot::<3, _>(c))?;
        } else {
            s.skip_field("code")?;
        }
        s.end()
    }
}

impl Serialize for ToolCall {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            id,
            tool_type,
            function,
        } = self;
        let mut s = serializer.serialize_struct("ToolCall", 3)?;
        s.serialize_field("id", &SerSlot::<4, _>(id))?;
        s.serialize_field("type", &SerSlot::<5, _>(tool_type))?;
        s.serialize_field("function", function)?;
        s.end()
    }
}

impl Serialize for FunctionCallResponse {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self { name, arguments } = self;
        let mut s = serializer.serialize_struct("FunctionCallResponse", 2)?;
        s.serialize_field("name", &SerSlot::<6, _>(name))?;
        s.serialize_field("arguments", &SerSlot::<7, _>(arguments))?;
        s.end()
    }
}

impl Serialize for ToolCallDelta {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            index,
            id,
            tool_type,
            function,
        } = self;
        let len = 1
            + usize::from(id.is_some())
            + usize::from(tool_type.is_some())
            + usize::from(function.is_some());
        let mut s = serializer.serialize_struct("ToolCallDelta", len)?;
        s.serialize_field("index", &SerSlot::<8, _>(index))?;
        if let Some(id) = id {
            s.serialize_field("id", &SomeSlot::<9, _>(id))?;
        } else {
            s.skip_field("id")?;
        }
        if let Some(tool_type) = tool_type {
            s.serialize_field("type", &SomeSlot::<10, _>(tool_type))?;
        } else {
            s.skip_field("type")?;
        }
        if let Some(function) = function {
            s.serialize_field("function", &SomeSlot::<11, _>(function))?;
        } else {
            s.skip_field("function")?;
        }
        s.end()
    }
}

impl Serialize for FunctionCallDelta {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self { name, arguments } = self;
        let len = usize::from(name.is_some()) + usize::from(arguments.is_some());
        let mut s = serializer.serialize_struct("FunctionCallDelta", len)?;
        if let Some(name) = name {
            s.serialize_field("name", &SomeSlot::<12, _>(name))?;
        } else {
            s.skip_field("name")?;
        }
        if let Some(arguments) = arguments {
            s.serialize_field("arguments", &SomeSlot::<13, _>(arguments))?;
        } else {
            s.skip_field("arguments")?;
        }
        s.end()
    }
}

#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum InputIds {
    Single(Vec<i32>),
    Batch(Vec<Vec<i32>>),
}

/// Shape probe for the first `input_ids` element: it alone picks the variant,
/// so the rest parses in place instead of through untagged-enum buffering.
enum FirstInputId {
    Id(i32),
    Ids(Vec<i32>),
}

impl<'de> Deserialize<'de> for FirstInputId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FirstInputIdVisitor;

        impl<'de> Visitor<'de> for FirstInputIdVisitor {
            type Value = FirstInputId;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a token id or an array of token ids")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                i32::try_from(v)
                    .map(FirstInputId::Id)
                    .map_err(|_| E::invalid_value(de::Unexpected::Signed(v), &self))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                i32::try_from(v)
                    .map(FirstInputId::Id)
                    .map_err(|_| E::invalid_value(de::Unexpected::Unsigned(v), &self))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                Deserialize::deserialize(SeqAccessDeserializer::new(seq)).map(FirstInputId::Ids)
            }
        }

        deserializer.deserialize_any(FirstInputIdVisitor)
    }
}

impl<'de> Deserialize<'de> for InputIds {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct InputIdsVisitor;

        impl<'de> Visitor<'de> for InputIdsVisitor {
            type Value = InputIds;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an array of token ids or an array of token id arrays")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                // An empty array is Single, matching untagged first-match order.
                let Some(first) = seq.next_element::<FirstInputId>()? else {
                    return Ok(InputIds::Single(Vec::new()));
                };
                let remaining = seq.size_hint().unwrap_or(0);
                match first {
                    FirstInputId::Id(id) => {
                        let mut ids = Vec::with_capacity(remaining.saturating_add(1));
                        ids.push(id);
                        while let Some(id) = seq.next_element()? {
                            ids.push(id);
                        }
                        Ok(InputIds::Single(ids))
                    }
                    FirstInputId::Ids(head) => {
                        let mut seqs = Vec::with_capacity(remaining.saturating_add(1));
                        seqs.push(head);
                        while let Some(ids) = seq.next_element()? {
                            seqs.push(ids);
                        }
                        Ok(InputIds::Batch(seqs))
                    }
                }
            }
        }

        deserializer.deserialize_seq(InputIdsVisitor)
    }
}

/// Token ids as their decimal rendering joined by spaces: the routing text of
/// a prompt given as ids, on `/generate` and `/v1/completions` alike.
pub(crate) fn join_ids<T: std::fmt::Display>(ids: impl IntoIterator<Item = T>) -> String {
    use std::fmt::Write as _;
    let ids = ids.into_iter();
    let mut text = String::with_capacity(ids.size_hint().0 * 6);
    for (i, id) in ids.enumerate() {
        if i > 0 {
            text.push(' ');
        }
        let _ = write!(text, "{id}");
    }
    text
}

/// LoRA adapter path - can be single path or batch of paths (an engine extension)
#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum LoRAPath {
    Single(Option<String>),
    Batch(Vec<Option<String>>),
}

#[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Redacted(pub String);

impl std::fmt::Debug for Redacted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Reference to a prompt template and its variables.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResponsePrompt {
    pub id: String,
    #[serde(serialize_with = "crate::common::serialize_with_sorted_keys")]
    pub variables: Option<HashMap<String, PromptVariable>>,
    pub version: Option<String>,
}

/// A prompt variable value: plain string or a typed input (text, image, file).
///
/// Variant order matters for `#[serde(untagged)]`: a bare JSON string succeeds
/// as `String`; a JSON object falls through to `Typed`.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum PromptVariable {
    String(String),
    Typed(PromptVariableTyped),
}

/// Typed prompt variable input.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match OpenAI API spec"
)]
pub enum PromptVariableTyped {
    #[serde(rename = "input_text")]
    ResponseInputText { text: String },
    #[serde(rename = "input_image")]
    ResponseInputImage {
        detail: Option<Detail>,
        file_id: Option<String>,
        image_url: Option<String>,
    },
    #[serde(rename = "input_file")]
    ResponseInputFile {
        /// The file's detail level, as an input file part takes it.
        detail: Option<crate::responses::FileDetail>,
        file_data: Option<String>,
        file_id: Option<String>,
        file_url: Option<String>,
        filename: Option<String>,
    },
}

/// Image detail level for [`PromptVariableTyped::ResponseInputImage`] and
/// [`crate::responses::ResponseContentPart::InputImage`]. Spec allows
/// `"low" | "high" | "auto" | "original"`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Detail {
    Low,
    High,
    #[default]
    Auto,
    Original,
}

/// Retention policy for prompt-cache entries on the Responses API.
///
/// Spec: `prompt_cache_retention: "in_memory" | "24h"` (`PromptCacheRetentionEnum`).
/// `in-memory`, the spelling this crate wrote before, still reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub enum PromptCacheRetention {
    #[serde(rename = "in_memory", alias = "in-memory")]
    InMemory,
    #[serde(rename = "24h")]
    Duration24h,
}

/// A single entry in the Responses API `context_management` array.
///
/// Spec: each entry has `type` (currently only `"compaction"`) and an optional
/// `compact_threshold` token count.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ContextManagementEntry {
    #[serde(rename = "type")]
    pub r#type: ContextManagementType,
    pub compact_threshold: Option<u32>,
}

/// Type tag for [`ContextManagementEntry`]. Currently only `compaction` is
/// defined by the spec; the enum is kept small so unknown values serde-fail
/// (consistent with P5's fail-fast direction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContextManagementType {
    Compaction,
}

/// Reference to a conversation the response belongs to.
///
/// Spec: `conversation: string | ResponseConversationParam { id: string }`.
/// Variant order matters for `#[serde(untagged)]`: a bare JSON string succeeds
/// as `Id`; an object falls through to `Object`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ConversationRef {
    Id(String),
    Object { id: String },
}

impl ConversationRef {
    /// Return the underlying conversation id regardless of the wire shape.
    pub fn as_id(&self) -> &str {
        match self {
            Self::Id(id) | Self::Object { id } => id.as_str(),
        }
    }

    /// `true` when the underlying conversation id is the empty string.
    /// Mirrors `String::is_empty` for callers that previously treated
    /// `Option<String>` empty values as "unset".
    pub fn is_empty(&self) -> bool {
        self.as_id().is_empty()
    }
}

pub(crate) fn read_once<'de, T: Deserialize<'de>, A: de::MapAccess<'de>>(
    slot: &mut Option<T>,
    field: &'static str,
    map: &mut A,
) -> Result<(), A::Error> {
    if slot.is_some() {
        return Err(de::Error::duplicate_field(field));
    }
    *slot = Some(map.next_value()?);
    Ok(())
}

#[cold]
fn read_stock<'de, T: Deserialize<'de>, A: de::MapAccess<'de>>(map: &mut A) -> Result<T, A::Error> {
    map.next_value()
}

pub(crate) fn read_direct<'de, S: DeserializeSeed<'de>, A: de::MapAccess<'de>>(
    slot: &mut Option<S::Value>,
    field: &'static str,
    map: &mut A,
    seed: S,
) -> Result<(), A::Error>
where
    S::Value: Deserialize<'de>,
{
    if slot.is_some() {
        return Err(de::Error::duplicate_field(field));
    }
    *slot = Some(if is_direct() {
        map.next_value_seed(seed)?
    } else {
        read_stock(map)?
    });
    Ok(())
}

pub(crate) fn insert_other<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    key: Cow<'de, str>,
    map: &mut A,
) -> Result<(), A::Error> {
    other.insert(key.into_owned(), map.next_value()?);
    Ok(())
}

pub(crate) fn req_field<T, E: de::Error>(slot: Option<T>, field: &'static str) -> Result<T, E> {
    slot.ok_or_else(|| de::Error::missing_field(field))
}

pub(crate) struct FastUnion<T, E>(
    pub(crate) fn(String) -> T,
    pub(crate) fn(Vec<E>) -> T,
    pub(crate) Option<fn(Map<String, Value>) -> T>,
);

impl<'de, T, E: Deserialize<'de>> DeserializeSeed<'de> for FastUnion<T, E> {
    type Value = T;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<T, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de, T, E: Deserialize<'de>> Visitor<'de> for FastUnion<T, E> {
    type Value = T;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a string, sequence, or map")
    }
    fn visit_str<Err: de::Error>(self, v: &str) -> Result<T, Err> {
        Ok((self.0)(v.to_owned()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
        Vec::deserialize(SeqAccessDeserializer::new(seq)).map(self.1)
    }
    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        let f = self.2.ok_or_else(|| de::Error::custom(""))?;
        Map::deserialize(de::value::MapAccessDeserializer::new(map)).map(f)
    }
}

/// Direct reader for internally tagged `"type"` objects with `#[serde(flatten)]`
/// extra fields; defers variant-specific and trailing extension keys via `kind_read::Held`.
pub(crate) trait TaggedFields: Default {
    type Output;
    const VARIANTS: &'static [&'static str];
    fn should_defer(key: &str, deferring: bool) -> bool;
    fn apply<'de, A: de::MapAccess<'de>>(
        &mut self,
        kind: Option<usize>,
        key: Cow<'de, str>,
        map: &mut A,
    ) -> Result<(), A::Error>;
    fn finish<E: de::Error>(self, kind: usize) -> Result<Self::Output, E>;
}

#[cold]
fn replay<'de, F: TaggedFields, E: de::Error>(
    fields: &mut F,
    kind: usize,
    first: (Cow<'de, str>, Held<'de>),
    rest: Vec<(Cow<'de, str>, Held<'de>)>,
) -> Result<(), E> {
    let mut map = MapDeserializer::<'de, _, E>::new(std::iter::once(first).chain(rest));
    while let Some(key) = de::MapAccess::next_key_seed(&mut map, Key)? {
        fields.apply(Some(kind), key, &mut map)?;
    }
    Ok(())
}

use std::marker::PhantomData as Pd;

#[cfg(feature = "axum")]
pub(crate) struct TaggedValue<F: TaggedFields>(pub(crate) F::Output);

#[cfg(feature = "axum")]
impl<'de, F: TaggedFields> Deserialize<'de> for TaggedValue<F> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        TaggedSeed::<F>(Pd).deserialize(d).map(Self)
    }
}

struct TaggedSeed<F>(Pd<F>);

impl<'de, F: TaggedFields> DeserializeSeed<'de> for TaggedSeed<F> {
    type Value = F::Output;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de, F: TaggedFields> Visitor<'de> for TaggedSeed<F> {
    type Value = F::Output;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a tagged object")
    }
    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let (mut kind, mut fields, mut first, mut rest) = (None, F::default(), None, Vec::new());
        while let Some(key) = map.next_key_seed(Key)? {
            if key == "type" {
                if kind.is_some() {
                    return Err(de::Error::duplicate_field("type"));
                }
                let tag = map.next_value_seed(Key)?;
                let parsed = req_field(F::VARIANTS.iter().position(|&v| v == &*tag), "type")?;
                kind = Some(parsed);
                if let Some(entry) = first.take() {
                    replay(&mut fields, parsed, entry, std::mem::take(&mut rest))?;
                }
            } else if kind.is_none() && F::should_defer(&key, first.is_some()) {
                let entry = (key, map.next_value_seed(Hold)?);
                match first {
                    None => first = Some(entry),
                    Some(_) => rest.push(entry),
                }
            } else {
                fields.apply(kind, key, &mut map)?;
            }
        }
        fields.finish(req_field(kind, "type")?)
    }
}

#[derive(Default)]
pub(crate) struct DirectSeq<F>(Pd<F>);

impl<'de, F: TaggedFields> DeserializeSeed<'de> for DirectSeq<F> {
    type Value = Vec<F::Output>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de, F: TaggedFields> Visitor<'de> for DirectSeq<F> {
    type Value = Vec<F::Output>;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a sequence")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(v) = seq.next_element_seed(TaggedSeed::<F>(Pd))? {
            items.push(v);
        }
        Ok(items)
    }
}

#[derive(Default)]
pub(crate) struct DirectMap<F>(Pd<F>);

impl<'de, F: TaggedFields> DeserializeSeed<'de> for DirectMap<F> {
    type Value = IndexMap<String, F::Output>;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de, F: TaggedFields> Visitor<'de> for DirectMap<F> {
    type Value = IndexMap<String, F::Output>;
    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a map")
    }
    fn visit_map<A: de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
        let mut out = IndexMap::new();
        while let Some((k, v)) = m.next_entry_seed(Pd, TaggedSeed::<F>(Pd))? {
            out.insert(k, v);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    /// Equal requests are written as one body: a request's map goes upstream with its keys
    /// sorted, where a standard map gave every parse an order of its own.
    #[test]
    fn equal_requests_are_written_as_one_body_with_sorted_map_keys() {
        fn check<T: de::DeserializeOwned + Serialize>(body: &str, sorted: &[&str]) {
            let written: HashSet<String> = (0..8)
                .map(|_| serde_json::to_string(&serde_json::from_str::<T>(body).unwrap()).unwrap())
                .collect();
            assert_eq!(
                written.len(),
                1,
                "equal requests are written as one body: {body}"
            );
            let written = written.iter().next().unwrap();
            for map in sorted {
                assert!(written.contains(map), "{map} is not in {written}");
            }
        }
        check::<crate::chat::ChatCompletionRequest>(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"logit_bias":{"9":1.0,"1":-1.0,"5":2.0,"3":0.5},"metadata":{"zone":"c","tenant":"a","trace":"b","app":"d"},"session_params":{"zone":"c","tenant":"a","trace":"b","app":"d"},"chat_template_kwargs":{"zone":"c","tenant":"a","trace":"b","app":"d"}}"#,
            &[
                r#""logit_bias":{"1":-1.0,"3":0.5,"5":2.0,"9":1.0}"#,
                r#""metadata":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
                r#""session_params":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
                r#""chat_template_kwargs":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
            ],
        );
        check::<crate::completion::CompletionRequest>(
            r#"{"model":"m","prompt":"hi","logit_bias":{"9":1.0,"1":-1.0,"5":2.0,"3":0.5},"session_params":{"zone":"c","tenant":"a","trace":"b","app":"d"}}"#,
            &[
                r#""logit_bias":{"1":-1.0,"3":0.5,"5":2.0,"9":1.0}"#,
                r#""session_params":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
            ],
        );
        check::<crate::generate::GenerateRequest>(
            r#"{"text":"hi","session_params":{"zone":"c","tenant":"a","trace":"b","app":"d"},"custom_labels":{"zone":"c","tenant":"a","trace":"b","app":"d"}}"#,
            &[
                r#""session_params":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
                r#""custom_labels":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
            ],
        );
        check::<crate::responses::ResponsesRequest>(
            r#"{"model":"m","input":"hi","metadata":{"zone":"c","tenant":"a","trace":"b","app":"d"},"prompt":{"id":"p","variables":{"zone":"c","tenant":"a","trace":"b","app":"d"}},"tools":[{"type":"mcp","server_label":"docs","server_url":"https://mcp.example/sse","headers":{"zone":"c","tenant":"a","trace":"b","app":"d"}}]}"#,
            &[
                r#""metadata":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
                r#""variables":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
                r#""headers":{"app":"d","tenant":"a","trace":"b","zone":"c"}"#,
            ],
        );
        check::<crate::messages::CreateMessageRequest>(
            r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"mcp_toolset","mcp_server_name":"docs","configs":{"zone":{"enabled":true},"tenant":{"enabled":true},"trace":{"enabled":true},"app":{"enabled":true}}}]}"#,
            &[
                r#""configs":{"app":{"enabled":true},"tenant":{"enabled":true},"trace":{"enabled":true},"zone":{"enabled":true}}"#,
            ],
        );
    }

    /// A history tool call's `arguments`: the JSON text the API documents,
    /// or the JSON object itself, kept as its text so every reader and a
    /// forwarded request see the documented shape; null and absent are
    /// none; any other shape is refused.
    #[test]
    fn tool_call_arguments_are_read_as_text_or_as_an_object() {
        let call = |arguments: Value| -> Result<ToolCall, serde_json::Error> {
            serde_json::from_value(json!({
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": arguments}
            }))
        };
        let text = call(json!("{\"city\": \"Paris\"}")).expect("text");
        assert_eq!(
            text.function.arguments.as_deref(),
            Some("{\"city\": \"Paris\"}")
        );

        let object = call(json!({"unit": "celsius", "city": "Paris"})).expect("object");
        assert_eq!(
            object.function.arguments.as_deref(),
            Some("{\"unit\":\"celsius\",\"city\":\"Paris\"}")
        );
        let forwarded = serde_json::to_value(&object).expect("serialize");
        assert_eq!(
            forwarded["function"]["arguments"],
            json!("{\"unit\":\"celsius\",\"city\":\"Paris\"}")
        );

        assert!(call(Value::Null)
            .expect("null")
            .function
            .arguments
            .is_none());
        let absent: ToolCall = serde_json::from_value(json!({
            "id": "call_1", "type": "function", "function": {"name": "get_weather"}
        }))
        .expect("absent");
        assert!(absent.function.arguments.is_none());

        for other in [json!(42), json!(["x"]), json!(true)] {
            let error = call(other.clone()).expect_err("refused").to_string();
            assert!(
                error.contains("expected a JSON string or an object"),
                "{other}: {error}"
            );
        }
    }

    #[test]
    fn the_logprobs_object_carries_content_and_refusal() {
        let logprobs: ChatLogProbs = serde_json::from_value(json!({
            "content": [{"token": "Hi", "logprob": -0.1, "bytes": [72, 105], "top_logprobs": []}]
        }))
        .expect("parse");
        assert!(matches!(logprobs, ChatLogProbs::Detailed { .. }));
        let value = serde_json::to_value(&logprobs).expect("serialize");
        assert_eq!(value["content"][0]["token"], "Hi", "{value}");
        assert_eq!(value.get("refusal"), Some(&Value::Null), "{value}");
    }

    #[test]
    fn to_value_exact_keeps_f32_fields_as_the_client_wrote_them() {
        let request: crate::chat::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 0.95,
            "temperature": 0.7
        }))
        .unwrap();
        // The widening this guards against: 0.95f32 is 0.949999988079071 as f64.
        assert_ne!(
            serde_json::to_value(&request).unwrap()["top_p"],
            json!(0.95)
        );
        let exact = to_value_exact(&request).unwrap();
        assert_eq!(exact["top_p"], json!(0.95));
        assert_eq!(exact["temperature"], json!(0.7));
        assert_eq!(exact["model"], json!("glm-5.3-flash"));
    }

    /// A tool definition may carry fields the OpenAI schema does not name
    /// (the `response` schema of a BFCL tool); the typed view keeps them, in
    /// their order, so the chat template and a forwarded request see the tool
    /// as the client wrote it.
    #[test]
    fn a_function_keeps_the_fields_beyond_the_schema_in_their_order() {
        let written = json!({
            "type": "function",
            "function": {
                "name": "authenticate",
                "description": "Authenticate a user.",
                "parameters": {"type": "object", "properties": {"user": {"type": "string"}}},
                "response": {"type": "dict", "properties": {"ok": {"type": "boolean"}}},
                "x_vendor": ["kept", 1]
            }
        });
        let tool: Tool = serde_json::from_value(written.clone()).unwrap();
        assert_eq!(tool.function.name, "authenticate");
        assert_eq!(tool.function.extra.len(), 2);
        assert_eq!(
            serde_json::to_string(&tool).unwrap(),
            serde_json::to_string(&written).unwrap()
        );
    }

    #[derive(Deserialize)]
    struct NullableBoolTest {
        #[serde(default, deserialize_with = "deserialize_null_as_false")]
        field: bool,
    }

    #[test]
    fn test_deserialize_null_as_false() {
        let cases = [
            (json!({"field": true}), true),
            (json!({"field": false}), false),
            (json!({"field": null}), false),
            (json!({}), false),
        ];
        for (input, expected) in cases {
            let t: NullableBoolTest = serde_json::from_value(input).unwrap();
            assert_eq!(t.field, expected);
        }
    }

    #[test]
    fn test_deserialize_null_as_false_rejects_non_bool() {
        let result = serde_json::from_value::<NullableBoolTest>(json!({"field": "yes"}));
        assert!(result.is_err());
    }

    #[test]
    fn stream_options_preserve_unknown_fields() {
        let raw = json!({
            "include_usage": true,
            "continuous_usage_stats": true,
            "step_usage_chunks": "all",
            "engine_specific": {"nested": 1},
        });

        let opts: StreamOptions = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(opts.include_usage, Some(true));
        assert_eq!(opts.continuous_usage_stats, Some(true));
        assert_eq!(opts.other.get("step_usage_chunks"), Some(&json!("all")));

        assert_eq!(serde_json::to_value(&opts).unwrap(), raw);
    }

    #[test]
    fn stream_options_without_unknown_fields_stay_compact() {
        let opts: StreamOptions = serde_json::from_value(json!({"include_usage": true})).unwrap();
        assert!(opts.other.is_empty());
        assert_eq!(
            serde_json::to_value(&opts).unwrap(),
            json!({"include_usage": true})
        );
    }

    #[test]
    fn cached_token_builder_preserves_explicit_zero() {
        let usage = Usage::from_counts(16, 1).with_cached_tokens(0);
        assert!(matches!(
            usage.prompt_tokens_details,
            Some(PromptTokenUsageInfo {
                cached_tokens: 0,
                audio_tokens: None,
                text_tokens: None,
                image_tokens: None,
                cache_write_tokens: None,
            })
        ));
    }

    #[test]
    fn unbilled_prompt_tokens_come_off_the_prompt_and_total() {
        let usage = Usage::from_counts(10, 4)
            .with_cached_tokens(10)
            .with_unbilled_prompt_tokens(3);
        assert_eq!(
            (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens
            ),
            (7, 4, 11)
        );
        assert_eq!(
            usage
                .prompt_tokens_details
                .as_ref()
                .map(|d| d.cached_tokens),
            Some(7),
            "cached tokens are clamped to the billed prompt"
        );

        let saturated = Usage::from_counts(2, 4).with_unbilled_prompt_tokens(3);
        assert_eq!((saturated.prompt_tokens, saturated.total_tokens), (0, 4));
        assert!(saturated.prompt_tokens_details.is_none());

        let unchanged = Usage::from_counts(10, 4).with_unbilled_prompt_tokens(0);
        assert_eq!((unchanged.prompt_tokens, unchanged.total_tokens), (10, 14));
    }

    #[test]
    fn image_tokens_are_reported_within_the_prompt_or_not_at_all() {
        let none = Usage::from_counts(10, 4).with_image_tokens(None);
        assert!(
            none.prompt_tokens_details.is_none(),
            "no image count opens no details"
        );
        let kept = Usage::from_counts(10, 4)
            .with_cached_tokens(2)
            .with_image_tokens(None);
        assert_eq!(
            kept.prompt_tokens_details
                .as_ref()
                .map(|d| (d.cached_tokens, d.image_tokens)),
            Some((2, None)),
            "no image count leaves the cache details as they are"
        );

        let reported = Usage::from_counts(535, 4).with_image_tokens(Some(324));
        assert_eq!(
            reported
                .prompt_tokens_details
                .as_ref()
                .map(|d| (d.cached_tokens, d.image_tokens)),
            Some((0, Some(324))),
            "the details the count opens default the cache to zero"
        );
        let beside_cache = Usage::from_counts(535, 4)
            .with_cached_tokens(100)
            .with_image_tokens(Some(324));
        assert_eq!(
            beside_cache
                .prompt_tokens_details
                .as_ref()
                .map(|d| (d.cached_tokens, d.image_tokens)),
            Some((100, Some(324)))
        );

        let clamped = Usage::from_counts(10, 4).with_image_tokens(Some(12));
        assert_eq!(
            clamped
                .prompt_tokens_details
                .as_ref()
                .and_then(|d| d.image_tokens),
            Some(10),
            "the count stays within the prompt"
        );
    }

    #[test]
    fn content_part_deserializes_audio_url() {
        let value = json!({
            "type": "audio_url",
            "audio_url": {
                "url": "https://example.com/audio.wav"
            }
        });
        let part: ContentPart = serde_json::from_value(value).expect("audio_url content part");
        assert_eq!(
            part,
            ContentPart::AudioUrl {
                audio_url: AudioUrl {
                    url: "https://example.com/audio.wav".to_string().into(),
                    extra: Default::default()
                },
                extra: Default::default()
            }
        );
    }

    /// A known `type` whose body does not fit it is refused with serde's
    /// reason for the field, not read as an unknown part.
    #[test]
    fn content_part_refuses_a_malformed_known_type_with_the_fields_reason() {
        for (value, reason) in [
            (
                json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA==", "max_long_side_pixel": -1}}),
                "invalid value: integer `-1`, expected u32, in `image_url`",
            ),
            (
                json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA==", "fps": "1"}}),
                "invalid type: string \"1\", expected f64, in `video_url`",
            ),
            (
                json!({"type": "image_url", "image_url": {"detail": "high"}}),
                "missing field `image_url.url`",
            ),
            (json!({"type": "image_url"}), "missing field `image_url`"),
            (
                json!({"type": "text", "text": 5}),
                "invalid type: integer `5`, expected a string, in `text`",
            ),
            (
                json!({"type": "refusal", "refusal": null}),
                "invalid type: null, expected a string, in `refusal`",
            ),
        ] {
            let error = serde_json::from_value::<ContentPart>(value.clone()).unwrap_err();
            assert_eq!(error.to_string(), reason, "{value}");
        }
    }

    /// Every typed kind reads back typed: the `ContentPart` variants, the
    /// `KnownContentPart` mirror and `KnownContentPart::names` name the same
    /// set, and the match below has no wildcard, so a new variant does not
    /// compile until it has a sample here (a kind missing from the mirror or
    /// the names would read back as an unknown part and fail the round trip).
    #[test]
    fn every_typed_content_part_reads_back_typed() {
        let samples = [
            ContentPart::Text {
                text: "t".to_string(),
                extra: Default::default(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "u".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
            ContentPart::AudioUrl {
                audio_url: AudioUrl {
                    url: "u".to_string().into(),
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
            ContentPart::InputAudio {
                input_audio: InputAudio {
                    data: "d".to_string().into(),
                    format: "wav".to_string(),
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
            ContentPart::VideoUrl {
                video_url: VideoUrl {
                    url: "u".to_string().into(),
                    detail: Some("high".to_string()),
                    fps: None,
                    max_long_side_pixel: None,
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
            ContentPart::Refusal {
                refusal: "r".to_string(),
                extra: Default::default(),
            },
        ];
        for part in samples {
            match &part {
                ContentPart::Text { .. }
                | ContentPart::ImageUrl { .. }
                | ContentPart::AudioUrl { .. }
                | ContentPart::InputAudio { .. }
                | ContentPart::VideoUrl { .. }
                | ContentPart::Refusal { .. } => {}
                ContentPart::Unknown(_) => panic!("a typed sample"),
            }
            let value = serde_json::to_value(&part).unwrap();
            assert_eq!(serde_json::from_value::<ContentPart>(value).unwrap(), part);
        }
    }

    #[test]
    fn content_part_round_trips_unknown_type() {
        let value = json!({
            "type": "vendor_special",
            "payload": {"items": [1, "two", null], "enabled": true},
            "vendor_option": "keep"
        });
        let part: ContentPart = serde_json::from_value(value.clone()).unwrap();

        assert!(
            matches!(&part, ContentPart::Unknown(fields) if fields["type"] == "vendor_special")
        );
        assert_eq!(serde_json::to_value(&part).unwrap(), value);
    }

    #[test]
    fn content_part_rejects_non_objects() {
        for value in [
            json!(null),
            json!(true),
            json!(42),
            json!("text"),
            json!([]),
        ] {
            assert!(serde_json::from_value::<ContentPart>(value).is_err());
        }
    }

    #[test]
    fn content_part_known_types_take_precedence_over_fallback() {
        for value in [
            json!({"type": "text", "text": "hello"}),
            json!({"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}}),
            json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}),
            json!({"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}),
        ] {
            let part: ContentPart = serde_json::from_value(value.clone()).unwrap();
            assert!(!matches!(&part, ContentPart::Unknown(_)));
            assert_eq!(serde_json::to_value(&part).unwrap(), value);
        }
    }

    #[test]
    fn content_part_round_trips_input_audio() {
        let value = json!({
            "type": "input_audio",
            "input_audio": {
                "data": "UklGRg==",
                "format": "wav"
            }
        });
        let part: ContentPart =
            serde_json::from_value(value.clone()).expect("input_audio content part");
        assert_eq!(
            part,
            ContentPart::InputAudio {
                input_audio: InputAudio {
                    data: "UklGRg==".to_string().into(),
                    format: "wav".to_string(),
                    extra: Default::default()
                },
                extra: Default::default()
            }
        );
        assert_eq!(serde_json::to_value(part).unwrap(), value);
    }

    #[test]
    fn conversation_ref_deserializes_bare_string() {
        let v = json!("conv_abc");
        let r: ConversationRef = serde_json::from_value(v).expect("string form");
        assert!(matches!(r, ConversationRef::Id(ref s) if s == "conv_abc"));
        assert_eq!(r.as_id(), "conv_abc");
        assert_eq!(serde_json::to_value(&r).unwrap(), json!("conv_abc"));
    }

    #[test]
    fn conversation_ref_deserializes_object() {
        let v = json!({"id": "conv_xyz"});
        let r: ConversationRef = serde_json::from_value(v).expect("object form");
        assert!(matches!(r, ConversationRef::Object { ref id } if id == "conv_xyz"));
        assert_eq!(r.as_id(), "conv_xyz");
        assert_eq!(serde_json::to_value(&r).unwrap(), json!({"id": "conv_xyz"}));
    }

    #[test]
    fn conversation_ref_is_empty() {
        assert!(ConversationRef::Id(String::new()).is_empty());
        assert!(!ConversationRef::Id("conv_1".to_string()).is_empty());
        assert!(ConversationRef::Object { id: String::new() }.is_empty());
    }

    #[test]
    fn input_ids_deserializes_single() {
        let ids: InputIds = serde_json::from_str("[1, -2, 3]").unwrap();
        assert!(matches!(ids, InputIds::Single(ref v) if v == &[1, -2, 3]));
    }

    #[test]
    fn input_ids_deserializes_batch() {
        let ids: InputIds = serde_json::from_str("[[1, 2], [3], []]").unwrap();
        assert!(matches!(ids, InputIds::Batch(ref v) if v == &[vec![1, 2], vec![3], vec![]]));
    }

    #[test]
    fn input_ids_empty_array_is_single() {
        let ids: InputIds = serde_json::from_str("[]").unwrap();
        assert!(matches!(ids, InputIds::Single(ref v) if v.is_empty()));
    }

    #[test]
    fn input_ids_rejects_invalid_input() {
        for input in [
            "[1, [2]]",
            "[[1], 2]",
            "[\"a\"]",
            "[1.5]",
            "[5000000000]",
            "\"nope\"",
            "null",
            "7",
        ] {
            assert!(
                serde_json::from_str::<InputIds>(input).is_err(),
                "accepted {input}"
            );
        }
    }

    #[test]
    fn input_ids_round_trip() {
        for input in [json!([1, 2, 3]), json!([[1, 2], [3]]), json!([])] {
            let ids: InputIds = serde_json::from_value(input.clone()).unwrap();
            assert_eq!(serde_json::to_value(&ids).unwrap(), input);
        }
    }

    #[test]
    fn function_deserializes_without_parameters() {
        let value = json!({"name": "web_search", "description": ""});
        let function: Function = serde_json::from_value(value).expect("parameterless function");
        assert_eq!(function.parameters, None);
        assert_eq!(function.parameters_schema(), &json!({}));

        let value = json!({"name": "web_search", "parameters": null});
        let function: Function = serde_json::from_value(value).expect("null parameters");
        assert_eq!(function.parameters, None);
        assert_eq!(function.parameters_schema(), &json!({}));

        assert_eq!(
            serde_json::to_value(&function).unwrap(),
            json!({"name": "web_search"})
        );
        let empty: Function =
            serde_json::from_value(json!({"name": "web_search", "parameters": {}})).unwrap();
        assert_eq!(empty.parameters, Some(json!({})));

        let schema = json!({"type": "object", "properties": {"q": {"type": "string"}}});
        let value = json!({"name": "web_search", "parameters": schema});
        let function: Function = serde_json::from_value(value).expect("schema");
        assert_eq!(function.parameters.as_ref(), Some(&schema));
        assert_eq!(function.parameters_schema(), &schema);
    }

    #[test]
    fn reasoning_tokens_do_not_clear_speculative_tokens() {
        let details = Usage::from_counts(10, 20)
            .with_speculative_tokens(12, 16)
            .with_reasoning_tokens(5)
            .completion_tokens_details
            .expect("details");
        assert_eq!(details.reasoning_tokens, Some(5));
        assert_eq!(details.accepted_prediction_tokens, Some(12));
        assert_eq!(details.rejected_prediction_tokens, Some(4));
    }

    #[test]
    fn speculative_tokens_do_not_clear_reasoning_tokens() {
        let details = Usage::from_counts(10, 20)
            .with_reasoning_tokens(5)
            .with_speculative_tokens(12, 16)
            .completion_tokens_details
            .expect("details");
        assert_eq!(details.reasoning_tokens, Some(5));
        assert_eq!(details.accepted_prediction_tokens, Some(12));
        assert_eq!(details.rejected_prediction_tokens, Some(4));
    }

    #[test]
    fn zero_speculative_counts_leave_usage_untouched() {
        let usage = Usage::from_counts(10, 20).with_speculative_tokens(0, 0);
        assert!(usage.completion_tokens_details.is_none());
    }

    /// The public API defaults `cached_tokens` to zero: prompt details an
    /// upstream writes without the key read as none cached, where the usage,
    /// and the completion around it, failed to parse.
    #[test]
    fn prompt_details_without_cached_tokens_read_as_none_cached() {
        let usage: Usage = serde_json::from_value(json!({
            "prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12,
            "prompt_tokens_details": {"audio_tokens": 0}
        }))
        .expect("a usage without cached_tokens parses");
        let details = usage.prompt_tokens_details.expect("details");
        assert_eq!(details.cached_tokens, 0);
        assert_eq!(details.audio_tokens, Some(0));
    }

    /// The newer counters an upstream reports, on the prompt and on the
    /// completion, are written back as they arrived.
    #[test]
    fn the_newer_token_counters_of_an_upstream_usage_are_kept() {
        let sent = json!({
            "prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12,
            "prompt_tokens_details": {
                "cached_tokens": 4, "audio_tokens": 0, "text_tokens": 7,
                "image_tokens": 2, "cache_write_tokens": 5
            },
            "completion_tokens_details": {
                "reasoning_tokens": 0, "audio_tokens": 0, "accepted_prediction_tokens": 0,
                "rejected_prediction_tokens": 0, "text_tokens": 3
            }
        });
        let usage: Usage = serde_json::from_value(sent.clone()).unwrap();
        assert_eq!(serde_json::to_value(&usage).unwrap(), sent);
    }

    /// A usage the gateway builds is written as before: the newer counters stay
    /// off the wire unless an upstream reported them.
    #[test]
    fn a_built_usage_is_written_without_the_newer_counters() {
        let usage = Usage::from_counts(3, 4)
            .with_cached_tokens(0)
            .with_complete_details();
        assert_eq!(
            serde_json::to_value(&usage).unwrap(),
            json!({
                "prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0, "audio_tokens": 0,
                    "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0
                }
            })
        );
    }

    #[test]
    fn json_schema_shape_requires_name_and_object_schema() {
        let cases = [
            ("", json!({}), Some("json_schema_name_empty")),
            ("", json!("x"), Some("json_schema_name_empty")),
            ("w", json!("x"), Some("json_schema_schema_not_object")),
            ("w", json!(1), Some("json_schema_schema_not_object")),
            ("w", json!([]), Some("json_schema_schema_not_object")),
            ("w", json!(null), Some("json_schema_schema_not_object")),
            ("w", json!(true), Some("json_schema_schema_not_object")),
            ("w", json!({}), None),
            (
                "w",
                json!({"type": "object", "properties": {"city": {"type": "string"}}}),
                None,
            ),
        ];
        for (name, schema, expected) in cases {
            let result = validate_json_schema_shape(name, &schema);
            match expected {
                Some(code) => {
                    let err = result.expect_err(&format!("{name:?}/{schema} should fail"));
                    assert_eq!(err.code, code, "{name:?}/{schema}");
                }
                None => assert!(result.is_ok(), "{name:?}/{schema} should pass"),
            }
        }
    }

    /// The strict walk names the first object node that lacks the pin by its
    /// path from the root, a segment a step, and the root itself as `()`; a
    /// schema that pins every object node names none.
    #[test]
    fn the_strict_walk_names_the_first_unpinned_node_by_its_path() {
        let open = || json!({"type": "object", "properties": {"x": {"type": "string"}}});
        let pinned = |key: &str, child: Value| {
            let mut node = json!({"type": "object", "additionalProperties": false});
            node[key] = child;
            node
        };
        let text = json!({"type": "string"});
        let cases = [
            (open(), Some("()")),
            (json!({"type": ["object", "null"]}), Some("()")),
            (json!({"properties": {}}), Some("()")),
            (
                pinned("properties", json!({"a": open()})),
                Some("/properties/a"),
            ),
            (
                pinned("properties", json!({"": open()})),
                Some("/properties/"),
            ),
            (pinned("$defs", json!({"a": open()})), Some("/$defs/a")),
            (
                pinned("definitions", json!({"a": open()})),
                Some("/definitions/a"),
            ),
            (pinned("anyOf", json!([text, open()])), Some("/anyOf/1")),
            (pinned("oneOf", json!([open()])), Some("/oneOf/0")),
            (
                pinned("allOf", json!([text, text, open()])),
                Some("/allOf/2"),
            ),
            (
                pinned("prefixItems", json!([text, open()])),
                Some("/prefixItems/1"),
            ),
            (pinned("items", open()), Some("/items")),
            (pinned("not", open()), Some("/not")),
            (
                pinned(
                    "properties",
                    json!({"a": {"type": "array", "items": {"anyOf": [
                        text,
                        pinned("properties", json!({"b": open()}))
                    ]}}}),
                ),
                Some("/properties/a/items/anyOf/1/properties/b"),
            ),
            (
                pinned(
                    "properties",
                    json!({"a": pinned("properties", json!({"deep": open()})), "b": open()}),
                ),
                Some("/properties/a/properties/deep"),
            ),
            // First is by kind: named children, then the lists, then `items` and `not`.
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "not": open(), "items": open(), "anyOf": [open()], "properties": {"p": open()}
                }),
                Some("/properties/p"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "not": open(), "items": open(), "anyOf": [open()]
                }),
                Some("/anyOf/0"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "not": open(), "items": open()
                }),
                Some("/items"),
            ),
            // First within a kind is by key: `properties`, `$defs`, `definitions`,
            // and `anyOf`, `oneOf`, `allOf`, `prefixItems`.
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "definitions": {"d": open()}, "$defs": {"d": open()},
                    "properties": {"p": open()}
                }),
                Some("/properties/p"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "definitions": {"d": open()}, "$defs": {"d": open()}
                }),
                Some("/$defs/d"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "prefixItems": [open()], "allOf": [open()],
                    "oneOf": [open()], "anyOf": [open()]
                }),
                Some("/anyOf/0"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "prefixItems": [open()], "allOf": [open()], "oneOf": [open()]
                }),
                Some("/oneOf/0"),
            ),
            (
                json!({
                    "type": "object", "additionalProperties": false,
                    "prefixItems": [open()], "allOf": [open()]
                }),
                Some("/allOf/0"),
            ),
            (pinned("anyOf", json!([open(), open()])), Some("/anyOf/0")),
            (
                pinned(
                    "properties",
                    json!({"a": text, "b": pinned("items", text.clone())}),
                ),
                None,
            ),
            (text.clone(), None),
            (json!(true), None),
        ];
        for (schema, path) in cases {
            assert_eq!(
                strict_schema_missing_additional_properties(&schema).as_deref(),
                path,
                "{schema}"
            );
        }
    }

    /// A named function, `required`, and allowed tools in `required` mode
    /// force a call; `auto`, `none`, and allowed tools in `auto` mode do not.
    #[test]
    fn a_tool_choice_says_whether_it_forces_a_call() {
        let choice =
            |body: Value| -> ToolChoice { serde_json::from_value(body).expect("a tool choice") };
        for forcing in [
            json!("required"),
            json!({"type": "function", "function": {"name": "lookup"}}),
            json!({"type": "allowed_tools", "mode": "required", "tools": []}),
        ] {
            assert!(choice(forcing.clone()).forces_call(), "{forcing}");
        }
        for free in [
            json!("auto"),
            json!("none"),
            json!({"type": "allowed_tools", "mode": "auto", "tools": []}),
        ] {
            assert!(!choice(free.clone()).forces_call(), "{free}");
        }
    }

    /// The allowed-tools choice reads in the contract's nested shape and in
    /// the flat shape this route read before, to the same choice, and is
    /// written back in the contract's shape; the words and the named function
    /// round-trip as they are.
    #[test]
    fn an_allowed_tools_choice_reads_both_shapes_and_writes_the_contracts() {
        let contract = json!({"type": "allowed_tools", "allowed_tools": {"mode": "required",
            "tools": [{"type": "function", "function": {"name": "get_weather"}},
                      {"type": "function", "function": {"name": "get_time"}}]}});
        let flat = json!({"type": "allowed_tools", "mode": "required",
            "tools": [{"type": "function", "name": "get_weather"},
                      {"type": "function", "function": {"name": "get_time"}}]});
        for body in [&contract, &flat] {
            let choice: ToolChoice = serde_json::from_value(body.clone()).expect("a tool choice");
            let ToolChoice::AllowedTools {
                tool_type,
                mode,
                tools,
            } = &choice
            else {
                panic!("{body} read as {choice:?}")
            };
            assert_eq!(
                (tool_type.as_str(), mode.as_str()),
                ("allowed_tools", "required")
            );
            assert_eq!(
                tools
                    .iter()
                    .map(ToolReference::function_name)
                    .collect::<Vec<_>>(),
                [Some("get_weather"), Some("get_time")],
                "{body}"
            );
            assert!(choice.forces_call(), "{body}");
            assert_eq!(
                serde_json::to_value(&choice).expect("json"),
                contract,
                "{body}"
            );
        }
        for body in [
            json!("auto"),
            json!("required"),
            json!({"type": "function", "function": {"name": "get_weather"}}),
        ] {
            let choice: ToolChoice = serde_json::from_value(body.clone()).expect("a tool choice");
            assert_eq!(serde_json::to_value(&choice).expect("json"), body);
        }
        for refused in [
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto"}}),
            json!({"type": "allowed_tools", "allowed_tools": {"mode": "auto",
                "tools": [{"type": "custom", "function": {"name": "x"}}]}}),
            json!({"type": "allowed_tools"}),
        ] {
            let err = serde_json::from_value::<ToolChoice>(refused.clone())
                .expect_err(&refused.to_string())
                .to_string();
            assert_eq!(
                err, "data did not match any variant of untagged enum ToolChoice",
                "{refused}"
            );
        }
    }

    /// An assistant `refusal` part reads as a typed part, writes back as the
    /// public API spells it, and is the turn's text to the renderers; a text
    /// part keeps being text and a media part has none.
    #[test]
    fn a_refusal_part_is_typed_and_read_as_text() {
        let body = json!({"type": "refusal", "refusal": "I cannot help with that."});
        let part: ContentPart = serde_json::from_value(body.clone()).expect("a content part");
        assert_eq!(
            part,
            ContentPart::Refusal {
                refusal: "I cannot help with that.".to_string(),
                extra: Default::default()
            }
        );
        assert_eq!(part.text(), Some("I cannot help with that."));
        assert_eq!(serde_json::to_value(&part).expect("json"), body);
        let text: ContentPart =
            serde_json::from_value(json!({"type": "text", "text": "hi"})).expect("a content part");
        assert_eq!(text.text(), Some("hi"));
        let image: ContentPart = serde_json::from_value(
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
        )
        .expect("a content part");
        assert_eq!(image.text(), None);
    }

    /// `response_format` on the wire: `{"type": ...}` with the schema object
    /// under `json_schema`. The three kinds read in either key order, an
    /// unknown key is ignored, and a kind that carries no schema ignores a
    /// `json_schema` field of any shape.
    #[test]
    fn a_response_format_reads_its_three_kinds_in_either_key_order() {
        let read = |text: &str| serde_json::from_str::<ResponseFormat>(text);
        assert!(matches!(
            read(r#"{"type":"text"}"#).expect("text"),
            ResponseFormat::Text
        ));
        assert!(matches!(
            read(r#"{"type":"json_object"}"#).expect("json_object"),
            ResponseFormat::JsonObject
        ));
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
            "additionalProperties": false
        });
        let type_first = format!(
            r#"{{"type":"json_schema","json_schema":{{"name":"answer","schema":{schema},"strict":true}}}}"#
        );
        let type_last = format!(
            r#"{{"json_schema":{{"strict":true,"schema":{schema},"name":"answer"}},"type":"json_schema"}}"#
        );
        for text in [&type_first, &type_last] {
            match read(text).expect("json_schema") {
                ResponseFormat::JsonSchema { json_schema } => {
                    assert_eq!(json_schema.name, "answer");
                    assert_eq!(json_schema.schema, schema);
                    assert_eq!(json_schema.strict, Some(true));
                }
                other => panic!("{other:?}"),
            }
        }
        let format = read(&type_first).expect("json_schema");
        assert_eq!(
            serde_json::to_value(&format).expect("serializes"),
            json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": true}})
        );
        assert!(matches!(
            read(r#"{"type":"text","verbosity":"low"}"#).expect("an unknown key is ignored"),
            ResponseFormat::Text
        ));
        assert!(matches!(
            read(r#"{"type":"text","json_schema":"not an object"}"#).expect("ignored for text"),
            ResponseFormat::Text
        ));
        assert!(matches!(
            read(r#"{"json_schema":{"name":1},"type":"json_object"}"#)
                .expect("ignored for json_object"),
            ResponseFormat::JsonObject
        ));
        assert!(matches!(
            read(r#"{"json_schema":{"name":"a","name":"b"},"type":"text"}"#)
                .expect("a repeated field is ignored with the object, for text"),
            ResponseFormat::Text
        ));
        assert!(matches!(
            read(r#"{"json_schema":{"strict":true,"strict":false},"type":"json_object"}"#)
                .expect("a repeated field is ignored with the object, for json_object"),
            ResponseFormat::JsonObject
        ));
        assert!(matches!(
            read(r#"{"type":"json_schema","json_schema":{"name":"a","schema":{}},"strict":true}"#)
                .expect("a stray key beside the schema is ignored"),
            ResponseFormat::JsonSchema { .. }
        ));
        assert!(serde_json::from_str::<Option<ResponseFormat>>("null")
            .expect("null")
            .is_none());
    }

    /// The errors are the derive's, word for word: the missing tag, an
    /// unknown kind, the missing or malformed schema object, a duplicate key,
    /// the sequence form's lengths. Read on their own they carry a position
    /// where the derive gave none (it read the variant from its buffer after
    /// the object); inside a request both point at the field's end, except a
    /// malformed schema object under `json_schema`, whose column is the
    /// failing token's instead of the closing brace's (pinned last).
    #[test]
    fn a_response_format_error_names_what_is_wrong() {
        let err = |text: &str| {
            serde_json::from_str::<ResponseFormat>(text)
                .expect_err(text)
                .to_string()
        };
        for (text, message) in [
            (
                r#"{"json_schema":{"name":"a","schema":{}}}"#,
                "missing field `type` at line 1 column 40",
            ),
            ("{}", "missing field `type` at line 1 column 2"),
            (
                r#"{"type":"xml"}"#,
                "unknown variant `xml`, expected one of `text`, `json_object`, `json_schema`, `structural_tag` at line 1 column 13",
            ),
            (
                r#"{"type":1}"#,
                "invalid type: integer `1`, expected variant identifier at line 1 column 9",
            ),
            (
                r#"{"type":"json_schema"}"#,
                "missing field `json_schema` at line 1 column 22",
            ),
            (
                r#"{"type":"json_schema","json_schema":null}"#,
                "invalid type: null, expected struct JsonSchemaFormat at line 1 column 40",
            ),
            (
                r#"{"type":"json_schema","json_schema":"text"}"#,
                "invalid type: string \"text\", expected struct JsonSchemaFormat at line 1 column 42",
            ),
            (
                r#"{"json_schema":"text","type":"json_schema"}"#,
                "invalid type: string \"text\", expected struct JsonSchemaFormat at line 1 column 43",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"schema":{}}}"#,
                "missing field `name` at line 1 column 49",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"name":"a"}}"#,
                "missing field `schema` at line 1 column 48",
            ),
            (
                r#"{"type":"text","type":"text"}"#,
                "duplicate field `type` at line 1 column 21",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"name":"a","schema":{}},"json_schema":{"name":"b","schema":{}}}"#,
                "duplicate field `json_schema` at line 1 column 100",
            ),
            (
                r#""text""#,
                "invalid type: string \"text\", expected internally tagged enum ResponseFormat at line 1 column 6",
            ),
            ("[]", "missing field `type` at line 1 column 2"),
            (
                r#"["xml"]"#,
                "unknown variant `xml`, expected one of `text`, `json_object`, `json_schema`, `structural_tag` at line 1 column 6",
            ),
            (
                "[1]",
                "invalid type: integer `1`, expected variant identifier at line 1 column 2",
            ),
            (
                r#"["json_schema"]"#,
                "invalid length 0, expected struct variant ResponseFormat::JsonSchema with 1 element at line 1 column 15",
            ),
            (
                r#"["json_schema","text"]"#,
                "invalid type: string \"text\", expected struct JsonSchemaFormat at line 1 column 21",
            ),
            (
                r#"["json_schema",{"name":"a","schema":{}},"extra"]"#,
                "invalid length 2, expected 1 element in sequence at line 1 column 48",
            ),
            (
                r#"["text",{"json_schema":"x"}]"#,
                "invalid length 1, expected 0 elements in sequence at line 1 column 28",
            ),
            (
                r#"["json_object","x","y"]"#,
                "invalid length 2, expected 0 elements in sequence at line 1 column 23",
            ),
        ] {
            assert_eq!(err(text), message, "{text}");
        }
        assert!(matches!(
            serde_json::from_str::<ResponseFormat>(r#"["text"]"#).expect("text"),
            ResponseFormat::Text
        ));
        match serde_json::from_str::<ResponseFormat>(
            r#"["json_schema",["a",{"type":"object"},true]]"#,
        )
        .expect("json_schema")
        {
            ResponseFormat::JsonSchema { json_schema } => {
                assert_eq!(json_schema.name, "a");
                assert_eq!(json_schema.strict, Some(true));
            }
            other => panic!("{other:?}"),
        }
        let request_err = |format: &str| {
            let text = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"response_format":{format},"max_tokens":8}}"#
            );
            serde_json::from_str::<crate::chat::ChatCompletionRequest>(&text)
                .expect_err(format)
                .to_string()
        };
        assert_eq!(
            request_err(r#"{"json_schema":{"name":"a","schema":{}},"type":"xml"}"#),
            "unknown variant `xml`, expected one of `text`, `json_object`, `json_schema`, `structural_tag` at line 1 column 127"
        );
        assert_eq!(
            request_err(r#"{"type":"json_schema","json_schema":"text"}"#),
            "invalid type: string \"text\", expected struct JsonSchemaFormat at line 1 column 117"
        );
    }

    /// The two kinds that carry a value carry it behind a pointer: a format is
    /// two words wherever one is held (the Gateway's chat route task holds a
    /// request's format three times over its awaits, and the schema's 128
    /// bytes inline had put that task's box over the allocator's 3,584-byte
    /// class edge on every chat request), and the text written back is the
    /// text read.
    #[test]
    fn a_response_formats_schema_and_tag_ride_behind_a_pointer_each() {
        assert_eq!(size_of::<ResponseFormat>(), 2 * size_of::<usize>());
        assert_eq!(
            size_of::<Option<ResponseFormat>>(),
            size_of::<ResponseFormat>()
        );
        let schema_text = concat!(
            r#"{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object"},"#,
            r#""strict":true,"description":"d"}}"#
        );
        let tag_text = r#"{"type":"structural_tag","structures":[],"triggers":["<w>"]}"#;
        let read = |text: &str| serde_json::from_str::<ResponseFormat>(text).expect(text);
        let schema = read(schema_text);
        let ResponseFormat::JsonSchema { json_schema } = &schema else {
            panic!("{schema:?}");
        };
        assert_eq!(size_of_val(json_schema), size_of::<usize>());
        assert_eq!(json_schema.description.as_deref(), Some("d"));
        let tag = read(tag_text);
        let ResponseFormat::StructuralTag { spec } = &tag else {
            panic!("{tag:?}");
        };
        assert_eq!(size_of_val(spec), size_of::<usize>());
        assert_eq!(spec.keys().collect::<Vec<_>>(), ["structures", "triggers"]);
        for (format, text) in [(&schema, schema_text), (&tag, tag_text)] {
            assert_eq!(serde_json::to_string(format).expect("writes"), text);
        }
    }

    /// A structural tag is carried as it arrived: every key but `type`, in
    /// the order they came, in whichever spelling the engine's grammar
    /// compiler takes (`structures` with `triggers`, or a `format`), unknown
    /// keys included, so the text written back is the text read. With `type`
    /// last the keys before it are kept the same, in their places, a
    /// `json_schema` among them as the value it was (the last one where the
    /// key repeats, in the first one's place, before the kind as after it, as
    /// the derive's flattened map keeps it); the sequence form reads the
    /// kind, then the object.
    #[test]
    fn a_structural_tag_response_format_is_kept_as_it_arrived() {
        let read = |text: &str| serde_json::from_str::<ResponseFormat>(text).expect(text);
        let spec_of = |format: &ResponseFormat| match format {
            ResponseFormat::StructuralTag { spec } => (**spec).clone(),
            other => panic!("{other:?}"),
        };
        let structures = concat!(
            r#"{"type":"structural_tag","structures":[{"begin":"<w>","schema":{"type":"object","#,
            r#""properties":{"city":{"type":"string"},"temp_c":{"type":"integer"}},"#,
            r#""required":["city","temp_c"],"additionalProperties":false},"end":"</w>"}],"#,
            r#""triggers":["<w>"]}"#
        );
        let triggered = concat!(
            r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<w>"],"#,
            r#""tags":[{"begin":"<w>","content":{"type":"json_schema","json_schema":"#,
            r#"{"type":"object"}},"end":"</w>"}]},"note":"kept"}"#
        );
        for text in [structures, triggered] {
            let format = read(text);
            assert_eq!(serde_json::to_string(&format).expect("writes"), text);
            assert_eq!(
                serde_json::to_value(&format).expect("writes"),
                serde_json::from_str::<Value>(text).expect("json")
            );
        }
        assert_eq!(
            spec_of(&read(structures)).keys().collect::<Vec<_>>(),
            ["structures", "triggers"]
        );
        let late = read(
            r#"{"triggers":["<w>"],"json_schema":{"name":"n","name":"m"},"structures":[],"type":"structural_tag"}"#,
        );
        let spec = spec_of(&late);
        assert_eq!(spec["triggers"], json!(["<w>"]));
        assert_eq!(spec["structures"], json!([]));
        assert_eq!(spec["json_schema"], json!({"name": "m"}));
        assert_eq!(spec.len(), 3);
        assert_eq!(
            spec.keys().collect::<Vec<_>>(),
            ["triggers", "json_schema", "structures"],
            "the keys keep their places"
        );
        let ordered = r#"{"triggers":["<w>"],"json_schema":{"name":"m"},"structures":[],"type":"structural_tag"}"#;
        assert_eq!(
            serde_json::to_string(&read(ordered)).expect("writes"),
            r#"{"type":"structural_tag","triggers":["<w>"],"json_schema":{"name":"m"},"structures":[]}"#
        );
        for text in [
            r#"{"json_schema":1,"triggers":[],"json_schema":2,"type":"structural_tag"}"#,
            r#"{"type":"structural_tag","json_schema":1,"triggers":[],"json_schema":2}"#,
            r#"{"json_schema":1,"type":"structural_tag","triggers":[],"json_schema":2}"#,
        ] {
            assert_eq!(
                serde_json::to_string(&read(text)).expect("writes"),
                r#"{"type":"structural_tag","json_schema":2,"triggers":[]}"#,
                "{text}"
            );
        }
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"response_format":{structures}}}"#
        );
        let request: crate::chat::ChatCompletionRequest =
            serde_json::from_str(&body).expect("a request");
        assert_eq!(
            serde_json::to_value(&request).expect("writes")["response_format"],
            serde_json::from_str::<Value>(structures).expect("json")
        );
        assert_eq!(
            spec_of(&read(r#"["structural_tag",{"triggers":[]}]"#)),
            serde_json::from_str::<Map<String, Value>>(r#"{"triggers":[]}"#).expect("an object")
        );
        assert_eq!(
            serde_json::from_str::<ResponseFormat>(r#"["structural_tag"]"#)
                .expect_err("no object")
                .to_string(),
            "invalid length 0, expected struct variant ResponseFormat::StructuralTag with 1 element at line 1 column 18"
        );
    }

    /// One value of each kind writes its name under `type` and reads back as
    /// the same kind, from a `Value` and from text; `kind_of` matches every
    /// variant of `ResponseFormat`, so a new variant fails this build until
    /// the reader learns it, and the unknown-kind list is the names in order.
    #[test]
    fn a_response_format_round_trips_each_kind_under_its_name() {
        fn kind_of(format: &ResponseFormat) -> ResponseFormatKind {
            match format {
                ResponseFormat::Text => ResponseFormatKind::Text,
                ResponseFormat::JsonObject => ResponseFormatKind::JsonObject,
                ResponseFormat::JsonSchema { .. } => ResponseFormatKind::JsonSchema,
                ResponseFormat::StructuralTag { .. } => ResponseFormatKind::StructuralTag,
            }
        }
        let formats = [
            ResponseFormat::Text,
            ResponseFormat::JsonObject,
            ResponseFormat::JsonSchema {
                json_schema: Box::new(JsonSchemaFormat {
                    description: None,
                    name: "answer".to_owned(),
                    schema: json!({"type": "object"}),
                    strict: None,
                }),
            },
            ResponseFormat::StructuralTag {
                spec: Box::default(),
            },
        ];
        assert_eq!(formats.len(), ResponseFormatKind::ALL.len());
        for (format, kind) in formats.iter().zip(ResponseFormatKind::ALL) {
            assert_eq!(kind_of(format), kind);
            let written = serde_json::to_value(format).expect("writes");
            assert_eq!(written["type"], kind.name(), "{written}");
            let read: ResponseFormat = serde_json::from_value(written.clone()).expect("reads back");
            assert_eq!(kind_of(&read), kind, "{written}");
            let read: ResponseFormat =
                serde_json::from_str(&written.to_string()).expect("reads back from text");
            assert_eq!(kind_of(&read), kind, "{written}");
        }
        assert_eq!(
            RESPONSE_FORMAT_KINDS,
            ResponseFormatKind::ALL.map(ResponseFormatKind::name)
        );
    }

    /// A schema object that arrives before `type` is kept as it arrived and
    /// read by the schema's own derive once the kind wants it: a repeated
    /// field is the duplicate-field error, a field malformed before it repeats
    /// the invalid-type error, in that order as in the other (the position
    /// then being the enclosing object's end, the derive's); a duplicate
    /// deeper in the schema keeps the last value in both orders, as a `Value`
    /// does.
    #[test]
    fn a_kept_schema_object_refuses_a_repeated_field_in_either_order() {
        let err = |text: &str| {
            serde_json::from_str::<ResponseFormat>(text)
                .expect_err(text)
                .to_string()
        };
        for (text, message) in [
            (
                r#"{"type":"json_schema","json_schema":{"name":"a","name":"b","schema":{}}}"#,
                "duplicate field `name` at line 1 column 54",
            ),
            (
                r#"{"json_schema":{"name":"a","name":"b","schema":{}},"type":"json_schema"}"#,
                "duplicate field `name` at line 1 column 72",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"name":"a","schema":{},"schema":{}}}"#,
                "duplicate field `schema` at line 1 column 68",
            ),
            (
                r#"{"json_schema":{"name":"a","schema":{},"schema":{}},"type":"json_schema"}"#,
                "duplicate field `schema` at line 1 column 73",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"name":"a","schema":{},"strict":true,"strict":false}}"#,
                "duplicate field `strict` at line 1 column 82",
            ),
            (
                r#"{"json_schema":{"name":"a","schema":{},"strict":true,"strict":false},"type":"json_schema"}"#,
                "duplicate field `strict` at line 1 column 90",
            ),
            (
                r#"{"type":"json_schema","json_schema":{"name":1,"name":"b","schema":{}}}"#,
                "invalid type: integer `1`, expected a string at line 1 column 45",
            ),
            (
                r#"{"json_schema":{"name":1,"name":"b","schema":{}},"type":"json_schema"}"#,
                "invalid type: integer `1`, expected a string at line 1 column 70",
            ),
            (
                r#"{"json_schema":{"name":1},"json_schema":{"name":"a","schema":{}},"type":"json_schema"}"#,
                "invalid type: integer `1`, expected a string at line 1 column 86",
            ),
            (
                r#"{"json_schema":5,"json_schema":{},"type":"json_schema"}"#,
                "invalid type: integer `5`, expected struct JsonSchemaFormat at line 1 column 55",
            ),
            (
                r#"{"json_schema":{"name":"a","schema":{}},"json_schema":{},"type":"json_schema"}"#,
                "duplicate field `json_schema` at line 1 column 78",
            ),
            // Unlike the derive, a repeated `type` after a malformed schema reports the schema's
            // error, not `duplicate field `type``; both refuse the body.
            (
                r#"{"type":"json_schema","json_schema":{"name":1},"type":"text"}"#,
                "invalid type: integer `1`, expected a string at line 1 column 45",
            ),
        ] {
            assert_eq!(err(text), message, "{text}");
        }
        for text in [
            r#"{"type":"json_schema","json_schema":{"name":"a","schema":{"x":1,"x":2}}}"#,
            r#"{"json_schema":{"name":"a","schema":{"x":1,"x":2}},"type":"json_schema"}"#,
        ] {
            match serde_json::from_str::<ResponseFormat>(text).expect(text) {
                ResponseFormat::JsonSchema { json_schema } => {
                    assert_eq!(json_schema.schema, json!({"x": 2}), "{text}");
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(
            serde_json::from_str::<ResponseFormat>(
                r#"{"json_schema":{"name":"a","schema":{},"note":1,"note":2},"type":"json_schema"}"#
            )
            .expect("an unknown key twice is ignored"),
            ResponseFormat::JsonSchema { .. }
        ));
    }

    #[cfg(test)]
    mod speculative_usage_regression {
        use super::Usage;

        #[test]
        fn accepted_survives_unknown_drafted_count() {
            let usage = Usage::from_counts(10, 5).with_speculative_tokens(2, 0);
            let details = usage
                .completion_tokens_details
                .expect("accepted must not be discarded");
            assert_eq!(details.accepted_prediction_tokens, Some(2));
            assert_eq!(
                details.rejected_prediction_tokens, None,
                "unknown drafted is not measured rejection"
            );
        }
    }

    #[cfg(test)]
    mod speculative_complete_details_regression {
        use super::Usage;

        #[test]
        fn complete_details_preserves_unknown_rejected() {
            for drafted in [0, 1] {
                let usage = Usage::from_counts(10, 5)
                    .with_reasoning_tokens(3)
                    .with_speculative_tokens(2, drafted)
                    .with_complete_details();
                let json = serde_json::to_value(&usage).unwrap();
                let details = &json["completion_tokens_details"];
                assert_eq!(details["accepted_prediction_tokens"], 2);
                assert_eq!(details["reasoning_tokens"], 3);
                assert!(
                    details.get("rejected_prediction_tokens").is_none(),
                    "unknown or inconsistent drafts must not be zero-filled: {json}"
                );
            }
        }
    }

    #[cfg(test)]
    mod speculative_usage_controls {
        use super::Usage;
        #[test]
        fn known_drafts_keep_measured_rejected_including_zero() {
            for (accepted, drafted, rejected) in [(2, 3, 1), (2, 2, 0), (0, 3, 3)] {
                let usage = Usage::from_counts(10, 5)
                    .with_speculative_tokens(accepted, drafted)
                    .with_reasoning_tokens(3)
                    .with_complete_details();
                let details = usage.completion_tokens_details.unwrap();
                assert_eq!(details.accepted_prediction_tokens, Some(accepted));
                assert_eq!(details.rejected_prediction_tokens, Some(rejected));
                assert_eq!(details.reasoning_tokens, Some(3));
            }
        }
        #[test]
        fn no_speculation_keeps_zero_schema_defaults() {
            assert!(Usage::from_counts(10, 5)
                .with_speculative_tokens(0, 0)
                .completion_tokens_details
                .is_none());
            for usage in [
                Usage::from_counts(10, 5),
                Usage::from_counts(10, 5).with_speculative_tokens(0, 0),
            ] {
                let json = serde_json::to_value(usage.with_complete_details()).unwrap();
                assert_eq!(
                    json["completion_tokens_details"]["accepted_prediction_tokens"],
                    0
                );
                assert_eq!(
                    json["completion_tokens_details"]["rejected_prediction_tokens"],
                    0
                );
            }
        }
    }

    #[cfg(test)]
    mod zero_accepted_unknown_rejections {
        use super::Usage;

        #[test]
        fn complete_details_keeps_explicit_zero_accepted_unknown_rejected() {
            let mut usage = Usage::from_counts(10, 5);
            usage
                .completion_tokens_details
                .get_or_insert_default()
                .accepted_prediction_tokens = Some(0);
            let details = usage
                .with_complete_details()
                .completion_tokens_details
                .unwrap();
            assert_eq!(details.accepted_prediction_tokens, Some(0));
            assert_eq!(details.rejected_prediction_tokens, None);
        }
    }

    /// The routing text of a JSON input: the string itself, an array's string
    /// members joined on spaces, nothing for any other shape.
    #[test]
    fn a_json_inputs_routing_text_is_its_strings_joined() {
        assert_eq!(routing_text_of_input(&json!("hello world")), "hello world");
        assert_eq!(routing_text_of_input(&json!(["a", 1, "b", null])), "a b");
        assert_eq!(routing_text_of_input(&json!([[1, 2], [3]])), "");
        assert_eq!(routing_text_of_input(&json!({"text": "x"})), "");
        assert_eq!(routing_text_of_input(&json!(7)), "");
    }

    /// Each body states its output limit under its own field's name, and
    /// one reader answers them all. A chat body's current field stands
    /// ahead of its deprecated one. A body that names no limit states none,
    /// and so does a protocol that generates no text.
    #[test]
    fn a_body_states_its_output_limit_through_one_reader() {
        use crate::{
            chat::ChatCompletionRequest, completion::CompletionRequest,
            embedding::EmbeddingRequest, generate::GenerateRequest, messages::CreateMessageRequest,
            responses::ResponsesRequest,
        };

        fn limit<T: GenerationRequest + de::DeserializeOwned>(body: Value) -> Option<u32> {
            let request: T = serde_json::from_value(body).expect("a body of its protocol");
            request.max_output_tokens()
        }
        let chat = |fields: Value| {
            let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
            let extra = fields.as_object().expect("an object").clone();
            body.as_object_mut().expect("an object").extend(extra);
            limit::<ChatCompletionRequest>(body)
        };
        assert_eq!(chat(json!({"max_completion_tokens": 64})), Some(64));
        assert_eq!(chat(json!({"max_tokens": 32})), Some(32));
        assert_eq!(
            chat(json!({"max_completion_tokens": 64, "max_tokens": 32})),
            Some(64),
            "the current field ahead of the deprecated one"
        );
        assert_eq!(chat(json!({})), None);

        let completion = json!({"model": "m", "prompt": "hi", "max_tokens": 16});
        assert_eq!(limit::<CompletionRequest>(completion), Some(16));
        let messages = json!({"model": "m", "max_tokens": 8, "messages": []});
        assert_eq!(limit::<CreateMessageRequest>(messages), Some(8));
        let responses = json!({"model": "m", "input": "hi", "max_output_tokens": 128});
        assert_eq!(limit::<ResponsesRequest>(responses), Some(128));
        let generate =
            json!({"model": "m", "text": "hi", "sampling_params": {"max_new_tokens": 4}});
        assert_eq!(limit::<GenerateRequest>(generate), Some(4));
        let unbounded = json!({"model": "m", "text": "hi"});
        assert_eq!(limit::<GenerateRequest>(unbounded), None);

        let embedding = json!({"model": "m", "input": "hi"});
        assert_eq!(limit::<EmbeddingRequest>(embedding), None);
    }

    /// The type names the validation messages print, one per JSON shape.
    #[test]
    fn a_json_values_type_name_is_the_word_a_validation_message_prints() {
        assert_eq!(json_type_name(&Value::Null), "null");
        assert_eq!(json_type_name(&json!(true)), "a boolean");
        assert_eq!(json_type_name(&json!(1)), "a number");
        assert_eq!(json_type_name(&json!("x")), "a string");
        assert_eq!(json_type_name(&json!([])), "an array");
        assert_eq!(json_type_name(&json!({})), "an object");
    }

    #[test]
    fn optional_arc_slice_deserialize_handles_all_lengths_and_errors() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Holder {
            #[serde(default, deserialize_with = "deserialize_optional_arc_slice")]
            items: Option<Arc<[u32]>>,
        }

        #[derive(Debug, Deserialize)]
        struct ToolHolder {
            #[serde(default, deserialize_with = "deserialize_optional_arc_slice")]
            tools: Option<Arc<[Tool]>>,
        }

        assert_eq!(serde_json::from_str::<Holder>("{}").unwrap().items, None);
        assert_eq!(
            serde_json::from_str::<Holder>(r#"{"items":null}"#)
                .unwrap()
                .items,
            None
        );
        assert!(serde_json::from_str::<ToolHolder>("{}")
            .unwrap()
            .tools
            .is_none());
        assert!(serde_json::from_str::<ToolHolder>(r#"{"tools":null}"#)
            .unwrap()
            .tools
            .is_none());
        for n in [0usize, 1, 2, 3, 4, 5, 8, 16, 128] {
            let expected: Vec<u32> = (0..n as u32).collect();
            let raw = serde_json::to_string(&json!({"items": expected})).unwrap();
            let from_s: Holder = serde_json::from_str(&raw).unwrap();
            assert_eq!(from_s.items.as_deref(), Some(expected.as_slice()), "n={n}");
            let from_v: Holder = serde_json::from_value(json!({"items": expected})).unwrap();
            assert_eq!(from_v.items.as_deref(), Some(expected.as_slice()), "n={n}");
        }
        for n in [0usize, 1, 2, 3, 4, 5, 8, 20] {
            let tools: Vec<Value> = (0..n)
                .map(|i| json!({"type": "function", "function": {"name": format!("f{i}")}}))
                .collect();
            let raw = serde_json::to_string(&json!({"tools": tools})).unwrap();
            let from_s: ToolHolder = serde_json::from_str(&raw).unwrap();
            assert_eq!(from_s.tools.as_ref().map(|t| t.len()), Some(n), "n={n}");
            let from_v: ToolHolder = serde_json::from_value(json!({"tools": tools})).unwrap();
            assert_eq!(from_v.tools.as_ref().map(|t| t.len()), Some(n), "n={n}");
        }
        for bad in [
            r#"{"items":123}"#,
            r#"{"items":"bad"}"#,
            r#"{"items":{}}"#,
            r#"{"items":[-1]}"#,
            r#"{"items":[1,2,-1]}"#,
        ] {
            assert!(serde_json::from_str::<Holder>(bad).is_err(), "{bad}");
        }
        for syntax in [r#"{"items":[1,1e400]}"#, r#"{"items":[1,2,"\udc00"]}"#] {
            let err = serde_json::from_str::<Holder>(syntax).unwrap_err();
            assert_eq!(
                err.classify(),
                serde_json::error::Category::Syntax,
                "{syntax}: {err}"
            );
        }

        assert_eq!(cautious_arc_slice_capacity::<u32>(Some(1024), 3), 1024);
        assert_eq!(
            cautious_arc_slice_capacity::<u32>(Some(usize::MAX), 3),
            1024
        );
        assert_eq!(cautious_arc_slice_capacity::<u32>(Some(5), 3), 8);
        assert_eq!(cautious_arc_slice_capacity::<u32>(None, 3), 4);
        let tool_cap = (4096 / size_of::<Tool>().max(1)).max(3);
        assert_eq!(
            cautious_arc_slice_capacity::<Tool>(Some(tool_cap), 3),
            tool_cap
        );
        assert_eq!(
            cautious_arc_slice_capacity::<Tool>(Some(usize::MAX), 3),
            tool_cap
        );
        assert_eq!(cautious_arc_slice_capacity::<Tool>(Some(0), 2), 2);
        assert_eq!(
            cautious_arc_slice_capacity::<Tool>(None, 3),
            4.min(tool_cap)
        );
    }

    /// Pins `tool_choice_de::deserialize` against `wire::ToolChoice::deserialize`
    /// so schema/oracle variants and runtime reads cannot drift apart.
    #[test]
    fn tool_choice_direct_reader_matches_wire_oracle() {
        let cases = [
            r#""auto""#,
            r#""none""#,
            r#""required""#,
            r#""\u0061uto""#,
            r#"{"auto":null}"#,
            r#"{"required":null}"#,
            r#"{"none":null}"#,
            r#"{"\u0061uto":null}"#,
            r#"{"type":"function","function":{"name":"lookup"}}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"a"}},{"type":"function","name":"b"}]}}"#,
            r#"{"type":"allowed_tools","mode":"required","tools":[{"type":"function","function":{"name":"a"}}]}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":["f","g"]}}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":123},"mode":"auto","tools":[]}"#,
            r#"{"type":"function","function":{"name":"a"},"allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"b"}}]}}"#,
            r#"{"auto":null,"extra":1}"#,
            r#"{"type":"function","function":{"name":"a","name":"b"}}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":0,"function":{"name":"f"}}]}}"#,
            r#"{"type":"function","function":{"name":"f"},"zz":"\udc00"}"#,
            "123",
        ];
        for body in cases {
            let direct = serde_json::from_str::<ToolChoice>(body);
            let oracle = serde_json::from_str::<wire::ToolChoice>(body).map(ToolChoice::from);
            match (direct, oracle) {
                (Ok(d), Ok(o)) => assert_eq!(
                    serde_json::to_value(&d).unwrap(),
                    serde_json::to_value(&o).unwrap(),
                    "{body}"
                ),
                (Err(d), Err(o)) => assert_eq!(d.is_syntax(), o.is_syntax(), "{body}: {d} vs {o}"),
                (d, o) => panic!("mismatch on {body}: direct={d:?} oracle={o:?}"),
            }
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn parse_arc_tools_str_matches_stock_parity_across_valid_sentinel_depth_and_error_cases()
    {
        use axum::{
            body::{Body, Bytes},
            extract::FromRequest,
            http::{header::CONTENT_TYPE, Request},
        };
        use validator::Validate;

        use crate::{
            chat::ChatCompletionRequest,
            validated::{Normalizable, ValidatedJson},
        };

        let depth_case = |n: usize| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"d","parameters":{}{}}}}}]}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        let depth_obj_case = |n: usize| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"d","parameters":{{"a":{}{}}}}}}}]}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        let depth_123_ok = depth_case(123);
        let depth_124_err = depth_case(124);
        let depth_obj_122_ok = depth_obj_case(122);
        let depth_obj_123_err = depth_obj_case(123);
        let sentinel_num_dup_123_err = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"d","parameters":{{"$serde_json::private::Number":"1","a":{}{},"a":0}}}}}}]}}"#,
            "[".repeat(123),
            "]".repeat(123)
        );
        let sentinel_num_dup_124_err = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"d","parameters":{{"$serde_json::private::Number":"1","a":{}{},"a":0}}}}}}]}}"#,
            "[".repeat(124),
            "]".repeat(124)
        );
        let unknown_tool_depth_case = |depth: usize| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"u"}},"kept":{}{}}}]}}"#,
                "[".repeat(depth),
                "]".repeat(depth)
            )
        };
        let unknown_tool_depth_124_ok = unknown_tool_depth_case(124);
        let unknown_tool_depth_125_err = unknown_tool_depth_case(125);
        let non_leading_sentinel_over_248 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"s8","parameters":{{"pad":"{}","a":1,"b":2,"c":3,"$serde_json::private::RawValue":"[]"}}}}}}]}}"#,
            "x".repeat(260)
        );
        let ten_tools = {
            let items = (0..10)
                .map(|i| {
                    format!(
                        r#"{{"type":"function","function":{{"name":"t{i}","description":"d{i}","parameters":{{"type":"object","properties":{{"a":{{"type":"integer","minimum":0,"maximum":10}},"b":{{"type":"number","default":-0.5}},"c":{{"type":"boolean"}},"d":{{"type":"string","enum":["x","y","z","w"]}}}},"required":["a","b"]}},"strict":true}}}}"#
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{items}]}}"#
            )
        };

        let valid_fast: &[&str] = &[
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":null}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"What is the weather?"}],"tools":[{"type":"function","function":{"name":"get_current_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string","description":"City, state"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}}],"tool_choice":"auto"}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f1","strict":true,"description":null,"parameters":{"type":"object","properties":{},"additionalProperties":false}}},{"type":"function","function":{"name":"f2","strict":false,"parameters":null}},{"type":"function","function":{"name":"f3","strict":null,"parameters":{}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"nums","parameters":{"z":0,"neg_z":-0,"pos":42,"neg":-17,"big":18446744073709551615,"min":-9223372036854775808,"flt":0.25,"sci":1e-5,"arr":[1,2,3,4,5],"obj":{"a":1,"b":2,"c":3,"d":4,"e":5}}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"esc","description":"line1\n\"quoted\"\t\\slash \u00e9 \ud83d\ude80 \u0000","parameters":{"type":"object","properties":{"k\ud83d\ude80a":{"type":"string","enum":["a\nb","c\"d"]}}}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"ty\u0070e":"function","func\u0074ion":{"na\u006de":"reordered","para\u006deters":{"a":1,"a":2}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"function":{"strict":true,"parameters":{"type":"object"},"description":"d","name":"rev"},"type":"function"}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ext","parameters":{"type":"object"},"response":{"type":"object","properties":{"id":{"type":"integer"}}},"vendor":"v1","$serde_json::private::RawValue":"[]"}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ign"},"cache_control":{"type":"ephemeral"}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s1","parameters":{"$serde_json::private::RawValue":"[]"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s2","parameters":{"a":{"$serde_json::private::RawValue":"[1,2]"}}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s3","parameters":{"\u0024serde_json::private::RawValue":"[]"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s4","parameters":{"$serde_json::private::Number":"1"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s5","parameters":{"a":1,"b":2,"c":3,"d":4,"$serde_json::private::RawValue":"[]"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s6","parameters":{"$serde_json::private::RawValue":"null"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"s7","parameters":{"\u0024serde_json::private::RawValue":"null"}}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[["function",{"name":"seq_tool","description":"positional","parameters":{"type":"object"}}]]}"#,
            &depth_123_ok,
            &depth_obj_122_ok,
            &unknown_tool_depth_124_ok,
            &non_leading_sentinel_over_248,
            &ten_tools,
        ];

        for &raw in valid_fast {
            let tools_idx = raw.find("\"tools\":").expect("tools key") + "\"tools\":".len();
            let parsed = parse_arc_tools_str(&raw[tools_idx..])
                .unwrap_or_else(|| panic!("parse_arc_tools_str bailed on valid case: {raw}"));
            assert!(
                parsed.1.starts_with(',') || parsed.1.starts_with('}'),
                "unexpected tools tail {:?}",
                parsed.1
            );

            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw.as_bytes())))
                .unwrap_or_default();
            let got = ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await;
            let stock_res: Result<ChatCompletionRequest, _> = serde_json::from_str(raw);
            match (got, stock_res) {
                (Ok(fast), Ok(mut stock)) => {
                    stock.normalize();
                    stock.validate().expect("stock validate");
                    assert_eq!(
                        serde_json::to_string(&fast.0).ok(),
                        serde_json::to_string(&stock).ok(),
                        "parity mismatch on {raw}"
                    );
                }
                (Err(resp), Ok(mut stock)) => {
                    stock.normalize();
                    assert!(
                        stock.validate().is_err(),
                        "ValidatedJson rejected valid body (status {}): {raw}",
                        resp.status()
                    );
                }
                (a, b) => panic!("outcome mismatch ({} vs {}) on {raw}", a.is_ok(), b.is_ok()),
            }
        }

        let err_cases: &[&[u8]] = &[
            depth_124_err.as_bytes(),
            depth_obj_123_err.as_bytes(),
            unknown_tool_depth_125_err.as_bytes(),
            sentinel_num_dup_123_err.as_bytes(),
            sentinel_num_dup_124_err.as_bytes(),
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[["function",{"name":"f"},"extra"]]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","type":"function","function":{"name":"f"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","ty\u0070e":"function","function":{"name":"f"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a","name":"b"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a","na\u006de":"b"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"description":"missing name"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"function":{"name":"f"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}},]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"a":1,}}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":[1,]}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","strict":truex}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":01}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":1e400}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","description":"\u+041"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","description":"\ud800"}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","description":"\udc00"}}]}"#,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"\\é\"}}]}".as_bytes(),
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"\\🚀\"}}]}".as_bytes(),
            b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"0123456789abcde\x01z\"}}]}",
            b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"k\":\"a\x01b\"}}}]}",
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":nullx}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":123}"#,
        ];

        for &raw in err_cases {
            if let Ok(s) = std::str::from_utf8(raw) {
                if let Some(pos) = s.find("\"tools\":") {
                    if let Some((_, rest)) = parse_arc_tools_str(&s[pos + "\"tools\":".len()..]) {
                        assert!(
                            !(rest.starts_with(',') || rest.starts_with('}')),
                            "parse_arc_tools_str unexpectedly accepted invalid tools in {s}"
                        );
                    }
                }
            }
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .unwrap_or_default();
            let got = ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await;
            assert!(
                got.is_err(),
                "ValidatedJson unexpectedly accepted invalid body: {:?}",
                String::from_utf8_lossy(raw)
            );
            let stock = serde_json::from_slice::<ChatCompletionRequest>(raw);
            assert!(
                stock.is_err(),
                "stock accepted case expected to fail: {:?}",
                String::from_utf8_lossy(raw)
            );
        }

        // Verify multi-frame Pending resume through TwoChunkBody hits exact parity.
        struct TwoChunkBody {
            first: Option<Bytes>,
            yielded: bool,
            second: Option<Bytes>,
        }
        impl http_body::Body for TwoChunkBody {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
                if let Some(a) = self.first.take() {
                    return std::task::Poll::Ready(Some(Ok(http_body::Frame::data(a))));
                }
                if !self.yielded {
                    self.yielded = true;
                    cx.waker().wake_by_ref();
                    return std::task::Poll::Pending;
                }
                std::task::Poll::Ready(self.second.take().map(|b| Ok(http_body::Frame::data(b))))
            }
        }
        let body = valid_fast[2].as_bytes();
        let mid = body.len() / 2;
        let mf_req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(TwoChunkBody {
                first: Some(Bytes::copy_from_slice(&body[..mid])),
                yielded: false,
                second: Some(Bytes::copy_from_slice(&body[mid..])),
            }))
            .unwrap_or_default();
        let mf = ValidatedJson::<ChatCompletionRequest>::from_request(mf_req, &())
            .await
            .expect("multi-frame tools body accepted");
        let mut st: ChatCompletionRequest =
            serde_json::from_slice(body).expect("stock multi-frame deserialize");
        st.normalize();
        assert_eq!(
            serde_json::to_string(&mf.0).ok(),
            serde_json::to_string(&st).ok()
        );
    }
}
