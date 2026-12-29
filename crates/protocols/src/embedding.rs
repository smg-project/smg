use std::{borrow::Cow, fmt};

use serde::{
    de::{
        self,
        value::{I128Deserializer, MapAccessDeserializer, U128Deserializer},
        DeserializeSeed, MapAccess, SeqAccess, Visitor,
    },
    ser::SerializeStruct,
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::{Number, Value};
use validator::Validate;

use super::{
    common::{
        invalid, routing_text_of_input, validate_batch_len, GenerationRequest, SecondSend,
        UsageInfo,
    },
    validated::Normalizable,
};

/// A request to the embeddings route: the model, the input (a text, texts,
/// token ids, a batch of them, or the serving engine's structured members) and
/// the encoding format of the vectors. Its rules are shape rules: `input` in
/// one of the five shapes `validate_embedding_input` names, `dimensions` at
/// least one. The validated extractor answers a body outside them in the
/// gateway's error envelope before any worker sees it; what a path does with a
/// body that passes is the path's own.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, schemars::JsonSchema)]
pub struct EmbeddingRequest {
    /// ID of the model to use
    pub model: String,

    /// A string, an array of strings, an array of token ids, an array of token
    /// id arrays, or an array of objects (the serving engine's structured
    /// members, forwarded unread); no string or array empty.
    pub input: Value,

    /// Optional encoding format of the vectors: `float`, `base64`, or one the
    /// serving engine answers. The gRPC path encodes `base64` itself (the
    /// engine's wire carries floats) and answers floats for any other value;
    /// the HTTP path forwards it to the engine.
    pub encoding_format: Option<String>,

    /// Optional user identifier
    pub user: Option<String>,

    /// Optional number of dimensions for the embedding, at least one
    #[schemars(range(min = 1))]
    pub dimensions: Option<u32>,

    /// Engine extension: request id for tracking
    pub rid: Option<String>,

    /// Additional fields not explicitly defined above (e.g. engine-specific parameters)
    #[serde(flatten)]
    pub other: serde_json::Map<String, Value>,
}

#[inline(always)]
pub(crate) fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

#[cold]
#[inline(never)]
pub(crate) fn store_unknown_str<T>(slot: &mut Option<String>, value: &str, other: T) -> T {
    *slot = Some(value.to_owned());
    other
}

#[cold]
#[inline(never)]
pub(crate) fn missing_model_or_input<E: de::Error>(seen: u8) -> E {
    de::Error::missing_field(if seen & 1 == 0 { "model" } else { "input" })
}

#[cold]
#[inline(never)]
pub(crate) fn input_validation_errors(
    input: &Value,
    mut err: validator::ValidationError,
) -> validator::ValidationErrors {
    let mut errors = validator::ValidationErrors::new();
    err.add_param(Cow::Borrowed("value"), &input);
    errors.add("input", err);
    errors
}

struct InputMap<M>(M);

impl<'de, M: MapAccess<'de>> MapAccess<'de> for InputMap<M> {
    type Error = M::Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        self.0.next_key_seed(seed)
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.next_value_seed(seed)
    }
}

pub(crate) struct WriteInputValue<'a>(pub(crate) &'a mut Value);

impl<'de> DeserializeSeed<'de> for WriteInputValue<'_> {
    type Value = ();

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for WriteInputValue<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<(), E> {
        write_fresh_field(self.0, Value::String(value.to_owned()));
        Ok(())
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<(), E> {
        self.visit_str(value)
    }

    #[inline(always)]
    fn visit_string<E: de::Error>(self, value: String) -> Result<(), E> {
        write_fresh_field(self.0, Value::String(value));
        Ok(())
    }

    fn visit_bool<E>(self, value: bool) -> Result<(), E> {
        write_fresh_field(self.0, Value::Bool(value));
        Ok(())
    }

    fn visit_i64<E>(self, value: i64) -> Result<(), E> {
        write_fresh_field(self.0, Value::Number(value.into()));
        Ok(())
    }

    fn visit_u64<E>(self, value: u64) -> Result<(), E> {
        write_fresh_field(self.0, Value::Number(value.into()));
        Ok(())
    }

    #[cold]
    fn visit_f64<E>(self, value: f64) -> Result<(), E> {
        let v = Number::from_f64(value).map_or(Value::Null, Value::Number);
        write_fresh_field(self.0, v);
        Ok(())
    }

    #[cold]
    fn visit_i128<E: de::Error>(self, value: i128) -> Result<(), E> {
        let v = Value::Number(Number::deserialize(I128Deserializer::new(value))?);
        write_fresh_field(self.0, v);
        Ok(())
    }

    #[cold]
    fn visit_u128<E: de::Error>(self, value: u128) -> Result<(), E> {
        let v = Value::Number(Number::deserialize(U128Deserializer::new(value))?);
        write_fresh_field(self.0, v);
        Ok(())
    }

    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        self.deserialize(deserializer)
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    #[inline(never)]
    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<(), S::Error> {
        let mut vec = Vec::new();
        while let Some(elem) = seq.next_element::<Value>()? {
            vec.push(elem);
        }
        write_fresh_field(self.0, Value::Array(vec));
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<(), M::Error> {
        write_fresh_field(
            self.0,
            Value::deserialize(MapAccessDeserializer::new(InputMap(map)))?,
        );
        Ok(())
    }
}

macro_rules! impl_input_request_deserialize {
    (
        $req:ident,
        $expecting:literal,
        fast: [ $( ($fast_var:ident, $fast_field:ident, $fast_name:literal, $fast_bit:expr) ),* $(,)? ],
        extra: [ $( ($extra_var:ident, $extra_field:ident, $extra_name:literal, $extra_ty:ty, $extra_bit:expr) ),* $(,)? ] $(,)?
    ) => {
        const _: fn(&$req) = |req| {
            let $req { model: _, input: _, $( $fast_field: _, )* $( $extra_field: _, )* other: _ } = req;
        };

        impl<'v_a> validator::ValidateArgs<'v_a> for $req {
            type Args = ();

            #[inline]
            fn validate_with_args(&self, _: ()) -> Result<(), validator::ValidationErrors> {
                self.validate()
            }
        }

        impl<'de> Deserialize<'de> for $req {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                use serde::de::{self, DeserializeSeed, MapAccess, Visitor};
                use $crate::embedding::{
                    missing_model_or_input, store_unknown_str, write_fresh_field, WriteInputValue,
                };

                #[repr(u8)]
                #[derive(Clone, Copy)]
                enum Key { Model, Input, $( $fast_var, )* $( $extra_var, )* Other }

                #[inline(always)]
                fn known_key(key: &str) -> Option<Key> {
                    match key {
                        "model" => Some(Key::Model),
                        "input" => Some(Key::Input),
                        $( $fast_name => Some(Key::$fast_var), )*
                        $( $extra_name => Some(Key::$extra_var), )*
                        _ => None,
                    }
                }

                struct KeySeed<'a, const FAST: bool>(&'a mut Option<String>);
                impl<'de, const FAST: bool> DeserializeSeed<'de> for KeySeed<'_, FAST> {
                    type Value = Key;

                    #[inline(always)]
                    fn deserialize<D2: serde::Deserializer<'de>>(self, d: D2) -> Result<Key, D2::Error> {
                        d.deserialize_str(self)
                    }
                }
                impl<'de, const FAST: bool> Visitor<'de> for KeySeed<'_, FAST> {
                    type Value = Key;

                    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                        f.write_str("a string")
                    }

                    #[inline(always)]
                    fn visit_str<E: de::Error>(self, value: &str) -> Result<Key, E> {
                        Ok(known_key(value)
                            .unwrap_or_else(|| store_unknown_str(self.0, value, Key::Other)))
                    }

                    #[inline(always)]
                    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Key, E> {
                        self.visit_str(value)
                    }

                    fn visit_string<E: de::Error>(self, value: String) -> Result<Key, E> {
                        Ok(known_key(&value).unwrap_or_else(|| {
                            *self.0 = Some(value);
                            Key::Other
                        }))
                    }
                }

                const BIT_MODEL: u8 = 1 << 0;
                const BIT_INPUT: u8 = 1 << 1;

                macro_rules! set_field {
                    ($seen:expr, $bit:expr, $name:literal, $slot:expr, $val:expr) => {{
                        if $seen & ($bit) != 0 {
                            return Err(de::Error::duplicate_field($name));
                        }
                        $seen |= $bit;
                        write_fresh_field(&mut $slot, $val);
                    }};
                }

                #[inline(never)]
                fn finish_with_extra<'de, A: MapAccess<'de>>(
                    first: Key,
                    mut unknown: Option<String>,
                    mut map: A,
                    mut model: String,
                    mut input: serde_json::Value,
                    mut seen: u8,
                    $( mut $fast_field: Option<String>, )*
                ) -> Result<$req, A::Error> {
                    $( let mut $extra_field: Option<$extra_ty> = None; )*
                    let mut other = serde_json::Map::new();
                    let mut current = Some(first);
                    while let Some(key) = match current.take() {
                        Some(k) => Some(k),
                        None => map.next_key_seed(KeySeed::<false>(&mut unknown))?,
                    } {
                        match key {
                            Key::Model => set_field!(seen, BIT_MODEL, "model", model, map.next_value()?),
                            Key::Input => {
                                if seen & BIT_INPUT != 0 {
                                    return Err(de::Error::duplicate_field("input"));
                                }
                                seen |= BIT_INPUT;
                                map.next_value_seed(WriteInputValue(&mut input))?;
                            }
                            $( Key::$fast_var => set_field!(seen, $fast_bit, $fast_name, $fast_field, map.next_value()?), )*
                            $( Key::$extra_var => set_field!(seen, $extra_bit, $extra_name, $extra_field, map.next_value()?), )*
                            Key::Other => {
                                other.insert(unknown.take().unwrap_or_default(), map.next_value()?);
                            }
                        }
                    }
                    if seen & (BIT_MODEL | BIT_INPUT) != (BIT_MODEL | BIT_INPUT) {
                        return Err(missing_model_or_input(seen));
                    }
                    Ok($req { model, input, $( $fast_field, )* $( $extra_field, )* other })
                }

                struct ReqVisitor;
                impl<'de> Visitor<'de> for ReqVisitor {
                    type Value = $req;

                    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                        f.write_str($expecting)
                    }

                    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                        let mut model = String::new();
                        let mut input = serde_json::Value::Null;
                        let mut seen: u8 = 0;
                        let mut unknown: Option<String> = None;
                        $( let mut $fast_field: Option<String> = None; )*
                        while let Some(key) = map.next_key_seed(KeySeed::<true>(&mut unknown))? {
                            match key {
                                Key::Model => set_field!(seen, BIT_MODEL, "model", model, map.next_value()?),
                                Key::Input => {
                                    if seen & BIT_INPUT != 0 {
                                        return Err(de::Error::duplicate_field("input"));
                                    }
                                    seen |= BIT_INPUT;
                                    map.next_value_seed(WriteInputValue(&mut input))?;
                                }
                                $( Key::$fast_var => set_field!(seen, $fast_bit, $fast_name, $fast_field, map.next_value()?), )*
                                extra => {
                                    return finish_with_extra(
                                        extra, unknown, map, model, input, seen, $( $fast_field, )*
                                    );
                                }
                            }
                        }
                        if seen & (BIT_MODEL | BIT_INPUT) != (BIT_MODEL | BIT_INPUT) {
                            return Err(missing_model_or_input(seen));
                        }
                        Ok($req {
                            model,
                            input,
                            $( $fast_field, )*
                            $( $extra_field: None, )*
                            other: serde_json::Map::new(),
                        })
                    }
                }

                deserializer.deserialize_map(ReqVisitor)
            }
        }
    };
}

pub(crate) use impl_input_request_deserialize;

impl_input_request_deserialize!(
    EmbeddingRequest,
    "struct EmbeddingRequest",
    fast: [(EncodingFormat, encoding_format, "encoding_format", 1 << 2)],
    extra: [
        (User, user, "user", String, 1 << 3),
        (Dimensions, dimensions, "dimensions", u32, 1 << 4),
        (Rid, rid, "rid", String, 1 << 5),
    ],
);

#[cfg(feature = "axum")]
pub(crate) mod fast_json {
    use serde::de::DeserializeOwned;

    use super::*;
    use crate::{classify::ClassifyRequest, rerank::fast_json::trim_spare};

    const K_MODEL: u8 = 0;
    const K_INPUT: u8 = 1;
    const K_ENC: u8 = 2;
    type Key<'a> = Cow<'a, str>;

    fn mark(seen: &mut u8, bit: u8) -> Option<()> {
        (*seen & bit == 0).then(|| *seen |= bit)
    }

    #[inline]
    fn stream_one<'de, T: Deserialize<'de>>(slice: &'de str) -> Option<(T, usize)> {
        let mut stream = serde_json::Deserializer::from_str(slice).into_iter::<T>();
        Some((stream.next()?.ok()?, stream.byte_offset()))
    }

    struct DepthValue(usize);

    impl<'de> DeserializeSeed<'de> for DepthValue {
        type Value = Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
            de.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for DepthValue {
        type Value = Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("any valid JSON value")
        }

        fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
            Ok(Value::Bool(v))
        }

        fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
            Ok(Value::Number(v.into()))
        }

        fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
            Ok(Value::Number(v.into()))
        }

        fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
            Ok(Number::from_f64(v).map_or(Value::Null, Value::Number))
        }

        fn visit_str<E>(self, v: &str) -> Result<Value, E> {
            Ok(Value::String(v.to_owned()))
        }

        fn visit_string<E>(self, v: String) -> Result<Value, E> {
            Ok(Value::String(v))
        }

        fn visit_none<E>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }

        fn visit_unit<E>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            if self.0 <= 1 {
                return Err(de::Error::custom("recursion limit exceeded"));
            }
            let mut vec = Vec::new();
            while let Some(elem) = seq.next_element_seed(DepthValue(self.0 - 1))? {
                vec.push(elem);
            }
            Ok(Value::Array(vec))
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
            if self.0 <= 1 {
                return Err(de::Error::custom("recursion limit exceeded"));
            }
            let mut out = serde_json::Map::new();
            while let Some(k) = map.next_key::<String>()? {
                if k.as_bytes().first() == Some(&b'$') && k.starts_with("$serde_json::private::") {
                    return Err(de::Error::custom("private sentinel"));
                }
                let v = map.next_value_seed(DepthValue(self.0 - 1))?;
                out.insert(k, v);
            }
            Ok(Value::Object(out))
        }
    }

    struct BoundedValue<const LIMIT: usize>(Value);

    impl<'de, const LIMIT: usize> Deserialize<'de> for BoundedValue<LIMIT> {
        fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
            DepthValue(LIMIT).deserialize(de).map(Self)
        }
    }

    #[inline(always)]
    fn skip_ws(s: &str) -> &str {
        if s.as_bytes().first().is_some_and(|&b| b <= b' ') {
            s.trim_start_matches([' ', '\t', '\n', '\r'])
        } else {
            s
        }
    }

    #[inline(always)]
    fn next_or_end(s: &str, close: u8) -> Option<Result<&str, &str>> {
        let s = skip_ws(s);
        s.strip_prefix(',')
            .map(|r| Ok(skip_ws(r)))
            .or_else(|| s.strip_prefix(close as char).map(Err))
    }

    #[inline(always)]
    fn simd_stop16(chunk: &[u8; 16]) -> u16 {
        let mut m = 0u16;
        for (i, &c) in chunk.iter().enumerate() {
            m |= u16::from((c == b'"') | (c == b'\\') | (c < 0x20)) << i;
        }
        m
    }

    #[inline(always)]
    fn read_str_body(rest: &str) -> Option<(&str, &str)> {
        let bytes = rest.as_bytes();
        let mut off = 0usize;
        for chunk in bytes.as_chunks::<16>().0 {
            let m = simd_stop16(chunk);
            if m != 0 {
                let i = m.trailing_zeros() as usize & 15;
                return (chunk[i] == b'"')
                    .then(|| rest.split_at_checked(off + i))
                    .flatten()
                    .and_then(|(v, a)| Some((v, a.strip_prefix('"')?)));
            }
            off += 16;
        }
        for &b in bytes.get(off..)? {
            if b == b'"' {
                let (v, a) = rest.split_at_checked(off)?;
                return Some((v, a.strip_prefix('"')?));
            }
            if b == b'\\' || b < 0x20 {
                return None;
            }
            off += 1;
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn unescape_str(start: &str) -> Option<(String, &str)> {
        fn hex4(b: &[u8]) -> Option<u16> {
            b.iter().try_fold(0u16, |a, &c| {
                Some((a << 4) | u16::try_from(char::from(c).to_digit(16)?).ok()?)
            })
        }
        let body = start.strip_prefix('"')?;
        let bytes = body.as_bytes();
        let (mut out, mut i) = (String::with_capacity(64), 0usize);
        while i < bytes.len() {
            let seg = i;
            for chunk in bytes[i..].as_chunks::<16>().0 {
                let m = simd_stop16(chunk);
                if m != 0 {
                    i += m.trailing_zeros() as usize & 15;
                    break;
                }
                i += 16;
            }
            while i < bytes.len() && bytes[i] >= 0x20 && bytes[i] != b'"' && bytes[i] != b'\\' {
                i += 1;
            }
            out.push_str(body.get(seg..i)?);
            match *bytes.get(i)? {
                b'"' => {
                    trim_spare(&mut out);
                    return Some((out, body.get(i + 1..)?));
                }
                b'\\' => {
                    let (ch, step) = match *bytes.get(i + 1)? {
                        e @ (b'"' | b'\\' | b'/') => (e as char, 2),
                        b'b' => ('\x08', 2),
                        b'f' => ('\x0C', 2),
                        b'n' => ('\n', 2),
                        b'r' => ('\r', 2),
                        b't' => ('\t', 2),
                        b'u' => {
                            let c = hex4(bytes.get(i + 2..i + 6)?)?;
                            if (0xD800..=0xDBFF).contains(&c) {
                                (bytes.get(i + 6..i + 8) == Some(b"\\u")).then_some(())?;
                                let lo = hex4(bytes.get(i + 8..i + 12)?)
                                    .filter(|v| (0xDC00..=0xDFFF).contains(v))?;
                                let cp = 0x1_0000
                                    + (((u32::from(c) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                                (char::from_u32(cp)?, 12)
                            } else {
                                (char::from_u32(u32::from(c))?, 6)
                            }
                        }
                        _ => return None,
                    };
                    out.push(ch);
                    i += step;
                }
                _ => return None,
            }
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn read_key_slow(s: &str) -> Option<(Key<'_>, &str)> {
        let (k, after) = read_str_body(s.strip_prefix('"')?).map_or_else(
            || unescape_str(s).map(|(v, r)| (Cow::Owned(v), r)),
            |(v, r)| Some((Cow::Borrowed(v), r)),
        )?;
        Some((k, skip_ws(skip_ws(after).strip_prefix(':')?)))
    }

    #[cold]
    #[inline(never)]
    fn resume_scalar<T: DeserializeOwned>(start: &str) -> Option<(T, &str)> {
        let (val, offset) = stream_one::<T>(start)?;
        Some((val, start.get(offset..)?))
    }

    #[inline(never)]
    fn resume_value<const LIMIT: usize>(start: &str) -> Option<(Value, &str)> {
        let (BoundedValue(val), offset) = stream_one::<BoundedValue<LIMIT>>(start)?;
        Some((val, start.get(offset..)?))
    }

    #[inline(never)]
    fn read_input_non_string(start: &str) -> Option<(Value, &str)> {
        if let Some(after) = start.strip_prefix('[') {
            let mut s = skip_ws(after);
            if s.as_bytes().first() == Some(&b'"') {
                let mut elems = Vec::new();
                loop {
                    let (val, rest) = match s.strip_prefix('"') {
                        Some(body) => read_str_body(body)
                            .map(|(v, r)| (Value::String(v.to_owned()), r))
                            .or_else(|| unescape_str(s).map(|(v, r)| (Value::String(v), r)))?,
                        None if s.starts_with(']') => return None,
                        None => resume_value::<126>(s)?,
                    };
                    elems.push(val);
                    match next_or_end(rest, b']')? {
                        Ok(next) => s = next,
                        Err(after_arr) => return Some((Value::Array(elems), after_arr)),
                    }
                }
            }
        }
        resume_value::<127>(start)
    }

    pub(crate) trait FastReq: Sized {
        const HAS_ENC: bool;
        fn wire_default() -> Self;
        fn write_hot(&mut self, model: &str, input: &str, enc: Option<&str>);
        fn write_core_str(&mut self, field: u8, s: String);
        fn input_mut(&mut self) -> &mut Value;
        fn read_extra<'a>(&mut self, s: &'a str, k: Key<'_>, seen: u8) -> Option<(&'a str, u8)>;
    }

    #[cold]
    #[inline(never)]
    fn read_common_extra<'a>(
        s: &'a str,
        key: Key<'_>,
        mut seen: u8,
        user: &mut Option<String>,
        rid: &mut Option<String>,
        other: &mut serde_json::Map<String, Value>,
    ) -> Option<(&'a str, u8)> {
        let (bit, slot) = match &*key {
            "user" => (1 << 3, user),
            "rid" => (1 << 4, rid),
            _ => {
                let (v, r) = resume_value::<127>(s)?;
                other.insert(key.into_owned(), v);
                return Some((r, seen));
            }
        };
        mark(&mut seen, bit)?;
        let (v, r) = if let Some(body) = s.strip_prefix('"') {
            match read_str_body(body) {
                Some((raw, rest)) => (Some(raw.to_owned()), rest),
                None => {
                    let (owned, rest) = unescape_str(s)?;
                    (Some(owned), rest)
                }
            }
        } else {
            (None, s.strip_prefix("null")?)
        };
        write_fresh_field(slot, v);
        Some((r, seen))
    }

    impl FastReq for EmbeddingRequest {
        const HAS_ENC: bool = true;
        #[inline(always)]
        fn wire_default() -> Self {
            let other = serde_json::Map::new();
            Self {
                model: String::new(),
                input: Value::Null,
                encoding_format: None,
                user: None,
                dimensions: None,
                rid: None,
                other,
            }
        }
        #[inline(always)]
        fn write_hot(&mut self, model: &str, input: &str, enc: Option<&str>) {
            write_fresh_field(&mut self.model, model.to_owned());
            write_fresh_field(&mut self.input, Value::String(input.to_owned()));
            if let Some(e) = enc {
                write_fresh_field(&mut self.encoding_format, Some(e.to_owned()));
            }
            debug_assert!(input.is_empty() || self.validate().is_ok());
        }
        #[inline(always)]
        fn write_core_str(&mut self, field: u8, s: String) {
            match field {
                K_MODEL => write_fresh_field(&mut self.model, s),
                K_INPUT => write_fresh_field(&mut self.input, Value::String(s)),
                _ => write_fresh_field(&mut self.encoding_format, Some(s)),
            }
        }
        fn input_mut(&mut self) -> &mut Value {
            &mut self.input
        }
        #[cold]
        #[inline(never)]
        fn read_extra<'a>(&mut self, s: &'a str, k: Key<'_>, mut m: u8) -> Option<(&'a str, u8)> {
            if &*k == "dimensions" {
                mark(&mut m, 1 << 5)?;
                let (v, r) = resume_scalar(s)?;
                self.dimensions = v;
                return Some((r, m));
            }
            read_common_extra(s, k, m, &mut self.user, &mut self.rid, &mut self.other)
        }
    }

    impl FastReq for ClassifyRequest {
        const HAS_ENC: bool = false;
        #[inline(always)]
        fn wire_default() -> Self {
            let other = serde_json::Map::new();
            Self {
                model: String::new(),
                input: Value::Null,
                user: None,
                rid: None,
                priority: None,
                other,
            }
        }
        #[inline(always)]
        fn write_hot(&mut self, model: &str, input: &str, _enc: Option<&str>) {
            write_fresh_field(&mut self.model, model.to_owned());
            write_fresh_field(&mut self.input, Value::String(input.to_owned()));
            debug_assert!(input.is_empty() || self.validate().is_ok());
        }
        #[inline(always)]
        fn write_core_str(&mut self, field: u8, s: String) {
            match field {
                K_MODEL => write_fresh_field(&mut self.model, s),
                _ => write_fresh_field(&mut self.input, Value::String(s)),
            }
        }
        fn input_mut(&mut self) -> &mut Value {
            &mut self.input
        }
        #[cold]
        #[inline(never)]
        fn read_extra<'a>(&mut self, s: &'a str, k: Key<'_>, mut m: u8) -> Option<(&'a str, u8)> {
            if &*k == "priority" {
                mark(&mut m, 1 << 5)?;
                let (v, r) = resume_scalar(s)?;
                self.priority = v;
                return Some((r, m));
            }
            read_common_extra(s, k, m, &mut self.user, &mut self.rid, &mut self.other)
        }
    }

    #[inline(always)]
    pub(crate) fn try_deserialize<R: FastReq>(text: &str, req: &mut R) -> Option<()> {
        match text.as_bytes().last() {
            Some(&b'}') => {}
            Some(&b) if b <= b' ' => return try_deserialize_slow(text, req),
            _ => return None,
        }
        if let Some(a) = text.strip_prefix(r#"{"model":""#) {
            if let Some((m, a)) = read_str_body(a) {
                if let Some(b) = a.strip_prefix(r#","input":"#) {
                    if let Some(q) = b.strip_prefix('"') {
                        if let Some((i, a)) = read_str_body(q) {
                            if a == "}" {
                                req.write_hot(m, i, None);
                                return Some(());
                            }
                            if R::HAS_ENC {
                                if let Some(c) = a.strip_prefix(r#","encoding_format":""#) {
                                    if let Some((e, c)) = read_str_body(c) {
                                        if c == "}" {
                                            req.write_hot(m, i, Some(e));
                                            return Some(());
                                        }
                                        if let Some(rest) = c.strip_prefix(',') {
                                            let next = skip_ws(rest);
                                            return try_deserialize_rest(
                                                next,
                                                req,
                                                0b111,
                                                Some(m),
                                                Some(i),
                                                Some(e),
                                            );
                                        }
                                    }
                                }
                            }
                            if let Some(rest) = a.strip_prefix(',') {
                                let (n, m, i) = (skip_ws(rest), Some(m), Some(i));
                                return try_deserialize_rest(n, req, 0b11, m, i, None);
                            }
                        }
                    } else if !b.as_bytes().first().is_some_and(|&c| c <= b' ') {
                        return finish_non_str_input(b, m, req);
                    }
                }
                if let Some(rest) = a.strip_prefix(',') {
                    return try_deserialize_rest(skip_ws(rest), req, 0b01, Some(m), None, None);
                }
            }
        }
        try_deserialize_slow(text, req)
    }

    #[cold]
    #[inline(never)]
    fn finish_non_str_input<R: FastReq>(b: &str, m: &str, req: &mut R) -> Option<()> {
        let (val, rest) = read_input_non_string(b)?;
        write_fresh_field(req.input_mut(), val);
        if R::HAS_ENC {
            if let Some(c) = rest.strip_prefix(r#","encoding_format":""#) {
                if let Some((e, c)) = read_str_body(c) {
                    if c == "}" {
                        req.write_core_str(K_MODEL, m.to_owned());
                        req.write_core_str(K_ENC, e.to_owned());
                        return Some(());
                    }
                    if let Some(next) = c.strip_prefix(',') {
                        let (n, m, e) = (skip_ws(next), Some(m), Some(e));
                        return try_deserialize_rest(n, req, 0b111, m, None, e);
                    }
                }
            }
        }
        match next_or_end(rest, b'}')? {
            Ok(next) => try_deserialize_rest(next, req, 0b11, Some(m), None, None),
            Err(tail) => {
                skip_ws(tail).is_empty().then_some(())?;
                req.write_core_str(K_MODEL, m.to_owned());
                Some(())
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn try_deserialize_slow<R: FastReq>(text: &str, req: &mut R) -> Option<()> {
        if !text
            .trim_end_matches([' ', '\t', '\n', '\r'])
            .ends_with('}')
        {
            return None;
        }
        let s = skip_ws(skip_ws(text).strip_prefix('{')?);
        try_deserialize_rest(s, req, 0, None, None, None)
    }

    #[cold]
    #[inline(never)]
    fn try_deserialize_rest<'a, R: FastReq>(
        mut s: &'a str,
        req: &mut R,
        mut seen: u8,
        mut model_s: Option<&'a str>,
        mut input_s: Option<&'a str>,
        mut enc_s: Option<&'a str>,
    ) -> Option<()> {
        loop {
            let field = if let Some(a) = s.strip_prefix(r#""model":"#) {
                s = skip_ws(a);
                Some(K_MODEL)
            } else if let Some(a) = s.strip_prefix(r#""input":"#) {
                s = skip_ws(a);
                Some(K_INPUT)
            } else if let Some(a) = R::HAS_ENC
                .then(|| s.strip_prefix(r#""encoding_format":"#))
                .flatten()
            {
                s = skip_ws(a);
                Some(K_ENC)
            } else {
                let (k, after) = read_key_slow(s)?;
                s = after;
                match &*k {
                    "model" => Some(K_MODEL),
                    "input" => Some(K_INPUT),
                    "encoding_format" if R::HAS_ENC => Some(K_ENC),
                    _ => {
                        (s, seen) = req.read_extra(s, k, seen)?;
                        None
                    }
                }
            };
            if let Some(field) = field {
                mark(&mut seen, 1 << field)?;
                if let Some(body) = s.strip_prefix('"') {
                    if let Some((val, rest)) = read_str_body(body) {
                        s = rest;
                        match field {
                            K_MODEL => model_s = Some(val),
                            K_INPUT => input_s = Some(val),
                            _ => enc_s = Some(val),
                        }
                    } else {
                        let (owned, rest) = unescape_str(s)?;
                        s = rest;
                        req.write_core_str(field, owned);
                    }
                } else if field == K_INPUT {
                    let (val, rest) = read_input_non_string(s)?;
                    s = rest;
                    write_fresh_field(req.input_mut(), val);
                } else if R::HAS_ENC && field == K_ENC {
                    s = s.strip_prefix("null")?;
                } else {
                    return None;
                }
            }
            match next_or_end(s, b'}')? {
                Ok(next) => s = next,
                Err(tail) => {
                    s = tail;
                    break;
                }
            }
        }
        (skip_ws(s).is_empty() && (seen & 0b11) == 0b11).then_some(())?;
        if let Some(m) = model_s {
            req.write_core_str(K_MODEL, m.to_owned());
        }
        if let Some(i) = input_s {
            req.write_core_str(K_INPUT, i.to_owned());
        }
        if let Some(e) = enc_s.filter(|_| R::HAS_ENC) {
            req.write_core_str(K_ENC, e.to_owned());
        }
        Some(())
    }
}

impl Validate for EmbeddingRequest {
    #[inline]
    fn validate(&self) -> Result<(), validator::ValidationErrors> {
        if matches!(&self.input, Value::String(text) if !text.is_empty())
            && !matches!(self.dimensions, Some(0))
        {
            return Ok(());
        }
        validate_embedding_request_slow(self)
    }
}

#[inline(never)]
fn validate_embedding_request_slow(
    req: &EmbeddingRequest,
) -> Result<(), validator::ValidationErrors> {
    let input_err = validate_embedding_input(&req.input).err();
    let bad_dims = matches!(req.dimensions, Some(0));
    if input_err.is_none() && !bad_dims {
        return Ok(());
    }
    collect_embedding_validation_errors(req, input_err, bad_dims)
}

#[cold]
#[inline(never)]
fn collect_embedding_validation_errors(
    req: &EmbeddingRequest,
    input_err: Option<validator::ValidationError>,
    bad_dims: bool,
) -> Result<(), validator::ValidationErrors> {
    let mut errors = match input_err {
        Some(err) => input_validation_errors(&req.input, err),
        None => validator::ValidationErrors::new(),
    };
    if bad_dims {
        let mut err = validator::ValidationError::new("range");
        err.add_param(Cow::Borrowed("min"), &1u32);
        err.add_param(Cow::Borrowed("value"), &0u32);
        errors.add("dimensions", err);
    }
    Err(errors)
}

impl Normalizable for EmbeddingRequest {}

/// The shapes the public API takes for an `input`, the classify route's whole
/// rule and the base of the embeddings route's: a string, an array of strings,
/// an array of token ids (non-negative integers), or an array of token id
/// arrays. No string and no array is empty; the array's first member sets its
/// kind, and a member of another kind is refused by its index. A batch (an
/// array whose first member is not a token id) holds at most
/// [`MAX_BATCH_PROMPTS`](crate::common::MAX_BATCH_PROMPTS) members; an array
/// of token ids is one prompt, not a batch. The codes are the envelope's
/// existing ones: `empty_array` and `empty_input` for the empty shapes,
/// `array_above_max_length` for a batch past the bound,
/// `integer_below_min_value` for a negative token id, `invalid_type` for
/// every other.
pub(crate) fn validate_input(input: &Value) -> Result<(), validator::ValidationError> {
    validate_input_shapes(input, false)
}

/// The embeddings route's rule: `validate_input`'s four shapes and a fifth the
/// serving engine takes, an array of objects (a structured member each: a text,
/// an image or another medium it embeds), which the gateway forwards without
/// reading a field of them. The first member sets the kind here too: a member
/// after an object that is not one is refused by its index, and an array of
/// objects is a batch under the same bound.
pub(crate) fn validate_embedding_input(input: &Value) -> Result<(), validator::ValidationError> {
    validate_input_shapes(input, true)
}

fn validate_input_shapes(
    input: &Value,
    structured_members: bool,
) -> Result<(), validator::ValidationError> {
    let shapes = if structured_members {
        "a string, an array of strings, an array of token ids, an array of token id arrays or an array of objects"
    } else {
        "a string, an array of strings, an array of token ids or an array of token id arrays"
    };
    let members = match input {
        Value::String(text) if text.is_empty() => {
            return Err(invalid(
                "empty_input",
                "Invalid 'input': empty string. Expected a string with minimum length 1, but got an empty string instead.",
            ));
        }
        Value::String(_) => return Ok(()),
        Value::Array(members) => members,
        _ => {
            return Err(invalid(
                "invalid_type",
                format!("Invalid 'input': expected {shapes}."),
            ));
        }
    };
    let Some(first) = members.first() else {
        return Err(invalid(
            "empty_array",
            "Invalid 'input': empty array. Expected an array with minimum length 1, but got an empty array instead.",
        ));
    };
    if !first.is_number() {
        validate_batch_len("input", members.len())?;
    }
    match first {
        Value::String(_) => {
            for (index, member) in members.iter().enumerate() {
                match member {
                    Value::String(text) if text.is_empty() => {
                        return Err(invalid(
                            "empty_input",
                            format!("Invalid 'input[{index}]': empty string. Expected a string with minimum length 1, but got an empty string instead."),
                        ));
                    }
                    Value::String(_) => {}
                    _ => {
                        return Err(invalid(
                            "invalid_type",
                            format!("Invalid 'input[{index}]': expected a string, as the array's first member is."),
                        ));
                    }
                }
            }
            Ok(())
        }
        Value::Number(_) => {
            if let Some(index) = members.iter().position(|member| member.as_u64().is_none()) {
                if let Some(id) = members[index].as_i64() {
                    return Err(invalid(
                        "integer_below_min_value",
                        format!("Invalid 'input[{index}]': a token id must be non-negative, but got {id} instead."),
                    ));
                }
                let why = if index == 0 {
                    ""
                } else {
                    ", as the array's first member is"
                };
                return Err(invalid(
                    "invalid_type",
                    format!("Invalid 'input[{index}]': expected a token id (a non-negative integer){why}."),
                ));
            }
            Ok(())
        }
        Value::Array(_) => {
            for (index, member) in members.iter().enumerate() {
                let Value::Array(ids) = member else {
                    return Err(invalid(
                        "invalid_type",
                        format!("Invalid 'input[{index}]': expected an array of token ids, as the array's first member is."),
                    ));
                };
                if ids.is_empty() {
                    return Err(invalid(
                        "empty_array",
                        format!("Invalid 'input[{index}]': empty array. Expected an array of token ids with minimum length 1, but got an empty array instead."),
                    ));
                }
                if let Some(position) = ids.iter().position(|id| id.as_u64().is_none()) {
                    if let Some(id) = ids[position].as_i64() {
                        return Err(invalid(
                            "integer_below_min_value",
                            format!("Invalid 'input[{index}][{position}]': a token id must be non-negative, but got {id} instead."),
                        ));
                    }
                    return Err(invalid(
                        "invalid_type",
                        format!("Invalid 'input[{index}][{position}]': expected a token id (a non-negative integer)."),
                    ));
                }
            }
            Ok(())
        }
        Value::Object(_) if structured_members => {
            if let Some(index) = members.iter().position(|member| !member.is_object()) {
                return Err(invalid(
                    "invalid_type",
                    format!("Invalid 'input[{index}]': expected an object, as the array's first member is."),
                ));
            }
            Ok(())
        }
        _ => Err(invalid(
            "invalid_type",
            format!("Invalid 'input[0]': expected {shapes}."),
        )),
    }
}

impl GenerationRequest for EmbeddingRequest {
    fn second_send(&self) -> SecondSend {
        SecondSend::judged(false, &self.other)
    }

    fn rid(&self) -> Option<&str> {
        self.rid.as_deref()
    }

    fn is_stream(&self) -> bool {
        false
    }

    fn get_model(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn extract_text_for_routing(&self) -> String {
        routing_text_of_input(&self.input)
    }
}

/// The vector of one embedding as the answer carries it, in the public API's
/// two encodings: the float array (`encoding_format: "float"`, or none), or
/// the base64 of the vector's little-endian f32 bytes (`"base64"`). Untagged,
/// so an answer reads either: a JSON array is the floats, a string the base64.
#[derive(Debug, Clone, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Embedding {
    Floats(Vec<f32>),
    Base64(String),
}

/// One embedding of the answer, object `embedding`: the vector, in the
/// encoding the request asked for, and the index of the input it embeds.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct EmbeddingObject {
    pub object: String, // "embedding"
    pub embedding: Embedding,
    pub index: u32,
}

/// The answer of the embeddings route, object `list`: one embedding per input,
/// the model and the usage.
#[derive(Debug, Clone, Deserialize, schemars::JsonSchema)]
pub struct EmbeddingResponse {
    pub object: String, // "list"
    pub data: Vec<EmbeddingObject>,
    pub model: String,
    pub usage: UsageInfo,
}

// Distinct `const SLOT` values give each `SerializeStruct::serialize_field` call
// its own single-caller monomorphization, so LLVM inlines the field write;
// keep each slot unique within this module.
#[repr(transparent)]
struct SerSlot<'a, const SLOT: u8, T: ?Sized>(&'a T);

impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for SerSlot<'_, SLOT, T> {
    #[inline(always)]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl Serialize for Embedding {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Floats(floats) => floats.serialize(serializer),
            Self::Base64(encoded) => serializer.serialize_str(encoded),
        }
    }
}

impl Serialize for EmbeddingObject {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            object,
            embedding,
            index,
        } = self;
        let mut state = serializer.serialize_struct("EmbeddingObject", 3)?;
        state.serialize_field("object", &SerSlot::<0, str>(object.as_str()))?;
        state.serialize_field("embedding", &SerSlot::<1, Embedding>(embedding))?;
        state.serialize_field("index", &SerSlot::<2, u32>(index))?;
        state.end()
    }
}

impl Serialize for EmbeddingResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            object,
            data,
            model,
            usage,
        } = self;
        let mut state = serializer.serialize_struct("EmbeddingResponse", 4)?;
        state.serialize_field("object", &SerSlot::<3, str>(object.as_str()))?;
        state.serialize_field("data", &SerSlot::<4, [EmbeddingObject]>(data.as_slice()))?;
        state.serialize_field("model", &SerSlot::<5, str>(model.as_str()))?;
        state.serialize_field("usage", &crate::common::UsageInfoSlot::<11>(usage))?;
        state.end()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::classify::ClassifyRequest;

    fn request(value: Value) -> EmbeddingRequest {
        serde_json::from_value(value).expect("an embeddings request")
    }

    /// A batch holds at most `MAX_BATCH_PROMPTS` members, as strings, as token
    /// id arrays or as objects; one array of token ids is no batch, whatever
    /// its length.
    #[test]
    fn a_batch_of_inputs_is_bounded_in_count() {
        let bound = crate::common::MAX_BATCH_PROMPTS;
        let object = json!({"text": "a"});
        for input in [
            json!(vec!["a"; bound]),
            json!(vec![vec![1]; bound]),
            json!(vec![object.clone(); bound]),
            json!(vec![1; bound + 1]),
        ] {
            assert!(request(json!({"model": "m", "input": input}))
                .validate()
                .is_ok());
        }
        for input in [
            json!(vec!["a"; bound + 1]),
            json!(vec![vec![1]; bound + 1]),
            json!(vec![object; bound + 1]),
        ] {
            let errors = request(json!({"model": "m", "input": input}))
                .validate()
                .expect_err("a batch past the bound must be refused");
            assert_eq!(code_at(&errors, "input"), "array_above_max_length");
            assert!(
                errors.to_string().contains(
                    "Expected an array with maximum length 2048, but got an array with length \
                     2049 instead."
                ),
                "{errors}"
            );
        }
    }

    /// The code of the first violation the rules file under `field`.
    fn code_at(errors: &validator::ValidationErrors, field: &str) -> String {
        let field_errors = errors.field_errors();
        let found = field_errors
            .get(field)
            .unwrap_or_else(|| panic!("a violation under '{field}': {errors:?}"));
        found[0].code.to_string()
    }

    /// The message of the first violation the rules file under `field`.
    fn message_at(errors: &validator::ValidationErrors, field: &str) -> String {
        let field_errors = errors.field_errors();
        let found = field_errors
            .get(field)
            .unwrap_or_else(|| panic!("a violation under '{field}': {errors:?}"));
        found[0].message.as_deref().unwrap_or_default().to_string()
    }

    /// The shapes the public API takes pass, and on this route the serving
    /// engine's array of objects, a batch at the count bound among them, with
    /// a `dimensions` of one and any encoding format: the door reads shapes and
    /// the count of a batch, not the options the serving engine bounds.
    #[test]
    fn the_shapes_the_public_api_takes_pass() {
        let many: Vec<Value> = vec![json!("x"); crate::common::MAX_BATCH_PROMPTS];
        for input in [
            json!("hello"),
            json!(["a", "b"]),
            json!([1, 2, 3]),
            json!([[1, 2], [3]]),
            // the serving engine's structured members, a fifth shape on this route
            json!([{"text": "a"}, {"image": "https://example.com/a.jpg"}]),
            Value::Array(many),
        ] {
            let within = request(json!({"model": "m", "input": input}));
            assert!(within.validate().is_ok(), "{}", within.input);
        }
        for options in [
            json!({"dimensions": 1, "encoding_format": "float"}),
            json!({"encoding_format": "base64"}),
            json!({"encoding_format": "hex"}),
        ] {
            let mut body = json!({"model": "m", "input": "hello"});
            body.as_object_mut()
                .expect("an object")
                .extend(options.as_object().expect("an object").clone());
            assert!(request(body.clone()).validate().is_ok(), "{body}");
        }
    }

    /// An answer's vector is the float array or the base64 string, bare in
    /// the JSON as the public API has it, and either reads back.
    #[test]
    fn an_embedding_is_the_float_array_or_the_base64_string() {
        let floats = Embedding::Floats(vec![0.5, 0.25]);
        let base64 = Embedding::Base64("AAAAPwAAgD4=".to_string());
        assert_eq!(serde_json::to_value(&floats).unwrap(), json!([0.5, 0.25]));
        assert_eq!(
            serde_json::to_value(&base64).unwrap(),
            json!("AAAAPwAAgD4=")
        );
        for value in [floats, base64] {
            let text = serde_json::to_string(&value).unwrap();
            assert_eq!(serde_json::from_str::<Embedding>(&text).unwrap(), value);
        }
    }

    /// Every shape the public API refuses is refused under `input` with the
    /// envelope's existing code for it.
    #[test]
    fn the_shapes_the_public_api_refuses_are_refused_under_input() {
        for (input, code) in [
            (json!([]), "empty_array"),
            (json!(""), "empty_input"),
            (json!(["a", ""]), "empty_input"),
            (json!({"text": "x"}), "invalid_type"),
            (json!(null), "invalid_type"),
            (json!(42), "invalid_type"),
            (json!(true), "invalid_type"),
            (json!(["a", 1, null]), "invalid_type"),
            (json!([1, "a"]), "invalid_type"),
            (json!([1, -2]), "integer_below_min_value"),
            (json!([-1]), "integer_below_min_value"),
            (json!([1.5]), "invalid_type"),
            (json!([[1, 2], "a"]), "invalid_type"),
            (json!([[1, 2], [3, -4]]), "integer_below_min_value"),
            (json!([[1, 2], []]), "empty_array"),
            (json!([[1, 2.5]]), "invalid_type"),
            (json!([null]), "invalid_type"),
            (json!([{"text": "a"}, "b"]), "invalid_type"),
            (json!([{"text": "a"}, null]), "invalid_type"),
        ] {
            let refused = request(json!({"model": "m", "input": input}));
            let errors = refused
                .validate()
                .expect_err("a shape the public API refuses is refused");
            assert_eq!(code_at(&errors, "input"), code, "{}", refused.input);
        }
    }

    /// The message names the member at fault by its index; at index 0 it
    /// does not point at "the array's first member", which is that member.
    /// A negative id is an integer below the field's minimum, not a wrong
    /// type: it gets the code and sentence the generate route gives one.
    #[test]
    fn a_bad_token_id_is_named_by_its_index() {
        let first = request(json!({"model": "m", "input": [1.5, 2]}));
        let errors = first
            .validate()
            .expect_err("a fractional token id is refused");
        assert_eq!(
            message_at(&errors, "input"),
            "Invalid 'input[0]': expected a token id (a non-negative integer)."
        );

        let negative = request(json!({"model": "m", "input": [-1, 2]}));
        let errors = negative
            .validate()
            .expect_err("a negative token id is refused");
        assert_eq!(
            message_at(&errors, "input"),
            "Invalid 'input[0]': a token id must be non-negative, but got -1 instead."
        );

        let nested = request(json!({"model": "m", "input": [[1, 2], [3, -4]]}));
        let errors = nested
            .validate()
            .expect_err("a negative token id in a nested array is refused");
        assert_eq!(
            message_at(&errors, "input"),
            "Invalid 'input[1][1]': a token id must be non-negative, but got -4 instead."
        );

        let later = request(json!({"model": "m", "input": [1, 2.5]}));
        let errors = later
            .validate()
            .expect_err("a fractional token id is refused");
        assert_eq!(
            message_at(&errors, "input"),
            "Invalid 'input[1]': expected a token id (a non-negative integer), as the array's first member is."
        );

        let mixed = request(json!({"model": "m", "input": [{"text": "a"}, "b"]}));
        let errors = mixed
            .validate()
            .expect_err("a member after an object that is not one is refused");
        assert_eq!(
            message_at(&errors, "input"),
            "Invalid 'input[1]': expected an object, as the array's first member is."
        );
    }

    /// `dimensions` under one is refused under its own field.
    #[test]
    fn dimensions_is_at_least_one() {
        let zero = request(json!({"model": "m", "input": "hello", "dimensions": 0}));
        let errors = zero.validate().expect_err("dimensions 0 is refused");
        assert_eq!(code_at(&errors, "dimensions"), "range");
    }

    /// The classify route runs the base `input` rule, without the object kind:
    /// its shapes and the count bound of a batch.
    #[test]
    fn the_classify_request_runs_the_base_input_rule() {
        let bound = crate::common::MAX_BATCH_PROMPTS;
        let classify = |input: Value| -> ClassifyRequest {
            serde_json::from_value(json!({"model": "m", "input": input}))
                .expect("a classify request")
        };
        for served in [
            json!("hello"),
            json!(["a", "b"]),
            json!([1, 2, 3]),
            json!(vec!["a"; bound]),
            json!(vec![vec![1]; bound]),
            json!(vec![1; bound + 1]),
        ] {
            assert!(classify(served.clone()).validate().is_ok(), "{served}");
        }
        for (input, code) in [
            (json!([]), "empty_array"),
            (json!(""), "empty_input"),
            (json!({"a": 1}), "invalid_type"),
            (json!([{"text": "a"}]), "invalid_type"),
            (json!(["a", 1]), "invalid_type"),
            (json!(vec!["a"; bound + 1]), "array_above_max_length"),
            (json!(vec![vec![1]; bound + 1]), "array_above_max_length"),
        ] {
            let errors = classify(input.clone())
                .validate()
                .expect_err("an input the public API refuses is refused");
            assert_eq!(code_at(&errors, "input"), code, "{input}");
        }
    }

    #[cfg(feature = "axum")]
    #[tokio::test]
    async fn fast_json_extractor_matches_stock_across_simd_boundaries_limits_and_errors() {
        use axum::{
            body::{to_bytes, Body, Bytes},
            extract::FromRequest,
            http::{header::CONTENT_TYPE, Request},
        };

        use crate::validated::{RejectionCode, ValidatedJson};

        async fn extract_with_ct<T>(
            ct: &'static str,
            raw: &[u8],
        ) -> Result<T, (axum::http::StatusCode, Option<RejectionCode>, Bytes)>
        where
            T: de::DeserializeOwned + Validate + Normalizable + Send + 'static,
        {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, ct)
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .expect("request builds");
            match ValidatedJson::<T>::from_request(req, &()).await {
                Ok(ValidatedJson(v)) => Ok(v),
                Err(resp) => {
                    let status = resp.status();
                    let code = resp.extensions().get::<RejectionCode>().cloned();
                    let body = to_bytes(resp.into_body(), usize::MAX)
                        .await
                        .expect("error body bytes");
                    Err((status, code, body))
                }
            }
        }

        async fn assert_stock_parity<T>(raw: &[u8])
        where
            T: de::DeserializeOwned + Serialize + Validate + Normalizable + Send + 'static,
        {
            let fast = extract_with_ct::<T>("application/json", raw).await;
            let stock = extract_with_ct::<T>("application/vnd.api+json", raw).await;
            match (fast, stock) {
                (Ok(a), Ok(b)) => assert_eq!(
                    serde_json::to_value(&a).expect("serialize fast"),
                    serde_json::to_value(&b).expect("serialize stock"),
                    "accepted mismatch for {:?}",
                    String::from_utf8_lossy(raw)
                ),
                (Err(a), Err(b)) => assert_eq!(
                    a,
                    b,
                    "refusal mismatch for {:?}",
                    String::from_utf8_lossy(raw)
                ),
                (f, s) => panic!(
                    "outcome mismatch (fast={} vs stock={}) for {:?}",
                    f.is_ok(),
                    s.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }

        let depth = |d: usize| -> String {
            let (o, c) = ("[".repeat(d - 1), "]".repeat(d - 1));
            format!(r#"{{"model":"m","input":"hi","ext":{o}{c}}}"#)
        };
        let depth_127 = depth(127);
        let depth_128 = depth(128);
        let over_batch = format!(
            r#"{{"model":"m","input":[{}]}}"#,
            vec![r#""a""#; crate::common::MAX_BATCH_PROMPTS + 1].join(",")
        );
        let cases: &[&[u8]] = &[
            br#"{"model":"m","input":"The food was delicious and the waiter was friendly.","encoding_format":"float"}"#,
            br#"{"model":"m","input":"I loved this film."}"#,
            br#"{"model":"m","input":"hi","encoding_format":"base64","dimensions":1,"user":"u1","rid":"r1","ext":{"k":[1,2]}}"#,
            br#"{"model":"m","input":"hi","encoding_format":"float","dimensions":0}"#,
            br#"{"model":"m","input":"hi","encoding_format":null,"user":null,"rid":null}"#,
            br#"{"model":"m","input":"hi","encoding_format":"a\nb\"c\\d\u0041\ud83d\ude80","user":"u\n1","rid":"r\t1"}"#,
            br#"{"model":"m","input":"hi","encoding_format":"float","encoding_format":"base64"}"#,
            br#"{"model":"m","input":"hi","model":"dup"}"#,
            br#"{"model":"m","input":"hi","input":"dup"}"#,
            br#"{"model":"m","input":"hi","encoding_format":"float","model":"dup"}"#,
            br#"{"model":"m","input":""}"#,
            br#"{"model":"m","input":[]}"#,
            br#"{"model":"m","input":["a\nb","plain","c\u0041\ud83d\ude80"]}"#,
            br#"{"model":"m","input":[1,2,3]}"#,
            br#"{"model":"m","input":[100,101,102],"encoding_format":"float"}"#,
            br#"{"model":"m","input":[100,101,102],"encoding_format":"float","dimensions":256}"#,
            br#"{"model":"m","input":[[1,2],[3,4]]}"#,
            br#"{"model":"m","input":[{"text":"structured"}]}"#,
            br#"{"model":"m","input":"hi","priority":2147483647}"#,
            br#"{"model":"m","input":"hi","priority":-2147483648}"#,
            br#"{"input":"reversed","model":"m"}"#,
            br#"{"\u006dodel":"m\n1","input":"hi"}"#,
            br#"{"model":"m","input":"hi"} "#,
            br#"{"model":"m","input":"hi"} trailing"#,
            br#"{"model":"m","input":"hi",}"#,
            br#"{"model":"m","input":"\udc00"}"#,
            br#"{"model":"m","input":"\ud800"}"#,
            br#"{"model":"m","input":"\u+0041"}"#,
            "{\"model\":\"m\",\"input\":\"\\é\"}".as_bytes(),
            "{\"model\":\"m\",\"input\":\"\\🚀\"}".as_bytes(),
            br#"{"model":"m","input":"hi","ext":{"$serde_json::private::RawValue":"1"}}"#,
            depth_127.as_bytes(),
            depth_128.as_bytes(),
            over_batch.as_bytes(),
        ];
        for &raw in cases {
            assert_stock_parity::<EmbeddingRequest>(raw).await;
            assert_stock_parity::<ClassifyRequest>(raw).await;
        }
        // Sweep 16-byte SIMD chunk boundaries (0..=36) for quotes, escapes, control bytes, and UTF-8.
        for n in 0..=36 {
            let pad = "a".repeat(n);
            for suffix in ["", r"\n", r#"\""#, r"\\", "\x01", "\x1f", "é", "🚀"] {
                let body = format!(r#"{{"model":"m","input":"{pad}{suffix}"}}"#);
                assert_stock_parity::<EmbeddingRequest>(body.as_bytes()).await;
                assert_stock_parity::<ClassifyRequest>(body.as_bytes()).await;
            }
        }
    }
}
