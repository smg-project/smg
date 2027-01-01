// Gemini Interactions API types
// https://ai.google.dev/gemini-api/docs/interactions

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::{self, Write as _},
};

use serde::{de, Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use serde_with::skip_serializing_none;
use validator::{Validate, ValidateArgs, ValidationError, ValidationErrors};

use super::{
    common::{
        deserialize_null_as_false, empty_tool_name, invalid, validate_stop_sequence_len, Function,
        GenerationRequest,
    },
    routing_marker::{
        fnv1a, fold_capped, fold_sampled, fold_value, FNV_OFFSET, PART_DIGEST_BYTES,
        PART_MARKERS_A_REQUEST, PART_MARKER_WIDTH,
    },
    sampling_params::validate_top_p_value,
    validated::Normalizable,
};

#[skip_serializing_none]
#[derive(Debug, Clone, Serialize)]
// Wire aliases and defaults live in InteractionsField::from_str, Default, and visit_map.
pub struct InteractionsRequest {
    pub model: Option<String>,

    pub agent: Option<String>,

    pub input: InteractionsInput,

    #[serde(alias = "systemInstruction")]
    pub system_instruction: Option<String>,

    pub tools: Option<Vec<InteractionsTool>>,

    #[serde(alias = "responseFormat")]
    pub response_format: Option<Value>,

    #[serde(alias = "responseMimeType")]
    pub response_mime_type: Option<String>,

    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub stream: bool,

    #[serde(default = "default_true")]
    pub store: bool,

    #[serde(default)]
    pub background: bool,

    #[serde(alias = "generationConfig")]
    pub generation_config: Option<GenerationConfig>,

    #[serde(alias = "agentConfig")]
    pub agent_config: Option<AgentConfig>,

    #[serde(alias = "responseModalities")]
    pub response_modalities: Option<Vec<ResponseModality>>,

    #[serde(alias = "previousInteractionId")]
    pub previous_interaction_id: Option<String>,

    /// Other request fields, forwarded upstream as written. A modeled field takes its camelCase
    /// spelling as an alias, so that spelling fills the typed field, where the gateway's checks
    /// read it.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

struct NullAsFalseSeed;

impl<'de> de::DeserializeSeed<'de> for NullAsFalseSeed {
    type Value = bool;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserialize_null_as_false(deserializer)
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum InteractionsField {
    Model,
    Input,
    Agent,
    SystemInstruction,
    Tools,
    ResponseFormat,
    ResponseMimeType,
    Stream,
    Store,
    Background,
    GenerationConfig,
    AgentConfig,
    ResponseModalities,
    PreviousInteractionId,
}

impl InteractionsField {
    const NAMES: [&'static str; 14] = [
        "model",
        "input",
        "agent",
        "system_instruction",
        "tools",
        "response_format",
        "response_mime_type",
        "stream",
        "store",
        "background",
        "generation_config",
        "agent_config",
        "response_modalities",
        "previous_interaction_id",
    ];

    #[inline]
    fn from_str(key: &str) -> Option<Self> {
        match key {
            "model" => Some(Self::Model),
            "input" => Some(Self::Input),
            "agent" => Some(Self::Agent),
            "system_instruction" | "systemInstruction" => Some(Self::SystemInstruction),
            "tools" => Some(Self::Tools),
            "response_format" | "responseFormat" => Some(Self::ResponseFormat),
            "response_mime_type" | "responseMimeType" => Some(Self::ResponseMimeType),
            "stream" => Some(Self::Stream),
            "store" => Some(Self::Store),
            "background" => Some(Self::Background),
            "generation_config" | "generationConfig" => Some(Self::GenerationConfig),
            "agent_config" | "agentConfig" => Some(Self::AgentConfig),
            "response_modalities" | "responseModalities" => Some(Self::ResponseModalities),
            "previous_interaction_id" | "previousInteractionId" => {
                Some(Self::PreviousInteractionId)
            }
            _ => None,
        }
    }
}

// Exhaustiveness guard: adding or renaming a field fails to compile here.
const _: fn(&InteractionsRequest) = |req| {
    let InteractionsRequest {
        model: _,
        agent: _,
        input: _,
        system_instruction: _,
        tools: _,
        response_format: _,
        response_mime_type: _,
        stream: _,
        store: _,
        background: _,
        generation_config: _,
        agent_config: _,
        response_modalities: _,
        previous_interaction_id: _,
        other: _,
    } = req;
};

#[inline(never)]
fn read_optional_interactions_field<'de, A: de::MapAccess<'de>>(
    field: InteractionsField,
    map: &mut A,
    req: &mut InteractionsRequest,
) -> Result<(), A::Error> {
    match field {
        InteractionsField::Model | InteractionsField::Input => {}
        InteractionsField::Agent => req.agent = map.next_value()?,
        InteractionsField::SystemInstruction => req.system_instruction = map.next_value()?,
        InteractionsField::Tools => req.tools = map.next_value()?,
        InteractionsField::ResponseFormat => req.response_format = map.next_value()?,
        InteractionsField::ResponseMimeType => req.response_mime_type = map.next_value()?,
        InteractionsField::Stream => req.stream = map.next_value_seed(NullAsFalseSeed)?,
        InteractionsField::Store => req.store = map.next_value()?,
        InteractionsField::Background => req.background = map.next_value()?,
        InteractionsField::GenerationConfig => req.generation_config = map.next_value()?,
        InteractionsField::AgentConfig => req.agent_config = map.next_value()?,
        InteractionsField::ResponseModalities => req.response_modalities = map.next_value()?,
        InteractionsField::PreviousInteractionId => {
            req.previous_interaction_id = map.next_value()?;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn store_unknown_interactions_key(slot: &mut Option<String>, key: &str) {
    *slot = Some(key.to_owned());
}

struct InteractionsKeySeed<'a>(&'a mut Option<String>);

impl<'de> de::DeserializeSeed<'de> for InteractionsKeySeed<'_> {
    type Value = Option<InteractionsField>;

    #[inline]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> de::Visitor<'de> for InteractionsKeySeed<'_> {
    type Value = Option<InteractionsField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if let Some(field) = InteractionsField::from_str(value) {
            return Ok(Some(field));
        }
        store_unknown_interactions_key(self.0, value);
        Ok(None)
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if let Some(field) = InteractionsField::from_str(&value) {
            return Ok(Some(field));
        }
        *self.0 = Some(value);
        Ok(None)
    }

    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        let text = std::str::from_utf8(value)
            .map_err(|_| de::Error::invalid_value(de::Unexpected::Bytes(value), &self))?;
        self.visit_str(text)
    }
}

#[cold]
#[inline(never)]
fn insert_unknown_interactions_field<'de, A: de::MapAccess<'de>>(
    other: &mut Map<String, Value>,
    unknown_key: &mut Option<String>,
    map: &mut A,
) -> Result<(), A::Error> {
    let key = unknown_key.take().unwrap_or_default();
    let value = map.next_value()?;
    other.insert(key, value);
    Ok(())
}

impl InteractionsRequest {
    fn fill<'de, D: Deserializer<'de>>(&mut self, seen: u16, de: D) -> Result<(), D::Error> {
        struct InteractionsRequestVisitor<'a>(&'a mut InteractionsRequest, u16);

        impl<'de> de::Visitor<'de> for InteractionsRequestVisitor<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("struct InteractionsRequest")
            }

            #[inline(never)]
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                let (req, mut seen) = (self.0, self.1);
                let mut unknown_key: Option<String> = None;
                while let Some(field) = map.next_key_seed(InteractionsKeySeed(&mut unknown_key))? {
                    match field {
                        Some(known) => {
                            let bit = 1u16 << (known as u8);
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(
                                    InteractionsField::NAMES[known as usize],
                                ));
                            }
                            seen |= bit;
                            match known {
                                InteractionsField::Model => req.model = map.next_value()?,
                                InteractionsField::Input => req.input = map.next_value()?,
                                optional => {
                                    read_optional_interactions_field(optional, &mut map, req)?;
                                }
                            }
                        }
                        None => insert_unknown_interactions_field(
                            &mut req.other,
                            &mut unknown_key,
                            &mut map,
                        )?,
                    }
                }
                if seen & (1u16 << (InteractionsField::Input as u8)) == 0 {
                    return Err(de::Error::missing_field("input"));
                }
                Ok(())
            }
        }

        de.deserialize_map(InteractionsRequestVisitor(self, seen))
    }
}

impl<'de> Deserialize<'de> for InteractionsRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut req = Self::default();
        req.fill(0, deserializer).map(|()| req)
    }
}

impl Default for InteractionsRequest {
    #[inline]
    fn default() -> Self {
        Self {
            model: None,
            agent: None,
            agent_config: None,
            input: InteractionsInput::Text(String::new()),
            system_instruction: None,
            previous_interaction_id: None,
            tools: None,
            generation_config: None,
            response_format: None,
            response_mime_type: None,
            response_modalities: None,
            stream: false,
            background: false,
            store: true,
            other: Map::new(),
        }
    }
}

impl Normalizable for InteractionsRequest {
    // Use default no-op implementation
}

#[cfg(feature = "axum")]
pub(crate) mod direct_json {
    use std::{borrow::Cow, task::Poll};

    use serde::de::DeserializeOwned as De;

    pub(crate) use crate::rerank::fast_json as fj;
    use crate::validated::{check, poll_stock_ready, Normalizable, ValidatedJson};

    pub(crate) type DirectPoll<T> = Poll<Result<ValidatedJson<T>, axum::response::Response>>;
    pub(crate) type StrDe<'a> = serde_json::Deserializer<serde_json::de::StrRead<'a>>;
    pub(crate) type Step<'a> = Result<&'a str, bool>;
    pub(crate) type Pair<'a> = (Option<&'a str>, Option<&'a str>);
    pub(crate) type ColdIn<'a> = (usize, Option<usize>, &'a str, Pair<'a>);
    pub(crate) type ColdOut = Result<(), Option<(u16, usize)>>;

    #[inline(always)]
    fn str_body_off(s: &str) -> Result<(&str, &str), Option<usize>> {
        if s.len() < 128 {
            return fj::read_str_body(s).ok_or(None);
        }
        let i = fj::scan_plain_long(s.as_bytes());
        match s.as_bytes().get(i) {
            Some(&b'"') => Ok((&s[..i], &s[i + 1..])),
            Some(&b'\\') => Err(Some(i)),
            _ => Err(None),
        }
    }

    pub(crate) fn read_str_val<'a>(s: &'a str, o: &mut String, esc: Option<usize>) -> Step<'a> {
        let b = s.strip_prefix('"').ok_or(false)?;
        let i = match esc.map_or_else(|| str_body_off(b), |i| Err(Some(i))) {
            Ok((v, r)) => {
                v.clone_into(o);
                return Ok(r);
            }
            Err(Some(i)) => i,
            Err(None) if b.len() < 128 => 0,
            Err(None) => return Err(false),
        };
        let (v, r) = fj::unescape_str_from(b, i).ok_or(false)?;
        *o = v;
        Ok(r)
    }

    pub(crate) fn opt_str<'a>(s: &'a str, o: &mut Option<String>) -> Step<'a> {
        if let Some(n) = s.strip_prefix("null") {
            *o = None;
            return Ok(n);
        }
        read_str_val(s, o.insert(String::new()), None)
    }

    pub(crate) fn bool_val<'a>(s: &'a str, slot: &mut bool, null: bool) -> Step<'a> {
        *slot = s.starts_with("true");
        s.strip_prefix("true")
            .or_else(|| s.strip_prefix("false"))
            .or_else(|| null.then(|| s.strip_prefix("null")).flatten())
            .ok_or(false)
    }

    #[inline(never)]
    fn has_127_opens(b: &[u8]) -> bool {
        let c = |s: &[u8]| usize::from(s.iter().fold(0, |a, &x| a + u8::from((x | 0x20) == b'{')));
        let (ch, rem) = b.as_chunks::<224>();
        ch.iter()
            .try_fold(0, |n, k| Some(n + c(k)).filter(|&x| x < 127))
            .is_none_or(|n| n + c(rem) > 126)
    }

    #[inline(always)]
    pub(crate) fn serde_val<'a, T: De>(s: &'a str, ok: &mut bool) -> Result<(T, &'a str), bool> {
        if !*ok && s.len() >= 254 && matches!(s.as_bytes()[0], b'{' | b'[') {
            let safe = !has_127_opens(s.as_bytes());
            safe.then(|| *ok = true).ok_or(true)?;
        }
        let mut st = serde_json::Deserializer::from_str(s).into_iter();
        let v = st.next().and_then(Result::ok).ok_or(false)?;
        Ok((v, &s[st.byte_offset()..]))
    }

    pub(crate) fn opt<'a, T: De>(s: &'a str, o: &mut Option<T>, ok: &mut bool) -> Step<'a> {
        if let Some(n) = s.strip_prefix("null") {
            *o = None;
            return Ok(n);
        }
        let (v, n) = serde_val(s, ok)?;
        *o = Some(v);
        Ok(n)
    }

    #[inline(always)]
    fn after_key<'a>(s: &'a str, k: &str) -> Option<&'a str> {
        let r = fj::skip_ws(s.strip_prefix(k)?).strip_prefix(':')?;
        Some(fj::skip_ws(r))
    }

    #[cfg(test)]
    thread_local! {
        pub(crate) static REPARSE_CALLS: std::cell::Cell<(usize, usize)> =
            const { std::cell::Cell::new((0, 0)) };
    }

    pub(crate) fn cold_obj<T>(
        (n, mut s, mut seen, req_bit, suffix): (usize, &str, u16, u16, bool),
        req: &mut T,
        seed: impl FnOnce(&mut T, u16),
        mut f: impl for<'a> FnMut(&mut T, &mut u16, Cow<'a, str>, &'a str, &mut bool) -> Step<'a>,
    ) -> ColdOut {
        let mut ok = false;
        loop {
            let (entry, prev, off) = (s, seen, n - s.len());
            let (key, vp) = match s.strip_prefix('"').and_then(fj::read_str_body) {
                Some((k, a)) => (Cow::Borrowed(k), after_key(a, "").ok_or(None)?),
                None => fj::read_key_slow(s).ok_or(None)?,
            };
            let rest = match f(req, &mut seen, key, vp, &mut ok) {
                Ok(r) => r,
                Err(true) if suffix && off >= 256 && entry.len() <= off * 4 => {
                    seed(req, prev);
                    return Err(Some((prev, off)));
                }
                Err(d) => return Err(d.then_some((0, 0))),
            };
            let Some(r) = fj::obj_next(rest).ok_or(None)? else {
                return (seen & req_bit != 0).then(|| seed(req, seen)).ok_or(None);
            };
            s = r;
        }
    }

    #[inline(never)]
    fn fill_in_place<T>(
        text: &str,
        (seen, off): (u16, usize),
        req: &mut T,
        fill: impl FnOnce(&mut T, u16, &mut StrDe<'_>) -> serde_json::Result<()>,
    ) -> bool {
        #[cfg(test)]
        REPARSE_CALLS.with(|c| c.set((c.get().0 + 1, off)));
        let buf = (off != 0).then(|| ["{", &text[off..]].concat());
        let mut de = serde_json::Deserializer::from_str(buf.as_deref().unwrap_or(text));
        fill(req, seen, &mut de).is_ok() && de.end().is_ok()
    }

    #[inline(always)]
    pub(crate) fn poll_pair<T: De + validator::Validate + Normalizable + 'static>(
        bytes: bytes::Bytes,
        keys: (&str, &str, Option<&'static str>),
        make: impl Copy + FnOnce() -> T,
        fill: impl FnOnce(&mut T, u16, &mut StrDe<'_>) -> serde_json::Result<()>,
        cold: impl FnOnce(&mut T, ColdIn<'_>) -> ColdOut,
        fast: (fn(&str, &str) -> bool, impl FnOnce(&mut T, String, String)),
    ) -> DirectPoll<T> {
        let Some((text, s0)) = std::str::from_utf8(&bytes)
            .ok()
            .and_then(|t| Some((t, fj::skip_ws(t).strip_prefix('{').map(fj::skip_ws)?)))
        else {
            return poll_stock_ready(bytes);
        };
        let n = text.len();
        let res = match after_key(s0, keys.0).and_then(|v| match keys.2 {
            Some(l) => Some(("", v.strip_prefix(l)?)),
            None => str_body_off(v.strip_prefix('"')?).ok(),
        }) {
            None => Err((n, None, s0, (None, None))),
            Some((v0, r0)) => {
                let Some(s1) = fj::skip_ws(r0).strip_prefix(',').map(fj::skip_ws) else {
                    return poll_stock_ready(bytes);
                };
                let v1 = after_key(s1, keys.1).and_then(|v| v.strip_prefix('"'));
                match v1.map_or(Err(None), str_body_off) {
                    Err(esc) => Err((n, esc, s1, (Some(v0), None))),
                    Ok((v1, r1)) => match fj::obj_next(r1) {
                        Some(Some(r)) => Err((n, None, r, (Some(v0), Some(v1)))),
                        Some(None) => Ok((v0, v1)),
                        None => return poll_stock_ready(bytes),
                    },
                }
            }
        };
        let (a, b) = match res {
            Ok((a, b)) if fast.0(a, b) => (a.to_owned(), b.to_owned()),
            res => {
                let mut out = Poll::Ready(Ok(ValidatedJson(make())));
                if let Poll::Ready(Ok(ValidatedJson(req))) = &mut out {
                    if match res.map_or_else(|ci| cold(req, ci), |_| Err(Some((0, 0)))) {
                        Ok(()) => true,
                        Err(Some(p)) => {
                            (p.1 == 0).then(|| *req = make());
                            fill_in_place(text, p, req, fill)
                        }
                        Err(None) => false,
                    } {
                        drop(bytes);
                        return check(req).map_or_else(|e| Poll::Ready(Err(e)), |()| out);
                    }
                }
                drop(out);
                return poll_stock_ready(bytes);
            }
        };
        drop(bytes);
        let mut out = Poll::Ready(Ok(ValidatedJson(make())));
        if let Poll::Ready(Ok(ValidatedJson(req))) = &mut out {
            fast.1(req, a, b);
            debug_assert!(req.validate().is_ok());
        }
        out
    }
}

#[cfg(feature = "axum")]
#[inline(always)]
pub(crate) fn typed_poll_interactions(
    bytes: bytes::Bytes,
) -> direct_json::DirectPoll<InteractionsRequest> {
    use direct_json as dj;
    use InteractionsField as F;
    #[inline(never)]
    fn cold(r: &mut InteractionsRequest, (n, mut esc, s, (m, i)): dj::ColdIn<'_>) -> dj::ColdOut {
        let (mb, ib) = (1u16 << (F::Model as u8), 1u16 << (F::Input as u8));
        let seen = (u16::from(m.is_some()) * mb) | (u16::from(i.is_some()) * ib);
        dj::cold_obj(
            (n, s, seen, ib, true),
            r,
            |req, _| {
                req.model = m.map(str::to_owned).or_else(|| req.model.take());
                if let Some(t) = i {
                    req.input = InteractionsInput::Text(t.to_owned());
                }
            },
            |req, seen, key, v, ok| {
                let Some(field) = F::from_str(&key) else {
                    let (val, r) = dj::serde_val(v, ok)?;
                    req.other.insert(key.into_owned(), val);
                    return Ok(r);
                };
                let bit = 1u16 << (field as u8);
                (*seen & bit == 0).then(|| *seen |= bit).ok_or(false)?;
                match field {
                    F::Model => dj::opt_str(v, &mut req.model),
                    F::Agent => dj::opt_str(v, &mut req.agent),
                    F::SystemInstruction => dj::opt_str(v, &mut req.system_instruction),
                    F::ResponseMimeType => dj::opt_str(v, &mut req.response_mime_type),
                    F::PreviousInteractionId => dj::opt_str(v, &mut req.previous_interaction_id),
                    F::Input if v.starts_with('"') => match &mut req.input {
                        InteractionsInput::Text(s) => dj::read_str_val(v, s, esc.take()),
                        _ => Err(false),
                    },
                    F::Input => dj::serde_val(v, ok).map(|(x, r)| {
                        req.input = x;
                        r
                    }),
                    F::Stream => dj::bool_val(v, &mut req.stream, true),
                    F::Store => dj::bool_val(v, &mut req.store, false),
                    F::Background => dj::bool_val(v, &mut req.background, false),
                    F::Tools => dj::opt(v, &mut req.tools, ok),
                    F::ResponseFormat => dj::opt(v, &mut req.response_format, ok),
                    F::GenerationConfig => dj::opt(v, &mut req.generation_config, ok),
                    F::AgentConfig => dj::opt(v, &mut req.agent_config, ok),
                    F::ResponseModalities => dj::opt(v, &mut req.response_modalities, ok),
                }
            },
        )
    }
    dj::poll_pair(
        bytes,
        ("\"model\"", "\"input\"", None),
        InteractionsRequest::default,
        |r, seen, d| r.fill(seen, d),
        cold,
        (
            |m, x| !is_blank(m) && !is_blank(x),
            |req, m, x| (req.model, req.input) = (Some(m), InteractionsInput::Text(x)),
        ),
    )
}

impl GenerationRequest for InteractionsRequest {
    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        joined_text::<false>(&self.input)
    }

    fn routing_text(&self) -> String {
        joined_text::<true>(&self.input)
    }
}

/// Non-text media or file content in an Interactions request that receives a
/// marker in [`GenerationRequest::routing_text`].
enum MarkedContent<'a> {
    Image {
        tag: &'static [u8],
        data: Option<&'a str>,
        uri: Option<&'a str>,
        mime_type: Option<&'a ImageMimeType>,
        resolution: Option<&'a MediaResolution>,
    },
    Audio {
        data: Option<&'a str>,
        uri: Option<&'a str>,
        mime_type: Option<&'a AudioMimeType>,
        channels: Option<u32>,
        sample_rate: Option<u32>,
    },
    Document {
        data: Option<&'a str>,
        uri: Option<&'a str>,
        mime_type: Option<&'a DocumentMimeType>,
    },
    Video {
        data: Option<&'a str>,
        uri: Option<&'a str>,
        mime_type: Option<&'a VideoMimeType>,
        resolution: Option<&'a MediaResolution>,
        processing: Option<&'a Value>,
        name: Option<&'a str>,
    },
    ResultMedia {
        tag: &'static [u8],
        fields: &'a Map<String, Value>,
    },
}

/// Walks the input in order, preserving the `join(" ")` spacing of
/// [`InteractionsRequest::extract_text_for_routing`] (empty text pieces and
/// turn separators included). When `INCLUDE_NON_TEXT` is set, emits up to
/// [`PART_MARKERS_A_REQUEST`] media markers at their positions using the same
/// `emitted` separator state as text pieces.
fn joined_text<const INCLUDE_NON_TEXT: bool>(input: &InteractionsInput) -> String {
    fn has_nonblank_media_payload(data: Option<&str>, uri: Option<&str>) -> bool {
        let is_nonblank = |s: &str| s.chars().any(|c| !c.is_whitespace());
        data.is_some_and(is_nonblank) || uri.is_some_and(is_nonblank)
    }

    fn is_media_map(map: &Map<String, Value>) -> bool {
        let has_media_type = matches!(
            map.get("type").and_then(Value::as_str),
            Some("image" | "audio" | "video" | "document")
        );
        has_media_type
            && has_nonblank_media_payload(
                map.get("data").and_then(Value::as_str),
                map.get("uri").and_then(Value::as_str),
            )
    }

    fn emit_content(
        buffer: &mut String,
        emitted: &mut bool,
        markers: &mut usize,
        item: MarkedContent<'_>,
    ) {
        if *markers < PART_MARKERS_A_REQUEST {
            *markers += 1;
            push_content_marker(buffer, item, *emitted);
            *emitted = true;
        }
    }

    fn visit_result_media(
        buffer: &mut String,
        emitted: &mut bool,
        markers: &mut usize,
        value: &Value,
        tag: &'static [u8],
    ) {
        if *markers >= PART_MARKERS_A_REQUEST {
            return;
        }
        match value {
            Value::Object(map) => {
                if is_media_map(map) {
                    emit_content(
                        buffer,
                        emitted,
                        markers,
                        MarkedContent::ResultMedia { tag, fields: map },
                    );
                } else if let Some(Value::Array(items)) = map.get("items") {
                    for item in items {
                        if *markers >= PART_MARKERS_A_REQUEST {
                            break;
                        }
                        if let Some(fields) = item.as_object().filter(|m| is_media_map(m)) {
                            emit_content(
                                buffer,
                                emitted,
                                markers,
                                MarkedContent::ResultMedia { tag, fields },
                            );
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if *markers >= PART_MARKERS_A_REQUEST {
                        break;
                    }
                    if let Some(fields) = item.as_object().filter(|m| is_media_map(m)) {
                        emit_content(
                            buffer,
                            emitted,
                            markers,
                            MarkedContent::ResultMedia { tag, fields },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    fn visit_non_text(
        buffer: &mut String,
        emitted: &mut bool,
        markers: &mut usize,
        content: &Content,
    ) {
        if *markers >= PART_MARKERS_A_REQUEST {
            return;
        }
        match content {
            Content::Text { .. } => {}
            Content::Image {
                data,
                uri,
                mime_type,
                resolution,
            } => emit_content(
                buffer,
                emitted,
                markers,
                MarkedContent::Image {
                    tag: b"image",
                    data: data.as_deref(),
                    uri: uri.as_deref(),
                    mime_type: mime_type.as_ref(),
                    resolution: resolution.as_ref(),
                },
            ),
            Content::Audio {
                data,
                uri,
                mime_type,
                channels,
                sample_rate,
            } => emit_content(
                buffer,
                emitted,
                markers,
                MarkedContent::Audio {
                    data: data.as_deref(),
                    uri: uri.as_deref(),
                    mime_type: mime_type.as_ref(),
                    channels: *channels,
                    sample_rate: *sample_rate,
                },
            ),
            Content::Document {
                data,
                uri,
                mime_type,
            } => emit_content(
                buffer,
                emitted,
                markers,
                MarkedContent::Document {
                    data: data.as_deref(),
                    uri: uri.as_deref(),
                    mime_type: mime_type.as_ref(),
                },
            ),
            Content::Video {
                data,
                uri,
                mime_type,
                resolution,
                processing,
                name,
            } => emit_content(
                buffer,
                emitted,
                markers,
                MarkedContent::Video {
                    data: data.as_deref(),
                    uri: uri.as_deref(),
                    mime_type: mime_type.as_ref(),
                    resolution: resolution.as_ref(),
                    processing: processing.as_ref(),
                    name: name.as_deref(),
                },
            ),
            Content::Thought {
                summary: Some(items),
                ..
            } => {
                for item in items {
                    if *markers >= PART_MARKERS_A_REQUEST {
                        break;
                    }
                    if let ThoughtSummaryContent::Image {
                        data,
                        uri,
                        mime_type,
                        resolution,
                    } = item
                    {
                        if !has_nonblank_media_payload(data.as_deref(), uri.as_deref()) {
                            continue;
                        }
                        emit_content(
                            buffer,
                            emitted,
                            markers,
                            MarkedContent::Image {
                                tag: b"thought_image",
                                data: data.as_deref(),
                                uri: uri.as_deref(),
                                mime_type: mime_type.as_ref(),
                                resolution: resolution.as_ref(),
                            },
                        );
                    }
                }
            }
            Content::FunctionResult { result, .. } => {
                visit_result_media(buffer, emitted, markers, result, b"fn_result_media");
            }
            Content::McpServerToolResult { result, .. } => {
                visit_result_media(buffer, emitted, markers, result, b"mcp_result_media");
            }
            Content::Thought { summary: None, .. }
            | Content::FunctionCall { .. }
            | Content::CodeExecutionCall { .. }
            | Content::CodeExecutionResult { .. }
            | Content::UrlContextCall { .. }
            | Content::UrlContextResult { .. }
            | Content::GoogleSearchCall { .. }
            | Content::GoogleSearchResult { .. }
            | Content::FileSearchCall { .. }
            | Content::FileSearchResult { .. }
            | Content::McpServerToolCall { .. } => {}
        }
    }

    fn push_contents<const INCLUDE_NON_TEXT: bool>(
        buffer: &mut String,
        contents: &[Content],
        markers: &mut usize,
    ) {
        let mut emitted = false;
        for content in contents {
            match content {
                Content::Text {
                    text: Some(text), ..
                } => {
                    if emitted {
                        buffer.push(' ');
                    }
                    buffer.push_str(text);
                    emitted = true;
                }
                Content::Text { text: None, .. } => {}
                other_content if INCLUDE_NON_TEXT => {
                    visit_non_text(buffer, &mut emitted, markers, other_content);
                }
                _ => {}
            }
        }
    }

    let mut markers = 0usize;
    match input {
        InteractionsInput::Text(text) => text.clone(),
        InteractionsInput::Content(content) => match content {
            Content::Text { text, .. } => text.as_deref().unwrap_or_default().to_owned(),
            other_content if INCLUDE_NON_TEXT => {
                let mut buffer = String::new();
                let mut emitted = false;
                visit_non_text(&mut buffer, &mut emitted, &mut markers, other_content);
                buffer
            }
            _ => String::new(),
        },
        InteractionsInput::Contents(contents) => {
            let mut buffer = String::new();
            push_contents::<INCLUDE_NON_TEXT>(&mut buffer, contents, &mut markers);
            buffer
        }
        InteractionsInput::Turns(turns) => {
            let mut buffer = String::new();
            for (index, turn) in turns.iter().enumerate() {
                if index > 0 {
                    buffer.push(' ');
                }
                match &turn.content {
                    Some(TurnContent::Text(text)) => buffer.push_str(text),
                    Some(TurnContent::Contents(contents)) => {
                        push_contents::<INCLUDE_NON_TEXT>(&mut buffer, contents, &mut markers);
                    }
                    None => {}
                }
            }
            buffer
        }
    }
}

#[cold]
fn push_content_marker(buffer: &mut String, content: MarkedContent<'_>, sep: bool) {
    let mut budget = PART_DIGEST_BYTES;
    let digest = match content {
        MarkedContent::Image {
            tag,
            data,
            uri,
            mime_type,
            resolution,
        } => {
            let mut state = fnv1a(FNV_OFFSET, tag);
            state = fold_mime(state, mime_type.map(ImageMimeType::as_str), &mut budget);
            state = fold_resolution(state, resolution);
            fold_media_payload(state, uri, data, &mut budget)
        }
        MarkedContent::Audio {
            data,
            uri,
            mime_type,
            channels,
            sample_rate,
        } => {
            let mut state = fnv1a(FNV_OFFSET, b"audio");
            state = fold_mime(state, mime_type.map(AudioMimeType::as_str), &mut budget);
            if let Some(channels) = channels {
                state = fnv1a(fnv1a(state, b"channels"), &channels.to_le_bytes());
            }
            if let Some(sample_rate) = sample_rate {
                state = fnv1a(fnv1a(state, b"sample_rate"), &sample_rate.to_le_bytes());
            }
            fold_media_payload(state, uri, data, &mut budget)
        }
        MarkedContent::Document {
            data,
            uri,
            mime_type,
        } => {
            let mut state = fnv1a(FNV_OFFSET, b"document");
            state = fold_mime(state, mime_type.map(DocumentMimeType::as_str), &mut budget);
            fold_media_payload(state, uri, data, &mut budget)
        }
        MarkedContent::Video {
            data,
            uri,
            mime_type,
            resolution,
            processing,
            name,
        } => {
            let mut state = fnv1a(FNV_OFFSET, b"video");
            state = fold_mime(state, mime_type.map(VideoMimeType::as_str), &mut budget);
            state = fold_resolution(state, resolution);
            if let Some(name) = name {
                let cap = (budget / 8).min(64);
                state = fold_capped(fnv1a(state, b"name"), name, &mut budget, cap);
            }
            if let Some(processing) = processing {
                // Cap metadata JSON so an oversized processing object cannot
                // starve the primary uri/data payload that follows.
                let allowance = (budget / 4).min(128);
                let mut own = allowance;
                state = fold_value(fnv1a(state, b"processing"), processing, &mut own);
                budget -= allowance - own;
            }
            fold_media_payload(state, uri, data, &mut budget)
        }
        MarkedContent::ResultMedia { tag, fields } => {
            let mut state = fnv1a(FNV_OFFSET, tag);
            if let Some(kind) = fields.get("type").and_then(Value::as_str) {
                state = fold_capped(fnv1a(state, b"type"), kind, &mut budget, 32);
            }
            // Cap auxiliary metadata so many or oversized extra fields cannot
            // starve the primary uri/data payload that follows.
            state = fold_result_media_metadata(state, fields, &mut budget);
            let uri = fields.get("uri").and_then(Value::as_str);
            let data = fields.get("data").and_then(Value::as_str);
            fold_media_payload(state, uri, data, &mut budget)
        }
    };
    buffer.reserve(usize::from(sep) + PART_MARKER_WIDTH);
    if sep {
        buffer.push(' ');
    }
    let start = buffer.len();
    let _ = write!(buffer, "{digest:016x}");
    for _ in 1..PART_MARKER_WIDTH / 16 {
        buffer.extend_from_within(start..start + 16);
    }
}

fn fold_mime(state: u64, mime: Option<&str>, budget: &mut usize) -> u64 {
    match mime {
        Some(mime) => {
            let cap = (*budget / 8).min(64);
            fold_capped(fnv1a(state, b"mime"), mime, budget, cap)
        }
        None => state,
    }
}

fn fold_resolution(state: u64, resolution: Option<&MediaResolution>) -> u64 {
    let Some(resolution) = resolution else {
        return state;
    };
    let tag = match resolution {
        MediaResolution::Low => 1u8,
        MediaResolution::Medium => 2,
        MediaResolution::High => 3,
        MediaResolution::UltraHigh => 4,
    };
    fnv1a(fnv1a(state, b"res"), &[tag])
}

fn fold_result_media_metadata(state: u64, fields: &Map<String, Value>, budget: &mut usize) -> u64 {
    const MAX_META_BUDGET: usize = 256;
    let is_extra = |key: &str| !matches!(key, "type" | "uri" | "data");
    let extra_count = fields.keys().filter(|k| is_extra(k)).count();
    if extra_count == 0 {
        return state;
    }
    let allowance = (*budget / 4).min(MAX_META_BUDGET);
    let share = allowance / extra_count;
    let mut members = [0u64; MAX_META_BUDGET / 8];
    let mut read = 0;
    if share >= 8 {
        let mut left = 0;
        for ((name, field), member) in fields.iter().filter(|(k, _)| is_extra(k)).zip(&mut members)
        {
            let mut own = share;
            *member = fold_value(fold_sampled(FNV_OFFSET, name, &mut own), field, &mut own);
            left += own;
        }
        *budget -= (extra_count * share).saturating_sub(left);
        read = extra_count;
    }
    let members = members.get_mut(..read).unwrap_or_default();
    members.sort_unstable();
    let count = u64::try_from(extra_count).unwrap_or(u64::MAX);
    members.iter().fold(
        fnv1a(fnv1a(state, b"meta"), &count.to_le_bytes()),
        |state, member| fnv1a(state, &member.to_le_bytes()),
    )
}

fn fold_media_payload(
    state: u64,
    uri: Option<&str>,
    data: Option<&str>,
    budget: &mut usize,
) -> u64 {
    match (uri, data) {
        (Some(uri), Some(data)) => {
            // Split allowance when both uri and inline data are sent so a huge
            // uri cannot starve inline bytes; unused uri budget flows to data.
            let uri_cap = *budget / 2;
            let state = fold_capped(fnv1a(state, b"uri"), uri, budget, uri_cap);
            fold_sampled(fnv1a(state, b"data"), data, budget)
        }
        (Some(uri), None) => fold_sampled(fnv1a(state, b"uri"), uri, budget),
        (None, Some(data)) => fold_sampled(fnv1a(state, b"data"), data, budget),
        (None, None) => state,
    }
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Interaction {
    pub object: Option<String>,

    pub model: Option<String>,

    pub agent: Option<String>,

    pub id: String,

    pub status: InteractionsStatus,

    /// Creation timestamp (ISO 8601)
    pub created: Option<String>,

    /// Last update timestamp (ISO 8601)
    pub updated: Option<String>,

    pub role: Option<String>,

    pub outputs: Option<Vec<Content>>,

    pub usage: Option<InteractionsUsage>,

    pub previous_interaction_id: Option<String>,
}

impl Interaction {
    pub fn is_complete(&self) -> bool {
        matches!(self.status, InteractionsStatus::Completed)
    }

    pub fn is_in_progress(&self) -> bool {
        matches!(self.status, InteractionsStatus::InProgress)
    }

    pub fn is_failed(&self) -> bool {
        matches!(self.status, InteractionsStatus::Failed)
    }

    pub fn requires_action(&self) -> bool {
        matches!(self.status, InteractionsStatus::RequiresAction)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "event_type")]
pub enum InteractionStreamEvent {
    #[serde(rename = "interaction.start")]
    InteractionStart {
        interaction: Option<Interaction>,
        event_id: Option<String>,
    },

    #[serde(rename = "interaction.complete")]
    InteractionComplete {
        interaction: Option<Interaction>,
        event_id: Option<String>,
    },

    #[serde(rename = "interaction.status_update")]
    InteractionStatusUpdate {
        interaction_id: Option<String>,
        status: Option<InteractionsStatus>,
        event_id: Option<String>,
    },

    #[serde(rename = "content.start")]
    ContentStart {
        index: Option<u32>,
        content: Option<Content>,
        event_id: Option<String>,
    },

    #[serde(rename = "content.delta")]
    ContentDelta {
        index: Option<u32>,
        event_id: Option<String>,
        delta: Option<Delta>,
    },

    #[serde(rename = "content.stop")]
    ContentStop {
        index: Option<u32>,
        event_id: Option<String>,
    },

    #[serde(rename = "error")]
    Error {
        error: Option<InteractionsError>,
        event_id: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Delta {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },
    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },
    Audio {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<AudioMimeType>,
        channels: Option<u32>,
        sample_rate: Option<u32>,
    },
    Document {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<DocumentMimeType>,
    },
    Video {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<VideoMimeType>,
        resolution: Option<MediaResolution>,
    },
    ThoughtSummary {
        content: Option<ThoughtSummaryContent>,
    },
    /// Thought signature delta
    ThoughtSignature { signature: Option<String> },
    FunctionCall {
        name: Option<String>,
        arguments: Option<String>,
        id: Option<String>,
    },
    FunctionResult {
        name: Option<String>,
        is_error: Option<bool>,
        result: Option<Value>,
        call_id: Option<String>,
    },
    CodeExecutionCall {
        arguments: Option<CodeExecutionArguments>,
        id: Option<String>,
    },
    CodeExecutionResult {
        result: Option<String>,
        is_error: Option<bool>,
        signature: Option<String>,
        call_id: Option<String>,
    },
    UrlContextCall {
        arguments: Option<UrlContextArguments>,
        id: Option<String>,
    },
    UrlContextResult {
        signature: Option<String>,
        result: Option<Vec<UrlContextResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },
    GoogleSearchCall {
        arguments: Option<GoogleSearchArguments>,
        id: Option<String>,
    },
    GoogleSearchResult {
        signature: Option<String>,
        result: Option<Vec<GoogleSearchResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },
    /// File search call delta
    FileSearchCall { id: Option<String> },
    FileSearchResult {
        result: Option<Vec<FileSearchResultData>>,
    },
    McpServerToolCall {
        name: Option<String>,
        server_name: Option<String>,
        arguments: Option<Value>,
        id: Option<String>,
    },
    McpServerToolResult {
        name: Option<String>,
        server_name: Option<String>,
        result: Option<Value>,
        call_id: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct InteractionsError {
    pub code: Option<String>,
    pub message: Option<String>,
}

mod stream_ser {
    use serde::{ser::SerializeStruct, Serialize, Serializer};

    use super::{Delta, InteractionStreamEvent, InteractionsError};

    #[repr(transparent)]
    struct SerSlot<const SLOT: u8, T>(T);

    impl<const SLOT: u8, T: Serialize> Serialize for SerSlot<SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.0.serialize(serializer)
        }
    }

    #[repr(transparent)]
    struct OptSome<'a, const SLOT: u8, T: ?Sized>(&'a T);

    impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for OptSome<'_, SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_some(self.0)
        }
    }

    #[inline(never)]
    fn ser_some_oob<T: Serialize + ?Sized, S: Serializer>(
        value: &T,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(value)
    }

    #[repr(transparent)]
    struct OptSomeOob<'a, const SLOT: u8, T: ?Sized>(&'a T);

    impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for OptSomeOob<'_, SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ser_some_oob(self.0, serializer)
        }
    }

    struct PlainTextDelta<'a>(Option<&'a str>);

    impl Serialize for PlainTextDelta<'_> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut s = serializer.serialize_struct("Delta", 1 + usize::from(self.0.is_some()))?;
            s.serialize_field("type", &SerSlot::<9, _>("text"))?;
            if let Some(v) = self.0 {
                s.serialize_field("text", &OptSome::<10, _>(v))?;
            } else {
                s.skip_field("text")?;
            }
            s.skip_field("annotations")?;
            s.end()
        }
    }

    macro_rules! ser_tagged_opts {
        ($ser:expr, $name:literal, $tag_key:literal => $tag_val:literal $(, $f:ident)* $(,)?) => {{
            let mut s = $ser.serialize_struct(
                $name,
                1usize $(+ usize::from($f.is_some()))*,
            )?;
            s.serialize_field($tag_key, $tag_val)?;
            $(
                if let Some(v) = $f {
                    s.serialize_field(stringify!($f), &OptSome::<0, _>(v))?;
                } else {
                    s.skip_field(stringify!($f))?;
                }
            )*
            s.end()
        }};
    }

    #[inline(never)]
    fn serialize_other_stream_event<S: Serializer>(
        event: &InteractionStreamEvent,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match event {
            InteractionStreamEvent::InteractionStart {
                interaction,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.start",
                interaction,
                event_id
            ),
            InteractionStreamEvent::InteractionComplete {
                interaction,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.complete",
                interaction,
                event_id
            ),
            InteractionStreamEvent::InteractionStatusUpdate {
                interaction_id,
                status,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.status_update",
                interaction_id,
                status,
                event_id
            ),
            InteractionStreamEvent::ContentStart {
                index,
                content,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "content.start",
                index,
                content,
                event_id
            ),
            InteractionStreamEvent::ContentStop { index, event_id } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "content.stop",
                index,
                event_id
            ),
            InteractionStreamEvent::Error { error, event_id } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "error",
                error,
                event_id
            ),
            InteractionStreamEvent::ContentDelta { .. } => serializer.serialize_unit(),
        }
    }

    impl Serialize for InteractionStreamEvent {
        #[inline]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::ContentDelta {
                    index,
                    event_id,
                    delta,
                } => {
                    let mut s = serializer.serialize_struct(
                        "InteractionStreamEvent",
                        1 + usize::from(index.is_some())
                            + usize::from(event_id.is_some())
                            + usize::from(delta.is_some()),
                    )?;
                    s.serialize_field("event_type", &SerSlot::<0, _>("content.delta"))?;
                    if let Some(v) = index {
                        s.serialize_field("index", &OptSome::<1, _>(v))?;
                    } else {
                        s.skip_field("index")?;
                    }
                    if let Some(v) = event_id {
                        s.serialize_field("event_id", &OptSome::<2, _>(v.as_str()))?;
                    } else {
                        s.skip_field("event_id")?;
                    }
                    match delta {
                        Some(Delta::Text {
                            text,
                            annotations: None,
                        }) => {
                            s.serialize_field(
                                "delta",
                                &OptSome::<3, _>(&PlainTextDelta(text.as_deref())),
                            )?;
                            s.end()
                        }
                        Some(v) => {
                            s.serialize_field("delta", &OptSome::<11, _>(v))?;
                            s.end()
                        }
                        None => {
                            s.skip_field("delta")?;
                            s.end()
                        }
                    }
                }
                other @ (Self::InteractionStart { .. }
                | Self::InteractionComplete { .. }
                | Self::InteractionStatusUpdate { .. }
                | Self::ContentStart { .. }
                | Self::ContentStop { .. }
                | Self::Error { .. }) => serialize_other_stream_event(other, serializer),
            }
        }
    }

    #[inline(never)]
    fn serialize_other_delta<S: Serializer>(
        delta: &Delta,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match delta {
            Delta::Image {
                data,
                uri,
                mime_type,
                resolution,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "image", data, uri, mime_type, resolution)
            }
            Delta::Audio {
                data,
                uri,
                mime_type,
                channels,
                sample_rate,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "audio", data, uri, mime_type, channels, sample_rate)
            }
            Delta::Document {
                data,
                uri,
                mime_type,
            } => ser_tagged_opts!(serializer, "Delta", "type" => "document", data, uri, mime_type),
            Delta::Video {
                data,
                uri,
                mime_type,
                resolution,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "video", data, uri, mime_type, resolution)
            }
            Delta::ThoughtSummary { content } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "thought_summary", content)
            }
            Delta::ThoughtSignature { signature } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "thought_signature", signature)
            }
            Delta::FunctionCall {
                name,
                arguments,
                id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "function_call", name, arguments, id)
            }
            Delta::FunctionResult {
                name,
                is_error,
                result,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "function_result", name, is_error, result, call_id)
            }
            Delta::CodeExecutionCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "code_execution_call", arguments, id)
            }
            Delta::CodeExecutionResult {
                result,
                is_error,
                signature,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "code_execution_result", result, is_error, signature, call_id)
            }
            Delta::UrlContextCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "url_context_call", arguments, id)
            }
            Delta::UrlContextResult {
                signature,
                result,
                is_error,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "url_context_result", signature, result, is_error, call_id)
            }
            Delta::GoogleSearchCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "google_search_call", arguments, id)
            }
            Delta::GoogleSearchResult {
                signature,
                result,
                is_error,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "google_search_result", signature, result, is_error, call_id)
            }
            Delta::FileSearchCall { id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "file_search_call", id)
            }
            Delta::FileSearchResult { result } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "file_search_result", result)
            }
            Delta::McpServerToolCall {
                name,
                server_name,
                arguments,
                id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "mcp_server_tool_call", name, server_name, arguments, id)
            }
            Delta::McpServerToolResult {
                name,
                server_name,
                result,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "mcp_server_tool_result", name, server_name, result, call_id)
            }
            Delta::Text { .. } => serializer.serialize_unit(),
        }
    }

    impl Serialize for Delta {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Text { text, annotations } => {
                    let mut s = serializer.serialize_struct(
                        "Delta",
                        1 + usize::from(text.is_some()) + usize::from(annotations.is_some()),
                    )?;
                    s.serialize_field("type", &SerSlot::<4, _>("text"))?;
                    if let Some(v) = text {
                        s.serialize_field("text", &OptSome::<5, _>(v.as_str()))?;
                    } else {
                        s.skip_field("text")?;
                    }
                    if let Some(v) = annotations {
                        s.serialize_field("annotations", &OptSomeOob::<6, _>(v))?;
                        return s.end();
                    }
                    s.skip_field("annotations")?;
                    s.end()
                }
                other @ (Self::Image { .. }
                | Self::Audio { .. }
                | Self::Document { .. }
                | Self::Video { .. }
                | Self::ThoughtSummary { .. }
                | Self::ThoughtSignature { .. }
                | Self::FunctionCall { .. }
                | Self::FunctionResult { .. }
                | Self::CodeExecutionCall { .. }
                | Self::CodeExecutionResult { .. }
                | Self::UrlContextCall { .. }
                | Self::UrlContextResult { .. }
                | Self::GoogleSearchCall { .. }
                | Self::GoogleSearchResult { .. }
                | Self::FileSearchCall { .. }
                | Self::FileSearchResult { .. }
                | Self::McpServerToolCall { .. }
                | Self::McpServerToolResult { .. }) => serialize_other_delta(other, serializer),
            }
        }
    }

    impl Serialize for InteractionsError {
        #[inline]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let Self { code, message } = self;
            let mut s = serializer.serialize_struct(
                "InteractionsError",
                usize::from(code.is_some()) + usize::from(message.is_some()),
            )?;
            if let Some(v) = code {
                s.serialize_field("code", &OptSome::<7, _>(v.as_str()))?;
            } else {
                s.skip_field("code")?;
            }
            if let Some(v) = message {
                s.serialize_field("message", &OptSome::<8, _>(v.as_str()))?;
            } else {
                s.skip_field("message")?;
            }
            s.end()
        }
    }
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsGetParams {
    pub stream: Option<bool>,
    pub last_event_id: Option<String>,
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsDeleteParams {
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsCancelParams {
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InteractionsTool {
    Function(Function),
    GoogleSearch {
        search_types: Option<Vec<String>>,
    },
    CodeExecution {},
    UrlContext {},
    McpServer {
        name: Option<String>,
        url: Option<String>,
        headers: Option<HashMap<String, String>>,
        allowed_tools: Option<Vec<AllowedTools>>,
    },
    FileSearch {
        file_search_store_names: Option<Vec<String>>,
        top_k: Option<u32>,
        metadata_filter: Option<String>,
    },
    ComputerUse {
        environment: Option<String>,
        excluded_predefined_functions: Option<Vec<String>>,
        disabled_safety_policies: Option<Vec<String>>,
        enable_prompt_injection_detection: Option<bool>,
    },
    GoogleMaps {
        enable_widget: Option<bool>,
        latitude: Option<f64>,
        longitude: Option<f64>,
    },
    Retrieval {
        retrieval_types: Option<Vec<String>>,
        vertex_ai_search_config: Option<Value>,
        rag_store_config: Option<Value>,
        exa_ai_search_config: Option<Value>,
        parallel_ai_search_config: Option<Value>,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct AllowedTools {
    pub mode: Option<ToolChoiceType>,
    pub tools: Option<Vec<String>>,
}

/// A tool choice mode. The SDK keeps the set open, so a mode this build does
/// not name is kept as written (`Other`), as the tools' other open sets are.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolChoiceType {
    Auto,
    Any,
    None,
    Validated,
    #[serde(untagged)]
    Other(String),
}

/// A field with an underscore also reads its camelCase spelling, which the public API accepts too,
/// so that key fills the typed field and goes upstream in snake_case.
#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Validate)]
pub struct GenerationConfig {
    #[validate(range(min = 0.0, max = 2.0))]
    pub temperature: Option<f32>,

    #[serde(alias = "topP")]
    #[validate(custom(function = "validate_top_p_value"))]
    pub top_p: Option<f32>,

    pub seed: Option<i64>,

    #[serde(alias = "stopSequences")]
    #[validate(custom(function = "validate_stop_sequences"))]
    pub stop_sequences: Option<Vec<String>>,

    #[serde(alias = "toolChoice")]
    pub tool_choice: Option<ToolChoice>,

    #[serde(alias = "thinkingLevel")]
    pub thinking_level: Option<ThinkingLevel>,

    #[serde(alias = "thinkingSummaries")]
    pub thinking_summaries: Option<ThinkingSummaries>,

    #[serde(alias = "maxOutputTokens")]
    #[validate(range(min = 1))]
    pub max_output_tokens: Option<u32>,

    #[serde(alias = "speechConfig")]
    pub speech_config: Option<Vec<SpeechConfig>>,

    #[serde(alias = "imageConfig")]
    pub image_config: Option<ImageConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingSummaries {
    Auto,
    None,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Type(ToolChoiceType),
    Config(ToolChoiceConfig),
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolChoiceConfig {
    #[serde(alias = "allowedTools")]
    pub allowed_tools: Option<AllowedTools>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpeechConfig {
    pub voice: Option<String>,
    pub language: Option<String>,
    pub speaker: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageConfig {
    #[serde(alias = "aspectRatio")]
    pub aspect_ratio: Option<AspectRatio>,
    #[serde(alias = "imageSize")]
    pub image_size: Option<ImageSize>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum AspectRatio {
    #[serde(rename = "1:1")]
    Square,
    #[serde(rename = "2:3")]
    Portrait2x3,
    #[serde(rename = "3:2")]
    Landscape3x2,
    #[serde(rename = "3:4")]
    Portrait3x4,
    #[serde(rename = "4:3")]
    Landscape4x3,
    #[serde(rename = "4:5")]
    Portrait4x5,
    #[serde(rename = "5:4")]
    Landscape5x4,
    #[serde(rename = "9:16")]
    Portrait9x16,
    #[serde(rename = "16:9")]
    Landscape16x9,
    #[serde(rename = "21:9")]
    UltraWide,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum ImageSize {
    #[serde(rename = "1K")]
    OneK,
    #[serde(rename = "2K")]
    TwoK,
    #[serde(rename = "4K")]
    FourK,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentConfig {
    Dynamic {},
    #[serde(rename = "deep-research")]
    DeepResearch {
        #[serde(alias = "thinkingSummaries", skip_serializing_if = "Option::is_none")]
        thinking_summaries: Option<ThinkingSummaries>,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum InteractionsInput {
    Text(String),
    Content(Content),
    Contents(Vec<Content>),
    Turns(Vec<Turn>),
}

const INTERACTIONS_INPUT_MISMATCH: &str =
    "data did not match any variant of untagged enum InteractionsInput";

#[derive(Deserialize)]
#[serde(untagged)]
enum InteractionsInputNonText {
    Content(Content),
    Contents(Vec<Content>),
    Turns(Vec<Turn>),
    Other(de::IgnoredAny),
}

// Isolates ContentVisitor::visit_map monomorphization so hot callers keep it inlined.
struct ColdMapAccess<A>(A);

impl<'de, A: de::MapAccess<'de>> de::MapAccess<'de> for ColdMapAccess<A> {
    type Error = A::Error;

    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        self.0.next_key_seed(seed)
    }

    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        self.0.next_value_seed(seed)
    }
}

#[cold]
#[inline(never)]
fn deserialize_interactions_input_non_text<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<InteractionsInput>, D::Error> {
    match InteractionsInputNonText::deserialize(deserializer)? {
        InteractionsInputNonText::Content(c) => Ok(Some(InteractionsInput::Content(c))),
        InteractionsInputNonText::Contents(c) => Ok(Some(InteractionsInput::Contents(c))),
        InteractionsInputNonText::Turns(t) => Ok(Some(InteractionsInput::Turns(t))),
        InteractionsInputNonText::Other(_) => Ok(None),
    }
}

impl<'de> Deserialize<'de> for InteractionsInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InteractionsInputVisitor;

        impl<'de> de::Visitor<'de> for InteractionsInputVisitor {
            type Value = Option<InteractionsInput>;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str(INTERACTIONS_INPUT_MISMATCH)
            }

            #[inline]
            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(Some(InteractionsInput::Text(value.to_owned())))
            }

            #[inline]
            fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
                Ok(Some(InteractionsInput::Text(value)))
            }

            #[cold]
            fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                deserialize_interactions_input_non_text(de::value::MapAccessDeserializer::new(
                    ColdMapAccess(map),
                ))
            }

            #[cold]
            fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                deserialize_interactions_input_non_text(de::value::SeqAccessDeserializer::new(seq))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }
        }

        deserializer
            .deserialize_any(InteractionsInputVisitor)?
            .ok_or_else(|| de::Error::custom(INTERACTIONS_INPUT_MISMATCH))
    }
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Turn {
    /// Role: "user" or "model"
    pub role: Option<String>,
    pub content: Option<TurnContent>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum TurnContent {
    Contents(Vec<Content>),
    Text(String),
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },

    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },

    Audio {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<AudioMimeType>,
        channels: Option<u32>,
        sample_rate: Option<u32>,
    },

    Document {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<DocumentMimeType>,
    },

    Video {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<VideoMimeType>,
        resolution: Option<MediaResolution>,
        processing: Option<Value>,
        name: Option<String>,
    },

    Thought {
        signature: Option<String>,
        summary: Option<Vec<ThoughtSummaryContent>>,
    },

    FunctionCall {
        name: String,
        arguments: Value,
        id: String,
    },

    FunctionResult {
        name: Option<String>,
        is_error: Option<bool>,
        result: Value,
        call_id: String,
    },

    CodeExecutionCall {
        arguments: Option<CodeExecutionArguments>,
        id: Option<String>,
    },

    CodeExecutionResult {
        result: Option<String>,
        is_error: Option<bool>,
        signature: Option<String>,
        call_id: Option<String>,
    },

    UrlContextCall {
        arguments: Option<UrlContextArguments>,
        id: Option<String>,
    },

    UrlContextResult {
        signature: Option<String>,
        result: Option<Vec<UrlContextResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },

    GoogleSearchCall {
        arguments: Option<GoogleSearchArguments>,
        id: Option<String>,
    },

    GoogleSearchResult {
        signature: Option<String>,
        result: Option<Vec<GoogleSearchResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },

    /// File search call content
    FileSearchCall { id: Option<String> },

    FileSearchResult {
        result: Option<Vec<FileSearchResultData>>,
    },

    McpServerToolCall {
        name: String,
        server_name: String,
        arguments: Value,
        id: String,
    },

    McpServerToolResult {
        name: Option<String>,
        server_name: Option<String>,
        result: Value,
        call_id: String,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThoughtSummaryContent {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },
    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Annotation {
    /// Start of the attributed segment, measured in bytes
    pub start_index: Option<u32>,
    /// End of the attributed segment, exclusive
    pub end_index: Option<u32>,
    pub source: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UrlContextArguments {
    pub urls: Option<Vec<String>>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UrlContextResultData {
    pub url: Option<String>,
    pub status: Option<UrlContextStatus>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum UrlContextStatus {
    Success,
    Error,
    Paywall,
    Unsafe,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoogleSearchArguments {
    pub queries: Option<Vec<String>>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoogleSearchResultData {
    pub url: Option<String>,
    pub title: Option<String>,
    pub rendered_content: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FileSearchResultData {
    pub title: Option<String>,
    pub text: Option<String>,
    pub file_search_store: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CodeExecutionArguments {
    pub language: Option<CodeExecutionLanguage>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CodeExecutionLanguage {
    Python,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MediaResolution {
    Low,
    Medium,
    High,
    UltraHigh,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum ImageMimeType {
    #[serde(rename = "image/png")]
    Png,
    #[serde(rename = "image/jpeg")]
    Jpeg,
    #[serde(rename = "image/webp")]
    Webp,
    #[serde(rename = "image/heic")]
    Heic,
    #[serde(rename = "image/heif")]
    Heif,
}

impl ImageMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ImageMimeType::Png => "image/png",
            ImageMimeType::Jpeg => "image/jpeg",
            ImageMimeType::Webp => "image/webp",
            ImageMimeType::Heic => "image/heic",
            ImageMimeType::Heif => "image/heif",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum AudioMimeType {
    #[serde(rename = "audio/wav")]
    Wav,
    #[serde(rename = "audio/mp3")]
    Mp3,
    #[serde(rename = "audio/aiff")]
    Aiff,
    #[serde(rename = "audio/aac")]
    Aac,
    #[serde(rename = "audio/ogg")]
    Ogg,
    #[serde(rename = "audio/flac")]
    Flac,
}

impl AudioMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            AudioMimeType::Wav => "audio/wav",
            AudioMimeType::Mp3 => "audio/mp3",
            AudioMimeType::Aiff => "audio/aiff",
            AudioMimeType::Aac => "audio/aac",
            AudioMimeType::Ogg => "audio/ogg",
            AudioMimeType::Flac => "audio/flac",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum DocumentMimeType {
    #[serde(rename = "application/pdf")]
    Pdf,
}

impl DocumentMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            DocumentMimeType::Pdf => "application/pdf",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum VideoMimeType {
    #[serde(rename = "video/mp4")]
    Mp4,
    #[serde(rename = "video/mpeg")]
    Mpeg,
    #[serde(rename = "video/mov")]
    Mov,
    #[serde(rename = "video/avi")]
    Avi,
    #[serde(rename = "video/x-flv")]
    Flv,
    #[serde(rename = "video/mpg")]
    Mpg,
    #[serde(rename = "video/webm")]
    Webm,
    #[serde(rename = "video/wmv")]
    Wmv,
    #[serde(rename = "video/3gpp")]
    ThreeGpp,
}

impl VideoMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            VideoMimeType::Mp4 => "video/mp4",
            VideoMimeType::Mpeg => "video/mpeg",
            VideoMimeType::Mov => "video/mov",
            VideoMimeType::Avi => "video/avi",
            VideoMimeType::Flv => "video/x-flv",
            VideoMimeType::Mpg => "video/mpg",
            VideoMimeType::Webm => "video/webm",
            VideoMimeType::Wmv => "video/wmv",
            VideoMimeType::ThreeGpp => "video/3gpp",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionsStatus {
    #[default]
    InProgress,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModalityTokens {
    pub modality: Option<ResponseModality>,
    pub tokens: Option<u32>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InteractionsUsage {
    pub total_input_tokens: Option<u32>,
    pub input_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_cached_tokens: Option<u32>,
    pub cached_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_output_tokens: Option<u32>,
    pub output_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_tool_use_tokens: Option<u32>,
    pub tool_use_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_thought_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ResponseModality {
    Text,
    Image,
    Audio,
}

#[inline]
fn is_blank(s: &str) -> bool {
    for &byte in s.as_bytes() {
        if !matches!(byte, b' ' | b'\t'..=b'\r') {
            return byte >= 0x80 && s.trim().is_empty();
        }
    }
    true
}

#[inline]
fn is_option_blank(v: Option<&String>) -> bool {
    v.is_none_or(|s| is_blank(s))
}

#[inline(never)]
fn check_slow_fields(req: &InteractionsRequest) -> Result<(), ValidationErrors> {
    let mut errors: Option<ValidationErrors> = None;
    if let Err(mut err) = validate_input(&req.input) {
        err.add_param(Cow::Borrowed("value"), &&req.input);
        errors.get_or_insert_default().add("input", err);
    }
    if let Some(ref tools) = req.tools {
        if let Err(mut err) = validate_tools(tools) {
            err.add_param(Cow::Borrowed("value"), &tools);
            errors.get_or_insert_default().add("tools", err);
        }
    }
    if let Some(ref generation_config) = req.generation_config {
        if let Err(nested) = generation_config.validate() {
            errors
                .get_or_insert_default()
                .merge_self("generation_config", Err(nested));
        }
    }
    errors.map_or(Ok(()), Err)
}

#[cold]
#[inline(never)]
fn collect_interactions_schema_error(req: &InteractionsRequest) -> ValidationErrors {
    let mut errors = ValidationErrors::new();
    if let Err(err) = validate_interactions_request(req) {
        errors.add("__all__", err);
    }
    errors
}

impl Validate for InteractionsRequest {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        let needs_slow = match &self.input {
            InteractionsInput::Text(s) => {
                is_blank(s) || self.tools.is_some() || self.generation_config.is_some()
            }
            _ => true,
        };
        if needs_slow {
            check_slow_fields(self)?;
        }
        let has_model = !is_option_blank(self.model.as_ref());
        let has_agent = !is_option_blank(self.agent.as_ref());
        let has_schema_err = has_model == has_agent
            || (self.response_format.is_some()
                && is_option_blank(self.response_mime_type.as_ref()))
            || (has_agent && !self.background)
            || (has_model && self.background)
            || (self.background && self.stream);
        debug_assert_eq!(has_schema_err, validate_interactions_request(self).is_err());
        if has_schema_err {
            return Err(collect_interactions_schema_error(self));
        }
        Ok(())
    }
}

impl<'v_a> ValidateArgs<'v_a> for InteractionsRequest {
    type Args = ();

    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

fn validate_interactions_request(req: &InteractionsRequest) -> Result<(), ValidationError> {
    if is_option_blank(req.model.as_ref()) && is_option_blank(req.agent.as_ref()) {
        return Err(ValidationError::new("model_or_agent_required"));
    }
    if !is_option_blank(req.model.as_ref()) && !is_option_blank(req.agent.as_ref()) {
        return Err(invalid(
            "model_and_agent_mutually_exclusive",
            "Cannot set both model and agent. Provide exactly one.".to_string(),
        ));
    }

    if req.response_format.is_some() && is_option_blank(req.response_mime_type.as_ref()) {
        return Err(invalid(
            "response_mime_type_required",
            "Invalid 'response_mime_type': required when 'response_format' is set.",
        ));
    }

    if !is_option_blank(req.agent.as_ref()) && !req.background {
        return Err(invalid(
            "agent_requires_background",
            "Agent interactions require background mode to be enabled.".to_string(),
        ));
    }
    if !is_option_blank(req.model.as_ref()) && req.background {
        return Err(invalid(
            "background_requires_agent",
            "Background mode is only supported for agent interactions.".to_string(),
        ));
    }

    if req.background && req.stream {
        return Err(invalid(
            "background_conflicts_with_stream",
            "Cannot set both background and stream to true.".to_string(),
        ));
    }
    Ok(())
}

fn validate_tools(tools: &[InteractionsTool]) -> Result<(), ValidationError> {
    if tools
        .iter()
        .any(|t| matches!(t, InteractionsTool::FileSearch { .. }))
    {
        return Err(ValidationError::new("file_search_tool_not_supported"));
    }
    for (index, tool) in tools.iter().enumerate() {
        if matches!(tool, InteractionsTool::Function(function) if function.name.is_empty()) {
            return Err(empty_tool_name(&format!("tools[{index}].name")));
        }
    }
    Ok(())
}

fn validate_input(input: &InteractionsInput) -> Result<(), ValidationError> {
    let empty_msg = match input {
        InteractionsInput::Text(s) if is_blank(s) => Some("Input text cannot be empty"),
        InteractionsInput::Content(content) if is_content_empty(content) => {
            Some("Input content cannot be empty")
        }
        InteractionsInput::Contents(contents) if contents.is_empty() => {
            Some("Input content array cannot be empty")
        }
        InteractionsInput::Contents(contents) if contents.iter().any(is_content_empty) => {
            Some("Input content array contains empty content items")
        }
        InteractionsInput::Turns(turns) if turns.is_empty() => {
            Some("Input turns array cannot be empty")
        }
        InteractionsInput::Turns(turns) if turns.iter().any(is_turn_empty) => {
            Some("Input turns array contains empty turn items")
        }
        _ => None,
    };
    if let Some(msg) = empty_msg {
        return Err(invalid("input_cannot_be_empty", msg.to_string()));
    }

    fn has_file_search_content(content: &Content) -> bool {
        matches!(
            content,
            Content::FileSearchCall { .. } | Content::FileSearchResult { .. }
        )
    }

    fn check_turn(turn: &Turn) -> bool {
        if let Some(content) = &turn.content {
            match content {
                TurnContent::Contents(contents) => contents.iter().any(has_file_search_content),
                TurnContent::Text(_) => false,
            }
        } else {
            false
        }
    }

    let has_file_search = match input {
        InteractionsInput::Text(_) => false,
        InteractionsInput::Content(content) => has_file_search_content(content),
        InteractionsInput::Contents(contents) => contents.iter().any(has_file_search_content),
        InteractionsInput::Turns(turns) => turns.iter().any(check_turn),
    };

    if has_file_search {
        return Err(ValidationError::new("file_search_content_not_supported"));
    }
    Ok(())
}

fn is_content_empty(content: &Content) -> bool {
    match content {
        Content::Text { text, .. } => is_option_blank(text.as_ref()),
        Content::Image { data, uri, .. }
        | Content::Audio { data, uri, .. }
        | Content::Document { data, uri, .. }
        | Content::Video { data, uri, .. } => {
            is_option_blank(data.as_ref()) && is_option_blank(uri.as_ref())
        }
        Content::CodeExecutionCall { id, .. }
        | Content::UrlContextCall { id, .. }
        | Content::GoogleSearchCall { id, .. } => is_option_blank(id.as_ref()),
        Content::CodeExecutionResult { call_id, .. }
        | Content::UrlContextResult { call_id, .. }
        | Content::GoogleSearchResult { call_id, .. } => is_option_blank(call_id.as_ref()),
        _ => false,
    }
}

fn is_turn_empty(turn: &Turn) -> bool {
    match &turn.content {
        None => true,
        Some(TurnContent::Text(s)) => is_blank(s),
        Some(TurnContent::Contents(contents)) => {
            contents.is_empty() || contents.iter().any(is_content_empty)
        }
    }
}

fn validate_stop_sequences(seqs: &[String]) -> Result<(), ValidationError> {
    if seqs.len() > 5 {
        return Err(invalid(
            "too_many_stop_sequences",
            "Maximum 5 stop sequences allowed".to_string(),
        ));
    }
    if seqs.iter().any(|s| is_blank(s)) {
        return Err(invalid(
            "stop_sequences_cannot_be_empty",
            "Stop sequences cannot contain empty strings".to_string(),
        ));
    }
    seqs.iter()
        .try_for_each(|s| validate_stop_sequence_len("stop_sequences", s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_keeps_the_audio_video_and_annotation_fields_the_public_api_added() {
        let contents = serde_json::json!([
            {"type": "audio", "data": "AAAA", "mime_type": "audio/wav", "channels": 1, "sample_rate": 24000},
            {
                "type": "video",
                "uri": "https://example.com/clip.mp4",
                "mime_type": "video/mp4",
                "processing": {"type": "static", "fps": 2.0, "start_offset": "10s"},
                "name": "clip"
            },
            {"type": "text", "text": "Paris is the capital of France.", "annotations": [
                {
                    "type": "url_citation",
                    "start_index": 0,
                    "end_index": 31,
                    "url": "https://en.wikipedia.org/wiki/Paris",
                    "title": "Paris"
                },
                {
                    "type": "file_citation",
                    "start_index": 0,
                    "end_index": 5,
                    "file_name": "atlas.pdf",
                    "page_number": 12,
                    "source": "fileSearchStores/atlas/documents/d1"
                }
            ]}
        ]);
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": contents, "store": false
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["input"], contents);

        let delta: Delta = serde_json::from_value(serde_json::json!({
            "type": "audio", "data": "AAAA", "mime_type": "audio/wav", "channels": 2, "sample_rate": 48000
        }))
        .unwrap();
        let written = serde_json::to_value(&delta).unwrap();
        assert_eq!(
            (written["channels"].clone(), written["sample_rate"].clone()),
            (serde_json::json!(2), serde_json::json!(48000))
        );
    }

    #[test]
    fn a_request_declaring_each_public_tool_writes_it_back_as_sent() {
        let tools = serde_json::json!([
            {
                "type": "computer_use",
                "environment": "browser",
                "excluded_predefined_functions": ["drag_and_drop"],
                "disabled_safety_policies": ["financial_transactions"],
                "enable_prompt_injection_detection": true
            },
            {"type": "google_maps", "enable_widget": true, "latitude": 37.7749, "longitude": -122.4194},
            {
                "type": "retrieval",
                "retrieval_types": ["vertex_ai_search"],
                "vertex_ai_search_config": {"datastores": ["projects/p/locations/global/dataStores/d"]}
            },
            {
                "type": "mcp_server",
                "name": "weather",
                "url": "https://mcp.example.com/mcp",
                "allowed_tools": [{"mode": "validated", "tools": ["get_forecast"]}]
            },
            {"type": "google_search", "search_types": ["web_search", "image_search"]}
        ]);
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "Find a cafe near the office.", "store": false, "tools": tools
        }))
        .unwrap();
        assert!(request.validate().is_ok(), "{:?}", request.validate());
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["tools"], tools);

        let open_mode: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "input": "Find a cafe near the office.",
            "store": false,
            "tools": [{
                "type": "mcp_server",
                "name": "maps",
                "allowed_tools": [{"mode": "a_mode_of_no_api", "tools": ["find_place"]}]
            }],
            "generation_config": {"tool_choice": "a_mode_of_no_api"}
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&open_mode).unwrap();
        assert_eq!(
            written["tools"][0]["allowed_tools"][0]["mode"],
            "a_mode_of_no_api"
        );
        assert_eq!(
            written["generation_config"]["tool_choice"],
            "a_mode_of_no_api"
        );
    }

    #[test]
    fn a_modeled_fields_camel_case_spelling_fills_the_typed_field() {
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi", "store": false,
            "systemInstruction": "be brief",
            "responseFormat": {"type": "object"},
            "responseMimeType": "application/json",
            "generationConfig": {"temperature": 0.5},
            "responseModalities": ["text"],
            "previousInteractionId": "int_1"
        }))
        .unwrap();
        assert!(request.other.is_empty(), "{:?}", request.other);
        assert_eq!(request.system_instruction.as_deref(), Some("be brief"));
        assert_eq!(
            request.response_mime_type.as_deref(),
            Some("application/json")
        );
        assert!(request.response_format.is_some());
        assert!(request.generation_config.is_some());
        assert!(request.response_modalities.is_some());
        assert_eq!(request.previous_interaction_id.as_deref(), Some("int_1"));
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["previous_interaction_id"], "int_1");
        assert!(written.get("previousInteractionId").is_none(), "{written}");

        let agent: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "agent": "deep-research", "input": "hi",
            "agentConfig": {"type": "deep-research"}
        }))
        .unwrap();
        assert!(agent.agent_config.is_some() && agent.other.is_empty());

        let both = serde_json::from_value::<InteractionsRequest>(serde_json::json!({
            "model": "m", "input": "hi",
            "previous_interaction_id": "int_1", "previousInteractionId": "int_2"
        }));
        let error = both.expect_err("both spellings of one field").to_string();
        assert!(error.contains("duplicate field"), "{error}");
    }

    #[test]
    fn a_config_keys_camel_case_spelling_fills_the_typed_field() {
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi",
            "generationConfig": {
                "topP": 0.5,
                "stopSequences": ["END"],
                "toolChoice": {"allowedTools": {"mode": "validated", "tools": ["f"]}},
                "thinkingLevel": "low",
                "thinkingSummaries": "auto",
                "maxOutputTokens": 1,
                "speechConfig": [{"voice": "Kore"}],
                "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"}
            }
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(
            written["generation_config"],
            serde_json::json!({
                "top_p": 0.5,
                "stop_sequences": ["END"],
                "tool_choice": {"allowed_tools": {"mode": "validated", "tools": ["f"]}},
                "thinking_level": "low",
                "thinking_summaries": "auto",
                "max_output_tokens": 1,
                "speech_config": [{"voice": "Kore"}],
                "image_config": {"aspect_ratio": "16:9", "image_size": "2K"}
            })
        );

        let agent: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "agent": "deep-research", "input": "hi",
            "agentConfig": {"type": "deep-research", "thinkingSummaries": "auto"}
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&agent).unwrap();
        assert_eq!(
            written["agent_config"],
            serde_json::json!({"type": "deep-research", "thinking_summaries": "auto"})
        );

        let zero: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi",
            "generationConfig": {"maxOutputTokens": 0}
        }))
        .unwrap();
        let error = zero
            .validate()
            .expect_err("a zero token budget")
            .to_string();
        assert!(error.contains("max_output_tokens"), "{error}");
    }

    #[test]
    fn a_request_keeps_the_fields_the_gateway_does_not_model() {
        let fields = serde_json::json!({
            "continuation_token": "tok_1",
            "safety_settings": [{"type": "harassment", "threshold": "block_none"}],
            "service_tier": "flex",
            "webhook_config": {"uris": ["https://example.com/hook"]},
            "environment": "remote",
            "labels": {"team": "a"},
            "cached_content": "cachedContents/1"
        });
        let mut body = serde_json::json!({"model": "m", "input": "hi", "store": false});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: InteractionsRequest = serde_json::from_value(body).unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        for (key, value) in fields.as_object().unwrap() {
            assert_eq!(&written[key], value, "{key}");
        }
    }

    fn refusal(result: Result<(), ValidationError>) -> (String, String) {
        let err = result.expect_err("a refusal");
        (
            err.code.to_string(),
            err.message.as_deref().unwrap_or("").to_string(),
        )
    }

    #[test]
    fn a_function_tool_has_a_name() {
        let tools = |names: &[&str]| -> Vec<InteractionsTool> {
            let mut tools = vec![InteractionsTool::GoogleSearch { search_types: None }];
            tools.extend(names.iter().map(|name| {
                serde_json::from_value::<InteractionsTool>(
                    serde_json::json!({"type": "function", "name": name}),
                )
                .expect("a function tool")
            }));
            tools
        };
        assert_eq!(
            refusal(validate_tools(&tools(&["f", ""]))),
            (
                "empty_string".to_string(),
                "Invalid 'tools[2].name': empty string. Expected a string with minimum length 1, \
                 but got an empty string instead."
                    .to_string()
            )
        );
        assert!(validate_tools(&tools(&["f", "g"])).is_ok());
    }

    #[test]
    fn the_cross_field_refusals_keep_their_codes_and_messages() {
        let agent = || InteractionsRequest {
            agent: Some("deep-research".to_string()),
            ..Default::default()
        };
        let cases = [
            (
                InteractionsRequest {
                    model: Some("m".to_string()),
                    agent: Some("a".to_string()),
                    ..Default::default()
                },
                "model_and_agent_mutually_exclusive",
                "Cannot set both model and agent. Provide exactly one.",
            ),
            (
                InteractionsRequest {
                    background: false,
                    ..agent()
                },
                "agent_requires_background",
                "Agent interactions require background mode to be enabled.",
            ),
            (
                InteractionsRequest {
                    model: Some("m".to_string()),
                    background: true,
                    ..Default::default()
                },
                "background_requires_agent",
                "Background mode is only supported for agent interactions.",
            ),
            (
                InteractionsRequest {
                    background: true,
                    stream: true,
                    ..agent()
                },
                "background_conflicts_with_stream",
                "Cannot set both background and stream to true.",
            ),
        ];
        for (request, code, message) in cases {
            assert_eq!(
                refusal(validate_interactions_request(&request)),
                (code.to_string(), message.to_string())
            );
        }
    }

    #[test]
    fn an_empty_input_is_refused_with_its_message() {
        assert_eq!(
            refusal(validate_input(&InteractionsInput::Text("  ".to_string()))),
            (
                "input_cannot_be_empty".to_string(),
                "Input text cannot be empty".to_string()
            )
        );
    }

    #[test]
    fn stop_sequences_are_refused_when_too_many_or_blank() {
        let six: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
        assert_eq!(
            refusal(validate_stop_sequences(&six)),
            (
                "too_many_stop_sequences".to_string(),
                "Maximum 5 stop sequences allowed".to_string()
            )
        );
        assert_eq!(
            refusal(validate_stop_sequences(&[
                "ok".to_string(),
                " ".to_string()
            ])),
            (
                "stop_sequences_cannot_be_empty".to_string(),
                "Stop sequences cannot contain empty strings".to_string()
            )
        );
    }

    #[test]
    fn a_stop_sequence_longer_than_the_bound_is_refused() {
        assert!(validate_stop_sequences(&["s".repeat(1024)]).is_ok());
        let (code, message) = refusal(validate_stop_sequences(&["s".repeat(1025)]));
        assert_eq!(code, "stop_sequence_too_long");
        assert!(message.contains("at most 1024 bytes"), "{message}");
    }

    /// The routing text keeps empty pieces and their spaces, the shape `join(" ")` gave, which a
    /// request's prefix-cache hash depends on.
    #[test]
    fn the_routing_text_joins_each_text_with_one_space() {
        let cases = [
            (serde_json::json!("plain"), "plain"),
            (serde_json::json!({"type": "text", "text": "one"}), "one"),
            (serde_json::json!({"type": "image", "uri": "u"}), ""),
            (
                serde_json::json!([
                    {"type": "text", "text": "a"},
                    {"type": "image", "uri": "u"},
                    {"type": "text"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "b"}
                ]),
                "a  b",
            ),
            (
                serde_json::json!([
                    {"role": "user", "content": "first"},
                    {"role": "model"},
                    {"role": "user", "content": [{"type": "image", "uri": "u"}]},
                    {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}
                ]),
                "first   x y",
            ),
        ];
        for (input, expected) in cases {
            let request = InteractionsRequest {
                input: serde_json::from_value(input.clone()).expect("an input"),
                ..Default::default()
            };
            assert_eq!(request.extract_text_for_routing(), expected, "{input}");
        }
    }

    #[test]
    fn interactions_deserialize_validate_and_is_blank_preserve_full_parity() {
        // Every ASCII byte + Unicode whitespace matches str::trim().is_empty().
        for byte in 0u8..=127 {
            let s = String::from(byte as char);
            assert_eq!(is_blank(&s), s.trim().is_empty(), "ascii byte {byte:#x}");
        }
        for s in [
            "",
            " \t\n\x0B\x0C\r ",
            "\u{00A0}\u{2003}\u{3000}",
            " \u{00A0}x",
            "é",
            "中",
        ] {
            assert_eq!(is_blank(s), s.trim().is_empty(), "{s:?}");
        }

        // Optional keys before required input, camelCase aliases, non-alphabetical unknown order,
        // and explicit null on stream all decode identically across from_str/from_slice/from_value.
        let body = r#"{
            "z_extra": 1,
            "systemInstruction": "be brief",
            "responseFormat": {"type": "object"},
            "responseMimeType": "application/json",
            "stream": null,
            "store": false,
            "background": false,
            "generationConfig": {"temperature": 0.5, "topP": 0.9, "maxOutputTokens": 64},
            "agentConfig": {"type": "dynamic"},
            "responseModalities": ["text"],
            "previousInteractionId": "int_1",
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            "a_extra": "second",
            "z_extra": 2,
            "model": "m",
            "input": "hello"
        }"#;
        let from_str: InteractionsRequest = serde_json::from_str(body).expect("from_str");
        let from_slice: InteractionsRequest =
            serde_json::from_slice(body.as_bytes()).expect("from_slice");
        let val: Value = serde_json::from_str(body).expect("value");
        let from_value: InteractionsRequest = serde_json::from_value(val).expect("from_value");
        assert_eq!(from_str.model.as_deref(), Some("m"));
        assert_eq!(from_str.system_instruction.as_deref(), Some("be brief"));
        assert_eq!(
            from_str.response_mime_type.as_deref(),
            Some("application/json")
        );
        assert!(!from_str.stream);
        assert!(!from_str.store);
        assert!(!from_str.background);
        assert_eq!(from_str.previous_interaction_id.as_deref(), Some("int_1"));
        assert_eq!(from_str.tools.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            from_str
                .generation_config
                .as_ref()
                .and_then(|g| g.max_output_tokens),
            Some(64)
        );
        assert!(from_str.agent_config.is_some());
        assert_eq!(from_str.response_modalities.as_ref().map(Vec::len), Some(1));
        assert_eq!(
            from_str
                .other
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            vec!["z_extra", "a_extra"]
        );
        assert_eq!(from_str.other["z_extra"], serde_json::json!(2));
        assert_eq!(
            serde_json::to_value(&from_str).unwrap(),
            serde_json::to_value(&from_slice).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&from_str).unwrap(),
            serde_json::to_value(&from_value).unwrap()
        );

        // Duplicate field (including alias collision), missing input, store:null, non-map refusals.
        for (bad, needle) in [
            (
                r#"{"model":"m","input":"hi","system_instruction":"a","systemInstruction":"b"}"#,
                "duplicate field `system_instruction`",
            ),
            (
                r#"{"model":"m","model":"n","input":"hi"}"#,
                "duplicate field `model`",
            ),
            (r#"{"model":"m"}"#, "missing field `input`"),
            (
                r#"{"model":"m","input":"hi","store":null}"#,
                "invalid type: null",
            ),
            ("[]", "expected struct InteractionsRequest"),
            (r#"{"model":"m","input":123}"#, INTERACTIONS_INPUT_MISMATCH),
            (r#"{"model":"m","input":{}}"#, INTERACTIONS_INPUT_MISMATCH),
            (
                r#"{"model":"m","input":{"type":"text","text":"a","text":"b"}}"#,
                INTERACTIONS_INPUT_MISMATCH,
            ),
            (
                r#"{"model":"m","input":{"type":"text","type":"image","text":"a"}}"#,
                INTERACTIONS_INPUT_MISMATCH,
            ),
            (
                r#"{"model":"m","input":[{"role":"user","role":"model","content":"hi"}]}"#,
                INTERACTIONS_INPUT_MISMATCH,
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":"a","content":"b"}]}"#,
                INTERACTIONS_INPUT_MISMATCH,
            ),
        ] {
            let err = serde_json::from_str::<InteractionsRequest>(bad)
                .expect_err("must fail")
                .to_string();
            assert!(err.contains(needle), "{bad}: {err}");
        }

        // Integer Content enum tags and duplicate-key Content seq fallback match derived untagged.
        assert!(matches!(
            serde_json::from_str::<InteractionsRequest>(
                r#"{"model":"m","input":{"type":0,"text":"a"}}"#
            )
            .unwrap()
            .input,
            InteractionsInput::Content(Content::Text { text: Some(ref t), .. }) if t == "a"
        ));
        assert!(matches!(
            serde_json::from_str::<InteractionsRequest>(
                r#"{"model":"m","input":[{"type":0,"text":"a"}]}"#
            )
            .unwrap()
            .input,
            InteractionsInput::Contents(ref v) if v.len() == 1
        ));
        let dup_content_seq: InteractionsRequest = serde_json::from_str(
            r#"{"model":"m","input":[{"type":"text","text":"a","text":"b"}]}"#,
        )
        .unwrap();
        assert!(matches!(dup_content_seq.input, InteractionsInput::Turns(ref v) if v.len() == 1));
        assert!(dup_content_seq.validate().is_err());

        // All four InteractionsInput shapes.
        assert!(matches!(
            serde_json::from_str::<InteractionsInput>("[]").unwrap(),
            InteractionsInput::Contents(v) if v.is_empty()
        ));
        assert!(matches!(
            serde_json::from_str::<InteractionsInput>(r#"{"type":"text","text":"a"}"#).unwrap(),
            InteractionsInput::Content(_)
        ));
        assert!(matches!(
            serde_json::from_str::<InteractionsInput>(r#"[{"role":"user","content":"a"}]"#).unwrap(),
            InteractionsInput::Turns(v) if v.len() == 1
        ));
        // Positional single-Content sequences match the derived untagged enum.
        let seq_content: InteractionsRequest =
            serde_json::from_str(r#"{"model":"m","store":false,"input":["text","hello",null]}"#)
                .unwrap();
        assert!(matches!(
            seq_content.input,
            InteractionsInput::Content(Content::Text {
                text: Some(ref s),
                annotations: None,
            }) if s == "hello"
        ));
        assert!(seq_content.validate().is_ok());

        // Validate + ValidateArgs<Args = ()> multi-field collection & skip_on_field_errors.
        fn assert_both<'v_a, T: Validate + ValidateArgs<'v_a, Args = ()>>(req: &T) {
            assert_eq!(req.validate(), req.validate_with_args(()));
        }
        let multi: InteractionsRequest = serde_json::from_str(
            r#"{"input":" ","tools":[{"type":"function","name":""}],"generation_config":{"temperature":9.0}}"#,
        )
        .unwrap();
        assert_both(&multi);
        let errs = multi.validate().expect_err("multi-field must fail");
        let keys: Vec<&str> = errs.errors().keys().map(|k| k.as_ref()).collect();
        for expected in ["input", "tools", "generation_config"] {
            assert!(keys.contains(&expected), "missing {expected}: {keys:?}");
        }
        assert!(
            !keys.contains(&"__all__"),
            "schema must skip on field errors"
        );

        let schema_only: InteractionsRequest = serde_json::from_str(r#"{"input":"hi"}"#).unwrap();
        assert_both(&schema_only);
        assert!(schema_only
            .validate()
            .expect_err("schema error")
            .field_errors()
            .contains_key("__all__"));

        // Minimal Validate regressions without slow tools/generation_config fields.
        let blank_text: InteractionsRequest =
            serde_json::from_str(r#"{"model":"m","input":"   "}"#).unwrap();
        assert_both(&blank_text);
        let blank_errs = blank_text.validate().expect_err("blank text must fail");
        assert_eq!(
            blank_errs.field_errors()["input"][0].code.as_ref(),
            "input_cannot_be_empty"
        );

        for (body, expected_code) in [
            (
                r#"{"agent":"a","background":true,"stream":true,"input":"hi"}"#,
                "background_conflicts_with_stream",
            ),
            (r#"{"agent":"a","input":"hi"}"#, "agent_requires_background"),
            (
                r#"{"model":"m","background":true,"input":"hi"}"#,
                "background_requires_agent",
            ),
            (
                r#"{"model":"m","response_format":{"type":"object"},"input":"hi"}"#,
                "response_mime_type_required",
            ),
            (
                r#"{"model":"m","agent":"a","background":true,"input":"hi"}"#,
                "model_and_agent_mutually_exclusive",
            ),
        ] {
            let req: InteractionsRequest = serde_json::from_str(body).unwrap();
            assert_both(&req);
            let errs = req.validate().expect_err(body);
            assert_eq!(
                errs.field_errors()["__all__"][0].code.as_ref(),
                expected_code,
                "{body}"
            );
        }
    }

    #[test]
    fn routing_text_marks_media_while_extract_text_stays_pure() {
        let make = |input: Value| -> InteractionsRequest {
            InteractionsRequest {
                model: Some("gemini-2.5-flash".to_string()),
                input: serde_json::from_value(input).unwrap(),
                ..Default::default()
            }
        };
        let text = |s: &str| serde_json::json!({"type": "text", "text": s});
        let img_uri = |u: &str| serde_json::json!({"type": "image", "uri": u});
        let img_data = |mime: &str, data: &str| serde_json::json!({"type": "image", "mime_type": mime, "data": data});
        let audio_uri = |u: &str| serde_json::json!({"type": "audio", "uri": u});
        let doc_uri = |u: &str| serde_json::json!({"type": "document", "uri": u});
        let video_uri = |u: &str| serde_json::json!({"type": "video", "uri": u});

        // Pure text across every InteractionsInput form keeps exact parity with
        // extract_text_for_routing, including empty text pieces, content-less
        // turns, and non-media tool/thought blocks.
        for pure_input in [
            serde_json::json!("plain text"),
            text("single content"),
            serde_json::json!([text("a"), {"type": "text"}, text(""), text("b")]),
            serde_json::json!([
                {"role": "user", "content": "first"},
                {"role": "model"},
                {"role": "user", "content": [
                    text("x"),
                    {"type": "thought", "signature": "sig_1", "summary": [{"type": "text", "text": "thinking"}]},
                    {"type": "function_call", "id": "c1", "name": "f", "arguments": {"a": 1}},
                    {"type": "function_result", "call_id": "c1", "result": {"temp": 72}},
                    {"type": "mcp_server_tool_result", "call_id": "c2", "result": "ok"},
                    text("y")
                ]}
            ]),
        ] {
            let req = make(pure_input);
            assert_eq!(req.routing_text(), req.extract_text_for_routing());
        }

        // Single Content::Image: extract_text_for_routing stays empty; routing_text is one 256-char marker.
        let single_a = make(img_uri("https://example.com/a.png"));
        let single_b = make(img_uri("https://example.com/b.png"));
        assert_eq!(single_a.extract_text_for_routing(), "");
        let key_a = single_a.routing_text();
        let key_b = single_b.routing_text();
        assert_eq!(key_a.len(), 256);
        assert_eq!(key_a, key_a[..16].repeat(16));
        assert_ne!(key_a, key_b);

        // Text around media and media before text preserve slot order and single-space separation.
        let wrapped = make(serde_json::json!([
            text("describe this"),
            img_uri("https://example.com/a.png"),
            text("describe this")
        ]));
        assert_eq!(
            wrapped.extract_text_for_routing(),
            "describe this describe this"
        );
        let wrapped_key = wrapped.routing_text();
        assert!(
            wrapped_key.starts_with("describe this ") && wrapped_key.ends_with(" describe this")
        );
        assert_eq!(wrapped_key.len(), 14 + 256 + 14);

        let leading_media = make(serde_json::json!([
            img_uri("https://example.com/a.png"),
            text("after")
        ]));
        assert_eq!(leading_media.extract_text_for_routing(), "after");
        let leading_key = leading_media.routing_text();
        assert!(leading_key.starts_with(&key_a) && leading_key.ends_with(" after"));
        assert_eq!(leading_key.len(), 256 + 6);

        // Multi-turn Turns preserve earlier key as a prefix on follow-up turns.
        let turn1 = make(serde_json::json!([
            {"role": "user", "content": [text("inspect"), img_uri("https://example.com/a.png")]}
        ]));
        let turn2 = make(serde_json::json!([
            {"role": "user", "content": [text("inspect"), img_uri("https://example.com/a.png")]},
            {"role": "model", "content": "It is a chart."},
            {"role": "user", "content": "Which bar is tallest?"}
        ]));
        assert!(turn2.routing_text().starts_with(&turn1.routing_text()));

        // Cross-variant distinctness: identical payload across every marked variant never collides.
        let shared = "https://example.com/same";
        let variant_keys = [
            make(img_uri(shared)).routing_text(),
            make(serde_json::json!({"type": "image", "data": shared})).routing_text(),
            make(audio_uri(shared)).routing_text(),
            make(doc_uri(shared)).routing_text(),
            make(video_uri(shared)).routing_text(),
            make(serde_json::json!({
                "type": "thought",
                "summary": [{"type": "image", "uri": shared}]
            }))
            .routing_text(),
            make(serde_json::json!({
                "type": "function_result",
                "call_id": "c1",
                "result": {"type": "image", "uri": shared}
            }))
            .routing_text(),
            make(serde_json::json!({
                "type": "mcp_server_tool_result",
                "call_id": "c1",
                "result": {"type": "image", "uri": shared}
            }))
            .routing_text(),
        ];
        for i in 0..variant_keys.len() {
            assert_eq!(variant_keys[i].len(), 256, "variant {i}");
            for j in (i + 1)..variant_keys.len() {
                assert_ne!(
                    variant_keys[i], variant_keys[j],
                    "variants {i} and {j} must not collide"
                );
            }
        }

        // Metadata fields diverge on Image, Audio, Document, and Video.
        assert_ne!(
            make(img_data("image/png", "AAAA")).routing_text(),
            make(img_data("image/jpeg", "AAAA")).routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "image", "uri": shared, "resolution": "low"}))
                .routing_text(),
            make(serde_json::json!({"type": "image", "uri": shared, "resolution": "high"}))
                .routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "audio", "uri": shared, "mime_type": "audio/wav"}))
                .routing_text(),
            make(serde_json::json!({"type": "audio", "uri": shared, "mime_type": "audio/mp3"}))
                .routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "audio", "uri": shared, "channels": 1})).routing_text(),
            make(serde_json::json!({"type": "audio", "uri": shared, "channels": 2})).routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "audio", "uri": shared, "sample_rate": 16000}))
                .routing_text(),
            make(serde_json::json!({"type": "audio", "uri": shared, "sample_rate": 48000}))
                .routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "document", "data": "JVBERi0xAAAA"})).routing_text(),
            make(serde_json::json!({"type": "document", "data": "JVBERi0xBBBB"})).routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "document", "uri": shared, "mime_type": "application/pdf"}))
                .routing_text(),
            make(doc_uri(shared)).routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "video", "uri": shared, "resolution": "low"}))
                .routing_text(),
            make(serde_json::json!({"type": "video", "uri": shared, "resolution": "ultra_high"}))
                .routing_text()
        );
        assert_ne!(
            make(serde_json::json!({"type": "video", "uri": shared, "name": "clip-a"}))
                .routing_text(),
            make(serde_json::json!({"type": "video", "uri": shared, "name": "clip-b"}))
                .routing_text()
        );
        // Video processing JSON is order-independent yet diverges on changed values.
        assert_eq!(
            make(serde_json::json!({
                "type": "video",
                "uri": shared,
                "processing": {"fps": 2.0, "start_offset": "10s"}
            }))
            .routing_text(),
            make(serde_json::json!({
                "type": "video",
                "uri": shared,
                "processing": {"start_offset": "10s", "fps": 2.0}
            }))
            .routing_text()
        );
        assert_ne!(
            make(serde_json::json!({
                "type": "video",
                "uri": shared,
                "processing": {"fps": 2.0, "start_offset": "10s"}
            }))
            .routing_text(),
            make(serde_json::json!({
                "type": "video",
                "uri": shared,
                "processing": {"fps": 4.0, "start_offset": "10s"}
            }))
            .routing_text()
        );

        // >1024B sampling sensitivity at head, middle, and tail, plus metadata
        // non-starvation when name/processing/uri are oversized.
        let mut base = vec![b'A'; 1 << 20];
        let payload_base = String::from_utf8(base.clone()).unwrap();
        base[0] = b'H';
        let payload_head = String::from_utf8(base.clone()).unwrap();
        base[0] = b'A';
        let mid = base.len() / 2;
        base[mid] = b'M';
        let payload_mid = String::from_utf8(base.clone()).unwrap();
        base[mid] = b'A';
        *base.last_mut().unwrap() = b'T';
        let payload_tail = String::from_utf8(base).unwrap();

        let base_key = make(img_data("image/png", &payload_base)).routing_text();
        assert_ne!(
            base_key,
            make(img_data("image/png", &payload_head)).routing_text()
        );
        assert_ne!(
            base_key,
            make(img_data("image/png", &payload_mid)).routing_text()
        );
        assert_ne!(
            base_key,
            make(img_data("image/png", &payload_tail)).routing_text()
        );

        let long_name = "n".repeat(4000);
        let long_uri = format!("https://example.com/{}", "u".repeat(4000));
        let big_processing = serde_json::json!({"blob": "p".repeat(4000), "fps": 2.0});
        assert_ne!(
            make(serde_json::json!({
                "type": "video",
                "name": long_name,
                "uri": long_uri,
                "processing": big_processing,
                "data": payload_base
            }))
            .routing_text(),
            make(serde_json::json!({
                "type": "video",
                "name": long_name,
                "uri": long_uri,
                "processing": big_processing,
                "data": payload_tail
            }))
            .routing_text()
        );

        // Nested FunctionResult and McpServerToolResult media in array and `items`
        // shapes diverge on media changes and stay order-independent on JSON keys.
        for kind in ["function_result", "mcp_server_tool_result"] {
            let array_req = |u: &str| {
                make(serde_json::json!([
                    text("tool turn"),
                    {
                        "type": kind,
                        "call_id": "c1",
                        "result": [
                            {"type": "text", "text": "caption"},
                            {"type": "document", "uri": u, "mime_type": "application/pdf"}
                        ]
                    }
                ]))
            };
            assert_eq!(
                array_req("https://example.com/1.pdf").extract_text_for_routing(),
                "tool turn"
            );
            assert_ne!(
                array_req("https://example.com/1.pdf").routing_text(),
                array_req("https://example.com/2.pdf").routing_text()
            );

            let items_req = |obj: Value| {
                make(serde_json::json!([
                    text("tool turn"),
                    {"type": kind, "call_id": "c1", "result": {"items": [obj]}}
                ]))
            };
            assert_eq!(
                items_req(
                    serde_json::json!({"type": "audio", "uri": "u1", "mime_type": "audio/wav"})
                )
                .routing_text(),
                items_req(
                    serde_json::json!({"mime_type": "audio/wav", "uri": "u1", "type": "audio"})
                )
                .routing_text()
            );
            assert_ne!(
                items_req(serde_json::json!({"type": "audio", "uri": "u1"})).routing_text(),
                items_req(serde_json::json!({"type": "audio", "uri": "u2"})).routing_text()
            );
            assert_ne!(
                items_req(
                    serde_json::json!({"type": "audio", "uri": "u1", "mime_type": "audio/wav"})
                )
                .routing_text(),
                items_req(
                    serde_json::json!({"type": "audio", "uri": "u1", "mime_type": "audio/mp3"})
                )
                .routing_text()
            );
            assert_ne!(
                items_req(serde_json::json!({"type": "image", "uri": "u1"})).routing_text(),
                items_req(serde_json::json!({"type": "document", "uri": "u1"})).routing_text()
            );
        }

        // 32-marker cap: 32nd image still parts two keys, 33rd does not, and
        // appending a later turn keeps the earlier key as a prefix.
        let forty = |changed: usize| -> Vec<Value> {
            (0..40)
                .map(|i| img_uri(&format!("https://example.com/cap-{i}-{}.png", i == changed)))
                .collect()
        };
        assert_ne!(
            make(serde_json::json!(forty(31))).routing_text(),
            make(serde_json::json!(forty(40))).routing_text()
        );
        assert_eq!(
            make(serde_json::json!(forty(32))).routing_text(),
            make(serde_json::json!(forty(40))).routing_text()
        );
        let turns_40 = serde_json::json!([
            {"role": "user", "content": forty(40)}
        ]);
        let turns_next = serde_json::json!([
            {"role": "user", "content": forty(40)},
            {"role": "user", "content": [text("follow up"), img_uri("https://example.com/turn2.png")]}
        ]);
        assert!(make(turns_next)
            .routing_text()
            .starts_with(&make(turns_40).routing_text()));

        // Multi-turn entries starting with media or tool-result media share the
        // same separator count as text-only turns (no spurious double space),
        // and leading empty text in `Contents` preserves its leading space.
        let follow_up_img = make(serde_json::json!([
            {"role": "user", "content": "describe this"},
            {"role": "user", "content": [img_uri("https://example.com/a.png")]}
        ]))
        .routing_text();
        assert!(follow_up_img.starts_with("describe this "));
        assert!(!follow_up_img.starts_with("describe this  "));
        assert_eq!(follow_up_img.len(), "describe this ".len() + 256);

        let tool_loop_img = make(serde_json::json!([
            {"role": "user", "content": "plot chart"},
            {"role": "model", "content": [{"type": "function_call", "id": "c1", "name": "plot", "arguments": {}}]},
            {"role": "user", "content": [{"type": "function_result", "call_id": "c1", "result": {"type": "image", "uri": "https://example.com/c.png"}}]}
        ]))
        .routing_text();
        assert!(tool_loop_img.starts_with("plot chart  "));
        assert!(!tool_loop_img.starts_with("plot chart   "));
        assert_eq!(tool_loop_img.len(), "plot chart  ".len() + 256);

        let leading_empty = make(serde_json::json!([
            text(""),
            img_uri("https://example.com/a.png"),
            text("after")
        ]))
        .routing_text();
        assert!(leading_empty.starts_with(' '));
        assert!(leading_empty.ends_with(" after"));
        assert_eq!(leading_empty.len(), 1 + 256 + " after".len());

        // Plain business JSON objects sharing a media type name without non-blank
        // `data` or `uri` must not consume marker budget and hide real media.
        let non_media_records: Vec<Value> = (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    serde_json::json!({"type": "document", "count": i})
                } else {
                    serde_json::json!({"type": "document", "uri": "   ", "count": i})
                }
            })
            .collect();
        let with_noise_and_real_a = make(serde_json::json!([
            {"type": "function_result", "call_id": "c1", "result": {"items": non_media_records}},
            img_uri("https://example.com/real-a.png")
        ]));
        let with_noise_and_real_b = make(serde_json::json!([
            {"type": "function_result", "call_id": "c1", "result": {"items": non_media_records}},
            img_uri("https://example.com/real-b.png")
        ]));
        assert_eq!(with_noise_and_real_a.routing_text().len(), 256);
        assert_ne!(
            with_noise_and_real_a.routing_text(),
            with_noise_and_real_b.routing_text()
        );

        // Payloadless thought-summary images must not consume marker slots and hide
        // later real media, while non-blank thought images still emit markers.
        let empty_thought_images: Vec<Value> = (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    serde_json::json!({"type": "image"})
                } else {
                    serde_json::json!({"type": "image", "uri": "  ", "data": "\t"})
                }
            })
            .collect();
        let thought_noise_a = make(serde_json::json!([
            {"type": "thought", "summary": empty_thought_images},
            img_uri("https://example.com/after-thought-a.png")
        ]));
        let thought_noise_b = make(serde_json::json!([
            {"type": "thought", "summary": empty_thought_images},
            img_uri("https://example.com/after-thought-b.png")
        ]));
        assert_eq!(thought_noise_a.routing_text().len(), 256);
        assert_ne!(
            thought_noise_a.routing_text(),
            thought_noise_b.routing_text()
        );

        // Tool-result media with many or oversized extra fields still reserves
        // digest budget for its primary uri/data payload.
        let mut bloated_a = Map::new();
        bloated_a.insert("type".to_string(), serde_json::json!("image"));
        bloated_a.insert(
            "uri".to_string(),
            serde_json::json!("https://example.com/tool-a.png"),
        );
        for i in 0..126 {
            bloated_a.insert(format!("extra_{i:03}"), serde_json::json!(i));
        }
        let mut bloated_b = bloated_a.clone();
        bloated_b.insert(
            "uri".to_string(),
            serde_json::json!("https://example.com/tool-b.png"),
        );
        for kind in ["function_result", "mcp_server_tool_result"] {
            assert_ne!(
                make(serde_json::json!({
                    "type": kind,
                    "call_id": "c1",
                    "result": Value::Object(bloated_a.clone())
                }))
                .routing_text(),
                make(serde_json::json!({
                    "type": kind,
                    "call_id": "c1",
                    "result": Value::Object(bloated_b.clone())
                }))
                .routing_text()
            );
            assert_ne!(
                make(serde_json::json!({
                    "type": kind,
                    "call_id": "c1",
                    "result": {
                        "type": "image",
                        "caption": "x".repeat(4000),
                        "data": payload_base
                    }
                }))
                .routing_text(),
                make(serde_json::json!({
                    "type": kind,
                    "call_id": "c1",
                    "result": {
                        "type": "image",
                        "caption": "x".repeat(4000),
                        "data": payload_tail
                    }
                }))
                .routing_text()
            );
        }
    }
}
