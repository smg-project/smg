//! Outbound proxy body construction for typed requests.
//!
//! Serializes the typed request straight to bytes and edits the top-level
//! object as borrowed [`RawValue`] slices, so token-heavy payloads
//! (`input_ids`, messages) are never materialized as a `serde_json::Value`
//! tree. The DP-aware rank and the PD router's bootstrap, rank and KV-handoff
//! fields are inserted the same way (see [`RawBody`]). Only a body the raw
//! editor cannot parse (in practice: a non-object) takes the `Value` path,
//! whose bytes every raw edit reproduces.

use std::{borrow::Cow, ops::Range};

use serde::{
    de::{self, MapAccess, Visitor},
    ser::SerializeMap,
    Deserialize, Deserializer, Serialize, Serializer,
};
use serde_json::value::{to_raw_value, RawValue};
use smg_worker::identity::{basic::Worker, error::WorkerError};

use crate::routers::common::{
    request_to_value, serialize_json_sized,
    sglang_fields::{
        is_stripped_sglang_default, may_carry_stripped_sglang_default, strip_default_sglang_fields,
        SGLANG_FIELDS,
    },
};

#[derive(Debug)]
pub(crate) enum RequestBodyError {
    ThinkingBudget(String),
    Serialize(serde_json::Error),
    Prepare(WorkerError),
}

/// The field the built-in [`Worker::prepare_request`] adds for a DP-aware
/// worker.
const DATA_PARALLEL_RANK: &str = "data_parallel_rank";

/// Serialize a typed request into the exact bytes the `Value`-mediated
/// pipeline (`to_value` → model rewrite → `prepare_request` → strip →
/// `to_vec`) produces.
pub(crate) fn serialize_request_body<T: Serialize>(
    typed_req: &T,
    canonical_model: Option<&str>,
    worker: &dyn Worker,
    raw_len: Option<usize>,
) -> Result<Vec<u8>, RequestBodyError> {
    serialize_request_body_impl(typed_req, canonical_model, worker, raw_len, true)
}

/// Preserve explicitly supplied backend fields while applying model aliases
/// and worker preparation. Decisions and SystemOne extensions have no shared defaults.
pub(crate) fn serialize_request_body_preserving_fields<T: Serialize>(
    typed_req: &T,
    canonical_model: Option<&str>,
    worker: &dyn Worker,
    raw_len: Option<usize>,
) -> Result<Vec<u8>, RequestBodyError> {
    serialize_request_body_impl(typed_req, canonical_model, worker, raw_len, false)
}

fn serialize_request_body_impl<T: Serialize>(
    typed_req: &T,
    canonical_model: Option<&str>,
    worker: &dyn Worker,
    raw_len: Option<usize>,
    strip_defaults: bool,
) -> Result<Vec<u8>, RequestBodyError> {
    let mut bytes =
        serialize_json_sized(typed_req, raw_len).map_err(RequestBodyError::Serialize)?;

    // With no alias only the strip and the worker's edit can change an
    // object: a body the strip would leave alone goes out unparsed, with the
    // DP rank, where that is the worker's edit, laid as its last field. An
    // alias beside that rank goes over the old id in the same buffer.
    let rank = worker
        .dp_rank()
        .filter(|_| worker.uses_builtin_prepare_request());
    if (canonical_model.is_none() || rank.is_some())
        && bytes.first() == Some(&b'{')
        && !(strip_defaults && may_carry_stripped_sglang_default(&bytes))
    {
        if canonical_model.is_none() && !worker.mutates_request() {
            return Ok(bytes);
        }
        if let Some(rank) = rank {
            let first_pass_len = bytes.len();
            if append_last_field(&mut bytes, DATA_PARALLEL_RANK, rank)? {
                let Some(model) = canonical_model else {
                    return Ok(bytes);
                };
                let model = to_raw_value(model).map_err(RequestBodyError::Serialize)?;
                let range = RawBody::parse(&bytes)
                    .ok()
                    .and_then(|body| body.model_range(&bytes, &model));
                if let Some(range) = range {
                    bytes.splice(range, model.get().bytes());
                    return Ok(bytes);
                }
                // No model value to lay over in place: the rank comes off
                // again and the raw editor takes the body as it was.
                bytes.truncate(first_pass_len - 1);
                bytes.push(b'}');
            }
        }
    }

    // A body the raw editor cannot parse (in practice: non-objects) takes
    // the Value pipeline rather than skipping the hooks.
    let Ok(mut body) = RawBody::parse(&bytes) else {
        return value_request_body(typed_req, canonical_model, worker, raw_len, strip_defaults);
    };
    // Edits only swap the model id, append the DP rank, or strip fields, so
    // the first pass plus the two inserted values bounds the reserialization.
    let mut extra = 0;
    // `Worker::prepare_request` on the raw slices, for the built-in edit
    // (`Worker::uses_builtin_prepare_request`): the DP rank goes in before
    // the strip, the order the Value pipeline runs, so the wire bytes are
    // the same. A worker with its own `prepare_request` keeps the Value
    // pipeline so its edits and errors still apply.
    if worker.mutates_request() {
        let rank = match worker.dp_rank() {
            Some(rank) if worker.uses_builtin_prepare_request() => rank,
            _ => {
                return value_request_body(
                    typed_req,
                    canonical_model,
                    worker,
                    raw_len,
                    strip_defaults,
                )
            }
        };
        let rank = to_raw_value(&rank).map_err(RequestBodyError::Serialize)?;
        extra += DATA_PARALLEL_RANK.len() + rank.get().len() + 4;
        body.insert(DATA_PARALLEL_RANK, rank);
    }
    if strip_defaults {
        body.strip_default_sglang_fields();
    }
    // The model swap goes last: it replaces, in place, the value of a field
    // neither edit above touches, so the bytes are those of the Value
    // pipeline, which swaps first. Where it is the only edit, the canonical
    // id is laid over the old one in the first pass's own buffer, whose
    // slack takes a longer id, instead of the whole body being written again.
    if let Some(model) = canonical_model {
        let model = to_raw_value(model).map_err(RequestBodyError::Serialize)?;
        if !body.mutated() {
            if let Some(range) = body.model_range(&bytes, &model) {
                drop(body);
                bytes.splice(range, model.get().bytes());
                return Ok(bytes);
            }
        }
        extra += model.get().len();
        body.set_model(model);
    }
    if body.mutated() {
        let mut out = Vec::with_capacity(bytes.len() + extra);
        serde_json::to_writer(&mut out, &body).map_err(RequestBodyError::Serialize)?;
        Ok(out)
    } else {
        Ok(bytes)
    }
}

/// Lay `"name":value` as the last field of `body`, a compact JSON object:
/// the bytes [`RawBody`] writes when it appends that field, written in the
/// buffer's own slack. Answers `false` and leaves `body` as it is where it
/// holds no field or `name` appears anywhere in it, so the raw editor decides
/// whether the field already stands. `name` needs no escaping.
fn append_last_field(
    body: &mut Vec<u8>,
    name: &str,
    value: usize,
) -> Result<bool, RequestBodyError> {
    if body.len() < 3
        || body.last() != Some(&b'}')
        || memchr::memmem::find(body, name.as_bytes()).is_some()
    {
        return Ok(false);
    }
    body.pop();
    body.extend_from_slice(b",\"");
    body.extend_from_slice(name.as_bytes());
    body.extend_from_slice(b"\":");
    serde_json::to_writer(&mut *body, &value).map_err(RequestBodyError::Serialize)?;
    body.push(b'}');
    Ok(true)
}

/// The member a stream's worker is asked for its usage frame by.
const STREAM_OPTIONS: &str = "stream_options";

/// Asks the worker of `body`, a streamed chat or completions request as
/// its serialized object, for the stream's usage frame: the member
/// `stream_options.include_usage` set to `true`. Answers whether the
/// gateway wrote it: a request that asks for the frame itself is left.
///
/// A body that names no `stream_options` takes the member as its last
/// field, in the buffer's own slack. Any other body is read by the raw
/// editor, which rewrites that one member ([`RawBody::ask_usage_frame`]).
pub(crate) fn ask_usage_frame(body: &mut Vec<u8>) -> serde_json::Result<bool> {
    const LAST: &[u8] = br#","stream_options":{"include_usage":true}}"#;
    let named = memchr::memmem::find(body, STREAM_OPTIONS.as_bytes()).is_some();
    if !named && body.len() >= 3 && body.last() == Some(&b'}') {
        body.pop();
        body.extend_from_slice(LAST);
        return Ok(true);
    }
    let asked = {
        let mut raw = RawBody::parse(body)?;
        if !raw.ask_usage_frame()? {
            return Ok(false);
        }
        raw.to_bytes(Some(body.len() + LAST.len()))?
    };
    *body = asked;
    Ok(true)
}

/// The `Value` pipeline, kept for bodies [`RawBody`] cannot parse and for a
/// worker whose `prepare_request` is not the built-in DP-rank edit.
fn value_request_body<T: Serialize>(
    typed_req: &T,
    canonical_model: Option<&str>,
    worker: &dyn Worker,
    raw_len: Option<usize>,
    strip_defaults: bool,
) -> Result<Vec<u8>, RequestBodyError> {
    let mut json_val = request_to_value(typed_req, raw_len).map_err(RequestBodyError::Serialize)?;
    if let Some(canonical_model) = canonical_model {
        super::set_request_model(&mut json_val, canonical_model);
    }
    let mut json_val = worker
        .prepare_request(json_val)
        .map_err(RequestBodyError::Prepare)?;
    if strip_defaults {
        strip_default_sglang_fields(&mut json_val);
    }
    serialize_json_sized(&json_val, raw_len).map_err(RequestBodyError::Serialize)
}

/// Top-level fields of a serialized JSON object; values stay borrowed raw
/// JSON until an edit replaces one.
///
/// Every edit does what the same edit does to a `serde_json::Map` under
/// `preserve_order`: [`Self::insert`] replaces in place or appends,
/// [`Self::remove`] swap-removes (the last field moves into the freed slot).
/// A body built here is therefore byte-identical to one built through a
/// `Value`, which the tests use as the oracle. Cloning copies the pointers
/// to the borrowed names and slices, not the payload; only an owned entry
/// (a value an edit already replaced, such as the model rewrite, or a name
/// the parser had to unescape) is copied, which is what the PD router's two
/// sides need.
#[derive(Clone)]
pub(crate) struct RawBody<'a> {
    fields: Vec<(Cow<'a, str>, Cow<'a, RawValue>)>,
    mutated: bool,
}

impl<'a> RawBody<'a> {
    /// Parse the top level of a JSON object; anything else is an error.
    pub(crate) fn parse(bytes: &'a [u8]) -> serde_json::Result<Self> {
        serde_json::from_slice(bytes)
    }

    /// Whether an edit changed the body since it was parsed. A body that
    /// did not change can go out as the bytes it was parsed from.
    pub(crate) fn mutated(&self) -> bool {
        self.mutated
    }

    /// The raw JSON of a top-level field.
    pub(crate) fn get(&self, name: &str) -> Option<&RawValue> {
        self.fields
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, value)| value.as_ref())
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.fields.iter().any(|(field, _)| field == name)
    }

    /// Mirrors [`super::set_request_model`]: only replaces an existing
    /// field. A body that already names the canonical model is left as it
    /// was parsed.
    pub(crate) fn set_model(&mut self, canonical_model: Box<RawValue>) {
        if let Some((_, value)) = self.fields.iter_mut().find(|(name, _)| name == "model") {
            if value.get() != canonical_model.get() {
                *value = Cow::Owned(canonical_model);
                self.mutated = true;
            }
        }
    }

    /// The bytes [`Self::set_model`] would replace with `canonical_model`,
    /// as a range of `bytes`, the buffer the body was parsed from: `None`
    /// where the body names no model, already names that one, or holds a
    /// model value that is not a slice of `bytes`.
    fn model_range(&self, bytes: &[u8], canonical_model: &RawValue) -> Option<Range<usize>> {
        let (_, value) = self.fields.iter().find(|(name, _)| name == "model")?;
        let old = value.get();
        if old == canonical_model.get() {
            return None;
        }
        let start = old.as_ptr().addr().checked_sub(bytes.as_ptr().addr())?;
        let end = start.checked_add(old.len())?;
        (end <= bytes.len()).then_some(start..end)
    }

    /// `serde_json::Map::insert` under `preserve_order`: an existing field
    /// keeps its position, a new one goes last. A value equal to the one
    /// present changes nothing, so the body stays unmutated. `name` outlives
    /// the body (a constant, as every caller's is) and is kept as it is.
    pub(crate) fn insert(&mut self, name: &'a str, value: Box<RawValue>) {
        match self.fields.iter_mut().find(|(field, _)| field == name) {
            Some((_, slot)) => {
                if slot.get() == value.get() {
                    return;
                }
                *slot = Cow::Owned(value);
            }
            None => self.fields.push((Cow::Borrowed(name), Cow::Owned(value))),
        }
        self.mutated = true;
    }

    /// `serde_json::Map::remove` under `preserve_order`: the last field moves
    /// into the removed one's slot. Returns whether the field was present.
    pub(crate) fn remove(&mut self, name: &str) -> bool {
        match self.fields.iter().position(|(field, _)| field == name) {
            Some(index) => {
                self.fields.swap_remove(index);
                self.mutated = true;
                true
            }
            None => false,
        }
    }

    /// Mirrors [`strip_default_sglang_fields`], including the swap-remove
    /// ordering of `serde_json::Map::remove` under `preserve_order`.
    pub(crate) fn strip_default_sglang_fields(&mut self) {
        for field in SGLANG_FIELDS {
            let index = self.fields.iter().position(|(name, value)| {
                name == field && is_stripped_sglang_default(field, value.get())
            });
            if let Some(index) = index {
                self.fields.swap_remove(index);
                self.mutated = true;
            }
        }
    }

    /// Sets `stream_options.include_usage` to `true` where the request does
    /// not ask for its stream's usage frame itself, and answers whether it
    /// did so. The client's other stream options stay, but for
    /// `continuous_usage_stats`: beside the frame the gateway asked for it
    /// would put usage on every chunk, which that client did not read.
    pub(crate) fn ask_usage_frame(&mut self) -> serde_json::Result<bool> {
        let stated = self.get(STREAM_OPTIONS).map(RawValue::get);
        let stated = stated.map(serde_json::from_str::<Option<serde_json::Map<String, _>>>);
        let mut options = stated.transpose()?.flatten().unwrap_or_default();
        let asks = |asked: &serde_json::Value| asked.as_bool() == Some(true);
        if options.get("include_usage").is_some_and(asks) {
            return Ok(false);
        }
        options.insert("include_usage".to_owned(), true.into());
        options.remove("continuous_usage_stats");
        self.insert(STREAM_OPTIONS, to_raw_value(&options)?);
        Ok(true)
    }

    /// The wire bytes, into a buffer pre-sized from the incoming request
    /// length (see [`serialize_json_sized`]).
    pub(crate) fn to_bytes(&self, raw_len: Option<usize>) -> serde_json::Result<Vec<u8>> {
        serialize_json_sized(self, raw_len)
    }
}

/// A top-level field's name: borrowed from the body's bytes where the
/// parser lends them (a name without an escape, as every field a typed
/// request declares is), owned where it had to unescape one (a client's key
/// kept in a flattened `other` map can carry an escape).
struct FieldName<'a>(Cow<'a, str>);

impl<'de> Deserialize<'de> for FieldName<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FieldNameVisitor;

        impl<'de> Visitor<'de> for FieldNameVisitor {
            type Value = FieldName<'de>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a field name")
            }

            fn visit_borrowed_str<E: de::Error>(self, name: &'de str) -> Result<Self::Value, E> {
                Ok(FieldName(Cow::Borrowed(name)))
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<Self::Value, E> {
                Ok(FieldName(Cow::Owned(name.to_owned())))
            }

            fn visit_string<E: de::Error>(self, name: String) -> Result<Self::Value, E> {
                Ok(FieldName(Cow::Owned(name)))
            }
        }

        deserializer.deserialize_str(FieldNameVisitor)
    }
}

impl<'de> Deserialize<'de> for RawBody<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct RawBodyVisitor;

        impl<'de> Visitor<'de> for RawBodyVisitor {
            type Value = RawBody<'de>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut fields = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((FieldName(name), value)) =
                    map.next_entry::<FieldName<'de>, &'de RawValue>()?
                {
                    fields.push((name, Cow::Borrowed(value)));
                }
                Ok(RawBody {
                    fields,
                    mutated: false,
                })
            }
        }

        deserializer.deserialize_map(RawBodyVisitor)
    }
}

impl Serialize for RawBody<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.fields.len()))?;
        for (name, value) in &self.fields {
            map.serialize_entry(name, value.as_ref())?;
        }
        map.end()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/request_body/tests.rs"]
mod tests;
