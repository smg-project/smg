pub trait Normalizable {
    fn normalize(&mut self) {
        // Default: no-op
    }
}

#[cfg(feature = "axum")]
use std::borrow::Cow;

#[cfg(feature = "axum")]
use axum::{
    body::{Body, Bytes},
    extract::{
        path::ErrorKind,
        rejection::{
            BytesRejection, FailedToBufferBody, JsonRejection, PathRejection, QueryRejection,
        },
        FromRequest, FromRequestParts, Path, Query, Request,
    },
    http::{
        header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE},
        request::Parts,
        HeaderValue, StatusCode,
    },
    response::{IntoResponse, Response},
    BoxError, Json,
};
#[cfg(feature = "axum")]
use serde::de::{DeserializeOwned, MapAccess, SeqAccess, Visitor};
#[cfg(feature = "axum")]
use serde_json::{json, map::Entry, Map, Value};
#[cfg(feature = "axum")]
use validator::{Validate, ValidationError, ValidationErrors, ValidationErrorsKind};

#[cfg(feature = "axum")]
pub use crate::chat::{ChatIngressResolver, ChatModelResolution};
#[cfg(feature = "axum")]
use crate::{common::FIELD_PARAM, strict_value::StrictValue};

/// A JSON extractor that automatically validates and normalizes the request body
///
/// This extractor deserializes the request body and automatically calls `.validate()`
/// on types that implement the `Validate` trait. If validation fails, it returns
/// a 400 Bad Request with detailed error information.
///
/// # Example
///
/// ```rust,ignore
/// async fn create_chat(
///     ValidatedJson(request): ValidatedJson<ChatCompletionRequest>,
/// ) -> Response {
///     // request is guaranteed to be valid here
///     process_request(request).await
/// }
/// ```
#[cfg(feature = "axum")]
pub struct ValidatedJson<T>(pub T);

#[cfg(feature = "axum")]
#[derive(Debug)]
pub struct ValueBody(pub Value);

#[cfg(feature = "axum")]
impl<'de> serde::Deserialize<'de> for ValueBody {
    #[inline]
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(BodyVisitor).map(ValueBody)
    }
}

#[cfg(feature = "axum")]
struct BodyVisitor;

#[cfg(feature = "axum")]
struct BodyFirstKeySeed;

#[cfg(feature = "axum")]
impl<'de> serde::de::DeserializeSeed<'de> for BodyFirstKeySeed {
    type Value = String;

    #[inline]
    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        <String as serde::Deserialize>::deserialize(deserializer)
    }
}

#[cfg(feature = "axum")]
struct BodyNextKeySeed;

#[cfg(feature = "axum")]
impl<'de> serde::de::DeserializeSeed<'de> for BodyNextKeySeed {
    type Value = String;

    #[inline(never)]
    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        <String as serde::Deserialize>::deserialize(deserializer)
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn duplicate_body_field<E: serde::de::Error>(key: &str) -> E {
    E::custom(format_args!("duplicate field `{key}`"))
}

#[cfg(feature = "axum")]
#[inline(never)]
fn read_metadata_value<'de, A: MapAccess<'de>>(entries: &mut A) -> Result<Value, A::Error> {
    entries.next_value()
}

#[cfg(feature = "axum")]
#[inline]
fn read_body_entry<'de, A: MapAccess<'de>>(key: &str, entries: &mut A) -> Result<Value, A::Error> {
    if key == "metadata" {
        read_metadata_value(entries)
    } else {
        entries.next_value_seed(StrictValue)
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn read_nonempty_body_map_more<'de, A: MapAccess<'de>>(
    e0: (String, Value),
    e1: (String, Value),
    e2: (String, Value),
    k3: String,
    entries: &mut A,
) -> Result<Map<String, Value>, A::Error> {
    if k3 == e0.0 || k3 == e1.0 || k3 == e2.0 {
        return Err(duplicate_body_field(&k3));
    }
    let v3 = read_body_entry(&k3, entries)?;
    let next = entries.next_key_seed(BodyNextKeySeed)?;
    let cap = if next.is_some() {
        entries
            .size_hint()
            .unwrap_or(3)
            .min(128)
            .saturating_add(5)
            .max(8)
    } else {
        4
    };
    let mut fields = Map::with_capacity(cap);
    fields.insert(e0.0, e0.1);
    fields.insert(e1.0, e1.1);
    fields.insert(e2.0, e2.1);
    fields.insert(k3, v3);
    let Some(mut key) = next else {
        return Ok(fields);
    };
    loop {
        let slot = match fields.entry(key) {
            Entry::Occupied(slot) => return Err(duplicate_body_field(slot.key())),
            Entry::Vacant(slot) => slot,
        };
        let value = read_body_entry(slot.key().as_str(), entries)?;
        slot.insert(value);
        match entries.next_key_seed(BodyNextKeySeed)? {
            Some(k) => key = k,
            None => return Ok(fields),
        }
    }
}

#[cfg(feature = "axum")]
#[inline(never)]
fn read_nonempty_body_map<'de, A: MapAccess<'de>>(
    k0: String,
    entries: &mut A,
) -> Result<Map<String, Value>, A::Error> {
    let v0 = read_body_entry(&k0, entries)?;
    let Some(k1) = entries.next_key_seed(BodyNextKeySeed)? else {
        let mut fields = Map::with_capacity(1);
        fields.insert(k0, v0);
        return Ok(fields);
    };
    if k1 == k0 {
        return Err(duplicate_body_field(&k1));
    }
    let v1 = read_body_entry(&k1, entries)?;
    let Some(k2) = entries.next_key_seed(BodyNextKeySeed)? else {
        let mut fields = Map::with_capacity(2);
        fields.insert(k0, v0);
        fields.insert(k1, v1);
        return Ok(fields);
    };
    if k2 == k0 || k2 == k1 {
        return Err(duplicate_body_field(&k2));
    }
    let v2 = read_body_entry(&k2, entries)?;
    if let Some(k3) = entries.next_key_seed(BodyNextKeySeed)? {
        return read_nonempty_body_map_more((k0, v0), (k1, v1), (k2, v2), k3, entries);
    }
    let mut fields = Map::with_capacity(3);
    fields.insert(k0, v0);
    fields.insert(k1, v1);
    fields.insert(k2, v2);
    Ok(fields)
}

#[cfg(feature = "axum")]
impl<'de> Visitor<'de> for BodyVisitor {
    type Value = Value;

    #[cold]
    #[inline(never)]
    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        StrictValue.expecting(formatter)
    }

    #[inline]
    fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Value, E> {
        StrictValue.visit_bool(value)
    }

    #[inline]
    fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Value, E> {
        StrictValue.visit_i64(value)
    }

    #[inline]
    fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Value, E> {
        StrictValue.visit_u64(value)
    }

    #[inline]
    fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Value, E> {
        StrictValue.visit_f64(value)
    }

    #[inline]
    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Value, E> {
        StrictValue.visit_str(value)
    }

    #[inline]
    fn visit_borrowed_str<E: serde::de::Error>(self, value: &'de str) -> Result<Value, E> {
        StrictValue.visit_str(value)
    }

    #[inline]
    fn visit_string<E: serde::de::Error>(self, value: String) -> Result<Value, E> {
        StrictValue.visit_string(value)
    }

    #[inline]
    fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
        StrictValue.visit_unit()
    }

    #[inline]
    fn visit_seq<A: SeqAccess<'de>>(self, elements: A) -> Result<Value, A::Error> {
        StrictValue.visit_seq(elements)
    }

    #[inline]
    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
        let Some(first_key) = entries.next_key_seed(BodyFirstKeySeed)? else {
            return Ok(Value::Object(Map::new()));
        };
        read_nonempty_body_map(first_key, &mut entries).map(Value::Object)
    }
}

#[cfg(feature = "axum")]
impl Validate for ValueBody {
    fn validate(&self) -> Result<(), ValidationErrors> {
        Ok(())
    }
}

#[cfg(feature = "axum")]
impl Normalizable for ValueBody {}

/// The codes are the extractor's own fixed set, never client input.
#[cfg(feature = "axum")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectionCode(pub String);

#[cfg(feature = "axum")]
pub(crate) fn rejection(
    status: StatusCode,
    code: &str,
    param: Option<String>,
    message: String,
) -> Response {
    let mut response = (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": code
            }
        })),
    )
        .into_response();
    response
        .extensions_mut()
        .insert(RejectionCode(code.to_string()));
    response
}

/// Format a 400 Bad Request rejection with `param` set, matching [`ValidatedJson`].
#[cfg(feature = "axum")]
pub fn parameter_rejection(code: &str, param: &str, message: impl Into<String>) -> Response {
    rejection(
        StatusCode::BAD_REQUEST,
        code,
        Some(param.to_owned()),
        message.into(),
    )
}

/// Format a validation error with the same 400 response shape as [`ValidatedJson`].
#[cfg(feature = "axum")]
pub fn validation_error_response(error: &ValidationError) -> Response {
    let param = error
        .params
        .get(FIELD_PARAM)
        .and_then(Value::as_str)
        .map(str::to_owned);
    let code = public_code(error);
    let message = error
        .message
        .as_ref()
        .map_or_else(|| error.to_string(), ToString::to_string);
    rejection(StatusCode::BAD_REQUEST, &code, param, message)
}

#[cfg(feature = "axum")]
const DESERIALIZE_PREFIX: &str = "Failed to deserialize the JSON body into the target type: ";

/// Order matters: the longer ``invalid value: integer `-`` must come before `invalid value`.
#[cfg(feature = "axum")]
const SERDE_REASONS: &[(&str, &str)] = &[
    ("missing field `", "missing_required_parameter"),
    ("unknown field `", "unknown_parameter"),
    ("unknown variant `", "invalid_value"),
    ("invalid value: integer `-", "integer_below_min_value"),
    ("invalid value", "invalid_value"),
    ("invalid type", "invalid_type"),
    ("invalid length", "invalid_type"),
    ("data did not match any variant", "invalid_type"),
];

#[cfg(feature = "axum")]
fn opens_a_reason(text: &str) -> bool {
    SERDE_REASONS
        .iter()
        .any(|(words, _)| text.starts_with(words))
}

/// Split at the prefix's first copy, since a client's value comes after axum's prefix. A key that
/// is no plain path, in front of a custom error, keeps no path.
#[cfg(feature = "axum")]
fn deserialize_detail(message: &str) -> (Option<Cow<'_, str>>, &str) {
    let detail = message
        .split_once(DESERIALIZE_PREFIX)
        .map_or(message, |(_, detail)| detail);
    if opens_a_reason(detail) {
        return (None, detail);
    }
    let mut splits = detail
        .match_indices(": ")
        .map(|(at, _)| (&detail[..at], &detail[at + 2..]));
    let is_path = |head: &str| {
        !head.is_empty()
            && head
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '[' | ']' | '-'))
    };
    match splits.next() {
        Some((head, mut reason)) if is_path(head) => {
            let mut path = Cow::Borrowed(head);
            while !opens_a_reason(reason) {
                match reason.split_once(": ") {
                    Some((inner, rest)) if is_path(inner) => {
                        let folded = path.to_mut();
                        folded.push('.');
                        folded.push_str(inner);
                        reason = rest;
                    }
                    _ => break,
                }
            }
            (Some(path), reason)
        }
        Some(first) => std::iter::once(first)
            .chain(splits)
            .find(|(_, reason)| opens_a_reason(reason))
            .map_or((None, detail), |(head, reason)| {
                (Some(Cow::Borrowed(head)), reason)
            }),
        None => (None, detail),
    }
}

#[cfg(feature = "axum")]
fn deserialize_code(message: &str) -> &'static str {
    let (_, reason) = deserialize_detail(message);
    SERDE_REASONS
        .iter()
        .find(|(words, _)| reason.starts_with(words))
        .map_or("json_parse_error", |(_, code)| code)
}

#[cfg(feature = "axum")]
fn param_from_deserialize_message(message: &str) -> Option<String> {
    let (path, reason) = deserialize_detail(message);
    let field = ["missing field `", "unknown field `"]
        .iter()
        .find_map(|marker| reason.strip_prefix(marker))
        .and_then(|rest| rest.split_once('`'))
        .map(|(field, _)| field);
    match (path.as_deref(), field) {
        (Some(path), Some(field)) if path == field || path.ends_with(&format!(".{field}")) => {
            Some(path.to_string())
        }
        (Some(path), Some(field)) if field.contains(": ") && path == field.replace(": ", ".") => {
            Some(field.to_string())
        }
        (Some(path), Some(field)) => Some(format!("{path}.{field}")),
        (Some(path), None) => Some(path.to_string()),
        (None, Some(field)) => Some(field.to_string()),
        (None, None) => None,
    }
}

/// The validator crate's own key; it is never printed and never a `param`.
#[cfg(feature = "axum")]
const WHOLE_REQUEST_KEY: &str = "__all__";

#[cfg(feature = "axum")]
fn join(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_string()
    } else {
        format!("{prefix}.{key}")
    }
}

#[cfg(feature = "axum")]
fn path_of(prefix: &str, key: &str) -> String {
    if key == WHOLE_REQUEST_KEY {
        prefix.to_string()
    } else {
        join(prefix, key)
    }
}

#[cfg(feature = "axum")]
fn sorted_entries(errors: &ValidationErrors) -> Vec<(&Cow<'static, str>, &ValidationErrorsKind)> {
    let mut entries: Vec<_> = errors.errors().iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    entries
}

#[cfg(feature = "axum")]
fn first_violation(errors: &ValidationErrors) -> (Option<String>, String) {
    fn walk(errors: &ValidationErrors, prefix: &str) -> Option<(Option<String>, String)> {
        for (key, kind) in sorted_entries(errors) {
            let path = path_of(prefix, key);
            match kind {
                ValidationErrorsKind::Field(field_errors) => {
                    if let Some(error) = field_errors.first() {
                        let param = match error.params.get(FIELD_PARAM).and_then(Value::as_str) {
                            Some(field) => Some(join(&path, field)),
                            None => (!path.is_empty()).then_some(path),
                        };
                        return Some((param, public_code(error)));
                    }
                }
                ValidationErrorsKind::Struct(inner) => {
                    if let Some(found) = walk(inner, &path) {
                        return Some(found);
                    }
                }
                ValidationErrorsKind::List(items) => {
                    for (index, inner) in items {
                        if let Some(found) = walk(inner, &format!("{path}[{index}]")) {
                            return Some(found);
                        }
                    }
                }
            }
        }
        None
    }
    walk(errors, "").unwrap_or_else(|| (None, "invalid_value".to_string()))
}

#[cfg(feature = "axum")]
fn message_of(errors: &ValidationErrors) -> String {
    fn walk(out: &mut String, errors: &ValidationErrors, prefix: &str) {
        for (key, kind) in sorted_entries(errors) {
            let path = path_of(prefix, key);
            match kind {
                ValidationErrorsKind::Field(field_errors) => {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    let sentences: Vec<Option<String>> = field_errors
                        .iter()
                        .map(|error| sentence_of(&path, error))
                        .collect();
                    if !path.is_empty() && sentences.iter().any(Option::is_none) {
                        out.push_str(&path);
                        out.push_str(": ");
                    }
                    for (index, (error, sentence)) in field_errors.iter().zip(sentences).enumerate()
                    {
                        if index > 0 {
                            out.push_str(", ");
                        }
                        match sentence {
                            Some(sentence) => out.push_str(&sentence),
                            None => out.push_str(&error.to_string()),
                        }
                    }
                }
                ValidationErrorsKind::Struct(inner) => walk(out, inner, &path),
                ValidationErrorsKind::List(items) => {
                    for (index, inner) in items {
                        walk(out, inner, &format!("{path}[{index}]"));
                    }
                }
            }
        }
    }
    let mut out = String::new();
    walk(&mut out, errors, "");
    out
}

#[cfg(feature = "axum")]
fn sentence_of(path: &str, error: &ValidationError) -> Option<String> {
    if error.message.is_some() {
        return None;
    }
    let field = if path.is_empty() { "value" } else { path };
    let value = error.params.get("value");
    match error.code.as_ref() {
        "range" => {
            let code = range_code(error);
            let (what, got) = match value {
                Some(v) if v.is_i64() || v.is_u64() => ("an integer", v.to_string()),
                Some(v) => match v.as_f64() {
                    // A decimal field (`f32`) reaches the report widened to `f64`, so a value that
                    // round-trips through `f32` prints as one.
                    Some(f) if f64::from(f as f32) == f => ("a value", (f as f32).to_string()),
                    Some(f) => ("a value", f.to_string()),
                    None => return None,
                },
                None => return None,
            };
            let (sign, limit) = if code.ends_with("_below_min_value") {
                bound(error, "min")
                    .map(|min| (">=", min))
                    .or_else(|| bound(error, "exclusive_min").map(|min| (">", min)))
            } else if code.ends_with("_above_max_value") {
                bound(error, "max")
                    .map(|max| ("<=", max))
                    .or_else(|| bound(error, "exclusive_max").map(|max| ("<", max)))
            } else {
                None
            }
            .unzip();
            let (Some(sign), Some(limit)) = (sign, limit) else {
                return None;
            };
            let words = code
                .replace("_min_", " minimum ")
                .replace("_max_", " maximum ")
                .replace('_', " ");
            Some(format!("Invalid '{field}': {words}. Expected {what} {sign} {limit}, but got {got} instead."))
        }
        "length" => {
            let code = length_code(error);
            let (kind, what, len) = match value {
                Some(Value::String(text)) => ("string", "a string", text.chars().count()),
                Some(Value::Array(items)) => ("array", "an array", items.len()),
                Some(Value::Object(members)) => ("object", "an object", members.len()),
                _ => return None,
            };
            let below = code == "empty_array" || code.contains("_below_min_");
            let limit = bound(error, if below { "min" } else { "max" })?;
            let (bound_word, words) = if below {
                ("minimum", "too short")
            } else {
                ("maximum", "too long")
            };
            Some(if kind == "object" {
                let words = if below { "too few" } else { "too many" };
                let noun = if len == 1 { "property" } else { "properties" };
                format!("Invalid '{field}': {words} properties. The object has {len} {noun}, but the {bound_word} is {limit}.")
            } else if below && len == 0 {
                format!("Invalid '{field}': empty {kind}. Expected {what} with minimum length {limit}, but got an empty {kind} instead.")
            } else {
                format!("Invalid '{field}': {kind} {words}. Expected {what} with {bound_word} length {limit}, but got {what} with length {len} instead.")
            })
        }
        _ => None,
    }
}

#[cfg(feature = "axum")]
fn public_code(error: &ValidationError) -> String {
    match error.code.as_ref() {
        "range" => range_code(error),
        "length" => length_code(error),
        "required" => "missing_required_parameter".to_string(),
        "email"
        | "url"
        | "regex"
        | "contains"
        | "does_not_contain"
        | "must_match"
        | "ip"
        | "credit_card"
        | "phone"
        | "non_control_character" => "invalid_value".to_string(),
        // A rule whose "code" is a sentence ("query cannot be empty") has
        // its text in the message already; the code stays an identifier.
        code if code.contains(char::is_whitespace) => "invalid_value".to_string(),
        code => code.to_string(),
    }
}

#[cfg(feature = "axum")]
fn bound(error: &ValidationError, name: &str) -> Option<f64> {
    error.params.get(name).and_then(Value::as_f64)
}

#[cfg(feature = "axum")]
fn range_code(error: &ValidationError) -> String {
    let value = error.params.get("value");
    let kind = match value {
        Some(value) if value.is_i64() || value.is_u64() => "integer",
        _ => "decimal",
    };
    match value.and_then(Value::as_f64) {
        Some(v)
            if bound(error, "min").is_some_and(|min| v < min)
                || bound(error, "exclusive_min").is_some_and(|min| v <= min) =>
        {
            format!("{kind}_below_min_value")
        }
        Some(v)
            if bound(error, "max").is_some_and(|max| v > max)
                || bound(error, "exclusive_max").is_some_and(|max| v >= max) =>
        {
            format!("{kind}_above_max_value")
        }
        _ => "invalid_value".to_string(),
    }
}

#[cfg(feature = "axum")]
fn length_code(error: &ValidationError) -> String {
    let (kind, unit, len) = match error.params.get("value") {
        Some(Value::String(s)) => ("string", "length", Some(s.chars().count())),
        Some(Value::Array(a)) => ("array", "length", Some(a.len())),
        Some(Value::Object(o)) => ("object", "properties", Some(o.len())),
        _ => ("value", "length", None),
    };
    let min = bound(error, "min");
    let max = bound(error, "max");
    match len {
        Some(0) if kind == "array" && min.is_some_and(|min| min >= 1.0) => {
            "empty_array".to_string()
        }
        Some(len) if min.is_some_and(|min| (len as f64) < min) => {
            format!("{kind}_below_min_{unit}")
        }
        Some(len) if max.is_some_and(|max| (len as f64) > max) => {
            format!("{kind}_above_max_{unit}")
        }
        _ => "invalid_value".to_string(),
    }
}

#[cfg(feature = "axum")]
#[derive(Clone, Copy)]
struct JsonHeaderCheck {
    has_content_encoding: bool,
    plain_json: bool,
}

#[cfg(feature = "axum")]
const SMALL_HEADER_SCAN_LIMIT: usize = 5;

/// A strict subset of what axum's extractor accepts; anything else is left to that extractor.
#[cfg(feature = "axum")]
#[inline]
fn is_plain_json_content_type(value: &HeaderValue) -> bool {
    if value.as_bytes() == b"application/json" {
        return true;
    }
    has_plain_json_content_type_slow(value)
}

#[cfg(feature = "axum")]
#[inline(never)]
fn inspect_large_json_headers(headers: &axum::http::HeaderMap) -> JsonHeaderCheck {
    JsonHeaderCheck {
        has_content_encoding: headers.contains_key(CONTENT_ENCODING),
        plain_json: headers
            .get(CONTENT_TYPE)
            .is_some_and(is_plain_json_content_type),
    }
}

#[cfg(feature = "axum")]
#[inline(never)]
fn inspect_small_multi_json_headers(headers: &axum::http::HeaderMap) -> JsonHeaderCheck {
    let mut content_type: Option<&HeaderValue> = None;
    let mut has_content_encoding = false;
    for (name, value) in headers {
        if name == CONTENT_TYPE {
            if content_type.is_none() {
                content_type = Some(value);
            }
        } else if name == CONTENT_ENCODING {
            has_content_encoding = true;
        }
    }
    JsonHeaderCheck {
        has_content_encoding,
        plain_json: content_type.is_some_and(is_plain_json_content_type),
    }
}

#[cfg(feature = "axum")]
#[inline]
fn json_header_check(headers: &axum::http::HeaderMap) -> JsonHeaderCheck {
    match headers.len() {
        1 => match headers.iter().next() {
            Some((name, value)) if name == CONTENT_TYPE => JsonHeaderCheck {
                has_content_encoding: false,
                plain_json: is_plain_json_content_type(value),
            },
            Some((name, _)) => JsonHeaderCheck {
                has_content_encoding: name == CONTENT_ENCODING,
                plain_json: false,
            },
            None => JsonHeaderCheck {
                has_content_encoding: false,
                plain_json: false,
            },
        },
        0 => JsonHeaderCheck {
            has_content_encoding: false,
            plain_json: false,
        },
        len if len <= SMALL_HEADER_SCAN_LIMIT => inspect_small_multi_json_headers(headers),
        _ => inspect_large_json_headers(headers),
    }
}

#[cfg(all(feature = "axum", test))]
fn has_plain_json_content_type(req: &Request) -> bool {
    json_header_check(req.headers()).plain_json
}

#[cfg(feature = "axum")]
#[cold]
fn has_plain_json_content_type_slow(value: &HeaderValue) -> bool {
    let Ok(value) = value.to_str() else {
        return false;
    };
    let mut parts = value.split(';');
    let mime = parts.next().unwrap_or("");
    mime.eq_ignore_ascii_case("application/json") && parts.all(is_mime_parameter)
}

#[cfg(feature = "axum")]
fn is_mime_parameter(part: &str) -> bool {
    fn is_token(text: &str) -> bool {
        !text.is_empty()
            && text
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
    }
    let Some((name, value)) = part.trim_start_matches(' ').split_once('=') else {
        return false;
    };
    let quoted = value.len() >= 3
        && value.starts_with('"')
        && value.ends_with('"')
        && value[1..value.len() - 1]
            .bytes()
            .all(|byte| (b' '..=b'~').contains(&byte) && byte != b'"' && byte != b'\\');
    is_token(name) && (is_token(value) || quoted)
}

/// The first `Content-Encoding` that is not `identity`, `gzip` included: a JSON extractor reads a
/// body under `gzip` alone through [`gunzipped`].
#[cfg(feature = "axum")]
pub fn undecodable_content_encoding(req: &Request) -> Option<String> {
    if !req.headers().contains_key(CONTENT_ENCODING) {
        return None;
    }
    undecodable_content_encoding_present(req)
}

#[cfg(feature = "axum")]
#[cold]
fn undecodable_content_encoding_present(req: &Request) -> Option<String> {
    for value in req.headers().get_all(CONTENT_ENCODING) {
        for coding in String::from_utf8_lossy(value.as_bytes()).split(',') {
            let coding = coding.trim();
            if !coding.is_empty() && !coding.eq_ignore_ascii_case("identity") {
                return Some(coding.to_string());
            }
        }
    }
    None
}

#[cfg(feature = "axum")]
const HEADER_ECHO_CHARS: usize = 64;

#[cfg(feature = "axum")]
pub fn header_echo(value: &str) -> String {
    let mut chars = value.chars();
    let mut shown: String = chars.by_ref().take(HEADER_ECHO_CHARS).collect();
    if chars.next().is_some() {
        shown.push_str("...");
    }
    shown
}

#[cfg(feature = "axum")]
pub fn content_encoding_message(encoding: &str) -> String {
    let echo = header_echo(encoding);
    format!("Content-Encoding `{echo}` is not decoded: send the JSON body unencoded")
}

#[cfg(feature = "axum")]
pub fn with_accept_encoding_identity(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    response
}

#[cfg(feature = "axum")]
const MORE_THAN_ONE_CODING: &str =
    "A body under more than one Content-Encoding is not decoded: send the JSON body unencoded";

#[cfg(feature = "axum")]
fn gzip_codings(req: &Request) -> Result<usize, String> {
    let mut gzips = 0_usize;
    for value in req.headers().get_all(CONTENT_ENCODING) {
        let decoded = String::from_utf8_lossy(value.as_bytes());
        for coding in decoded.split(',') {
            let coding = coding.trim();
            if coding.is_empty() || coding.eq_ignore_ascii_case("identity") {
                continue;
            }
            if !coding.eq_ignore_ascii_case("gzip") && !coding.eq_ignore_ascii_case("x-gzip") {
                return Err(content_encoding_message(coding));
            }
            gzips += 1;
        }
    }
    Ok(gzips)
}

/// A caller that passes a body on unread asks this before handing the request to a JSON extractor.
#[cfg(feature = "axum")]
pub fn under_gzip_alone(req: &Request) -> bool {
    matches!(gzip_codings(req), Ok(1))
}

#[cfg(feature = "axum")]
#[derive(Debug)]
struct BrokenGzip(std::io::Error);

#[cfg(feature = "axum")]
impl std::fmt::Display for BrokenGzip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "not a valid gzip stream: {}", self.0)
    }
}

#[cfg(feature = "axum")]
impl std::error::Error for BrokenGzip {}

/// Each member costs a decoder of its own however few bytes it holds, a cost no byte limit counts,
/// so a body of more members is refused as a broken stream.
#[cfg(feature = "axum")]
const MOST_GZIP_MEMBERS: usize = 64;

/// Deflate makes about a thousand bytes of one, so the body limit alone would let a small upload be
/// held as a large body.
#[cfg(feature = "axum")]
const MOST_INFLATE_RATIO: usize = 200;

#[cfg(feature = "axum")]
const INFLATE_SLACK: usize = 1024 * 1024;

/// A body, not a stream for `Body::from_stream`: the framework boxes a stream's error twice, and
/// its extractors look for the payload limit's error at the depth of a body.
#[cfg(feature = "axum")]
struct Gunzipped {
    wire: Body,
    read: Bytes,
    decoder: Option<flate2::write::GzDecoder<Vec<u8>>>,
    /// The members that ended with bytes behind them.
    members: usize,
    sent: usize,
    decoded: usize,
}

#[cfg(feature = "axum")]
impl Gunzipped {
    fn frame(&mut self, chunk: Vec<u8>) -> Result<http_body::Frame<Bytes>, BoxError> {
        self.decoded = self.decoded.saturating_add(chunk.len());
        let most = self
            .sent
            .saturating_mul(MOST_INFLATE_RATIO)
            .saturating_add(INFLATE_SLACK);
        if self.decoded > most {
            self.decoder = None;
            let bound = format!("it decodes to more than {MOST_INFLATE_RATIO} times its size");
            return Err(BrokenGzip(std::io::Error::other(bound)).into());
        }
        Ok(http_body::Frame::data(Bytes::from(chunk)))
    }
}

#[cfg(feature = "axum")]
impl http_body::Body for Gunzipped {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, BoxError>>> {
        use std::task::Poll;

        let this = &mut *self;
        loop {
            let Some(decoder) = this.decoder.as_mut() else {
                return Poll::Ready(None);
            };
            if this.read.is_empty() {
                let wire = std::pin::Pin::new(&mut this.wire);
                match std::task::ready!(http_body::Body::poll_frame(wire, cx)) {
                    Some(Ok(frame)) => {
                        if let Ok(read) = frame.into_data() {
                            this.sent = this.sent.saturating_add(read.len());
                            this.read = read;
                        }
                        continue;
                    }
                    // Boxed once, as the wire's was, so a wire over the payload limit reads as a
                    // plain body over it does.
                    Some(Err(err)) => {
                        this.decoder = None;
                        return Poll::Ready(Some(Err(err.into_inner())));
                    }
                    // A request with no body is not a broken stream, whatever its header names.
                    None if this.sent == 0 => {
                        this.decoder = None;
                        return Poll::Ready(None);
                    }
                    None => {
                        let ended = decoder.try_finish();
                        let rest = std::mem::take(decoder.get_mut());
                        this.decoder = None;
                        return Poll::Ready(match ended {
                            Err(err) => Some(Err(BrokenGzip(err).into())),
                            Ok(()) if rest.is_empty() => None,
                            Ok(()) => Some(this.frame(rest)),
                        });
                    }
                }
            }
            match std::io::Write::write(decoder, &this.read) {
                // Once a member has ended, the decoder takes no byte of a non-empty read; the bytes
                // left belong to the next member.
                Ok(0) => {
                    let ended = decoder.try_finish();
                    let chunk = std::mem::take(decoder.get_mut());
                    this.members += 1;
                    let ended = match ended {
                        Ok(()) if this.members >= MOST_GZIP_MEMBERS => {
                            let bound = format!("more than {MOST_GZIP_MEMBERS} members");
                            Err(std::io::Error::other(bound))
                        }
                        ended => ended,
                    };
                    if let Err(err) = ended {
                        this.decoder = None;
                        return Poll::Ready(Some(Err(BrokenGzip(err).into())));
                    }
                    *decoder = flate2::write::GzDecoder::new(Vec::new());
                    if !chunk.is_empty() {
                        return Poll::Ready(Some(this.frame(chunk)));
                    }
                }
                Ok(taken) => {
                    bytes::Buf::advance(&mut this.read, taken);
                    let chunk = std::mem::take(decoder.get_mut());
                    if !chunk.is_empty() {
                        return Poll::Ready(Some(this.frame(chunk)));
                    }
                }
                Err(err) => {
                    this.decoder = None;
                    return Poll::Ready(Some(Err(BrokenGzip(err).into())));
                }
            }
        }
    }
}

#[cfg(feature = "axum")]
pub fn gunzipped(req: Request) -> Result<Request, String> {
    match gzip_codings(&req)? {
        0 => return Ok(req),
        1 => {}
        _ => return Err(MORE_THAN_ONE_CODING.to_string()),
    }
    let (mut parts, body) = req.into_parts();
    parts.headers.remove(CONTENT_ENCODING);
    parts.headers.remove(CONTENT_LENGTH);
    let decoded = Gunzipped {
        wire: body,
        read: Bytes::new(),
        decoder: Some(flate2::write::GzDecoder::new(Vec::new())),
        members: 0,
        sent: 0,
        decoded: 0,
    };
    Ok(Request::from_parts(parts, Body::new(decoded)))
}

#[cfg(feature = "axum")]
pub fn broken_gzip_message(mut error: &(dyn std::error::Error + 'static)) -> Option<String> {
    loop {
        if let Some(BrokenGzip(reason)) = error.downcast_ref::<BrokenGzip>() {
            return Some(format!(
                "Content-Encoding `gzip`: the body is not a valid gzip stream ({reason})"
            ));
        }
        error = error.source()?;
    }
}

#[cfg(feature = "axum")]
pub(crate) fn json_rejection(err: JsonRejection) -> Response {
    if let Some(message) = broken_gzip_message(&err) {
        return rejection(StatusCode::BAD_REQUEST, "json_parse_error", None, message);
    }
    // A chunked upload that crosses the payload limit gets the same 413 a declared Content-Length
    // over it gets.
    if let JsonRejection::BytesRejection(BytesRejection::FailedToBufferBody(
        FailedToBufferBody::LengthLimitError(_),
    )) = &err
    {
        return rejection(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_body_too_large",
            None,
            "Request body exceeded the payload limit (max_payload_size)".to_string(),
        );
    }
    let (code, error_message) = match err {
        JsonRejection::JsonDataError(e) => {
            let mut message = format!("Invalid JSON data: {e}");
            if let (Some(Cow::Owned(path)), reason) = deserialize_detail(&message) {
                message = format!("Invalid JSON data: {DESERIALIZE_PREFIX}{path}: {reason}");
            }
            (deserialize_code(&message), message)
        }
        JsonRejection::JsonSyntaxError(e) => ("invalid_json", format!("JSON syntax error: {e}")),
        JsonRejection::MissingJsonContentType(_) => (
            "json_parse_error",
            "Missing Content-Type: application/json header".to_string(),
        ),
        _ => ("json_parse_error", format!("Failed to parse JSON: {err}")),
    };
    let param = param_from_deserialize_message(&error_message);
    rejection(StatusCode::BAD_REQUEST, code, param, error_message)
}

#[cfg(feature = "axum")]
type ColdExtractFuture<T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<ValidatedJson<T>, Response>> + Send>>;

#[cfg(feature = "axum")]
type ContentTypeProbeFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), JsonRejection>> + Send>>;

#[cfg(feature = "axum")]
enum ColdState {
    MultiFrame {
        reader: ReadBodyBytes,
        stock: bool,
    },
    Probe {
        reader: ReadBodyBytes,
        probe: ContentTypeProbeFuture,
    },
}

#[cfg(feature = "axum")]
enum ExtraState<T> {
    PendingOne(Bytes),
    Stock,
    Rejection(JsonRejection),
    UnsupportedEncoding(String),
    Offload(ColdExtractFuture<T>),
    Cold(Box<ColdState>),
}

#[cfg(feature = "axum")]
struct PendingOrCold<T>(ExtraState<T>);

#[cfg(feature = "axum")]
impl<T> Drop for PendingOrCold<T> {
    #[cold]
    #[inline(never)]
    fn drop(&mut self) {}
}

#[cfg(feature = "axum")]
struct ValidatedJsonFuture<T> {
    body: Option<Body>,
    extra: Option<PendingOrCold<T>>,
}

// `json_type_taken` probes an empty body and finishes in one poll in axum 0.8; any `Pending`
// falls back to `ColdState::Probe` driven on the task's own waker.
#[cfg(feature = "axum")]
fn json_type_taken_sync(
    content_type: Option<HeaderValue>,
) -> std::task::Poll<Result<(), JsonRejection>> {
    let mut fut = std::pin::pin!(json_type_taken(content_type));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    std::future::Future::poll(fut.as_mut(), &mut cx)
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn cold_encoded_request<T>(req: Request, plain_json: bool) -> ValidatedJsonFuture<T>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    match gunzipped(req) {
        Ok(decoded) if plain_json => ValidatedJsonFuture {
            body: Some(axum::RequestExt::into_limited_body(decoded)),
            extra: None,
        },
        Ok(decoded) => cold_non_plain_json::<T>(decoded),
        Err(message) => ValidatedJsonFuture {
            body: None,
            extra: Some(PendingOrCold(ExtraState::UnsupportedEncoding(message))),
        },
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn cold_non_plain_json<T>(req: Request) -> ValidatedJsonFuture<T>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    let content_type = req.headers().get(CONTENT_TYPE).cloned();
    match json_type_taken_sync(content_type.clone()) {
        std::task::Poll::Ready(Ok(())) => ValidatedJsonFuture {
            body: Some(axum::RequestExt::into_limited_body(req)),
            extra: Some(PendingOrCold(ExtraState::Stock)),
        },
        std::task::Poll::Ready(Err(err)) => ValidatedJsonFuture {
            body: None,
            extra: Some(PendingOrCold(ExtraState::Rejection(err))),
        },
        std::task::Poll::Pending => ValidatedJsonFuture {
            body: None,
            extra: Some(PendingOrCold(ExtraState::Cold(Box::new(
                ColdState::Probe {
                    reader: read_body_bytes(axum::RequestExt::into_limited_body(req)),
                    probe: Box::pin(json_type_taken(content_type)),
                },
            )))),
        },
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_offload<T>(
    this: &mut ValidatedJsonFuture<T>,
    bytes: Bytes,
    read: fn(Bytes) -> Result<ValidatedJson<T>, Response>,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>>
where
    T: Send + 'static,
{
    let mut fut: ColdExtractFuture<T> = Box::pin(read_on_pool(bytes, read));
    match std::future::Future::poll(fut.as_mut(), cx) {
        std::task::Poll::Ready(res) => std::task::Poll::Ready(res),
        std::task::Poll::Pending => {
            this.extra = Some(PendingOrCold(ExtraState::Offload(fut)));
            std::task::Poll::Pending
        }
    }
}

#[cfg(feature = "axum")]
#[inline(always)]
fn is_fast_direct<T: 'static>() -> bool {
    let ty = std::any::TypeId::of::<T>();
    ty == std::any::TypeId::of::<crate::rerank::RerankRequest>()
        || ty == std::any::TypeId::of::<crate::tokenize::TokenizeRequest>()
        || ty == std::any::TypeId::of::<crate::embedding::EmbeddingRequest>()
        || ty == std::any::TypeId::of::<crate::classify::ClassifyRequest>()
        || ty == std::any::TypeId::of::<crate::decisions::DecisionsRequest>()
        || ty == std::any::TypeId::of::<crate::systemone::SystemOneRequest>()
}

#[cfg(feature = "axum")]
#[cold]
fn finish_bytes<T>(
    this: &mut ValidatedJsonFuture<T>,
    bytes: Bytes,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
        let read: fn(Bytes) -> Result<ValidatedJson<T>, Response> =
            if stock_mode { stock::<T> } else { typed::<T> };
        return poll_offload(this, bytes, read, cx);
    }
    if stock_mode {
        std::task::Poll::Ready(stock(bytes))
    } else if let Some(poll_fn) = direct_poll_messages_fn::<T>() {
        poll_fn(bytes)
    } else if std::any::TypeId::of::<T>()
        == std::any::TypeId::of::<crate::chat::ChatCompletionRequest>()
        || std::any::TypeId::of::<T>() == std::any::TypeId::of::<crate::generate::GenerateRequest>()
        || std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<crate::completion::CompletionRequest>()
        || std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<crate::responses::ResponsesRequest>()
        || std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<crate::interactions::InteractionsRequest>()
        || std::any::TypeId::of::<T>()
            == std::any::TypeId::of::<crate::realtime_session::RealtimeSessionCreateRequest>()
        || is_fast_direct::<T>()
    {
        typed_poll_direct(bytes)
    } else {
        typed_poll(bytes)
    }
}

#[cfg(feature = "axum")]
#[cold]
fn park_multi<T>(
    this: &mut ValidatedJsonFuture<T>,
    reader: ReadBodyBytes,
    stock: bool,
) -> std::task::Poll<Result<Bytes, Response>> {
    this.extra = Some(PendingOrCold(ExtraState::Cold(Box::new(
        ColdState::MultiFrame { reader, stock },
    ))));
    std::task::Poll::Pending
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_multi_frame_bytes<T>(
    this: &mut ValidatedJsonFuture<T>,
    frame: http_body::Frame<Bytes>,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, Response>> {
    let Some(mut body) = this.body.take() else {
        return std::task::Poll::Ready(Ok(Bytes::new()));
    };
    let mut first = frame.into_data().ok().filter(|data| !data.is_empty());
    let (mut second, mut third, mut fourth, mut rest) = (None, None, None, Vec::new());
    let mut total = first.as_ref().map_or(0, Bytes::len);

    loop {
        match http_body::Body::poll_frame(std::pin::Pin::new(&mut body), cx) {
            std::task::Poll::Pending => {
                if !stock_mode && second.is_none() && rest.is_empty() {
                    if let Some(first) = first {
                        this.body = Some(body);
                        this.extra = Some(PendingOrCold(ExtraState::PendingOne(first)));
                        return std::task::Poll::Pending;
                    }
                }
                if third.is_some() {
                    flatten_pending(&mut second, &mut third, &mut fourth, &mut rest);
                }
                let state = match (first, second) {
                    (Some(a), Some(b)) if rest.is_empty() => ReadState::Two(a, b),
                    (first, _) => ReadState::More { first, rest, total },
                };
                return park_multi(
                    this,
                    ReadBodyBytes {
                        body: Some(body),
                        state,
                    },
                    stock_mode,
                );
            }
            std::task::Poll::Ready(Some(Ok(next))) => {
                let done = http_body::Body::is_end_stream(&body);
                if let Some(data) = next.into_data().ok().filter(|d| !d.is_empty()) {
                    total = total.saturating_add(data.len());
                    if first.is_none() {
                        first = Some(data);
                    } else if second.is_none() {
                        second = Some(data);
                    } else if third.is_none() {
                        third = Some(data);
                    } else if fourth.is_none() {
                        fourth = Some(data);
                    } else {
                        if rest.is_empty() {
                            rest = Vec::with_capacity(4);
                        }
                        rest.push(data);
                    }
                }
                if done {
                    break;
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                drop(body);
                return poll_body_err(this, err, stock_mode, cx);
            }
            std::task::Poll::Ready(None) => {
                if second.is_none() && rest.is_empty() {
                    drop(body);
                    return std::task::Poll::Ready(Ok(first.unwrap_or_default()));
                }
                break;
            }
        }
    }

    drop(body);
    std::task::Poll::Ready(Ok(coalesce_chunks(
        first, second, third, fourth, rest, total,
    )))
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_body_err<T>(
    this: &mut ValidatedJsonFuture<T>,
    err: axum::Error,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, Response>> {
    this.body = None;
    let mut reader = ReadBodyBytes::empty();
    match poll_rejection(&mut reader, err, cx) {
        std::task::Poll::Pending => park_multi(this, reader, stock_mode),
        std::task::Poll::Ready(Ok(bytes)) => std::task::Poll::Ready(Ok(bytes)),
        std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(json_rejection(err))),
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_extra<T>(
    this: &mut ValidatedJsonFuture<T>,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    let Some(mut extra) = this.extra.take() else {
        return std::task::Poll::Ready(stock(Bytes::new()));
    };
    let state = std::mem::replace(&mut extra.0, ExtraState::Stock);
    std::mem::forget(extra);
    match state {
        ExtraState::PendingOne(first) => {
            match poll_multi_frame_bytes(this, http_body::Frame::data(first), false, cx) {
                std::task::Poll::Pending => std::task::Poll::Pending,
                std::task::Poll::Ready(Ok(bytes)) => finish_bytes(this, bytes, false, cx),
                std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(err)),
            }
        }
        ExtraState::Stock => {
            let Some(body) = this.body.as_mut() else {
                return finish_bytes(this, Bytes::new(), true, cx);
            };
            let poll = match http_body::Body::poll_frame(std::pin::Pin::new(body), cx) {
                std::task::Poll::Pending => {
                    this.extra = Some(PendingOrCold(ExtraState::Stock));
                    return std::task::Poll::Pending;
                }
                std::task::Poll::Ready(Some(Ok(frame))) if http_body::Body::is_end_stream(body) => {
                    this.body = None;
                    std::task::Poll::Ready(Ok(frame.into_data().unwrap_or_default()))
                }
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    poll_multi_frame_bytes(this, frame, true, cx)
                }
                std::task::Poll::Ready(Some(Err(err))) => poll_body_err(this, err, true, cx),
                std::task::Poll::Ready(None) => {
                    this.body = None;
                    std::task::Poll::Ready(Ok(Bytes::new()))
                }
            };
            match poll {
                std::task::Poll::Pending => std::task::Poll::Pending,
                std::task::Poll::Ready(Ok(bytes)) => finish_bytes(this, bytes, true, cx),
                std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(err)),
            }
        }
        ExtraState::UnsupportedEncoding(message) => {
            std::task::Poll::Ready(Err(with_accept_encoding_identity(rejection(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "json_parse_error",
                None,
                message,
            ))))
        }
        ExtraState::Rejection(err) => std::task::Poll::Ready(Err(json_rejection(err))),
        ExtraState::Offload(mut fut) => match std::future::Future::poll(fut.as_mut(), cx) {
            std::task::Poll::Ready(res) => std::task::Poll::Ready(res),
            std::task::Poll::Pending => {
                this.extra = Some(PendingOrCold(ExtraState::Offload(fut)));
                std::task::Poll::Pending
            }
        },
        ExtraState::Cold(mut boxed) => match &mut *boxed {
            ColdState::MultiFrame { reader, stock } => {
                match std::future::Future::poll(std::pin::Pin::new(reader), cx) {
                    std::task::Poll::Pending => {
                        this.extra = Some(PendingOrCold(ExtraState::Cold(boxed)));
                        std::task::Poll::Pending
                    }
                    std::task::Poll::Ready(Ok(bytes)) => {
                        let stock_mode = *stock;
                        drop(boxed);
                        finish_bytes(this, bytes, stock_mode, cx)
                    }
                    std::task::Poll::Ready(Err(err)) => {
                        std::task::Poll::Ready(Err(json_rejection(err)))
                    }
                }
            }
            ColdState::Probe { probe, .. } => match std::future::Future::poll(probe.as_mut(), cx) {
                std::task::Poll::Pending => {
                    this.extra = Some(PendingOrCold(ExtraState::Cold(boxed)));
                    std::task::Poll::Pending
                }
                std::task::Poll::Ready(Err(err)) => {
                    std::task::Poll::Ready(Err(json_rejection(err)))
                }
                std::task::Poll::Ready(Ok(())) => {
                    let ColdState::Probe { mut reader, .. } = *boxed else {
                        return std::task::Poll::Ready(stock(Bytes::new()));
                    };
                    match std::future::Future::poll(std::pin::Pin::new(&mut reader), cx) {
                        std::task::Poll::Pending => {
                            let _ = park_multi(this, reader, true);
                            std::task::Poll::Pending
                        }
                        std::task::Poll::Ready(Ok(bytes)) => finish_bytes(this, bytes, true, cx),
                        std::task::Poll::Ready(Err(err)) => {
                            std::task::Poll::Ready(Err(json_rejection(err)))
                        }
                    }
                }
            },
        },
    }
}

#[cfg(feature = "axum")]
impl<T> std::future::Future for ValidatedJsonFuture<T>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    type Output = Result<ValidatedJson<T>, Response>;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        if this.extra.is_some() {
            return poll_extra(this, cx);
        }
        let Some(body) = this.body.as_mut() else {
            return std::task::Poll::Ready(stock(Bytes::new()));
        };
        let bytes = match http_body::Body::poll_frame(std::pin::Pin::new(body), cx) {
            std::task::Poll::Pending => return std::task::Poll::Pending,
            std::task::Poll::Ready(Some(Ok(frame))) => {
                if http_body::Body::is_end_stream(body) {
                    this.body = None;
                    frame.into_data().unwrap_or_default()
                } else {
                    match poll_multi_frame_bytes(this, frame, false, cx) {
                        std::task::Poll::Pending => return std::task::Poll::Pending,
                        std::task::Poll::Ready(Ok(bytes)) => bytes,
                        std::task::Poll::Ready(Err(err)) => {
                            return std::task::Poll::Ready(Err(err));
                        }
                    }
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => match poll_body_err(this, err, false, cx) {
                std::task::Poll::Pending => return std::task::Poll::Pending,
                std::task::Poll::Ready(Ok(bytes)) => bytes,
                std::task::Poll::Ready(Err(err)) => return std::task::Poll::Ready(Err(err)),
            },
            std::task::Poll::Ready(None) => {
                this.body = None;
                Bytes::new()
            }
        };
        if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
            return poll_offload(this, bytes, typed::<T>, cx);
        }
        if let Some(poll_fn) = direct_poll_fn::<T>() {
            return poll_fn(bytes);
        }
        if let Some(poll_fn) = direct_poll_messages_fn::<T>() {
            return poll_fn(bytes);
        }
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<crate::generate::GenerateRequest>()
            || is_fast_direct::<T>()
        {
            return typed_poll_direct(bytes);
        }
        typed_poll(bytes)
    }
}

#[cfg(feature = "axum")]
impl<S, T> FromRequest<S> for ValidatedJson<T>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    S: Send + Sync,
{
    type Rejection = Response;

    // Header checks and `into_limited_body` run before the future is built so `req`
    // and cold paths stay out of `ValidatedJsonFuture`.
    #[inline(always)]
    fn from_request(
        req: Request,
        _state: &S,
    ) -> impl std::future::Future<Output = Result<Self, Self::Rejection>> + Send {
        let check = json_header_check(req.headers());
        if check.has_content_encoding && undecodable_content_encoding_present(&req).is_some() {
            cold_encoded_request::<T>(req, check.plain_json)
        } else if check.plain_json {
            ValidatedJsonFuture {
                body: Some(axum::RequestExt::into_limited_body(req)),
                extra: None,
            }
        } else {
            cold_non_plain_json::<T>(req)
        }
    }
}

/// Extracts a [`crate::chat::ChatCompletionRequest`] after resolving empty models and live
/// aliases against the gateway state so vendor profiles apply before normalization and validation.
#[cfg(feature = "axum")]
pub struct ResolvedChatJson(
    pub crate::chat::ChatCompletionRequest,
    pub ChatModelResolution,
);

#[cfg(feature = "axum")]
type ResolvedChatOffloadFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<ResolvedChatJson, Response>> + Send>>;

#[cfg(feature = "axum")]
enum ResolvedChatExtra {
    PendingOne(Bytes),
    Stock,
    Rejection(JsonRejection),
    UnsupportedEncoding(String),
    Offload(ResolvedChatOffloadFuture),
    Cold(Box<ColdState>),
}

/// Future returned by [`extract_resolved_chat`].
#[cfg(feature = "axum")]
pub struct ResolvedChatFuture<R> {
    body: Option<Body>,
    resolver: R,
    extra: Option<Box<ResolvedChatExtra>>,
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn cold_resolved_encoded<R: ChatIngressResolver>(
    req: Request,
    plain_json: bool,
    resolver: R,
) -> ResolvedChatFuture<R> {
    match gunzipped(req) {
        Ok(decoded) if plain_json => ResolvedChatFuture {
            body: Some(axum::RequestExt::into_limited_body(decoded)),
            resolver,
            extra: None,
        },
        Ok(decoded) => cold_resolved_non_plain_json(decoded, resolver),
        Err(message) => ResolvedChatFuture {
            body: None,
            resolver,
            extra: Some(Box::new(ResolvedChatExtra::UnsupportedEncoding(message))),
        },
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn cold_resolved_non_plain_json<R: ChatIngressResolver>(
    req: Request,
    resolver: R,
) -> ResolvedChatFuture<R> {
    let content_type = req.headers().get(CONTENT_TYPE).cloned();
    match json_type_taken_sync(content_type.clone()) {
        std::task::Poll::Ready(Ok(())) => ResolvedChatFuture {
            body: Some(axum::RequestExt::into_limited_body(req)),
            resolver,
            extra: Some(Box::new(ResolvedChatExtra::Stock)),
        },
        std::task::Poll::Ready(Err(err)) => ResolvedChatFuture {
            body: None,
            resolver,
            extra: Some(Box::new(ResolvedChatExtra::Rejection(err))),
        },
        std::task::Poll::Pending => ResolvedChatFuture {
            body: None,
            resolver,
            extra: Some(Box::new(ResolvedChatExtra::Cold(Box::new(
                ColdState::Probe {
                    reader: read_body_bytes(axum::RequestExt::into_limited_body(req)),
                    probe: Box::pin(json_type_taken(content_type)),
                },
            )))),
        },
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
async fn read_resolved_on_pool<R: ChatIngressResolver>(
    bytes: Bytes,
    resolver: R,
    stock_mode: bool,
) -> Result<ResolvedChatJson, Response> {
    let permit = parse_permits().acquire().await.ok();
    let shared = bytes.clone();
    let resolver_for_job = resolver.clone();
    let span = tracing::Span::current();
    let run = move |bytes: Bytes, resolver: &R| {
        let parsed = if stock_mode {
            crate::chat::stock_resolved_chat(bytes, resolver)
        } else {
            crate::chat::typed_poll_chat_resolved(bytes, resolver)
        };
        parsed.map(|(req, res)| ResolvedChatJson(req, res))
    };
    let job = tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let _permit = permit;
        run(shared, &resolver_for_job)
    });
    match job.await {
        Ok(answer) => answer,
        Err(failed) => match failed.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            Err(_) => run(bytes, &resolver),
        },
    }
}

#[cfg(feature = "axum")]
#[cold]
fn finish_resolved_bytes<R: ChatIngressResolver>(
    this: &mut ResolvedChatFuture<R>,
    bytes: Bytes,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<ResolvedChatJson, Response>> {
    if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
        let mut fut: ResolvedChatOffloadFuture = Box::pin(read_resolved_on_pool(
            bytes,
            this.resolver.clone(),
            stock_mode,
        ));
        return match std::future::Future::poll(fut.as_mut(), cx) {
            std::task::Poll::Ready(res) => std::task::Poll::Ready(res),
            std::task::Poll::Pending => {
                this.extra = Some(Box::new(ResolvedChatExtra::Offload(fut)));
                std::task::Poll::Pending
            }
        };
    }
    let parsed = if stock_mode {
        crate::chat::stock_resolved_chat(bytes, &this.resolver)
    } else {
        crate::chat::typed_poll_chat_resolved(bytes, &this.resolver)
    };
    std::task::Poll::Ready(parsed.map(|(req, res)| ResolvedChatJson(req, res)))
}

#[cfg(feature = "axum")]
#[cold]
fn park_resolved_multi<R>(
    this: &mut ResolvedChatFuture<R>,
    reader: ReadBodyBytes,
    stock: bool,
) -> std::task::Poll<Result<Bytes, Response>> {
    this.extra = Some(Box::new(ResolvedChatExtra::Cold(Box::new(
        ColdState::MultiFrame { reader, stock },
    ))));
    std::task::Poll::Pending
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_resolved_body_err<R>(
    this: &mut ResolvedChatFuture<R>,
    err: axum::Error,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, Response>> {
    this.body = None;
    let mut reader = ReadBodyBytes::empty();
    match poll_rejection(&mut reader, err, cx) {
        std::task::Poll::Pending => park_resolved_multi(this, reader, stock_mode),
        std::task::Poll::Ready(Ok(bytes)) => std::task::Poll::Ready(Ok(bytes)),
        std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(json_rejection(err))),
    }
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_resolved_multi_frame<R>(
    this: &mut ResolvedChatFuture<R>,
    frame: http_body::Frame<Bytes>,
    stock_mode: bool,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, Response>> {
    let Some(mut body) = this.body.take() else {
        return std::task::Poll::Ready(Ok(Bytes::new()));
    };
    let mut first = frame.into_data().ok().filter(|data| !data.is_empty());
    let (mut second, mut third, mut fourth, mut rest) = (None, None, None, Vec::new());
    let mut total = first.as_ref().map_or(0, Bytes::len);

    loop {
        match http_body::Body::poll_frame(std::pin::Pin::new(&mut body), cx) {
            std::task::Poll::Pending => {
                if !stock_mode && second.is_none() && rest.is_empty() {
                    if let Some(first) = first {
                        this.body = Some(body);
                        this.extra = Some(Box::new(ResolvedChatExtra::PendingOne(first)));
                        return std::task::Poll::Pending;
                    }
                }
                if third.is_some() {
                    flatten_pending(&mut second, &mut third, &mut fourth, &mut rest);
                }
                let state = match (first, second) {
                    (Some(a), Some(b)) if rest.is_empty() => ReadState::Two(a, b),
                    (first, _) => ReadState::More { first, rest, total },
                };
                return park_resolved_multi(
                    this,
                    ReadBodyBytes {
                        body: Some(body),
                        state,
                    },
                    stock_mode,
                );
            }
            std::task::Poll::Ready(Some(Ok(next))) => {
                let done = http_body::Body::is_end_stream(&body);
                if let Some(data) = next.into_data().ok().filter(|d| !d.is_empty()) {
                    total = total.saturating_add(data.len());
                    if first.is_none() {
                        first = Some(data);
                    } else if second.is_none() {
                        second = Some(data);
                    } else if third.is_none() {
                        third = Some(data);
                    } else if fourth.is_none() {
                        fourth = Some(data);
                    } else {
                        if rest.is_empty() {
                            rest = Vec::with_capacity(4);
                        }
                        rest.push(data);
                    }
                }
                if done {
                    break;
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                drop(body);
                return poll_resolved_body_err(this, err, stock_mode, cx);
            }
            std::task::Poll::Ready(None) => {
                if second.is_none() && rest.is_empty() {
                    drop(body);
                    return std::task::Poll::Ready(Ok(first.unwrap_or_default()));
                }
                break;
            }
        }
    }

    drop(body);
    std::task::Poll::Ready(Ok(coalesce_chunks(
        first, second, third, fourth, rest, total,
    )))
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
fn poll_resolved_extra<R: ChatIngressResolver>(
    this: &mut ResolvedChatFuture<R>,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<ResolvedChatJson, Response>> {
    let Some(extra) = this.extra.take() else {
        return finish_resolved_bytes(this, Bytes::new(), true, cx);
    };
    match *extra {
        ResolvedChatExtra::PendingOne(first) => {
            match poll_resolved_multi_frame(this, http_body::Frame::data(first), false, cx) {
                std::task::Poll::Pending => std::task::Poll::Pending,
                std::task::Poll::Ready(Ok(bytes)) => finish_resolved_bytes(this, bytes, false, cx),
                std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(err)),
            }
        }
        ResolvedChatExtra::Stock => {
            let Some(body) = this.body.as_mut() else {
                return finish_resolved_bytes(this, Bytes::new(), true, cx);
            };
            let poll = match http_body::Body::poll_frame(std::pin::Pin::new(body), cx) {
                std::task::Poll::Pending => {
                    this.extra = Some(Box::new(ResolvedChatExtra::Stock));
                    return std::task::Poll::Pending;
                }
                std::task::Poll::Ready(Some(Ok(frame))) if http_body::Body::is_end_stream(body) => {
                    this.body = None;
                    std::task::Poll::Ready(Ok(frame.into_data().unwrap_or_default()))
                }
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    poll_resolved_multi_frame(this, frame, true, cx)
                }
                std::task::Poll::Ready(Some(Err(err))) => {
                    poll_resolved_body_err(this, err, true, cx)
                }
                std::task::Poll::Ready(None) => {
                    this.body = None;
                    std::task::Poll::Ready(Ok(Bytes::new()))
                }
            };
            match poll {
                std::task::Poll::Pending => std::task::Poll::Pending,
                std::task::Poll::Ready(Ok(bytes)) => finish_resolved_bytes(this, bytes, true, cx),
                std::task::Poll::Ready(Err(err)) => std::task::Poll::Ready(Err(err)),
            }
        }
        ResolvedChatExtra::UnsupportedEncoding(message) => {
            std::task::Poll::Ready(Err(with_accept_encoding_identity(rejection(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "json_parse_error",
                None,
                message,
            ))))
        }
        ResolvedChatExtra::Rejection(err) => std::task::Poll::Ready(Err(json_rejection(err))),
        ResolvedChatExtra::Offload(mut fut) => match std::future::Future::poll(fut.as_mut(), cx) {
            std::task::Poll::Ready(res) => std::task::Poll::Ready(res),
            std::task::Poll::Pending => {
                this.extra = Some(Box::new(ResolvedChatExtra::Offload(fut)));
                std::task::Poll::Pending
            }
        },
        ResolvedChatExtra::Cold(mut boxed) => match &mut *boxed {
            ColdState::MultiFrame { reader, stock } => {
                match std::future::Future::poll(std::pin::Pin::new(reader), cx) {
                    std::task::Poll::Pending => {
                        this.extra = Some(Box::new(ResolvedChatExtra::Cold(boxed)));
                        std::task::Poll::Pending
                    }
                    std::task::Poll::Ready(Ok(bytes)) => {
                        let stock_mode = *stock;
                        drop(boxed);
                        finish_resolved_bytes(this, bytes, stock_mode, cx)
                    }
                    std::task::Poll::Ready(Err(err)) => {
                        std::task::Poll::Ready(Err(json_rejection(err)))
                    }
                }
            }
            ColdState::Probe { probe, .. } => match std::future::Future::poll(probe.as_mut(), cx) {
                std::task::Poll::Pending => {
                    this.extra = Some(Box::new(ResolvedChatExtra::Cold(boxed)));
                    std::task::Poll::Pending
                }
                std::task::Poll::Ready(Err(err)) => {
                    std::task::Poll::Ready(Err(json_rejection(err)))
                }
                std::task::Poll::Ready(Ok(())) => {
                    let ColdState::Probe { mut reader, .. } = *boxed else {
                        return finish_resolved_bytes(this, Bytes::new(), true, cx);
                    };
                    match std::future::Future::poll(std::pin::Pin::new(&mut reader), cx) {
                        std::task::Poll::Pending => {
                            let _ = park_resolved_multi(this, reader, true);
                            std::task::Poll::Pending
                        }
                        std::task::Poll::Ready(Ok(bytes)) => {
                            finish_resolved_bytes(this, bytes, true, cx)
                        }
                        std::task::Poll::Ready(Err(err)) => {
                            std::task::Poll::Ready(Err(json_rejection(err)))
                        }
                    }
                }
            },
        },
    }
}

#[cfg(feature = "axum")]
impl<R: ChatIngressResolver> std::future::Future for ResolvedChatFuture<R> {
    type Output = Result<ResolvedChatJson, Response>;

    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        if this.extra.is_some() {
            return poll_resolved_extra(this, cx);
        }
        let Some(body) = this.body.as_mut() else {
            return finish_resolved_bytes(this, Bytes::new(), true, cx);
        };
        let bytes = match http_body::Body::poll_frame(std::pin::Pin::new(body), cx) {
            std::task::Poll::Pending => return std::task::Poll::Pending,
            std::task::Poll::Ready(Some(Ok(frame))) => {
                if http_body::Body::is_end_stream(body) {
                    this.body = None;
                    frame.into_data().unwrap_or_default()
                } else {
                    match poll_resolved_multi_frame(this, frame, false, cx) {
                        std::task::Poll::Pending => return std::task::Poll::Pending,
                        std::task::Poll::Ready(Ok(bytes)) => bytes,
                        std::task::Poll::Ready(Err(err)) => {
                            return std::task::Poll::Ready(Err(err));
                        }
                    }
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => {
                match poll_resolved_body_err(this, err, false, cx) {
                    std::task::Poll::Pending => return std::task::Poll::Pending,
                    std::task::Poll::Ready(Ok(bytes)) => bytes,
                    std::task::Poll::Ready(Err(err)) => return std::task::Poll::Ready(Err(err)),
                }
            }
            std::task::Poll::Ready(None) => {
                this.body = None;
                Bytes::new()
            }
        };
        if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
            return finish_resolved_bytes(this, bytes, false, cx);
        }
        std::task::Poll::Ready(
            crate::chat::typed_poll_chat_resolved(bytes, &this.resolver)
                .map(|(req, res)| ResolvedChatJson(req, res)),
        )
    }
}

/// Parse, resolve, normalize, and validate a chat completions request body using `resolver`.
#[cfg(feature = "axum")]
#[inline(always)]
pub fn extract_resolved_chat<R: ChatIngressResolver>(
    req: Request,
    resolver: R,
) -> ResolvedChatFuture<R> {
    let check = json_header_check(req.headers());
    if check.has_content_encoding && undecodable_content_encoding_present(&req).is_some() {
        cold_resolved_encoded(req, check.plain_json, resolver)
    } else if check.plain_json {
        ResolvedChatFuture {
            body: Some(axum::RequestExt::into_limited_body(req)),
            resolver,
            extra: None,
        }
    } else {
        cold_resolved_non_plain_json(req, resolver)
    }
}

/// Delegates rejection classification to axum's `Bytes` extractor without copying `axum-core`'s
/// private downcasting, keeping the source chain (including `BrokenGzip`).
#[cfg(feature = "axum")]
struct FailedBody(Option<BoxError>);

#[cfg(feature = "axum")]
impl http_body::Body for FailedBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        std::task::Poll::Ready(self.0.take().map(Err))
    }
}

#[cfg(feature = "axum")]
#[cold]
async fn body_error_rejection(err: axum::Error) -> Result<Bytes, JsonRejection> {
    let mut failed = Request::new(Body::new(FailedBody(Some(err.into_inner()))));
    axum::extract::DefaultBodyLimit::disable().apply(&mut failed);
    Bytes::from_request(failed, &())
        .await
        .map_err(JsonRejection::from)
}

#[cfg(feature = "axum")]
type BodyErrorRejectionFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<Bytes, JsonRejection>> + Send>>;

#[cfg(feature = "axum")]
#[cold]
fn poll_rejection(
    this: &mut ReadBodyBytes,
    err: axum::Error,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, JsonRejection>> {
    this.body = None;
    let mut fut: BodyErrorRejectionFuture = Box::pin(body_error_rejection(err));
    match std::future::Future::poll(fut.as_mut(), cx) {
        std::task::Poll::Ready(res) => std::task::Poll::Ready(res),
        std::task::Poll::Pending => {
            this.state = ReadState::Rejecting(fut);
            std::task::Poll::Pending
        }
    }
}

#[cfg(feature = "axum")]
#[inline(always)]
fn coalesce_chunks(
    first: Option<Bytes>,
    second: Option<Bytes>,
    third: Option<Bytes>,
    fourth: Option<Bytes>,
    rest: Vec<Bytes>,
    total: usize,
) -> Bytes {
    let Some(first) = first else {
        return Bytes::new();
    };
    if second.is_none() && rest.is_empty() {
        return first;
    }
    let mut buf = bytes::BytesMut::with_capacity(total);
    buf.extend_from_slice(&first);
    if let Some(chunk) = second {
        buf.extend_from_slice(&chunk);
    }
    if let Some(chunk) = third {
        buf.extend_from_slice(&chunk);
    }
    if let Some(chunk) = fourth {
        buf.extend_from_slice(&chunk);
    }
    for chunk in rest {
        buf.extend_from_slice(&chunk);
    }
    buf.freeze()
}

#[cfg(feature = "axum")]
#[inline(always)]
fn flatten_pending(
    second: &mut Option<Bytes>,
    third: &mut Option<Bytes>,
    fourth: &mut Option<Bytes>,
    rest: &mut Vec<Bytes>,
) {
    if !rest.is_empty() {
        if let (Some(s), Some(t)) = (second.take(), third.take()) {
            if let Some(u) = fourth.take() {
                rest.splice(0..0, [s, t, u]);
            } else {
                rest.splice(0..0, [s, t]);
            }
        }
    } else if let Some(t) = third.take() {
        *rest = Vec::with_capacity(4);
        if let Some(s) = second.take() {
            rest.push(s);
        }
        rest.push(t);
        if let Some(u) = fourth.take() {
            rest.push(u);
        }
    }
}

#[cfg(feature = "axum")]
#[inline(never)]
fn continue_after_first(
    this: &mut ReadBodyBytes,
    frame: http_body::Frame<Bytes>,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, JsonRejection>> {
    let Some(body) = this.body.as_mut() else {
        return std::task::Poll::Ready(Ok(Bytes::new()));
    };
    let mut first = frame.into_data().ok().filter(|data| !data.is_empty());
    let (mut second, mut third, mut fourth, mut rest) = (None, None, None, Vec::new());
    let mut total = first.as_ref().map_or(0, Bytes::len);

    loop {
        match http_body::Body::poll_frame(std::pin::Pin::new(&mut *body), cx) {
            std::task::Poll::Pending => {
                if third.is_some() {
                    flatten_pending(&mut second, &mut third, &mut fourth, &mut rest);
                }
                this.state = match (first, second) {
                    (Some(a), Some(b)) if rest.is_empty() => ReadState::Two(a, b),
                    (first, _) => ReadState::More { first, rest, total },
                };
                return std::task::Poll::Pending;
            }
            std::task::Poll::Ready(Some(Ok(next))) => {
                let done = http_body::Body::is_end_stream(&*body);
                if let Ok(data) = next.into_data() {
                    if !data.is_empty() {
                        total = total.saturating_add(data.len());
                        if first.is_none() {
                            first = Some(data);
                        } else if second.is_none() {
                            second = Some(data);
                        } else if third.is_none() {
                            third = Some(data);
                        } else if fourth.is_none() {
                            fourth = Some(data);
                        } else {
                            if rest.is_empty() {
                                rest = Vec::with_capacity(4);
                            }
                            rest.push(data);
                        }
                    }
                }
                if done {
                    break;
                }
            }
            std::task::Poll::Ready(Some(Err(err))) => return poll_rejection(this, err, cx),
            std::task::Poll::Ready(None) => break,
        }
    }

    // Dropped where axum's `collect` dropped it: the gateway counts upload
    // wait until the body is dropped, and the copy below is its own work.
    this.body = None;
    std::task::Poll::Ready(Ok(coalesce_chunks(
        first, second, third, fourth, rest, total,
    )))
}

#[cfg(feature = "axum")]
#[inline(never)]
fn poll_resumed(
    this: &mut ReadBodyBytes,
    cx: &mut std::task::Context<'_>,
) -> std::task::Poll<Result<Bytes, JsonRejection>> {
    let (first, second, third, rest, total) = match &mut this.state {
        ReadState::Two(_, _) => {
            let Some(body) = this.body.as_mut() else {
                return std::task::Poll::Ready(Ok(Bytes::new()));
            };
            let (mut third, mut rest, mut extra) = (None, Vec::new(), 0usize);
            loop {
                match http_body::Body::poll_frame(std::pin::Pin::new(&mut *body), cx) {
                    std::task::Poll::Pending => {
                        if let Some(t) = third {
                            if let ReadState::Two(first, second) =
                                std::mem::replace(&mut this.state, ReadState::First)
                            {
                                let total = first
                                    .len()
                                    .saturating_add(second.len())
                                    .saturating_add(extra);
                                if rest.is_empty() {
                                    rest = Vec::with_capacity(4);
                                    rest.extend([second, t]);
                                } else {
                                    rest.splice(0..0, [second, t]);
                                }
                                this.state = ReadState::More {
                                    first: Some(first),
                                    rest,
                                    total,
                                };
                            }
                        }
                        return std::task::Poll::Pending;
                    }
                    std::task::Poll::Ready(Some(Ok(frame))) => {
                        let done = http_body::Body::is_end_stream(&*body);
                        if let Ok(data) = frame.into_data() {
                            if !data.is_empty() {
                                extra = extra.saturating_add(data.len());
                                if third.is_none() {
                                    third = Some(data);
                                } else {
                                    if rest.is_empty() {
                                        rest = Vec::with_capacity(4);
                                    }
                                    rest.push(data);
                                }
                            }
                        }
                        if done {
                            break;
                        }
                    }
                    std::task::Poll::Ready(Some(Err(err))) => {
                        this.state = ReadState::First;
                        return poll_rejection(this, err, cx);
                    }
                    std::task::Poll::Ready(None) => break,
                }
            }
            let ReadState::Two(first, second) =
                std::mem::replace(&mut this.state, ReadState::First)
            else {
                return std::task::Poll::Ready(Ok(Bytes::new()));
            };
            let total = first
                .len()
                .saturating_add(second.len())
                .saturating_add(extra);
            (Some(first), Some(second), third, rest, total)
        }
        ReadState::More { first, rest, total } => {
            let Some(body) = this.body.as_mut() else {
                return std::task::Poll::Ready(Ok(Bytes::new()));
            };
            let (mut second, mut third) = (None, None);
            loop {
                match http_body::Body::poll_frame(std::pin::Pin::new(&mut *body), cx) {
                    std::task::Poll::Pending => {
                        if third.is_some() {
                            flatten_pending(&mut second, &mut third, &mut None, rest);
                        }
                        if let Some(b) = second.filter(|_| rest.is_empty()) {
                            if let Some(a) = first.take() {
                                this.state = ReadState::Two(a, b);
                            }
                        }
                        return std::task::Poll::Pending;
                    }
                    std::task::Poll::Ready(Some(Ok(frame))) => {
                        let done = http_body::Body::is_end_stream(&*body);
                        if let Ok(data) = frame.into_data() {
                            if !data.is_empty() {
                                *total = total.saturating_add(data.len());
                                if first.is_none() {
                                    *first = Some(data);
                                } else if !rest.is_empty() {
                                    rest.push(data);
                                } else if second.is_none() {
                                    second = Some(data);
                                } else if third.is_none() {
                                    third = Some(data);
                                } else {
                                    *rest = Vec::with_capacity(4);
                                    rest.push(data);
                                }
                            }
                        }
                        if done {
                            break;
                        }
                    }
                    std::task::Poll::Ready(Some(Err(err))) => {
                        this.state = ReadState::First;
                        return poll_rejection(this, err, cx);
                    }
                    std::task::Poll::Ready(None) => break,
                }
            }
            let ReadState::More { first, rest, total } =
                std::mem::replace(&mut this.state, ReadState::First)
            else {
                return std::task::Poll::Ready(Ok(Bytes::new()));
            };
            (first, second, third, rest, total)
        }
        ReadState::Rejecting(fut) => match std::future::Future::poll(fut.as_mut(), cx) {
            std::task::Poll::Ready(res) => {
                this.state = ReadState::First;
                return std::task::Poll::Ready(res);
            }
            std::task::Poll::Pending => return std::task::Poll::Pending,
        },
        ReadState::First => return std::task::Poll::Ready(Ok(Bytes::new())),
    };
    this.body = None;
    std::task::Poll::Ready(Ok(coalesce_chunks(first, second, third, None, rest, total)))
}

#[cfg(feature = "axum")]
enum ReadState {
    First,
    Two(Bytes, Bytes),
    More {
        first: Option<Bytes>,
        rest: Vec<Bytes>,
        total: usize,
    },
    Rejecting(BodyErrorRejectionFuture),
}

/// Hand-written future behind [`read_body_bytes`].
#[cfg(feature = "axum")]
struct ReadBodyBytes {
    body: Option<Body>,
    state: ReadState,
}

#[cfg(feature = "axum")]
impl ReadBodyBytes {
    #[inline]
    fn empty() -> Self {
        Self {
            body: None,
            state: ReadState::First,
        }
    }
}

#[cfg(feature = "axum")]
impl std::future::Future for ReadBodyBytes {
    type Output = Result<Bytes, JsonRejection>;

    #[inline(always)]
    fn poll(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        if !matches!(this.state, ReadState::First) {
            return poll_resumed(this, cx);
        }
        let Some(body) = this.body.as_mut() else {
            return std::task::Poll::Ready(Ok(Bytes::new()));
        };
        match http_body::Body::poll_frame(std::pin::Pin::new(body), cx) {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(Some(Ok(frame))) => {
                if http_body::Body::is_end_stream(body) {
                    this.body = None;
                    return std::task::Poll::Ready(Ok(frame.into_data().unwrap_or_default()));
                }
                continue_after_first(this, frame, cx)
            }
            std::task::Poll::Ready(Some(Err(err))) => poll_rejection(this, err, cx),
            std::task::Poll::Ready(None) => {
                this.body = None;
                std::task::Poll::Ready(Ok(Bytes::new()))
            }
        }
    }
}

/// Callers convert with `axum::RequestExt::into_limited_body` before awaiting, so the extractor
/// future holds no second `Request`.
#[cfg(feature = "axum")]
#[inline]
fn read_body_bytes(body: Body) -> ReadBodyBytes {
    ReadBodyBytes {
        body: Some(body),
        state: ReadState::First,
    }
}

#[cfg(feature = "axum")]
const PARSE_OFFLOAD_MIN_BYTES: usize = 8 * 1024 * 1024;

/// The blocking pool grows to hundreds of threads; bound to host parallelism so a burst of parses
/// does not starve the runtime threads.
#[cfg(feature = "axum")]
fn parse_permits() -> &'static tokio::sync::Semaphore {
    static PERMITS: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();
    PERMITS.get_or_init(|| {
        let jobs = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        tokio::sync::Semaphore::new(jobs)
    })
}

#[cfg(feature = "axum")]
#[inline(always)]
fn try_fill_poll_in_place<T, W, D>(
    bytes: Bytes,
    slot: &mut std::task::Poll<Result<ValidatedJson<T>, Response>>,
    wire_default: W,
    deserialize_into: D,
) -> Result<(), Bytes>
where
    T: DeserializeOwned + Validate + Normalizable + 'static,
    W: FnOnce() -> T,
    D: FnOnce(&str, &mut T) -> Option<()>,
{
    use crate::generate::fast_json;

    if let Ok(text) = std::str::from_utf8(&bytes) {
        if !fast_json::has_object_bounds(text) {
            return Err(bytes);
        }
        *slot = std::task::Poll::Ready(Ok(ValidatedJson(wire_default())));
        if let std::task::Poll::Ready(Ok(ValidatedJson(data))) = slot {
            if deserialize_into(text, data).is_some() {
                drop(bytes);
                if let Err(err) = check(data) {
                    *slot = std::task::Poll::Ready(Err(err));
                }
                return Ok(());
            }
        }
        *slot = std::task::Poll::Pending;
    }
    Err(bytes)
}

#[cfg(all(feature = "axum", test))]
thread_local! {
    static STOCK_FALLBACK_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "axum")]
#[cold]
#[inline(never)]
pub(crate) fn poll_stock_ready<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>> {
    #[cfg(test)]
    STOCK_FALLBACK_CALLS.with(|calls| calls.set(calls.get() + 1));
    std::task::Poll::Ready(stock(bytes))
}

#[cfg(feature = "axum")]
type DirectPollFn<T> = fn(Bytes) -> std::task::Poll<Result<ValidatedJson<T>, Response>>;

#[cfg(feature = "axum")]
#[inline(always)]
fn direct_poll_fn<T: DeserializeOwned + Validate + Normalizable + 'static>(
) -> Option<DirectPollFn<T>> {
    let mut out: Option<DirectPollFn<T>> = None;
    if let Some(slot) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::chat::ChatCompletionRequest>>>()
    {
        *slot = Some(crate::chat::typed_poll_chat::<Bytes>);
    } else if let Some(slot) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::completion::CompletionRequest>>>()
    {
        *slot = Some(crate::completion::typed_poll_completion);
    } else if let Some(slot) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::responses::ResponsesRequest>>>()
    {
        *slot = Some(crate::responses::typed_poll_responses::<Bytes>);
    } else if let Some(slot) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::interactions::InteractionsRequest>>>()
    {
        *slot = Some(crate::interactions::typed_poll_interactions);
    } else if let Some(slot) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::realtime_session::RealtimeSessionCreateRequest>>>(
        )
    {
        *slot = Some(crate::realtime_session::typed_poll_realtime_session);
    }
    out
}

#[cfg(feature = "axum")]
#[inline(always)]
fn direct_poll_messages_fn<T: DeserializeOwned + Validate + Normalizable + 'static>(
) -> Option<DirectPollFn<T>> {
    let mut out: Option<DirectPollFn<T>> = None;
    if let Some(s) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<Option<DirectPollFn<crate::messages::CreateMessageRequest>>>()
    {
        *s = Some(typed_poll_messages);
    }
    out
}

#[cfg(feature = "axum")]
#[inline(always)]
fn typed_poll_messages(
    bytes: Bytes,
) -> std::task::Poll<Result<ValidatedJson<crate::messages::CreateMessageRequest>, Response>> {
    use std::task::Poll;

    use crate::messages::{fast_json, CreateMessageRequest};

    if let Ok(text) = std::str::from_utf8(&bytes) {
        let mut out = Poll::Ready(Ok(ValidatedJson(CreateMessageRequest::wire_default())));
        if let Poll::Ready(Ok(ValidatedJson(req))) = &mut out {
            match fast_json::try_deserialize(text, req) {
                Some(true) => {
                    drop(bytes);
                    return match check(req) {
                        Ok(()) => out,
                        Err(err) => Poll::Ready(Err(err)),
                    };
                }
                Some(false) => {
                    drop(out);
                    let mut de = serde_json::Deserializer::from_str(text);
                    let guard = crate::kind_read::enter_direct::<CreateMessageRequest>();
                    let mut parsed =
                        <CreateMessageRequest as serde::Deserialize>::deserialize(&mut de);
                    drop(guard);
                    if let Ok(data) = &mut parsed {
                        if de.end().is_ok() {
                            drop(de);
                            drop(bytes);
                            if let Err(err) = check(data) {
                                return Poll::Ready(Err(err));
                            }
                            return match parsed {
                                Ok(data) => Poll::Ready(Ok(ValidatedJson(data))),
                                Err(err) => Poll::Ready(Err(json_parse_rejection(&err))),
                            };
                        }
                    }
                }
                None => {}
            }
        }
    }
    poll_stock_ready(bytes)
}

#[cfg(feature = "axum")]
#[inline(always)]
fn try_fill_fast_str<R: DeserializeOwned + Validate + Normalizable + 'static>(
    text: &str,
    slot: &mut std::task::Poll<Result<ValidatedJson<R>, Response>>,
    wire_default: fn() -> R,
    try_deserialize: fn(&str, &mut R) -> Option<()>,
) -> bool {
    if text
        .as_bytes()
        .first()
        .is_some_and(|&b| b == b'{' || b <= b' ')
    {
        *slot = std::task::Poll::Ready(Ok(ValidatedJson(wire_default())));
        if let std::task::Poll::Ready(Ok(ValidatedJson(data))) = slot {
            if try_deserialize(text, data).is_some() {
                return true;
            }
        }
        *slot = std::task::Poll::Pending;
    }
    false
}

/// Direct `Poll::Ready` fill path for `ChatCompletionRequest`, `CompletionRequest`,
/// `ResponsesRequest`, `InteractionsRequest`, `RealtimeSessionCreateRequest` (via
/// `direct_poll_fn`), `GenerateRequest` (in-place `wire_default` +
/// `fast_json::try_deserialize`), and `RerankRequest` / `TokenizeRequest` / `EmbeddingRequest` /
/// `ClassifyRequest` / `DecisionsRequest` / `SystemOneRequest` (`&str` fast path).
#[cfg(feature = "axum")]
#[inline(always)]
fn typed_poll_direct<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>> {
    if let Some(poll_fn) = direct_poll_fn::<T>() {
        return poll_fn(bytes);
    }
    type PollRes<U> = std::task::Poll<Result<ValidatedJson<U>, Response>>;
    if is_fast_direct::<T>() {
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return poll_stock_ready(bytes);
        };
        let mut out: PollRes<T> = std::task::Poll::Pending;
        let any = &mut out as &mut dyn std::any::Any;
        let mut skip_check = false;
        let ok = if let Some(s) = any.downcast_mut::<PollRes<crate::rerank::RerankRequest>>() {
            use crate::rerank::fast_json::{rerank_wire_default, try_deserialize_rerank};
            try_fill_fast_str(text, s, rerank_wire_default, try_deserialize_rerank)
        } else if let Some(s) = any.downcast_mut::<PollRes<crate::tokenize::TokenizeRequest>>() {
            use crate::tokenize::TokenizeRequest as Tr;
            try_fill_fast_str(text, s, Tr::wire_default, Tr::try_deserialize_fast)
        } else if let Some(s) = any.downcast_mut::<PollRes<crate::embedding::EmbeddingRequest>>() {
            use crate::embedding::fast_json::{try_deserialize, FastReq};
            try_fill_fast_str(text, s, FastReq::wire_default, try_deserialize)
        } else if let Some(s) = any.downcast_mut::<PollRes<crate::classify::ClassifyRequest>>() {
            use crate::embedding::fast_json::{try_deserialize, FastReq};
            try_fill_fast_str(text, s, FastReq::wire_default, try_deserialize)
        } else if let Some(s) = any.downcast_mut::<PollRes<crate::decisions::DecisionsRequest>>() {
            use crate::decisions::fast_json::try_parse_poll;
            try_parse_poll(text, s, &mut skip_check)
        } else if let Some(s) = any.downcast_mut::<PollRes<crate::systemone::SystemOneRequest>>() {
            use crate::decisions::fast_json::try_parse_poll;
            try_parse_poll(text, s, &mut skip_check)
        } else {
            false
        };
        if ok {
            drop(bytes);
            if !skip_check {
                if let std::task::Poll::Ready(Ok(ValidatedJson(data))) = &mut out {
                    if let Err(err) = check(data) {
                        return std::task::Poll::Ready(Err(err));
                    }
                }
            }
            return out;
        }
        return poll_stock_ready(bytes);
    }
    let mut out: PollRes<T> = std::task::Poll::Pending;
    if let Some(gen_out) = (&mut out as &mut dyn std::any::Any)
        .downcast_mut::<PollRes<crate::generate::GenerateRequest>>()
    {
        use crate::generate::{fast_json, GenerateRequest};
        return match try_fill_poll_in_place(
            bytes,
            gen_out,
            #[expect(clippy::redundant_closure, reason = "inline wire_default")]
            #[inline(always)]
            || GenerateRequest::wire_default(),
            fast_json::try_deserialize,
        ) {
            Ok(()) => out,
            Err(bytes) => poll_stock_ready(bytes),
        };
    }
    poll_stock_ready(bytes)
}

#[cfg(feature = "axum")]
type EmptyBodyPollFn<T> = fn(bool) -> std::task::Poll<Result<ValidatedJson<T>, Response>>;

#[cfg(feature = "axum")]
#[inline(always)]
fn empty_value_body_ready(
    empty_array: bool,
) -> std::task::Poll<Result<ValidatedJson<ValueBody>, Response>> {
    std::task::Poll::Ready(Ok(ValidatedJson(ValueBody(if empty_array {
        Value::Array(Vec::new())
    } else {
        Value::Object(Map::new())
    }))))
}

#[cfg(feature = "axum")]
#[inline(always)]
fn empty_value_body_poll_fn<T: 'static>() -> Option<EmptyBodyPollFn<T>> {
    let mut out: Option<EmptyBodyPollFn<T>> = None;
    if let Some(slot) =
        (&mut out as &mut dyn std::any::Any).downcast_mut::<Option<EmptyBodyPollFn<ValueBody>>>()
    {
        *slot = Some(empty_value_body_ready);
    }
    out
}

#[cfg(feature = "axum")]
type EmptyBodyFn<T> = fn(bool) -> ValidatedJson<T>;

#[cfg(feature = "axum")]
#[inline(always)]
fn empty_value_body(empty_array: bool) -> ValidatedJson<ValueBody> {
    ValidatedJson(ValueBody(if empty_array {
        Value::Array(Vec::new())
    } else {
        Value::Object(Map::new())
    }))
}

#[cfg(feature = "axum")]
#[inline(always)]
fn empty_value_body_fn<T: 'static>() -> Option<EmptyBodyFn<T>> {
    let mut out: Option<EmptyBodyFn<T>> = None;
    if let Some(slot) =
        (&mut out as &mut dyn std::any::Any).downcast_mut::<Option<EmptyBodyFn<ValueBody>>>()
    {
        *slot = Some(empty_value_body);
    }
    out
}

#[cfg(feature = "axum")]
macro_rules! parse_value_body {
    (@empty $empty_ready:expr, $arr:expr) => {
        Ok($empty_ready($arr))
    };
    (@empty $empty_ready:expr, $arr:expr, $wrap:path) => {
        $empty_ready($arr)
    };
    (@wrap $val:expr) => {
        $val
    };
    (@wrap $val:expr, $wrap:path) => {
        $wrap($val)
    };
    ($T:ty, $bytes:expr, $empty_ready:expr $(, $wrap:path)?) => {{
        if $bytes.len() == 2 {
            if $bytes.as_ref() == b"{}" {
                drop($bytes);
                return parse_value_body!(@empty $empty_ready, false $(, $wrap)?);
            }
            if $bytes.as_ref() == b"[]" {
                drop($bytes);
                return parse_value_body!(@empty $empty_ready, true $(, $wrap)?);
            }
        }
        if let Ok(text) = std::str::from_utf8(&$bytes) {
            let mut de = serde_json::Deserializer::from_str(text);
            let parsed = <$T>::deserialize(&mut de);
            if parsed.is_ok() && de.end().is_ok() {
                drop(de);
                drop($bytes);
                return match parsed {
                    Ok(data) => parse_value_body!(@wrap Ok(ValidatedJson(data)) $(, $wrap)?),
                    Err(err) => parse_value_body!(@wrap Err(json_parse_rejection(&err)) $(, $wrap)?),
                };
            }
        }
        #[cfg(test)]
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(calls.get() + 1));
        parse_value_body!(@wrap stock($bytes) $(, $wrap)?)
    }};
}

#[cfg(feature = "axum")]
#[inline(always)]
fn typed_poll_value_body<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
    empty_ready: EmptyBodyPollFn<T>,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>> {
    parse_value_body!(T, bytes, empty_ready, std::task::Poll::Ready)
}

/// Plain-JSON body parsed, normalized, and validated in place (`#[inline(always)]`,
/// `&mut parsed`, and `check(&mut T)` copy `T` straight from `parsed` into `Poll::Ready`;
/// `ValueBody` routes through `typed_poll_value_body`, since its `normalize` and `validate` are
/// no-ops).
#[cfg(feature = "axum")]
#[inline(always)]
fn typed_poll<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
) -> std::task::Poll<Result<ValidatedJson<T>, Response>> {
    if let Some(empty_ready) = empty_value_body_poll_fn::<T>() {
        return typed_poll_value_body(bytes, empty_ready);
    }
    if let Ok(text) = std::str::from_utf8(&bytes) {
        let mut de = serde_json::Deserializer::from_str(text);
        let guard = crate::kind_read::enter_direct::<T>();
        let mut parsed = T::deserialize(&mut de);
        drop(guard);
        if let Ok(data) = &mut parsed {
            if de.end().is_ok() {
                // Drop de's scratch and this reader's Bytes handle before check.
                drop(de);
                drop(bytes);
                if let Err(err) = check(data) {
                    return std::task::Poll::Ready(Err(err));
                }
                return match parsed {
                    Ok(data) => std::task::Poll::Ready(Ok(ValidatedJson(data))),
                    Err(err) => std::task::Poll::Ready(Err(json_parse_rejection(&err))),
                };
            }
        }
    }
    // Parsed once directly; axum's extractor parses again only on failure, so the rejection
    // names the failing field's path.
    std::task::Poll::Ready(stock(bytes))
}

#[cfg(feature = "axum")]
fn typed<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
) -> Result<ValidatedJson<T>, Response> {
    if is_fast_direct::<T>()
        || std::any::TypeId::of::<T>() == std::any::TypeId::of::<crate::generate::GenerateRequest>()
        || direct_poll_fn::<T>().is_some()
    {
        let fallback = bytes.clone();
        return match typed_poll_direct(bytes) {
            std::task::Poll::Ready(res) => res,
            std::task::Poll::Pending => stock(fallback),
        };
    }
    if let Some(poll_fn) = direct_poll_messages_fn::<T>() {
        if let std::task::Poll::Ready(res) = poll_fn(bytes) {
            return res;
        }
        return stock(Bytes::new());
    }
    if let Some(empty_ready) = empty_value_body_fn::<T>() {
        return parse_value_body!(T, bytes, empty_ready);
    }
    if let Ok(text) = std::str::from_utf8(&bytes) {
        let mut de = serde_json::Deserializer::from_str(text);
        let guard = crate::kind_read::enter_direct::<T>();
        let mut parsed = T::deserialize(&mut de);
        drop(guard);
        if let Ok(data) = &mut parsed {
            if de.end().is_ok() {
                // Drop de's scratch and this reader's Bytes handle before check.
                drop(de);
                drop(bytes);
                check(data)?;
                return match parsed {
                    Ok(data) => Ok(ValidatedJson(data)),
                    Err(err) => Err(json_parse_rejection(&err)),
                };
            }
        }
    }
    // Parsed once directly; axum's extractor parses again only on failure, so the rejection
    // names the failing field's path.
    stock(bytes)
}

/// Serves only the unreachable `Err` arm after `if let Ok(data) = &mut parsed` in
/// `typed`/`typed_poll`/`typed_poll_messages` (`check` only borrows the payload) and after
/// `if parsed.is_ok() && de.end().is_ok()` in `typed`/`typed_poll_value_body`.
#[cfg(feature = "axum")]
#[cold]
fn json_parse_rejection(err: &serde_json::Error) -> Response {
    rejection(
        StatusCode::BAD_REQUEST,
        "invalid_json",
        None,
        format!("JSON syntax error: {err}"),
    )
}

/// Axum's extractor decides by this header alone before it reads a body, so the probe needs no
/// body.
#[cfg(feature = "axum")]
async fn json_type_taken(content_type: Option<HeaderValue>) -> Result<(), JsonRejection> {
    let mut probe = Request::new(Body::empty());
    if let Some(value) = content_type {
        probe.headers_mut().insert(CONTENT_TYPE, value);
    }
    match Json::<serde::de::IgnoredAny>::from_request(probe, &()).await {
        Err(refused @ JsonRejection::MissingJsonContentType(_)) => Err(refused),
        _ => Ok(()),
    }
}

#[cfg(feature = "axum")]
fn stock<T: DeserializeOwned + Validate + Normalizable + 'static>(
    bytes: Bytes,
) -> Result<ValidatedJson<T>, Response> {
    let mut data = Json::<T>::from_bytes(&bytes)
        .map(|Json(data)| data)
        .map_err(json_rejection)?;
    drop(bytes);
    check(&mut data)?;
    Ok(ValidatedJson(data))
}

#[cfg(feature = "axum")]
#[cold]
pub(crate) fn validation_rejection(validation_errors: &ValidationErrors) -> Response {
    let (param, code) = first_violation(validation_errors);
    rejection(
        StatusCode::BAD_REQUEST,
        &code,
        param,
        message_of(validation_errors),
    )
}

#[cfg(feature = "axum")]
#[inline(always)]
pub(crate) fn check<T: Validate + Normalizable + 'static>(data: &mut T) -> Result<(), Response> {
    let validated = if let Some(chat) =
        (data as &mut dyn std::any::Any).downcast_mut::<crate::chat::ChatCompletionRequest>()
    {
        chat.normalize_and_validate()
    } else {
        data.normalize();
        data.validate()
    };

    validated.map_err(|validation_errors| validation_rejection(&validation_errors))
}

/// The permit rides in the job, so a dropped request still counts its running parse; a job the pool
/// ends before it ran is read in place.
#[cfg(feature = "axum")]
async fn read_on_pool<T>(
    bytes: Bytes,
    read: fn(Bytes) -> Result<ValidatedJson<T>, Response>,
) -> Result<ValidatedJson<T>, Response>
where
    T: Send + 'static,
{
    // The semaphore is never closed, so a permit is always handed.
    let permit = parse_permits().acquire().await.ok();
    let shared = bytes.clone();
    let span = tracing::Span::current();
    let job = tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let _permit = permit;
        read(shared)
    });
    match job.await {
        Ok(answer) => answer,
        Err(failed) => match failed.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            Err(_) => read(bytes),
        },
    }
}

#[cfg(feature = "axum")]
impl<T> std::ops::Deref for ValidatedJson<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(feature = "axum")]
impl<T> std::ops::DerefMut for ValidatedJson<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(feature = "axum")]
pub struct ValidatedQuery<T>(pub T);

#[cfg(feature = "axum")]
impl<S, T> FromRequestParts<S> for ValidatedQuery<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Query::<T>::from_request_parts(parts, state).await {
            Ok(Query(value)) => Ok(Self(value)),
            Err(err) => Err(query_rejection(&err)),
        }
    }
}

/// A rejection the route itself causes keeps the framework's answer: a 500 of the route's making.
#[cfg(feature = "axum")]
pub struct ValidatedPath<T>(pub T);

#[cfg(feature = "axum")]
impl<S, T> FromRequestParts<S> for ValidatedPath<T>
where
    T: DeserializeOwned + Send,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Path::<T>::from_request_parts(parts, state).await {
            Ok(Path(value)) => Ok(Self(value)),
            Err(err) => Err(path_rejection(err)),
        }
    }
}

#[cfg(feature = "axum")]
const QUERY_PREFIX: &str = "Failed to deserialize query string: ";

#[cfg(feature = "axum")]
fn query_rejection(err: &QueryRejection) -> Response {
    let message = err.body_text();
    let reason = message.strip_prefix(QUERY_PREFIX).unwrap_or(&message);
    let code = match deserialize_code(reason) {
        "json_parse_error" => "invalid_value",
        code => code,
    };
    let param = param_from_deserialize_message(reason);
    rejection(StatusCode::BAD_REQUEST, code, param, message)
}

#[cfg(feature = "axum")]
fn path_rejection(err: PathRejection) -> Response {
    match err {
        PathRejection::FailedToDeserializePathParams(failed)
            if failed.status() == StatusCode::BAD_REQUEST =>
        {
            let param = match failed.kind() {
                ErrorKind::InvalidUtf8InPathParam { key }
                | ErrorKind::ParseErrorAtKey { key, .. }
                | ErrorKind::DeserializeError { key, .. } => Some(key.clone()),
                _ => None,
            };
            rejection(
                StatusCode::BAD_REQUEST,
                "invalid_value",
                param,
                failed.body_text(),
            )
        }
        other => other.into_response(),
    }
}

#[cfg(all(test, feature = "axum"))]
mod tests {
    use axum::body::Body;
    use serde::{Deserialize, Serialize};
    use validator::Validate;

    use super::*;
    use crate::{
        chat::{ChatCompletionRequest, ChatMessage},
        common::{invalid, invalid_at},
        responses::ResponsesRequest,
    };

    #[derive(Debug, Deserialize, Serialize, Validate)]
    struct TestRequest {
        #[validate(range(min = 0.0, max = 1.0))]
        value: f32,
        #[validate(length(min = 1))]
        name: String,
    }

    impl Normalizable for TestRequest {
        // Use default no-op implementation
    }

    #[test]
    fn the_extractor_future_is_smaller_than_the_axum_json_future_it_falls_back_to() {
        let request = || {
            Request::builder()
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .expect("the request builds")
        };
        let ours = size_of_val(&ValidatedJson::<ChatCompletionRequest>::from_request(
            request(),
            &(),
        ));
        let value_fut = size_of_val(&ValidatedJson::<ValueBody>::from_request(request(), &()));
        let axums = size_of_val(&Json::<ChatCompletionRequest>::from_request(request(), &()));
        assert_eq!(
            ours, value_fut,
            "manual future should not grow with T (chat={ours}, value={value_fut})"
        );
        assert!(
            ours < axums,
            "the extractor future holds {ours} bytes, the axum Json future {axums}"
        );
        assert!(
            ours < size_of::<ChatCompletionRequest>(),
            "manual future holds {ours} bytes, ChatCompletionRequest holds {}",
            size_of::<ChatCompletionRequest>()
        );
        assert!(
            ours <= 184,
            "ValidatedJson::from_request future grew past 184 bytes: {ours}"
        );
    }

    #[tokio::test]
    async fn test_validated_json_valid() {
        let request = TestRequest {
            value: 0.5,
            name: "test".to_string(),
        };
        assert!(request.validate().is_ok());
    }

    #[tokio::test]
    async fn test_validated_json_invalid_range() {
        let request = TestRequest {
            value: 1.5, // Out of range
            name: "test".to_string(),
        };
        assert!(request.validate().is_err());
    }

    #[tokio::test]
    async fn test_validated_json_invalid_length() {
        let request = TestRequest {
            value: 0.5,
            name: String::new(), // Empty name
        };
        assert!(request.validate().is_err());
    }

    #[derive(Debug, Deserialize, Serialize, Validate)]
    struct Item {
        #[validate(length(min = 1))]
        role: String,
    }

    #[derive(Debug, Deserialize, Serialize, Validate)]
    #[serde(deny_unknown_fields)]
    struct Dependency {
        #[validate(length(min = 1))]
        version: String,
    }

    fn not_vip(tier: &str) -> Result<(), ValidationError> {
        if tier == "vip" {
            return Err(ValidationError::new("unsupported_value"));
        }
        if tier == "gold" {
            return Err(ValidationError::new("tier must not be gold"));
        }
        Ok(())
    }

    fn not_both(request: &BodyRequest) -> Result<(), ValidationError> {
        if request.both {
            return Err(ValidationError::new("mutually_exclusive_parameters"));
        }
        Ok(())
    }

    #[derive(Debug, Deserialize, Serialize, Validate)]
    #[validate(schema(function = "not_both"))]
    struct BodyRequest {
        #[validate(range(min = 0.0, max = 1.0))]
        value: f32,
        #[validate(length(min = 1, max = 8))]
        name: String,
        #[serde(default)]
        #[validate(range(min = 1, max = 20))]
        count: Option<u32>,
        #[serde(default)]
        #[validate(length(min = 1))]
        tags: Option<Vec<String>>,
        #[serde(default)]
        #[validate(length(max = 2))]
        metadata: Option<std::collections::HashMap<String, String>>,
        #[serde(default)]
        #[validate(nested)]
        items: Vec<Item>,
        #[serde(default)]
        #[validate(nested)]
        dependency: Option<Dependency>,
        #[serde(default)]
        #[validate(custom(function = "not_vip"))]
        tier: Option<String>,
        #[serde(default)]
        both: bool,
        #[serde(default)]
        kind: Option<Kind>,
    }

    #[derive(Debug, Deserialize, Serialize)]
    #[serde(rename_all = "snake_case")]
    enum Kind {
        Plain,
        Fancy,
    }

    impl Normalizable for BodyRequest {}

    async fn reject(body: &str) -> (StatusCode, Value) {
        rejected::<BodyRequest>(body).await
    }

    async fn extract(
        content_type: &str,
        body: impl AsRef<[u8]>,
    ) -> Result<BodyRequest, (StatusCode, Value)> {
        let request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", content_type)
            .body(Body::from(body.as_ref().to_vec()))
            .unwrap_or_default();
        match ValidatedJson::<BodyRequest>::from_request(request, &()).await {
            Ok(ValidatedJson(body)) => Ok(body),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                Err((
                    status,
                    serde_json::from_slice(&bytes).unwrap_or(Value::Null),
                ))
            }
        }
    }

    #[tokio::test]
    async fn bodies_parse_once_and_a_failure_keeps_its_named_path() {
        let good = r#"{"value":0.5,"name":"x"}"#;
        assert!(extract("application/json", good).await.is_ok());
        assert!(
            extract("application/json; charset=utf-8", good)
                .await
                .is_ok(),
            "parameters do not change the content type"
        );
        for malformed in [
            "application/json; charset",
            "application/json;;",
            "application/json; a=b=c\"",
            "application/json ;charset=utf-8",
            "application/json;\tcharset=utf-8",
            "application/json; charset=utf-8 ; x=y",
            "application/json; foo=\"\"",
            "application/json; foo=\"a\tb\"",
            "application/json; foo=\"a\\\"b\"",
        ] {
            let (status, body) = extract(malformed, good).await.unwrap_err();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{malformed}");
            assert!(
                body.to_string().contains("Missing Content-Type"),
                "a parameter the check doubts goes to axum's extractor, which refuses it as before: {malformed}: {body}"
            );
        }
        assert!(
            extract("application/vnd.api+json", good).await.is_ok(),
            "a +json type is accepted through axum's extractor"
        );
        let (status, body) = extract("text/plain", good).await.unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.to_string().contains("Missing Content-Type"), "{body}");
        let (status, body) = extract("application/json", r#"{"value":"half","name":"x"}"#)
            .await
            .unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let text = body.to_string();
        assert!(
            text.contains("value") && text.contains("invalid type"),
            "the second parse names the failing field: {text}"
        );
        let (status, body) = extract("application/json", r#"{"value":0.5,"name":"#)
            .await
            .unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.to_string().contains("syntax"), "{body}");
        let skipped = b"{\"value\":0.5,\"name\":\"x\",\"extra\":\"\xff\"}";
        for content_type in ["application/json", "application/vnd.api+json"] {
            assert!(
                extract(content_type, skipped).await.is_ok(),
                "a byte that is not UTF-8 inside a string the type skips does not refuse the body: {content_type}"
            );
        }
    }

    /// Refuses trailing bytes (400 `invalid_json`, `param: null`), accepts
    /// trailing whitespace, and validates non-UTF-8 fallback bodies.
    #[tokio::test]
    async fn typed_refuses_trailing_bytes_and_validates_utf8_fallback() {
        for trailing in [
            r#"{"value":0.5,"name":"x"} {}"#,
            r#"{"value":0.5,"name":"x"} x"#,
        ] {
            let (status, body) = extract("application/json", trailing)
                .await
                .err()
                .unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{trailing}: {body}");
            assert_eq!(body["error"]["code"], "invalid_json", "{trailing}: {body}");
            assert_eq!(
                body["error"].get("param"),
                Some(&Value::Null),
                "{trailing}: {body}"
            );
            assert!(
                body["error"]["message"].as_str().is_some_and(|msg| {
                    msg.starts_with("JSON syntax error: ") && msg.contains("trailing characters")
                }),
                "{trailing}: {body}"
            );
        }
        assert!(
            extract("application/json", "{\"value\":0.5,\"name\":\"x\"} \n\t")
                .await
                .is_ok()
        );

        let chat_trailing = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]} {}"#;
        let (status, body) = rejected::<ChatCompletionRequest>(chat_trailing).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_json", "{body}");
        assert_eq!(body["error"].get("param"), Some(&Value::Null), "{body}");
        assert!(
            body["error"]["message"].as_str().is_some_and(|msg| {
                msg.starts_with("JSON syntax error: ") && msg.contains("trailing characters")
            }),
            "{body}"
        );

        let chat_whitespace =
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]} \n\t";
        let (status, body) = rejected::<ChatCompletionRequest>(chat_whitespace).await;
        assert_eq!(status, StatusCode::OK, "{body}");

        let utf8_invalid = b"{\"value\":1.5,\"name\":\"x\",\"extra\":\"\xff\"}";
        for content_type in ["application/json", "application/vnd.api+json"] {
            let (status, body) = extract(content_type, utf8_invalid)
                .await
                .err()
                .unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{content_type}: {body}");
            assert_eq!(
                body["error"]["code"], "decimal_above_max_value",
                "{content_type}: {body}"
            );
        }
    }

    /// Plain JSON content-type detection handles the exact lowercase fast path,
    /// mixed case, well-formed parameters, malformed or non-UTF-8 headers, and
    /// duplicate headers (first value wins, matching axum's extractor).
    #[tokio::test]
    async fn has_plain_json_content_type_matches_fast_and_fallback_header_cases() {
        for (headers, expect_plain) in [
            (&[][..], false),
            (&[b"application/json".as_slice()][..], true),
            (&[b"Application/JSON".as_slice()][..], true),
            (&[b"APPLICATION/JSON".as_slice()][..], true),
            (&[b"application/json; charset=utf-8".as_slice()][..], true),
            (&[b"application/json;charset=utf-8".as_slice()][..], true),
            (
                &[b"Application/JSON; charset=\"utf-8\"".as_slice()][..],
                true,
            ),
            (&[b"application/json ".as_slice()][..], false),
            (&[b"application/json; charset".as_slice()][..], false),
            (&[b"application/vnd.api+json".as_slice()][..], false),
            (&[b"text/plain".as_slice()][..], false),
            (&[b"application/json\xff".as_slice()][..], false),
            (
                &[b"application/json".as_slice(), b"text/plain".as_slice()][..],
                true,
            ),
            (
                &[b"text/plain".as_slice(), b"application/json".as_slice()][..],
                false,
            ),
        ] {
            let mut request = Request::builder().method("POST").uri("/");
            for raw in headers {
                let Ok(value) = HeaderValue::from_bytes(raw) else {
                    panic!("test header bytes must build a HeaderValue: {raw:?}");
                };
                request = request.header(CONTENT_TYPE, value);
            }
            let request = request.body(Body::empty()).unwrap_or_default();
            assert_eq!(
                has_plain_json_content_type(&request),
                expect_plain,
                "{headers:?}"
            );
        }

        let good = r#"{"value":0.5,"name":"x"}"#;
        let dup_json_first = Request::builder()
            .method("POST")
            .uri("/")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_TYPE, "text/plain")
            .body(Body::from(good))
            .unwrap_or_default();
        assert!(extracted(dup_json_first).await.is_ok());

        let dup_plain_first = Request::builder()
            .method("POST")
            .uri("/")
            .header(CONTENT_TYPE, "text/plain")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(good))
            .unwrap_or_default();
        let (status, body) = extracted(dup_plain_first).await.err().unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.to_string().contains("Missing Content-Type"), "{body}");

        let Ok(non_utf8) = HeaderValue::from_bytes(b"application/json\xff") else {
            panic!("obs-text byte is valid in HeaderValue");
        };
        let bad_utf8 = Request::builder()
            .method("POST")
            .uri("/")
            .header(CONTENT_TYPE, non_utf8)
            .body(Body::from(good))
            .unwrap_or_default();
        let (status, body) = extracted(bad_utf8).await.err().unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.to_string().contains("Missing Content-Type"), "{body}");
    }

    #[tokio::test]
    async fn small_and_large_header_map_paths_match_content_type_and_encoding_parity() {
        use std::io::Write;

        use flate2::{write::GzEncoder, Compression};

        let good = r#"{"value":0.5,"name":"x"}"#;
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(good.as_bytes()).expect("gzip write");
        let gz = enc.finish().expect("gzip finish");

        let with_extras = |n: usize| {
            (0..n).fold(Request::builder().method("POST").uri("/"), |b, i| {
                b.header(format!("x-extra-{i}"), "v")
            })
        };

        for extra_headers in [0, 3, 4, 5, 11, 63] {
            let no_ct = with_extras(extra_headers)
                .body(Body::from(good))
                .expect("no_ct request");
            let (status, body) = extracted(no_ct).await.err().unwrap_or_default();
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "no_ct extra={extra_headers}"
            );
            assert!(
                body.to_string().contains("Missing Content-Type"),
                "no_ct extra={extra_headers}: {body}"
            );

            let gz_no_ct = with_extras(extra_headers)
                .header(CONTENT_ENCODING, "gzip")
                .body(Body::from(gz.clone()))
                .expect("gz_no_ct request");
            assert!(
                !has_plain_json_content_type(&gz_no_ct),
                "gz_no_ct plain extra={extra_headers}"
            );
            let (status, body) = extracted(gz_no_ct).await.err().unwrap_or_default();
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "gz_no_ct extra={extra_headers}"
            );
            assert!(
                body.to_string().contains("Missing Content-Type"),
                "gz_no_ct extra={extra_headers}: {body}"
            );

            let ok_req = with_extras(extra_headers)
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(good))
                .expect("ok request");
            assert!(
                has_plain_json_content_type(&ok_req),
                "plain extra={extra_headers}"
            );
            assert!(extracted(ok_req).await.is_ok(), "extra={extra_headers}");

            let dup_ok = with_extras(extra_headers)
                .header(CONTENT_TYPE, "application/json")
                .header(CONTENT_TYPE, "text/plain")
                .body(Body::from(good))
                .expect("dup_ok request");
            assert!(
                has_plain_json_content_type(&dup_ok),
                "dup_ok plain extra={extra_headers}"
            );
            assert!(
                extracted(dup_ok).await.is_ok(),
                "dup_ok extra={extra_headers}"
            );

            let dup_bad = with_extras(extra_headers)
                .header(CONTENT_TYPE, "text/plain")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(good))
                .expect("dup_bad request");
            assert!(
                !has_plain_json_content_type(&dup_bad),
                "dup_bad plain extra={extra_headers}"
            );
            let (status, _) = extracted(dup_bad).await.err().unwrap_or_default();
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "dup_bad extra={extra_headers}"
            );

            let gz_req = with_extras(extra_headers)
                .header(CONTENT_TYPE, "Application/JSON; charset=\"utf-8\"")
                .header(CONTENT_ENCODING, "gzip")
                .body(Body::from(gz.clone()))
                .expect("gz request");
            assert!(
                has_plain_json_content_type(&gz_req),
                "gzip plain extra={extra_headers}"
            );
            assert!(
                extracted(gz_req).await.is_ok(),
                "gzip extra={extra_headers}"
            );

            let br_req = with_extras(extra_headers)
                .header(CONTENT_TYPE, "text/plain")
                .header(CONTENT_ENCODING, "identity")
                .header(CONTENT_ENCODING, "br")
                .body(Body::from(good))
                .expect("br request");
            let (status, _) = extracted(br_req).await.err().unwrap_or_default();
            assert_eq!(
                status,
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "br extra={extra_headers}"
            );
        }

        let mut many_vals = Request::builder()
            .method("POST")
            .uri("/")
            .header(CONTENT_TYPE, "application/json");
        for _ in 0..10 {
            many_vals = many_vals.header("x-dup", "v");
        }
        let many_vals = many_vals.body(Body::from(good)).expect("many_vals request");
        assert!(has_plain_json_content_type(&many_vals));
        assert!(extracted(many_vals).await.is_ok());
    }

    /// `undecodable_content_encoding` returns `None` when absent, empty, or
    /// `identity`-only, and returns the first non-identity coding across
    /// comma-separated lists, repeated headers, and non-UTF-8 obs-text bytes.
    #[tokio::test]
    async fn undecodable_content_encoding_reads_absent_identity_multi_header_and_obs_text() {
        for (headers, expected) in [
            (&[][..], None),
            (&[b"".as_slice()][..], None),
            (&[b" , \t , ".as_slice()][..], None),
            (&[b"identity".as_slice()][..], None),
            (&[b"Identity , identity".as_slice()][..], None),
            (&[b"identity".as_slice(), b"IDENTITY".as_slice()][..], None),
            (&[b"gzip".as_slice()][..], Some("gzip")),
            (&[b"identity".as_slice(), b"br".as_slice()][..], Some("br")),
            (&[b"identity, br".as_slice()][..], Some("br")),
            (
                &[b"x-gzip".as_slice(), b"deflate, br".as_slice()][..],
                Some("x-gzip"),
            ),
            (
                &[b" , identity , deflate , br".as_slice()][..],
                Some("deflate"),
            ),
            (&[b"\xff".as_slice()][..], Some("\u{FFFD}")),
            (&[b"identity, \x80br".as_slice()][..], Some("\u{FFFD}br")),
        ] {
            let mut request = Request::builder().method("POST").uri("/");
            for raw in headers {
                let Ok(value) = HeaderValue::from_bytes(raw) else {
                    panic!("test encoding bytes must build a HeaderValue: {raw:?}");
                };
                request = request.header(CONTENT_ENCODING, value);
            }
            let request = request.body(Body::empty()).unwrap_or_default();
            assert_eq!(
                undecodable_content_encoding(&request).as_deref(),
                expected,
                "{headers:?}"
            );
        }

        let Ok(obs_text) = HeaderValue::from_bytes(b"identity, \x80br") else {
            panic!("obs-text byte is valid in HeaderValue");
        };
        let req = Request::builder()
            .method("POST")
            .uri("/")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, obs_text)
            .body(Body::from(r#"{"value":0.5,"name":"x"}"#))
            .unwrap_or_default();
        let Err(response) = ValidatedJson::<BodyRequest>::from_request(req, &()).await else {
            panic!("obs-text content-encoding must be refused with 415");
        };
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(
            response
                .headers()
                .get(ACCEPT_ENCODING)
                .map(HeaderValue::as_bytes),
            Some(&b"identity"[..])
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        assert_eq!(
            body["error"]["message"].as_str(),
            Some("Content-Encoding `\u{FFFD}br` is not decoded: send the JSON body unencoded")
        );
    }

    #[tokio::test]
    async fn a_content_encoding_the_gateway_does_not_decode_is_a_415_before_the_body_is_read() {
        let names = |coding: &str| {
            format!("Content-Encoding `{coding}` is not decoded: send the JSON body unencoded")
        };
        let more_than_one =
            "A body under more than one Content-Encoding is not decoded: send the JSON body unencoded";
        for (fields, accepted, message) in [
            (&["br"][..], false, names("br")),
            (&["br, gzip"][..], false, names("br")),
            (&["gzip, br"][..], false, names("br")),
            (&["x-gzip", "deflate, br"][..], false, names("deflate")),
            (&["gzip", "gzip"][..], false, more_than_one.to_string()),
            (&["gzip, x-gzip"][..], false, more_than_one.to_string()),
            (&["identity", "br"][..], false, names("br")),
            (&["identity, br"][..], false, names("br")),
            (&["identity"][..], true, String::new()),
            (&["identity, identity"][..], true, String::new()),
            (&["Identity , identity"][..], true, String::new()),
        ] {
            let encoding = fields.join(" + ");
            let mut request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json");
            for field in fields {
                request = request.header("content-encoding", *field);
            }
            let request = request
                .body(Body::from(r#"{"value":0.5,"name":"x"}"#))
                .unwrap_or_default();
            let result = ValidatedJson::<BodyRequest>::from_request(request, &()).await;
            if accepted {
                assert!(result.is_ok(), "{encoding}: read as the plain body it is");
                continue;
            }
            let response = result.err().expect("refused");
            assert_eq!(
                response.status(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{encoding}"
            );
            assert_eq!(
                response
                    .headers()
                    .get(ACCEPT_ENCODING)
                    .map(HeaderValue::as_bytes),
                Some(&b"identity"[..]),
                "{encoding}: the 415 names the one encoding it takes"
            );
            assert_eq!(
                response.extensions().get::<RejectionCode>(),
                Some(&RejectionCode("json_parse_error".to_string())),
                "{encoding}"
            );
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
            assert_eq!(
                body["error"]["code"], "json_parse_error",
                "{encoding}: {body}"
            );
            assert_eq!(
                body["error"]["message"].as_str().unwrap_or(""),
                message,
                "{encoding}: {body}"
            );
        }
    }

    fn gzip(text: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(text).unwrap_or_default();
        encoder.finish().unwrap_or_default()
    }

    async fn extract_encoded(
        encodings: &[&str],
        body: Vec<u8>,
    ) -> Result<BodyRequest, (StatusCode, Value)> {
        let mut request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json");
        for encoding in encodings {
            request = request.header("content-encoding", *encoding);
        }
        let request = request.body(Body::from(body)).unwrap_or_default();
        extracted(request).await
    }

    async fn extracted(request: Request) -> Result<BodyRequest, (StatusCode, Value)> {
        match ValidatedJson::<BodyRequest>::from_request(request, &()).await {
            Ok(ValidatedJson(body)) => Ok(body),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                Err((
                    status,
                    serde_json::from_slice(&bytes).unwrap_or(Value::Null),
                ))
            }
        }
    }

    #[test]
    fn under_gzip_alone_is_true_where_the_body_is_decoded_and_nowhere_else() {
        for (encodings, decoded) in [
            (&["gzip"][..], true),
            (&["x-gzip"][..], true),
            (&["identity", "gzip"][..], true),
            (&["gzip, identity"][..], true),
            (&[][..], false),
            (&["identity"][..], false),
            (&["br"][..], false),
            (&["gzip, br"][..], false),
            (&["br, gzip"][..], false),
            (&["gzip", "gzip"][..], false),
            (&["gzip, x-gzip"][..], false),
        ] {
            let mut request = Request::builder().uri("/");
            for encoding in encodings {
                request = request.header("content-encoding", *encoding);
            }
            let request = request.body(Body::empty()).unwrap_or_default();
            assert_eq!(under_gzip_alone(&request), decoded, "{encodings:?}");
            let read_decoded = gunzipped(request).is_ok_and(|read| {
                !encodings.is_empty() && !read.headers().contains_key("content-encoding")
            });
            assert_eq!(
                read_decoded, decoded,
                "{encodings:?}: as gunzipped reads it"
            );
        }
    }

    #[tokio::test]
    async fn a_gzip_body_is_read_as_the_json_it_holds() {
        let good = br#"{"value":0.5,"name":"x"}"#;
        for encodings in [
            &["gzip"][..],
            &["x-gzip"][..],
            &["GZip"][..],
            &["identity", "gzip"][..],
            &["gzip, identity"][..],
        ] {
            let name = extract_encoded(encodings, gzip(good))
                .await
                .map(|body| body.name)
                .map_err(|(status, body)| format!("{status}: {body}"));
            assert_eq!(name, Ok("x".to_string()), "{encodings:?}");
        }
        let mut members = gzip(br#"{"value":0.5,"#);
        members.extend(gzip(br#""name":"x"}"#));
        assert!(extract_encoded(&["gzip"], members).await.is_ok());

        let invalid = br#"{"value":2.0,"name":"x"}"#;
        let decoded = extract_encoded(&["gzip"], gzip(invalid)).await.err();
        assert_eq!(
            decoded.as_ref().map(|(status, _)| *status),
            Some(StatusCode::BAD_REQUEST)
        );
        assert_eq!(decoded, extract("application/json", invalid).await.err());
    }

    #[tokio::test]
    async fn a_gzip_body_under_another_type_answers_as_the_unencoded_body() {
        let good = br#"{"value":0.5,"name":"x"}"#;
        for content_type in ["application/vnd.api+json", "text/plain"] {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", content_type)
                .header("content-encoding", "gzip")
                .body(Body::from(gzip(good)))
                .unwrap_or_default();
            assert_eq!(
                extracted(request).await.map(|body| body.name),
                extract(content_type, good).await.map(|body| body.name),
                "{content_type}"
            );
        }
    }

    #[tokio::test]
    async fn a_body_that_is_not_the_gzip_stream_its_header_names_is_a_400_that_says_so() {
        let whole = gzip(br#"{"value":0.5,"name":"x"}"#);
        let mut wrong_sum = whole.clone();
        if let Some(byte) = wrong_sum.iter_mut().rev().nth(7) {
            *byte ^= 0xff;
        }
        for (what, body) in [
            ("cut in its trailer", whole[..whole.len() - 6].to_vec()),
            ("cut in its data", whole[..whole.len() / 2].to_vec()),
            ("plain text", br#"{"value":0.5,"name":"x"}"#.to_vec()),
            ("a wrong checksum", wrong_sum),
            ("a few bytes behind its end", [&whole[..], b"abc"].concat()),
            (
                "more bytes than a head behind its end",
                [&whole[..], b"0123456789abcdef"].concat(),
            ),
        ] {
            let (status, body) = extract_encoded(&["gzip"], body)
                .await
                .err()
                .unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{what}: {body}");
            assert_eq!(body["error"]["code"], "json_parse_error", "{what}: {body}");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .starts_with("Content-Encoding `gzip`: the body is not a valid gzip stream ("),
                "{what}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn a_gzip_body_of_no_byte_reads_the_answer_of_an_empty_plain_body() {
        let plain = extract("application/json", "").await.err();
        let (status, body) = plain.clone().unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_json", "{body}");
        assert_eq!(extract_encoded(&["gzip"], Vec::new()).await.err(), plain);
    }

    #[tokio::test]
    async fn a_gzip_body_of_more_members_than_the_bound_is_a_400_that_says_so() {
        let empty = gzip(b"");
        let mut members = gzip(br#"{"value":0.5,"name":"x"}"#);
        members.extend(empty.repeat(MOST_GZIP_MEMBERS - 1));
        assert!(extract_encoded(&["gzip"], members.clone()).await.is_ok());

        members.extend(empty);
        let (status, body) = extract_encoded(&["gzip"], members)
            .await
            .err()
            .unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "json_parse_error", "{body}");
        let bound = format!("more than {MOST_GZIP_MEMBERS} members");
        assert_eq!(
            body["error"]["message"],
            format!("Content-Encoding `gzip`: the body is not a valid gzip stream ({bound})"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn a_gzip_body_that_decodes_past_the_ratio_bound_is_a_400_that_says_so() {
        let text = format!(
            r#"{{"value":0.5,"name":"x","tags":["{}"]}}"#,
            " ".repeat(3 * 512 * 1024)
        );
        let wire = gzip(text.as_bytes());
        assert!(
            wire.len() * MOST_INFLATE_RATIO + INFLATE_SLACK < text.len(),
            "{} bytes on the wire",
            wire.len()
        );
        assert!(extract("application/json", text.as_bytes()).await.is_ok());

        let (status, body) = extract_encoded(&["gzip"], wire)
            .await
            .err()
            .unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "json_parse_error", "{body}");
        let bound = format!("it decodes to more than {MOST_INFLATE_RATIO} times its size");
        assert_eq!(
            body["error"]["message"],
            format!("Content-Encoding `gzip`: the body is not a valid gzip stream ({bound})"),
            "{body}"
        );
    }

    fn numbered_tags(tags: usize) -> (Vec<String>, String) {
        let tags: Vec<String> = (0..tags).map(|tag| format!("tag-{tag:07}")).collect();
        let text = serde_json::json!({"value": 0.5, "name": "x", "tags": tags}).to_string();
        (tags, text)
    }

    #[tokio::test]
    async fn a_gzip_body_of_ordinary_json_far_over_the_slack_is_read() {
        let (tags, text) = numbered_tags(400_000);
        assert!(
            text.len() > 5 * INFLATE_SLACK,
            "{} bytes of text",
            text.len()
        );
        let wire = gzip(text.as_bytes());
        assert!(
            wire.len() * 2 < text.len(),
            "{} bytes on the wire",
            wire.len()
        );

        let mut request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json")
            .header("content-encoding", "gzip")
            .body(Body::from(wire))
            .unwrap_or_default();
        axum::extract::DefaultBodyLimit::max(2 * text.len()).apply(&mut request);
        let read = ValidatedJson::<BodyRequest>::from_request(request, &()).await;
        assert_eq!(
            read.ok().and_then(|ValidatedJson(body)| body.tags),
            Some(tags)
        );
    }

    struct Reads(std::collections::VecDeque<Bytes>);

    impl http_body::Body for Reads {
        type Data = Bytes;
        type Error = std::convert::Infallible;

        fn poll_frame(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
            let read = self.0.pop_front();
            std::task::Poll::Ready(read.map(|read| Ok(http_body::Frame::data(read))))
        }
    }

    #[tokio::test]
    async fn a_gzip_body_within_the_ratio_bound_is_a_400_where_its_first_reads_decode_past_it() {
        let (mut tags, _) = numbered_tags(40_000);
        tags.insert(0, " ".repeat(4 * INFLATE_SLACK));
        let text = serde_json::json!({"value": 0.5, "name": "x", "tags": tags}).to_string();
        let wire = gzip(text.as_bytes());
        assert!(
            text.len() <= wire.len() * MOST_INFLATE_RATIO + INFLATE_SLACK,
            "{} bytes on the wire",
            wire.len()
        );

        let reads = wire.chunks(1024).map(Bytes::copy_from_slice).collect();
        let mut request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json")
            .header("content-encoding", "gzip")
            .body(Body::new(Reads(reads)))
            .unwrap_or_default();
        axum::extract::DefaultBodyLimit::max(2 * text.len()).apply(&mut request);
        let (status, body) = extracted(request).await.err().unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "json_parse_error", "{body}");
        let bound = format!("it decodes to more than {MOST_INFLATE_RATIO} times its size");
        assert_eq!(
            body["error"]["message"],
            format!("Content-Encoding `gzip`: the body is not a valid gzip stream ({bound})"),
            "{body}"
        );
    }

    /// No limit is set on these requests, so the framework's default of 2 MiB is the limit.
    #[tokio::test]
    async fn a_gzip_body_that_decodes_past_the_body_limit_is_the_413_of_a_plain_body() {
        let (_, over) = numbered_tags(220_000);
        let wire = gzip(over.as_bytes());
        assert!(wire.len() < 1024 * 1024, "{} bytes on the wire", wire.len());
        let plain = extract("application/json", over.as_bytes()).await.err();
        assert_eq!(
            plain.as_ref().map(|(status, _)| *status),
            Some(StatusCode::PAYLOAD_TOO_LARGE)
        );
        assert_eq!(extract_encoded(&["gzip"], wire).await.err(), plain);

        let within = format!(
            r#"{{"value":0.5,"name":"x","tags":["{}"]}}"#,
            " ".repeat(1024 * 1024)
        );
        let within = gzip(within.as_bytes());
        assert!(extract_encoded(&["gzip"], within).await.is_ok());
    }

    #[test]
    fn the_415_message_cuts_a_long_coding() {
        assert_eq!(
            content_encoding_message("gzip"),
            "Content-Encoding `gzip` is not decoded: send the JSON body unencoded"
        );
        let at_the_bound = "y".repeat(HEADER_ECHO_CHARS);
        assert!(
            content_encoding_message(&at_the_bound).contains(&format!("`{at_the_bound}`")),
            "a coding at the bound is echoed whole"
        );
        let long = "x".repeat(HEADER_ECHO_CHARS + 1);
        assert_eq!(
            content_encoding_message(&long),
            format!(
                "Content-Encoding `{}...` is not decoded: send the JSON body unencoded",
                "x".repeat(HEADER_ECHO_CHARS)
            )
        );
        let accented = "é".repeat(HEADER_ECHO_CHARS + 1);
        assert_eq!(
            content_encoding_message(&accented),
            format!(
                "Content-Encoding `{}...` is not decoded: send the JSON body unencoded",
                "é".repeat(HEADER_ECHO_CHARS)
            ),
            "the cut is counted in characters"
        );
    }

    #[tokio::test]
    async fn rejections_carry_their_code_as_an_extension() {
        for (body, code) in [
            (r#"{"value":0.5,"name":"x","tier":"vi"#, "invalid_json"),
            (r#"{"value":1.5,"name":"x"}"#, "decimal_above_max_value"),
        ] {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap_or_default();
            let response = ValidatedJson::<BodyRequest>::from_request(request, &())
                .await
                .err()
                .expect("rejected");
            assert_eq!(
                response.extensions().get::<RejectionCode>(),
                Some(&RejectionCode(code.to_string())),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn a_thinking_display_outside_its_set_is_refused_by_name() {
        use crate::messages::{CreateMessageRequest, ThinkingConfig, ThinkingDisplay};

        let extract = |display: &str| {
            let body = json!({
                "model": "m", "max_tokens": 64,
                "thinking": {"type": "adaptive", "display": display},
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string();
            let request = Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap_or_default();
            ValidatedJson::<CreateMessageRequest>::from_request(request, &())
        };
        let Ok(ValidatedJson(accepted)) = extract("updates").await else {
            panic!("`updates` is refused");
        };
        assert!(matches!(
            accepted.thinking,
            Some(ThinkingConfig::Adaptive {
                display: Some(ThinkingDisplay::Updates)
            })
        ));
        let Err(refused) = extract("full").await else {
            panic!("`full` is accepted");
        };
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(refused.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        assert_eq!(json["error"]["code"], "invalid_value", "{json}");
        assert_eq!(json["error"]["param"], "thinking", "{json}");
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(
                "thinking: unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates`"
            ),
            "{message}"
        );
    }

    async fn envelope(body: &str) -> (StatusCode, String, String, Option<String>) {
        let (status, json) = reject(body).await;
        let error = json["error"].as_object().cloned().unwrap_or_default();
        let code = match error.get("code") {
            Some(Value::String(code)) => code.clone(),
            other => format!("<code must be a string, got {other:?}>"),
        };
        let param = match error.get("param") {
            Some(Value::Null) => None,
            Some(Value::String(param)) => Some(param.clone()),
            other => Some(format!(
                "<param must be present as a string or null, got {other:?}>"
            )),
        };
        let kind = error
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("<type must be a string>")
            .to_string();
        assert!(
            error
                .get("message")
                .and_then(Value::as_str)
                .is_some_and(|m| !m.is_empty()),
            "{json}"
        );
        (status, kind, code, param)
    }

    #[tokio::test]
    async fn range_violations_name_the_field_and_the_bound_crossed() {
        for (body, code, param) in [
            (
                r#"{"value": 1.5, "name": "x"}"#,
                "decimal_above_max_value",
                "value",
            ),
            (
                r#"{"value": -0.5, "name": "x"}"#,
                "decimal_below_min_value",
                "value",
            ),
            (
                r#"{"value": 0.5, "name": "x", "count": 0}"#,
                "integer_below_min_value",
                "count",
            ),
            (
                r#"{"value": 0.5, "name": "x", "count": 25}"#,
                "integer_above_max_value",
                "count",
            ),
        ] {
            assert_eq!(
                envelope(body).await,
                (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error".to_string(),
                    code.to_string(),
                    Some(param.to_string())
                ),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn length_violations_name_the_kind_of_value() {
        for (body, code, param) in [
            (
                r#"{"value": 0.5, "name": ""}"#,
                "string_below_min_length",
                "name",
            ),
            (
                r#"{"value": 0.5, "name": "far too long"}"#,
                "string_above_max_length",
                "name",
            ),
            (
                r#"{"value": 0.5, "name": "x", "tags": []}"#,
                "empty_array",
                "tags",
            ),
            (
                r#"{"value": 0.5, "name": "x", "metadata": {"a": "1", "b": "2", "c": "3"}}"#,
                "object_above_max_properties",
                "metadata",
            ),
        ] {
            let (_, _, got_code, got_param) = envelope(body).await;
            assert_eq!(
                (got_code.as_str(), got_param.as_deref()),
                (code, Some(param)),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn nested_violations_carry_the_full_path() {
        let body = r#"{"value": 0.5, "name": "x", "items": [{"role": "user"}, {"role": ""}]}"#;
        let (_, _, code, param) = envelope(body).await;
        assert_eq!(code, "string_below_min_length");
        assert_eq!(param.as_deref(), Some("items[1].role"));
    }

    #[tokio::test]
    async fn custom_rule_codes_pass_through_unless_they_are_sentences() {
        let body = r#"{"value": 0.5, "name": "x", "tier": "vip"}"#;
        let (_, _, code, param) = envelope(body).await;
        assert_eq!(code, "unsupported_value");
        assert_eq!(param.as_deref(), Some("tier"));

        let body = r#"{"value": 0.5, "name": "x", "tier": "gold"}"#;
        let (_, _, code, param) = envelope(body).await;
        assert_eq!(code, "invalid_value");
        assert_eq!(param.as_deref(), Some("tier"));
    }

    #[tokio::test]
    async fn rules_over_the_whole_request_have_no_param() {
        let body = r#"{"value": 0.5, "name": "x", "both": true}"#;
        let (_, _, code, param) = envelope(body).await;
        assert_eq!(code, "mutually_exclusive_parameters");
        assert_eq!(param, None);
    }

    #[tokio::test]
    async fn deserialization_errors_name_the_offending_field() {
        for (body, code, param) in [
            (r#"{"value": 0.5}"#, "missing_required_parameter", "name"),
            (r#"{"value": "high", "name": "x"}"#, "invalid_type", "value"),
            (
                r#"{"value": 0.5, "name": "x", "items": [{"nope": 1}]}"#,
                "missing_required_parameter",
                "items[0].role",
            ),
        ] {
            let (status, kind, got_code, got_param) = envelope(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(kind, "invalid_request_error", "{body}");
            assert_eq!(got_code, code, "{body}");
            assert_eq!(got_param.as_deref(), Some(param), "{body}");
        }
    }

    #[tokio::test]
    async fn deserialization_errors_carry_the_public_api_code() {
        for (body, code, param) in [
            (
                r#"{"value": 0.5, "name": "x", "kind": "odd"}"#,
                "invalid_value",
                Some("kind"),
            ),
            (
                r#"{"value": 0.5, "name": "x", "count": -1}"#,
                "integer_below_min_value",
                Some("count"),
            ),
            (
                r#"{"value": 0.5, "name": "x", "tags": "a"}"#,
                "invalid_type",
                Some("tags"),
            ),
            ("[]", "invalid_type", None),
        ] {
            let (status, kind, got_code, got_param) = envelope(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(kind, "invalid_request_error", "{body}");
            assert_eq!(got_code, code, "{body}");
            assert_eq!(got_param.as_deref(), param, "{body}");
        }
    }

    #[tokio::test]
    async fn an_unknown_key_of_a_nested_object_is_named_once() {
        let body = r#"{"value": 0.5, "name": "x", "dependency": {"version": "1", "nope": true}}"#;
        let (status, kind, code, param) = envelope(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(kind, "invalid_request_error");
        assert_eq!(code, "unknown_parameter");
        assert_eq!(param.as_deref(), Some("dependency.nope"));
    }

    #[tokio::test]
    async fn an_unreadable_messages_block_is_named_by_position() {
        use crate::messages::CreateMessageRequest;

        let refusal = |body: String| async move {
            let request = Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap_or_default();
            let Err(refused) =
                ValidatedJson::<CreateMessageRequest>::from_request(request, &()).await
            else {
                panic!("accepted");
            };
            assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
            let bytes = axum::body::to_bytes(refused.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null)
        };
        let json = refusal(
            json!({
                "model": "m", "max_tokens": 8,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": [{"type": "a_block_kind_of_no_api", "file_id": "file_1"}]}
                ]
            })
            .to_string(),
        )
        .await;
        assert_eq!(json["error"]["code"], "invalid_value", "{json}");
        assert_eq!(
            json["error"]["param"], "messages[1].content[0].type",
            "{json}"
        );
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.starts_with(
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: messages[1].content[0].type: unknown variant `a_block_kind_of_no_api`, expected one of `text`, `image`"
            ),
            "{message}"
        );
        let json = refusal(
            json!({
                "model": "m", "max_tokens": 8,
                "messages": [{"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}]
            })
            .to_string(),
        )
        .await;
        assert_eq!(
            json["error"]["code"], "missing_required_parameter",
            "{json}"
        );
        assert_eq!(
            json["error"]["param"], "messages[0].content[0].tool_use_id",
            "{json}"
        );
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("messages[0].content[0]: missing field `tool_use_id`"),
            "{message}"
        );
    }

    #[tokio::test]
    async fn syntax_errors_have_no_param() {
        let (status, json) = reject(r#"{"value": "#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["code"], "invalid_json");
        assert!(json["error"]["param"].is_null(), "{json}");
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|m| m.starts_with("JSON syntax error")),
            "{json}"
        );
    }

    #[tokio::test]
    async fn a_body_nested_past_the_parser_depth_limit_is_a_400() {
        // The request object and the `chat_template_kwargs` map are two of the `depth` levels.
        let body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 2), "]".repeat(depth - 2));
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"chat_template_kwargs":{{"k":{open}{close}}}}}"#
            )
        };
        let (status, json) = rejected::<ChatCompletionRequest>(&body(127)).await;
        assert_eq!(status, StatusCode::OK, "{json}");
        let (status, json) = rejected::<ChatCompletionRequest>(&body(128)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert_eq!(json["error"]["code"], "invalid_json", "{json}");
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("recursion limit exceeded")),
            "{json}"
        );
    }

    #[derive(Debug, Deserialize, Serialize, Validate)]
    #[validate(schema(function = "crossed"))]
    struct CrossRequest {
        #[serde(default)]
        base: bool,
        #[serde(default)]
        top: bool,
        #[serde(default)]
        whole: bool,
        #[serde(default)]
        #[validate(range(min = 1, max = 3))]
        level: Option<u32>,
    }

    impl Normalizable for CrossRequest {}

    fn crossed(request: &CrossRequest) -> Result<(), ValidationError> {
        if request.top && !request.base {
            return Err(invalid_at(
                "top",
                "top_requires_base",
                "top is only allowed when base is set",
            ));
        }
        if request.whole {
            return Err(invalid(
                "whole_request_refused",
                "the request as a whole is refused",
            ));
        }
        Ok(())
    }

    async fn rejected<T>(body: &str) -> (StatusCode, Value)
    where
        T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    {
        let request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap_or_default();
        let response = match ValidatedJson::<T>::from_request(request, &()).await {
            Ok(_) => return (StatusCode::OK, Value::Null),
            Err(response) => response,
        };
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    #[tokio::test]
    async fn request_level_refusals_name_their_field_and_print_no_internal_key() {
        let (status, json) = rejected::<CrossRequest>(r#"{"top": true}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["code"], "top_requires_base", "{json}");
        assert_eq!(json["error"]["param"], "top", "{json}");
        assert_eq!(
            json["error"]["message"], "top is only allowed when base is set",
            "{json}"
        );

        let (status, json) = rejected::<CrossRequest>(r#"{"whole": true}"#).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["code"], "whole_request_refused", "{json}");
        assert!(json["error"]["param"].is_null(), "{json}");
        assert_eq!(
            json["error"]["message"], "the request as a whole is refused",
            "{json}"
        );

        let (_, json) = rejected::<CrossRequest>(r#"{"level": 9}"#).await;
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert_eq!(
            message,
            "Invalid 'level': integer above maximum value. Expected an integer <= 3, but got 9 instead.",
            "{json}"
        );
        assert_eq!(json["error"]["param"], "level", "{json}");

        let (_, json) = reject(r#"{"value": 0.5, "name": "x", "items": [{"role": ""}]}"#).await;
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(message.starts_with("Invalid 'items[0].role': "), "{json}");

        let (_, json) = reject(r#"{"value": 1.5, "name": ""}"#).await;
        let message = json["error"]["message"].as_str().unwrap_or_default();
        let lines: Vec<&str> = message.lines().collect();
        assert_eq!(lines.len(), 2, "{json}");
        assert!(lines[0].starts_with("Invalid 'name': "), "{json}");
        assert!(lines[1].starts_with("Invalid 'value': "), "{json}");
        assert_eq!(json["error"]["param"], "name", "{json}");
    }

    #[tokio::test]
    async fn a_malformed_known_content_part_is_refused_at_its_field() {
        use crate::chat::ChatCompletionRequest;

        for (part, code, param) in [
            (
                r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","max_long_side_pixel":-1}}"#,
                "integer_below_min_value",
                "messages[0]",
            ),
            (
                r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA==","fps":"1"}}"#,
                "invalid_type",
                "messages[0]",
            ),
            (
                r#"{"type":"image_url","image_url":{"detail":"high"}}"#,
                "missing_required_parameter",
                "messages[0].content[1].image_url.url",
            ),
            (
                r#"{"type":"image_url"}"#,
                "missing_required_parameter",
                "messages[0].content[1].image_url",
            ),
        ] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"hi"}},{part}]}}]}}"#
            );
            let (status, json) = rejected::<ChatCompletionRequest>(&body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], code, "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
        }
    }

    #[tokio::test]
    async fn a_repeated_key_inside_a_chat_content_part_is_refused() {
        use crate::chat::ChatCompletionRequest;

        for (body, param, message) in [
            (
                r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}"#,
                "messages[0]",
                "messages[0]: duplicate field `text`, in `content[0]`",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"a"},{"type":"text","text":"a","text":"b"}]}]}"#,
                "messages[1]",
                "messages[1]: duplicate field `text`, in `content[1]`",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"function_call":{"name":"f","name":"g"}}"#,
                "function_call",
                "function_call: duplicate field `name`",
            ),
        ] {
            let (status, json) = rejected::<ChatCompletionRequest>(body).await;
            let text = json["error"]["message"].as_str().unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], "json_parse_error", "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
            assert!(
                text.starts_with(&format!("Invalid JSON data: {DESERIALIZE_PREFIX}{message}")),
                "{text}"
            );
        }
    }

    #[tokio::test]
    async fn a_repeated_key_below_an_input_items_own_keys_is_refused_at_its_place() {
        for (body, param, message) in [
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"a","text":"b"}]}],"max_output_tokens":2}"#,
                "input[0].content[0]",
                "input[0].content[0]: duplicate field `text`",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"t","annotations":[{"type":"file_citation","file_id":"f","filename":"n","index":0,"index":1}]}]}],"max_output_tokens":2}"#,
                "input[0].content[0].annotations[0]",
                "input[0].content[0].annotations[0]: duplicate field `index`",
            ),
            (
                r#"{"model":"m","input":[{"type":"apply_patch_call","id":"ap_1","call_id":"c","operation":{"type":"create_file","path":"a","diff":"d","path":"b"},"status":"completed"}],"max_output_tokens":2}"#,
                "input[0].operation",
                "input[0].operation: duplicate field `path`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":"hi","role":"system"}],"max_output_tokens":2}"#,
                "input[0]",
                "input[0]: duplicate field `role`",
            ),
        ] {
            let (status, json) = rejected::<ResponsesRequest>(body).await;
            let text = json["error"]["message"].as_str().unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], "json_parse_error", "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
            assert!(
                text.starts_with(&format!("Invalid JSON data: {DESERIALIZE_PREFIX}{message}")),
                "{text}"
            );
        }
    }

    #[tokio::test]
    async fn a_value_body_refuses_a_repeated_key_outside_metadata_at_its_place() {
        for (body, param, message) in [
            (
                r#"{"metadata":{"a":"1"},"metadata":{"a":"2"}}"#,
                Value::Null,
                "duplicate field `metadata`",
            ),
            (
                r#"{"items":[{"type":"message","role":"user","content":"hi","role":"system"}]}"#,
                json!("items[0]"),
                "items[0]: duplicate field `role`",
            ),
            (
                r#"{"items":[{"type":"message","role":"user","content":[{"type":"input_text","text":"a","text":"b"}]}]}"#,
                json!("items[0].content[0]"),
                "items[0].content[0]: duplicate field `text`",
            ),
        ] {
            let (status, json) = rejected::<ValueBody>(body).await;
            let text = json["error"]["message"].as_str().unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], "json_parse_error", "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
            assert!(
                text.starts_with(&format!("Invalid JSON data: {DESERIALIZE_PREFIX}{message}")),
                "{text}"
            );
        }
        for (body, read) in [
            (
                r#"{"metadata":{"a":"1","a":"2"}}"#,
                json!({"metadata": {"a": "2"}}),
            ),
            ("[1]", json!([1])),
        ] {
            let request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap_or_default();
            let accepted = ValidatedJson::<ValueBody>::from_request(request, &()).await;
            assert!(
                matches!(&accepted, Ok(ValidatedJson(ValueBody(value))) if *value == read),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn value_body_reads_empty_populated_metadata_scalars_and_refusals() {
        for (body, expected) in [
            ("{}", json!({})),
            ("  { \n\t } ", json!({})),
            (r#"{"z":1,"a":2,"m":3}"#, json!({"z": 1, "a": 2, "m": 3})),
            (
                r#"{"x":1,"metadata":{"a":"1","a":"2","b":{"c":1,"c":2}}}"#,
                json!({"x": 1, "metadata": {"a": "2", "b": {"c": 2}}}),
            ),
            (
                r#"{"metadata":{"a":"1","a":"2"},"items":[{"k":"v"}]}"#,
                json!({"metadata": {"a": "2"}, "items": [{"k": "v"}]}),
            ),
            (
                r#"[1,"two",true,false,null,-5,3.5,{"k":"v"}]"#,
                json!([1, "two", true, false, null, -5, 3.5, {"k": "v"}]),
            ),
            (r#""borrowed""#, json!("borrowed")),
            (r#""escaped\n\t\"""#, json!("escaped\n\t\"")),
            ("-42", json!(-42)),
            ("18446744073709551615", json!(18_446_744_073_709_551_615u64)),
            ("3.5", json!(3.5)),
            ("true", json!(true)),
            ("false", json!(false)),
            ("null", Value::Null),
        ] {
            for content_type in ["application/json", "application/vnd.api+json"] {
                let request = Request::builder()
                    .method("POST")
                    .uri("/")
                    .header("content-type", content_type)
                    .body(Body::from(body))
                    .unwrap_or_default();
                let accepted = ValidatedJson::<ValueBody>::from_request(request, &()).await;
                let Ok(ValidatedJson(ValueBody(actual))) = accepted else {
                    panic!("expected acceptance for {content_type} {body}");
                };
                assert_eq!(actual, expected, "{content_type} {body}");
                assert_eq!(
                    actual.to_string(),
                    expected.to_string(),
                    "key order mismatch for {content_type} {body}"
                );
            }
        }

        for val in [
            json!({}),
            json!({"a": 1, "metadata": {"k": "v"}}),
            Value::String("owned".to_string()),
            json!([1, true, null, -2, 1.5]),
            Value::Bool(true),
            Value::Null,
        ] {
            let parsed = serde_json::from_value::<ValueBody>(val.clone());
            assert!(
                matches!(&parsed, Ok(ValueBody(v)) if *v == val),
                "from_value failed for {val}"
            );
        }

        for (body, expected_code, expected_param, needle) in [
            (
                r#"{"a":1,"a":1e400}"#,
                "json_parse_error",
                Value::Null,
                "duplicate field `a`",
            ),
            (
                r#"{"outer":{"metadata":{"a":"1","a":"2"}}}"#,
                "json_parse_error",
                json!("outer.metadata"),
                "outer.metadata: duplicate field `a`",
            ),
            (
                r#"[{"a":1,"a":2}]"#,
                "json_parse_error",
                json!("[0]"),
                "[0]: duplicate field `a`",
            ),
            (
                r#"{"a":1e400}"#,
                "invalid_json",
                Value::Null,
                "number out of range",
            ),
            (
                r#"{"\udc00":1}"#,
                "invalid_json",
                Value::Null,
                "lone leading surrogate",
            ),
            (
                r#""\udc00""#,
                "invalid_json",
                Value::Null,
                "lone leading surrogate",
            ),
        ] {
            let (status, json) = rejected::<ValueBody>(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {json}");
            assert_eq!(json["error"]["code"], expected_code, "{body}: {json}");
            assert_eq!(json["error"]["param"], expected_param, "{body}: {json}");
            assert!(
                json["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(needle)),
                "{body}: {json}"
            );
        }
    }

    #[tokio::test]
    async fn the_public_requests_refusals_name_the_field_without_the_internal_key() {
        use crate::{
            chat::ChatCompletionRequest, interactions::InteractionsRequest,
            messages::CreateMessageRequest, responses::ResponsesRequest,
        };

        for (body, code, param, message) in [
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"top_logprobs":2}"#,
                "top_logprobs_requires_logprobs",
                "top_logprobs",
                "top_logprobs is only allowed when logprobs is enabled",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#,
                "stream_options_requires_stream",
                "stream_options",
                "The 'stream_options' parameter is only allowed when 'stream' is enabled",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
                "tool_choice_requires_tools",
                "tool_choice",
                "Invalid value for 'tool_choice': 'tool_choice' is only allowed when 'tools' are specified.",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":{"type":"function","function":{"name":"nope"}}}"#,
                "tool_choice_function_not_found",
                "tool_choice",
                "Invalid value for 'tool_choice': function 'nope' not found in 'tools'.",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":[]}}]}"#,
                "invalid_type",
                "tools[0].function.parameters",
                "Invalid 'tools[0].function.parameters': expected an object, but got an array instead",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":""}}]}"#,
                "empty_string",
                "tools[1].function.name",
                "Invalid 'tools[1].function.name': empty string. Expected a string with minimum length 1, but got an empty string instead.",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"functions":[{"name":""}]}"#,
                "empty_string",
                "tools[0].function.name",
                "Invalid 'tools[0].function.name': empty string. Expected a string with minimum length 1, but got an empty string instead.",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"regex":"a+","ebnf":"root ::= \"a\""}"#,
                "multiple_constraints",
                "ebnf",
                "only one structured output constraint (regex, ebnf, or json_schema) can be active at a time",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"regex":"a+","response_format":{"type":"structural_tag","structures":[],"triggers":[]}}"#,
                "regex_conflicts_with_json",
                "regex",
                "cannot use regex constraint with a JSON or structural_tag response format",
            ),
            (
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"ebnf":"root ::= \"a\"","response_format":{"type":"structural_tag","structures":[],"triggers":[]}}"#,
                "ebnf_conflicts_with_json",
                "ebnf",
                "cannot use EBNF constraint with a JSON or structural_tag response format",
            ),
        ] {
            let (status, json) = rejected::<ChatCompletionRequest>(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], code, "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
            assert_eq!(json["error"]["message"], message, "{json}");
        }

        let body = r#"{"model":"kimi-k2","messages":[{"role":"root","content":"hi"}]}"#;
        let (status, json) = rejected::<ChatCompletionRequest>(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert_eq!(json["error"]["code"], "invalid_role", "{json}");
        assert_eq!(json["error"]["message"], "invalid role: root", "{json}");
        assert!(json["error"]["param"].is_null(), "{json}");

        let body = r#"{"model":"m","max_tokens":8,"temperature":1.5,"messages":[{"role":"user","content":"hi"}]}"#;
        let (status, json) = rejected::<CreateMessageRequest>(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert_eq!(json["error"]["code"], "value_out_of_range", "{json}");
        assert_eq!(
            json["error"]["message"], "temperature: range: 0..1",
            "{json}"
        );

        let body = r#"{"model":"m","input":"hi","tools":[{"type":"function","name":"f"},{"type":"function","name":""}]}"#;
        for (surface, (status, json)) in [
            ("responses", rejected::<ResponsesRequest>(body).await),
            ("interactions", rejected::<InteractionsRequest>(body).await),
        ] {
            assert_eq!(status, StatusCode::BAD_REQUEST, "{surface}: {json}");
            assert_eq!(json["error"]["code"], "empty_string", "{surface}: {json}");
            assert_eq!(json["error"]["param"], "tools", "{surface}: {json}");
            let message = json["error"]["message"].as_str().unwrap_or_default();
            assert!(
                message.contains("Invalid 'tools[1].name': empty string."),
                "{surface}: {json}"
            );
        }

        // A namespace member whose parameters are no object, on Responses: the refusal is the
        // `tools` field's, and its message says which member.
        let body = r#"{"model":"m","input":"hi","tools":[{"type":"namespace","name":"ns","description":"d","tools":[{"type":"function","name":"f","parameters":[]}]}]}"#;
        let (status, json) = rejected::<ResponsesRequest>(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert_eq!(json["error"]["code"], "invalid_type", "{json}");
        assert_eq!(json["error"]["param"], "tools", "{json}");
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(
                "Invalid type for 'tools[0].tools[0].parameters': expected an object, but got an array instead."
            ),
            "{json}"
        );
    }

    #[tokio::test]
    async fn a_responses_input_part_refusal_names_the_part_and_its_field() {
        let image = |part: &str| {
            format!(
                r#"{{"model":"m","input":[{{"role":"user","content":[{{"type":"input_text","text":"describe"}},{{"type":"input_image","image_url":"data:image/png;base64,AQ==",{part}}}]}}],"max_output_tokens":2}}"#
            )
        };
        for (body, code, param, message) in [
            (
                image(r#""detail":"LOW""#),
                "invalid_value",
                "input[0].content[1].detail",
                "input[0].content[1].detail: unknown variant `LOW`, expected one of `low`, `high`, `auto`, `original`",
            ),
            (
                image(r#""detail":"bogus""#),
                "invalid_value",
                "input[0].content[1].detail",
                "input[0].content[1].detail: unknown variant `bogus`, expected one of `low`, `high`, `auto`, `original`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":{"url":"data:image/png;base64,AQ=="}}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].content[1].image_url",
                "input[0].content[1].image_url: invalid type: map, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":["describe"]}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].content[0].text",
                "input[0].content[0].text: invalid type: sequence, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_video","video_url":"http://127.0.0.1/clip.mp4"}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_value",
                "input[0].content[1].type",
                "input[0].content[1].type: unknown variant `input_video`, expected one of `output_text`, `input_text`, `input_image`, `input_file`, `refusal`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text"}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].content[0].text",
                "input[0].content[0]: missing field `text`",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":"data:image/png;base64,AQ==","detail":"LOW"}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_value",
                "input[0].content[1].detail",
                "input[0].content[1].detail: unknown variant `LOW`, expected one of `low`, `high`, `auto`, `original`",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":"user","content":[{"type":"input_text","text":"describe"},{"type":"input_image","image_url":"data:image/png;base64,AQ==","detail":"LOW"}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_value",
                "input[0].content[1].detail",
                "input[0].content[1].detail: unknown variant `LOW`, expected one of `low`, `high`, `auto`, `original`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":7,"text":"hi"}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].content[0].type",
                "input[0].content[0].type: invalid type: integer `7`, expected variant identifier",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"output_text","text":"hi","annotations":[{"type":"file_citation","index":0}]}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].content[0].annotations[0].file_id",
                "input[0].content[0].annotations[0]: missing field `file_id`",
            ),
            (
                r#"{"model":"m","input":[{"role":"user","content":[{"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":5}]}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].content[0].annotations[0]",
                "input[0].content[0].annotations[0]: invalid type: integer `5`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call_output","call_id":"call_1","output":[{"type":"input_text"}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].output[0].text",
                "input[0].output[0]: missing field `text`",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","id":"fc_1","name":"lookup","arguments":"{}"}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].call_id",
                "input[0]: missing field `call_id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":7}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].arguments",
                "input[0].arguments: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":["{}"]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].arguments",
                "input[0].arguments: invalid type: sequence, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":7,"content":[{"type":"input_text","text":"hi"}]}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].role",
                "input[0].role: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"web_search_results","id":"ws_1"}],"max_output_tokens":2}"#.to_string(),
                "invalid_value",
                "input[0].type",
                "input[0].type: unknown variant `web_search_results`, expected one of `message`, `reasoning`, `function_call`",
            ),
            (
                r#"{"model":"m","input":[{"type":"mcp_list_tools","id":"mcpl_1","server_label":"docs","tools":[{"name":"search"}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].tools[0].input_schema",
                "input[0].tools[0]: missing field `input_schema`",
            ),
            (
                r#"{"model":"m","input":[{"type":"computer_call_output","call_id":"call_1","output":{"type":"computer_screenshot"},"acknowledged_safety_checks":[{}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].acknowledged_safety_checks[0].id",
                "input[0].acknowledged_safety_checks[0]: missing field `id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"item_reference"}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].id",
                "input[0]: missing field `id`",
            ),
            (
                r#"{"model":"m","input":[{"type":"item_reference","id":7}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].id",
                "input[0].id: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"type":"message","id":"msg_1","content":"hi","role":7}],"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input[0].role",
                "input[0].role: invalid type: integer `7`, expected a string",
            ),
            (
                r#"{"model":"m","input":[{"content":"hi"}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].role",
                "input[0]: missing field `role`",
            ),
            (
                r#"{"model":"m","input":7,"max_output_tokens":2}"#.to_string(),
                "invalid_type",
                "input",
                "input: invalid type: integer `7`, expected a string or an array of input items",
            ),
        ] {
            let (status, json) = rejected::<ResponsesRequest>(&body).await;
            let text = json["error"]["message"].as_str().unwrap_or_default();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], code, "{json}");
            assert_eq!(json["error"]["param"], param, "{json}");
            assert!(
                text.starts_with(&format!("Invalid JSON data: {DESERIALIZE_PREFIX}{message}")),
                "{text}"
            );
        }
        for body in [
            image(r#""detail":"low""#),
            r#"{"model":"m","input":"hi","max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"role":"user","content":"hi"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"type":"message","role":"user","content":"hi"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":"user","content":[{"type":"input_text","text":"hi"}]}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"id":"msg_1"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"id":"msg_1","content":"hi"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"id":"msg_1","type":"item_reference"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"type":"message","id":"msg_1","role":"user","content":"hi"}],"max_output_tokens":2}"#.to_string(),
            r#"{"model":"m","input":[{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{}"},{"type":"function_call_output","call_id":"call_1","output":"found"}],"max_output_tokens":2}"#.to_string(),
        ] {
            let (status, json) = rejected::<ResponsesRequest>(&body).await;
            assert_eq!(status, StatusCode::OK, "{body}: {json}");
        }
    }

    #[test]
    fn deserialize_code_follows_the_reason_in_the_message() {
        for (message, code) in [
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: missing field `model` at line 1 column 14",
                "missing_required_parameter",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: frobnicate: unknown field `frobnicate`, expected one of `include`, `input` at line 1 column 44",
                "unknown_parameter",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: include[0]: unknown variant `bogus.field`, expected one of `code_interpreter_call.outputs` at line 1 column 60",
                "invalid_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: thinking: unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates` at line 1 column 71",
                "invalid_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: messages[1]: invalid value: `reasoning_content` and `reasoning` disagree; send one of them, or the same text in both at line 1 column 312",
                "invalid_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: max_output_tokens: invalid value: integer `-1`, expected u32 at line 1 column 49",
                "integer_below_min_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: messages: invalid type: string \"hi\", expected a sequence at line 1 column 29",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: input: data did not match any variant of untagged enum ResponseInput at line 1 column 71",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: invalid type: sequence, expected struct ChatCompletionRequest at line 1 column 0",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: invalid length 0, expected struct BodyRequest with 11 elements at line 1 column 2",
                "invalid_type",
            ),
            ("Missing Content-Type: application/json header", "json_parse_error"),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: reasoning_effort: unknown variant `missing field `x`, expected one of `low`, `medium`, `high` at line 1 column 60",
                "invalid_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: messages: invalid type: string \"an invalid value\", expected a sequence at line 1 column 42",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: invalid type: string \"unknown field `x`\", expected struct ChatCompletionRequest at line 1 column 20",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: truncation: unknown variant `Failed to deserialize the JSON body into the target type: missing field `x``, expected `auto` or `disabled` at line 1 column 110",
                "invalid_value",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: max tokens: unknown field `max tokens`, expected one of `model`, `input` at line 1 column 19",
                "unknown_parameter",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: températur: unknown field `températur`, expected one of `model`, `input` at line 1 column 15",
                "unknown_parameter",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: metadata.user id: invalid type: integer `5`, expected a string at line 1 column 40",
                "invalid_type",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: reasoning_effort: reasoning_effort must be a string, number, or null at line 1 column 42",
                "json_parse_error",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: invalid type\" at line 1 column 44",
                "json_parse_error",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: missing field `y`\" at line 1 column 48",
                "json_parse_error",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: a: b: unknown field `a: b`, expected one of `model`, `input` at line 1 column 12",
                "unknown_parameter",
            ),
        ] {
            assert_eq!(deserialize_code(message), code, "{message}");
        }
    }

    #[test]
    fn param_is_read_from_serde_paths_and_field_names() {
        for (message, param) in [
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: missing field `messages` at line 1 column 15",
                Some("messages"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: messages[0]: unknown field `foo`, expected one of `role`, `content` at line 1 column 40",
                Some("messages[0].foo"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: dependency.nope: unknown field `nope`, expected `version` at line 1 column 58",
                Some("dependency.nope"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: frobnicate: unknown field `frobnicate`, expected one of `model`, `input` at line 1 column 44",
                Some("frobnicate"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: messages[0].content: data did not match any variant of untagged enum Content at line 1 column 60",
                Some("messages[0].content"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: thinking: unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates` at line 1 column 71",
                Some("thinking"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: messages[1]: invalid value: `reasoning_content` and `reasoning` disagree; send one of them, or the same text in both at line 1 column 312",
                Some("messages[1]"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: invalid type: integer `5`, expected a string at line 1 column 10",
                None,
            ),
            (
                "Failed to deserialize the JSON body into the target type: reasoning_effort: unknown variant `missing field `x`, expected one of `low`, `medium`, `high` at line 1 column 60",
                Some("reasoning_effort"),
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: truncation: unknown variant `Failed to deserialize the JSON body into the target type: missing field `x``, expected `auto` or `disabled` at line 1 column 110",
                Some("truncation"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: max tokens: unknown field `max tokens`, expected one of `model`, `input` at line 1 column 19",
                Some("max tokens"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: températur: unknown field `températur`, expected one of `model`, `input` at line 1 column 15",
                Some("températur"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: metadata.user id: invalid type: integer `5`, expected a string at line 1 column 40",
                Some("metadata.user id"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: reasoning_effort: reasoning_effort must be a string, number, or null at line 1 column 42",
                Some("reasoning_effort"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: invalid type\" at line 1 column 44",
                Some("function_call"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: missing field `y`\" at line 1 column 48",
                Some("function_call"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: a: b: unknown field `a: b`, expected one of `model`, `input` at line 1 column 12",
                Some("a: b"),
            ),
            ("JSON syntax error: expected value at line 1 column 1", None),
            ("Missing Content-Type: application/json header", None),
        ] {
            assert_eq!(param_from_deserialize_message(message).as_deref(), param, "{message}");
        }
    }

    fn replayed_turn(reasoning: &str) -> String {
        json!({
            "model": "zai-org/GLM-5.3",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "list files"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning": reasoning,
                    "reasoning_content": "I should run ls.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "file.txt"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "terminal",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
                }
            }]
        })
        .to_string()
    }

    async fn chat_request(body: &str) -> Result<ChatCompletionRequest, (StatusCode, Value)> {
        let request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap_or_default();
        match ValidatedJson::<ChatCompletionRequest>::from_request(request, &()).await {
            Ok(ValidatedJson(body)) => Ok(body),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                Err((
                    status,
                    serde_json::from_slice(&bytes).unwrap_or(Value::Null),
                ))
            }
        }
    }

    #[tokio::test]
    async fn glm_flash_sampling_defaults_and_explicit_values() {
        for do_sample in [None, Some(Value::Null), Some(json!(true))] {
            let mut body = json!({
                "model": "zai-org/GLM-5.3-Flash",
                "messages": [{"role": "user", "content": "hi"}]
            });
            if let Some(do_sample) = do_sample {
                body["do_sample"] = do_sample;
            }
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(
                (req.temperature, req.top_p, req.top_k),
                (Some(1.0), Some(0.95), None)
            );

            body["temperature"] = json!(0.7);
            body["top_p"] = json!(0.8);
            body["top_k"] = json!(20);
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(
                (req.temperature, req.top_p, req.top_k),
                (Some(0.7), Some(0.8), Some(20))
            );

            body["top_p"] = json!(0);
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(
                (req.temperature, req.top_p, req.top_k),
                (Some(0.7), Some(1.0), Some(1))
            );
        }
    }

    #[tokio::test]
    async fn glm_flash_sampling_validates_effective_values_for_the_model_and_its_alias() {
        use crate::profile::ProviderProfile;

        const ALIAS: &str = "flash-sampling-chat-alias";
        const CHECKPOINT: &str = "flash-sampling-chat-checkpoint";
        ProviderProfile::register_model_aliases([
            (ALIAS, "zai-org/GLM-5.3-Flash"),
            ("glm-5.3-flash-sampling-checkpoint-alias", CHECKPOINT),
        ]);
        for model in [
            "zai-org/GLM-5.3-Flash",
            "GLM5.3-FLASH-FP8",
            ALIAS,
            CHECKPOINT,
        ] {
            let mut body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "do_sample": false, "temperature": 99, "top_p": -1, "top_k": 0
            });
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(
                (req.temperature, req.top_p, req.top_k),
                (Some(0.0), Some(1.0), Some(1))
            );

            body["top_k"] = json!(20);
            body["top_p"] = json!(0.9);
            body["do_sample"] = json!(true);
            body["temperature"] = json!(1.01);
            let (status, error) = chat_request(&body.to_string()).await.unwrap_err();
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(error["error"]["param"], "temperature");

            body["temperature"] = json!(-0.01);
            assert!(chat_request(&body.to_string()).await.is_err());
            for temperature in [0.0, 1.0] {
                body["temperature"] = json!(temperature);
                assert!(chat_request(&body.to_string()).await.is_ok());
            }
            for invalid in [json!(0), json!("false"), json!([]), json!({})] {
                body["do_sample"] = invalid;
                let (status, error) = chat_request(&body.to_string()).await.unwrap_err();
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert_eq!(error["error"]["param"], "do_sample");
            }
        }
    }

    #[tokio::test]
    async fn glm_flash_sampling_rules_do_not_reach_other_models() {
        for model in [
            "glm-5.3-air",
            "glm-5.3-flashlight",
            "glm53flash2",
            "local-model",
        ] {
            let mut body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "do_sample": false, "temperature": 1.5, "top_p": 0.7, "top_k": 20
            });
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(
                (req.temperature, req.top_p, req.top_k),
                (Some(1.5), Some(0.7), Some(20))
            );
            assert_eq!(req.other["do_sample"], false);
            body["do_sample"] = json!("false");
            let req = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(req.other["do_sample"], "false");
            body["top_p"] = json!(0);
            let (status, _) = chat_request(&body.to_string()).await.unwrap_err();
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
    }

    /// The Chat Completions extractor leaves a Flash budget past z.ai's hosted
    /// maximum (131,072) to the backend, under a model name and a registered
    /// alias alike, preserving both wire fields and their precedence. The shared
    /// lower bound still applies to each field.
    #[tokio::test]
    async fn glm53_flash_chat_output_budget() {
        use serde_json::json;

        use crate::profile::ProviderProfile;

        const ALIAS: &str = "opaque-glm-flash-budget-test";
        ProviderProfile::register_model_aliases([(ALIAS, "zai-org/GLM-5.3-Flash")]);

        for (model, flash) in [
            ("glm-5.3-flash", true),
            ("zai-org/GLM-5.3-Flash-FP8", true),
            ("glm53flash", false),
            (ALIAS, true),
            ("glm-5.3", false),
            ("glm-5.2", false),
            ("glm-5.3-flashlight", false),
            ("glm-5.3-flash2", false),
            ("local-model", false),
        ] {
            let mut body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}]
            });
            let request = chat_request(&body.to_string()).await.unwrap();
            assert_eq!(request.output_token_cap(), None, "{model}");
            if !flash {
                body["max_completion_tokens"] = json!(163_840);
                let request = chat_request(&body.to_string()).await.unwrap();
                assert_eq!(request.output_token_cap(), Some(163_840), "{model}");
                continue;
            }

            body["max_tokens"] = Value::Null;
            body["max_completion_tokens"] = Value::Null;
            assert_eq!(
                chat_request(&body.to_string())
                    .await
                    .unwrap()
                    .output_token_cap(),
                None
            );

            let mut minimum_only = body.clone();
            minimum_only["min_tokens"] = json!(65_537);
            assert!(chat_request(&minimum_only.to_string()).await.is_ok());

            for fields in [
                json!({"max_tokens": 1}),
                json!({"max_tokens": 131_073}),
                json!({"max_tokens": 262_144}),
                json!({"max_completion_tokens": 1}),
                json!({"max_completion_tokens": 1_048_576}),
                json!({"max_tokens": 262_144, "max_completion_tokens": 1}),
                json!({"max_tokens": 1, "max_completion_tokens": 262_144}),
            ] {
                let mut input = body.clone();
                input
                    .as_object_mut()
                    .unwrap()
                    .extend(fields.as_object().unwrap().clone());
                let request = chat_request(&input.to_string()).await.unwrap();
                assert_eq!(
                    request.output_token_cap().map(u64::from),
                    fields["max_completion_tokens"]
                        .as_u64()
                        .or_else(|| fields["max_tokens"].as_u64()),
                    "{input}"
                );
                let serialized = serde_json::to_value(request).unwrap();
                assert_eq!(serialized["max_tokens"], fields["max_tokens"], "{input}");
                assert_eq!(
                    serialized["max_completion_tokens"], fields["max_completion_tokens"],
                    "{input}"
                );
            }

            for (field, other) in [
                ("max_tokens", "max_completion_tokens"),
                ("max_completion_tokens", "max_tokens"),
            ] {
                for other_value in [Value::Null, json!(1)] {
                    body[field] = json!(0);
                    body[other] = other_value;
                    let (status, error) = chat_request(&body.to_string()).await.unwrap_err();
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
                    assert_eq!(
                        error["error"]["code"], "integer_below_min_value",
                        "{body}: {error}"
                    );
                    assert_eq!(error["error"]["param"], field, "{body}: {error}");
                }
            }
        }
    }

    #[tokio::test]
    async fn an_assistant_turn_spelling_its_reasoning_both_ways_is_a_request() {
        let request = chat_request(&replayed_turn("I should run ls."))
            .await
            .unwrap();
        let ChatMessage::Assistant { reasoning, .. } = &request.messages[1] else {
            panic!("{:?}: not an assistant message", request.messages[1]);
        };
        assert_eq!(reasoning.text.as_deref(), Some("I should run ls."));

        let (status, json) = chat_request(&replayed_turn("I should run pwd."))
            .await
            .unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(json["error"]["type"], "invalid_request_error", "{json}");
        assert_eq!(json["error"]["code"], "invalid_value", "{json}");
        assert_eq!(json["error"]["param"], "messages[1]", "{json}");
        assert!(
            json["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("`reasoning_content` and `reasoning` disagree")),
            "{json}"
        );
    }

    #[tokio::test]
    async fn a_built_in_rule_without_a_message_answers_a_sentence() {
        for (body, code, param, sentence) in [
            (
                r#"{"value": 1.5, "name": "x"}"#,
                "decimal_above_max_value",
                "value",
                "Invalid 'value': decimal above maximum value. Expected a value <= 1, but got 1.5 instead.",
            ),
            (
                r#"{"value": 1.1, "name": "x"}"#,
                "decimal_above_max_value",
                "value",
                "Invalid 'value': decimal above maximum value. Expected a value <= 1, but got 1.1 instead.",
            ),
            (
                r#"{"value": 0.5, "name": "x", "count": 0}"#,
                "integer_below_min_value",
                "count",
                "Invalid 'count': integer below minimum value. Expected an integer >= 1, but got 0 instead.",
            ),
            (
                r#"{"value": 0.5, "name": "toolongname"}"#,
                "string_above_max_length",
                "name",
                "Invalid 'name': string too long. Expected a string with maximum length 8, but got a string with length 11 instead.",
            ),
            (
                r#"{"value": 0.5, "name": ""}"#,
                "string_below_min_length",
                "name",
                "Invalid 'name': empty string. Expected a string with minimum length 1, but got an empty string instead.",
            ),
            (
                r#"{"value": 0.5, "name": "x", "metadata": {"a": "1", "b": "2", "c": "3"}}"#,
                "object_above_max_properties",
                "metadata",
                "Invalid 'metadata': too many properties. The object has 3 properties, but the maximum is 2.",
            ),
            (
                r#"{"value": 0.5, "name": "x", "tags": []}"#,
                "empty_array",
                "tags",
                "Invalid 'tags': empty array. Expected an array with minimum length 1, but got an empty array instead.",
            ),
        ] {
            let (status, json) = reject(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(json["error"]["code"], code, "{body}: {json}");
            assert_eq!(json["error"]["param"], param, "{body}: {json}");
            assert_eq!(json["error"]["message"], sentence, "{body}: {json}");
        }
    }

    enum ScriptedStep {
        Pending,
        Data(Bytes),
        Trailers(axum::http::HeaderMap),
        Error(std::io::Error),
    }

    struct ScriptedBody(std::collections::VecDeque<ScriptedStep>);

    impl http_body::Body for ScriptedBody {
        type Data = Bytes;
        type Error = std::io::Error;

        fn poll_frame(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
            match self.0.pop_front() {
                Some(ScriptedStep::Pending) => {
                    cx.waker().wake_by_ref();
                    std::task::Poll::Pending
                }
                Some(ScriptedStep::Data(data)) => {
                    std::task::Poll::Ready(Some(Ok(http_body::Frame::data(data))))
                }
                Some(ScriptedStep::Trailers(headers)) => {
                    std::task::Poll::Ready(Some(Ok(http_body::Frame::trailers(headers))))
                }
                Some(ScriptedStep::Error(err)) => std::task::Poll::Ready(Some(Err(err))),
                None => std::task::Poll::Ready(None),
            }
        }
    }

    async fn rejection_status_and_body(response: Response) -> (StatusCode, Bytes) {
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        (status, body)
    }

    #[tokio::test]
    async fn read_body_bytes_reads_empty_and_zero_length_frame_bodies() {
        let empty = read_body_bytes(Body::empty()).await;
        assert_eq!(empty.ok(), Some(Bytes::new()));

        let make_zeros = || {
            Body::new(ScriptedBody(
                [
                    ScriptedStep::Data(Bytes::new()),
                    ScriptedStep::Pending,
                    ScriptedStep::Data(Bytes::new()),
                ]
                .into(),
            ))
        };
        let read = read_body_bytes(make_zeros()).await;
        assert_eq!(read.ok(), Some(Bytes::new()));

        let mut refusals = Vec::with_capacity(2);
        for body in [Body::empty(), make_zeros()] {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(body)
                .unwrap_or_default();
            let Err(refused) = ValidatedJson::<TestRequest>::from_request(req, &()).await else {
                panic!("an empty body is not valid JSON");
            };
            let (status, bytes) = rejection_status_and_body(refused).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            refusals.push((status, bytes));
        }
        assert_eq!(refusals[0], refusals[1]);
    }

    #[tokio::test]
    async fn read_body_bytes_returns_single_frame_body_without_copying() {
        let payload = Bytes::from_static(br#"{"value":0.5,"name":"single"}"#);
        let expected_ptr = payload.as_ptr();
        let body = ScriptedBody(
            [
                ScriptedStep::Data(Bytes::new()),
                ScriptedStep::Data(payload.clone()),
                ScriptedStep::Data(Bytes::new()),
            ]
            .into(),
        );
        let Ok(read) = read_body_bytes(Body::new(body)).await else {
            panic!("single-frame body reads");
        };
        assert_eq!(read, payload);
        assert_eq!(
            read.as_ptr(),
            expected_ptr,
            "single-frame body returns the original buffer without copying"
        );

        for (content_type, expect_plain) in [
            ("application/json", true),
            ("application/vnd.api+json", false),
        ] {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, content_type)
                .body(Body::from(payload.clone()))
                .unwrap_or_default();
            assert_eq!(has_plain_json_content_type(&req), expect_plain);
            let Ok(ValidatedJson(parsed)) =
                ValidatedJson::<TestRequest>::from_request(req, &()).await
            else {
                panic!("single-frame request parses under {content_type}");
            };
            assert_eq!(parsed.name, "single");
        }
    }

    #[tokio::test]
    async fn read_body_bytes_coalesces_multi_frame_body_across_pending_polls() {
        let make_body = || {
            Body::new(ScriptedBody(
                [
                    ScriptedStep::Data(Bytes::from_static(br#"{"value":0."#)),
                    ScriptedStep::Pending,
                    ScriptedStep::Data(Bytes::new()),
                    ScriptedStep::Data(Bytes::from_static(br#"25,"name":"#)),
                    ScriptedStep::Pending,
                    ScriptedStep::Data(Bytes::from_static(br#""multi"}"#)),
                ]
                .into(),
            ))
        };

        let Ok(read) = read_body_bytes(make_body()).await else {
            panic!("multi-frame body reads");
        };
        assert_eq!(read.as_ref(), br#"{"value":0.25,"name":"multi"}"#);

        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(make_body())
            .unwrap_or_default();
        let Ok(ValidatedJson(parsed)) = ValidatedJson::<TestRequest>::from_request(req, &()).await
        else {
            panic!("multi-frame request parses");
        };
        assert_eq!(parsed.name, "multi");
    }

    #[tokio::test]
    async fn read_body_bytes_ignores_interleaved_and_trailing_trailer_frames() {
        let mut trailers = axum::http::HeaderMap::new();
        trailers.insert("x-checksum", HeaderValue::from_static("ok"));

        let body = ScriptedBody(
            [
                ScriptedStep::Data(Bytes::from_static(br#"{"value":0.5,"#)),
                ScriptedStep::Trailers(trailers.clone()),
                ScriptedStep::Data(Bytes::from_static(br#""name":"trailers"}"#)),
                ScriptedStep::Trailers(trailers.clone()),
            ]
            .into(),
        );
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(body))
            .unwrap_or_default();
        let Ok(ValidatedJson(parsed)) = ValidatedJson::<TestRequest>::from_request(req, &()).await
        else {
            panic!("trailer-interleaved body parses");
        };
        assert_eq!(parsed.name, "trailers");

        let trailer_only = ScriptedBody([ScriptedStep::Trailers(trailers)].into());
        let read = read_body_bytes(Body::new(trailer_only)).await;
        assert_eq!(read.ok(), Some(Bytes::new()));
    }

    #[tokio::test]
    async fn read_body_bytes_over_limit_matches_bytes_from_request_413() {
        let make_over_limit = |content_type: &'static str, multi: bool, stacked: bool| {
            let body = if multi {
                Body::new(ScriptedBody(
                    [
                        ScriptedStep::Data(Bytes::from_static(b"123456")),
                        ScriptedStep::Data(Bytes::from_static(b"789012")),
                    ]
                    .into(),
                ))
            } else {
                Body::from("123456789012")
            };
            let mut req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, content_type)
                .body(body)
                .unwrap_or_default();
            axum::extract::DefaultBodyLimit::max(8).apply(&mut req);
            if stacked {
                axum::RequestExt::with_limited_body(req)
            } else {
                req
            }
        };

        for content_type in ["application/json", "application/vnd.api+json"] {
            for multi in [false, true] {
                for stacked in [false, true] {
                    let Err(stock_err) =
                        Bytes::from_request(make_over_limit(content_type, multi, stacked), &())
                            .await
                    else {
                        panic!("axum Bytes rejects over-limit body");
                    };
                    let expected =
                        rejection_status_and_body(json_rejection(stock_err.into())).await;

                    let Err(refused) = ValidatedJson::<TestRequest>::from_request(
                        make_over_limit(content_type, multi, stacked),
                        &(),
                    )
                    .await
                    else {
                        panic!("ValidatedJson rejects over-limit body under {content_type}");
                    };
                    let actual = rejection_status_and_body(refused).await;
                    assert_eq!(actual.0, StatusCode::PAYLOAD_TOO_LARGE, "{content_type}");
                    assert_eq!(actual, expected, "{content_type}");
                }
            }
        }
    }

    #[tokio::test]
    async fn read_body_bytes_stream_error_matches_bytes_from_request_rejection() {
        let make_failing = || {
            let body = ScriptedBody(
                [
                    ScriptedStep::Data(Bytes::from_static(br#"{"value":0.5,"#)),
                    ScriptedStep::Error(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "connection reset",
                    )),
                ]
                .into(),
            );
            Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::new(body))
                .unwrap_or_default()
        };

        let Err(stock_err) = Bytes::from_request(make_failing(), &()).await else {
            panic!("axum Bytes rejects failing stream");
        };
        let expected = rejection_status_and_body(json_rejection(stock_err.into())).await;

        let Err(refused) = ValidatedJson::<TestRequest>::from_request(make_failing(), &()).await
        else {
            panic!("ValidatedJson rejects failing stream");
        };
        let actual = rejection_status_and_body(refused).await;
        assert_eq!(actual.0, StatusCode::BAD_REQUEST);
        assert_eq!(actual, expected);
    }

    /// A body reporting `is_end_stream() == true` after yielding its final
    /// frame stops without a trailing EOF `poll_frame` call on both single- and
    /// multi-frame streams, drops the body immediately, and handles empty or
    /// trailer frames at end of stream cleanly.
    #[tokio::test]
    async fn read_body_bytes_stops_on_is_end_stream_without_trailing_poll() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Arc,
        };

        struct EndStreamBody {
            frames: std::collections::VecDeque<ScriptedStep>,
            polls: Arc<AtomicUsize>,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for EndStreamBody {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        impl http_body::Body for EndStreamBody {
            type Data = Bytes;
            type Error = std::io::Error;

            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                self.polls.fetch_add(1, Ordering::SeqCst);
                match self.frames.pop_front() {
                    Some(ScriptedStep::Pending) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(ScriptedStep::Data(data)) => {
                        std::task::Poll::Ready(Some(Ok(http_body::Frame::data(data))))
                    }
                    Some(ScriptedStep::Trailers(headers)) => {
                        std::task::Poll::Ready(Some(Ok(http_body::Frame::trailers(headers))))
                    }
                    Some(ScriptedStep::Error(err)) => std::task::Poll::Ready(Some(Err(err))),
                    None => std::task::Poll::Ready(None),
                }
            }

            fn is_end_stream(&self) -> bool {
                self.frames.is_empty()
            }
        }

        // Single-frame body reporting `is_end_stream() == true` after frame 1:
        // polled once (no trailing EOF poll), dropped immediately, zero-copy.
        let payload = Bytes::from_static(br#"{"value":0.5,"name":"end-stream"}"#);
        let expected_ptr = payload.as_ptr();
        let polls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let body = Body::new(EndStreamBody {
            frames: [ScriptedStep::Data(payload.clone())].into(),
            polls: Arc::clone(&polls),
            dropped: Arc::clone(&dropped),
        });
        let Ok(read) = read_body_bytes(body).await else {
            panic!("single-frame end-stream body reads");
        };
        assert_eq!(read, payload);
        assert_eq!(read.as_ptr(), expected_ptr);
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert!(dropped.load(Ordering::SeqCst));

        // Multi-frame body reporting `is_end_stream() == true` on its last frame:
        // polled exactly twice, coalesced in order, dropped before return.
        let polls2 = Arc::new(AtomicUsize::new(0));
        let dropped2 = Arc::new(AtomicBool::new(false));
        let body2 = Body::new(EndStreamBody {
            frames: [
                ScriptedStep::Data(Bytes::from_static(br#"{"value":0.5,"#)),
                ScriptedStep::Data(Bytes::from_static(br#""name":"two"}"#)),
            ]
            .into(),
            polls: Arc::clone(&polls2),
            dropped: Arc::clone(&dropped2),
        });
        let Ok(read2) = read_body_bytes(body2).await else {
            panic!("two-frame end-stream body reads");
        };
        assert_eq!(read2.as_ref(), br#"{"value":0.5,"name":"two"}"#);
        assert_eq!(polls2.load(Ordering::SeqCst), 2);
        assert!(dropped2.load(Ordering::SeqCst));

        // Empty data frame and trailer frame at end of stream each complete in 1 poll.
        for step in [
            ScriptedStep::Data(Bytes::new()),
            ScriptedStep::Trailers(axum::http::HeaderMap::new()),
        ] {
            let polls3 = Arc::new(AtomicUsize::new(0));
            let dropped3 = Arc::new(AtomicBool::new(false));
            let body3 = Body::new(EndStreamBody {
                frames: [step].into(),
                polls: Arc::clone(&polls3),
                dropped: Arc::clone(&dropped3),
            });
            let Ok(read3) = read_body_bytes(body3).await else {
                panic!("empty/trailer end-stream body reads");
            };
            assert!(read3.is_empty());
            assert_eq!(polls3.load(Ordering::SeqCst), 1);
            assert!(dropped3.load(Ordering::SeqCst));
        }
    }

    #[tokio::test]
    async fn read_body_bytes_coalesces_four_plus_frames_and_pending_resumes() {
        type Case = (&'static [Option<&'static [u8]>], &'static [u8]);
        let cases: &[Case] = &[
            (&[Some(b"a"), Some(b"b"), Some(b"c"), Some(b"d")], b"abcd"),
            (
                &[
                    Some(b"a"),
                    Some(b"b"),
                    Some(b"c"),
                    Some(b"d"),
                    Some(b"e"),
                    Some(b"f"),
                ],
                b"abcdef",
            ),
            (&[Some(b"a"), None, Some(b"b"), None, Some(b"c")], b"abc"),
            (
                &[Some(b"a"), Some(b"b"), None, Some(b"c"), Some(b"d")],
                b"abcd",
            ),
            (
                &[
                    Some(b"a"),
                    Some(b"b"),
                    None,
                    Some(b"c"),
                    Some(b"d"),
                    None,
                    Some(b"e"),
                ],
                b"abcde",
            ),
            (
                &[Some(b"a"), Some(b"b"), Some(b"c"), None, Some(b"d")],
                b"abcd",
            ),
            (
                &[
                    Some(b"a"),
                    Some(b"b"),
                    Some(b"c"),
                    Some(b"d"),
                    None,
                    Some(b"e"),
                ],
                b"abcde",
            ),
            (
                &[
                    Some(b"a"),
                    Some(b"b"),
                    Some(b"c"),
                    Some(b"d"),
                    Some(b"e"),
                    None,
                    Some(b"f"),
                ],
                b"abcdef",
            ),
            (
                &[
                    Some(b"a"),
                    None,
                    Some(b"b"),
                    Some(b"c"),
                    Some(b"d"),
                    None,
                    Some(b"e"),
                ],
                b"abcde",
            ),
        ];

        for (steps, expected) in cases {
            let frames = steps
                .iter()
                .map(|step| match step {
                    Some(bytes) => ScriptedStep::Data(Bytes::from_static(bytes)),
                    None => ScriptedStep::Pending,
                })
                .collect();
            let Ok(read) = read_body_bytes(Body::new(ScriptedBody(frames))).await else {
                panic!("scripted streaming body reads");
            };
            assert_eq!(read.as_ref(), *expected);
        }
    }

    #[test]
    fn validated_json_future_state_stays_within_64_bytes() {
        let req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap_or_default();
        let fut = ValidatedJson::<ChatCompletionRequest>::from_request(req, &());
        let bytes = size_of_val(&fut);
        assert!(
            bytes <= 64,
            "ValidatedJsonFuture grew to {bytes} bytes (budget <= 64)"
        );
    }

    #[test]
    fn json_header_check_matches_full_lookup_across_single_multi_duplicate_and_large_maps() {
        let cases: &[&[(&str, &str)]] = &[
            &[],
            &[("content-type", "application/json")],
            &[("content-type", "application/json; charset=utf-8")],
            &[("content-type", "text/plain")],
            &[("content-type", "application/problem+json")],
            &[("content-encoding", "gzip")],
            &[("x-other", "1")],
            &[
                ("content-type", "application/json"),
                ("content-type", "text/plain"),
            ],
            &[
                ("content-type", "text/plain"),
                ("content-type", "application/json"),
            ],
            &[
                ("host", "api.example.com"),
                ("authorization", "Bearer tok"),
                ("user-agent", "client/1.0"),
                ("content-type", "application/json"),
            ],
            &[
                ("content-encoding", "identity"),
                ("content-type", "application/json"),
            ],
            &[
                ("host", "api.example.com"),
                ("authorization", "Bearer tok"),
                ("user-agent", "client/1.0"),
                ("accept", "application/json"),
                ("x-req-id", "r1"),
                ("x-trace-id", "t1"),
                ("x-tenant", "acme"),
                ("content-type", "application/json"),
            ],
            &[
                ("host", "api.example.com"),
                ("authorization", "Bearer tok"),
                ("user-agent", "client/1.0"),
                ("accept", "application/json"),
                ("x-req-id", "r1"),
                ("x-trace-id", "t1"),
                ("content-encoding", "gzip"),
                ("content-type", "application/json"),
                ("content-type", "text/plain"),
            ],
        ];
        for pairs in cases {
            let mut headers = axum::http::HeaderMap::new();
            for &(name, value) in *pairs {
                let Ok(header_name) = axum::http::HeaderName::from_bytes(name.as_bytes()) else {
                    panic!("valid header name {name}");
                };
                let Ok(header_val) = HeaderValue::from_str(value) else {
                    panic!("valid header value {value}");
                };
                headers.append(header_name, header_val);
            }
            let got = json_header_check(&headers);
            let want_ce = headers.contains_key(CONTENT_ENCODING);
            let want_plain = headers
                .get(CONTENT_TYPE)
                .is_some_and(is_plain_json_content_type);
            assert_eq!(got.has_content_encoding, want_ce, "cases={pairs:?}");
            assert_eq!(got.plain_json, want_plain, "cases={pairs:?}");
        }
    }

    #[tokio::test]
    async fn validated_json_future_preserves_order_across_five_frames_and_pending() {
        let frames = [
            ScriptedStep::Data(Bytes::from_static(br#"{"model":"gpt-4","#)),
            ScriptedStep::Data(Bytes::from_static(br#""messages":[{"#)),
            ScriptedStep::Data(Bytes::from_static(br#""role":"user","#)),
            ScriptedStep::Data(Bytes::from_static(br#""content":"alpha-"#)),
            ScriptedStep::Data(Bytes::from_static(b"beta-")),
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#"gamma"}]}"#)),
        ]
        .into();
        let req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(ScriptedBody(frames)))
            .unwrap_or_default();
        let Ok(ValidatedJson(parsed)) =
            ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await
        else {
            panic!("five-frame pending ChatCompletionRequest must succeed");
        };
        assert_eq!(parsed.model, "gpt-4");
        assert!(matches!(
            parsed.messages.as_slice(),
            [ChatMessage::User {
                content: crate::chat::MessageContent::Text(text),
                ..
            }] if text == "alpha-beta-gamma"
        ));
    }

    #[tokio::test]
    async fn validated_json_future_resumes_across_pending_frames_and_cold_paths() {
        let plain_frames = [
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#"{"value":0.5,"#)),
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#""name":"stream"}"#)),
        ]
        .into();
        let plain_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(ScriptedBody(plain_frames)))
            .unwrap_or_default();
        let mut plain_fut =
            std::pin::pin!(ValidatedJson::<TestRequest>::from_request(plain_req, &()));
        let Ok(ValidatedJson(parsed)) = plain_fut.as_mut().await else {
            panic!("multi-frame pending JSON body extracts");
        };
        assert_eq!(parsed.name, "stream");
        let Err(repoll) =
            std::future::poll_fn(|cx| std::future::Future::poll(plain_fut.as_mut(), cx)).await
        else {
            panic!("polling after completion returns an error");
        };
        assert_eq!(repoll.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            repoll.extensions().get::<RejectionCode>(),
            Some(&RejectionCode("invalid_json".to_string()))
        );

        let invalid_frames = [
            ScriptedStep::Data(Bytes::from_static(br#"{"value":2.0,"#)),
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#""name":"bad"}"#)),
        ]
        .into();
        let invalid_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(ScriptedBody(invalid_frames)))
            .unwrap_or_default();
        let Err(invalid_resp) = ValidatedJson::<TestRequest>::from_request(invalid_req, &()).await
        else {
            panic!("out-of-range multi-frame body is rejected");
        };
        assert_eq!(invalid_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            invalid_resp.extensions().get::<RejectionCode>(),
            Some(&RejectionCode("decimal_above_max_value".to_string()))
        );

        let compressed = gzip(br#"{"value":0.25,"name":"gz"}"#);
        let mid = compressed.len() / 2;
        let gz_frames = [
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::copy_from_slice(&compressed[..mid])),
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::copy_from_slice(&compressed[mid..])),
        ]
        .into();
        let gz_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "gzip")
            .body(Body::new(ScriptedBody(gz_frames)))
            .unwrap_or_default();
        let Ok(ValidatedJson(gz_parsed)) =
            ValidatedJson::<TestRequest>::from_request(gz_req, &()).await
        else {
            panic!("multi-frame gzipped JSON body extracts");
        };
        assert_eq!(gz_parsed.name, "gz");

        let br_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "br")
            .body(Body::from(r#"{"value":0.5,"name":"br"}"#))
            .unwrap_or_default();
        let mut br_fut = std::pin::pin!(ValidatedJson::<TestRequest>::from_request(br_req, &()));
        let Err(br_resp) = br_fut.as_mut().await else {
            panic!("unsupported Content-Encoding is rejected");
        };
        assert_eq!(br_resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(
            br_resp.headers().get(ACCEPT_ENCODING),
            Some(&HeaderValue::from_static("identity"))
        );
        let Err(br_repoll) =
            std::future::poll_fn(|cx| std::future::Future::poll(br_fut.as_mut(), cx)).await
        else {
            panic!("cold future repoll after completion returns an error");
        };
        assert_eq!(br_repoll.status(), StatusCode::BAD_REQUEST);

        let problem_frames = [
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#"{"value":0.5,"#)),
            ScriptedStep::Pending,
            ScriptedStep::Data(Bytes::from_static(br#""name":"alt"}"#)),
        ]
        .into();
        let problem_req = Request::builder()
            .header(CONTENT_TYPE, "application/problem+json")
            .body(Body::new(ScriptedBody(problem_frames)))
            .unwrap_or_default();
        let Ok(ValidatedJson(alt)) =
            ValidatedJson::<TestRequest>::from_request(problem_req, &()).await
        else {
            panic!("non-plain +json Content-Type extracts through cold path");
        };
        assert_eq!(alt.name, "alt");

        let identity_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_ENCODING, "identity")
            .body(Body::from(r#"{"value":0.5,"name":"id"}"#))
            .unwrap_or_default();
        let Ok(ValidatedJson(ident)) =
            ValidatedJson::<TestRequest>::from_request(identity_req, &()).await
        else {
            panic!("identity Content-Encoding extracts cleanly");
        };
        assert_eq!(ident.name, "id");

        let text_req = Request::builder()
            .header(CONTENT_TYPE, "text/plain")
            .body(Body::from(r#"{"value":0.5,"name":"txt"}"#))
            .unwrap_or_default();
        let Err(text_resp) = ValidatedJson::<TestRequest>::from_request(text_req, &()).await else {
            panic!("text/plain Content-Type is rejected");
        };
        assert_eq!(text_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            text_resp.extensions().get::<RejectionCode>(),
            Some(&RejectionCode("json_parse_error".to_string()))
        );

        let mut big_req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"value":0.5,"name":"too-long-for-limit"}"#))
            .unwrap_or_default();
        axum::extract::DefaultBodyLimit::max(8).apply(&mut big_req);
        let Err(big_resp) = ValidatedJson::<TestRequest>::from_request(big_req, &()).await else {
            panic!("body over DefaultBodyLimit is rejected");
        };
        assert_eq!(big_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            big_resp.extensions().get::<RejectionCode>(),
            Some(&RejectionCode("request_body_too_large".to_string()))
        );
    }
}

#[cfg(all(test, feature = "axum"))]
mod query_tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize)]
    struct Page {
        limit: Option<usize>,
    }

    async fn extract(uri: &str) -> Result<Option<usize>, (StatusCode, Value)> {
        let request = Request::builder().uri(uri).body(()).unwrap_or_default();
        let (mut parts, ()) = request.into_parts();
        match ValidatedQuery::<Page>::from_request_parts(&mut parts, &()).await {
            Ok(ValidatedQuery(page)) => Ok(page.limit),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                Err((status, serde_json::from_slice(&bytes).unwrap_or_default()))
            }
        }
    }

    #[tokio::test]
    async fn a_query_string_the_type_does_not_take_is_refused_in_the_envelope() {
        assert_eq!(extract("/list?limit=5").await, Ok(Some(5)));
        assert_eq!(extract("/list").await, Ok(None));
        let (status, body) = extract("/list?limit=-1").await.unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["code"], "invalid_value", "{body}");
        assert_eq!(body["error"]["param"], "limit", "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .starts_with(QUERY_PREFIX),
            "{body}"
        );
    }
}

#[cfg(all(test, feature = "axum"))]
mod path_tests {
    use super::*;

    #[tokio::test]
    async fn a_rejection_of_the_routes_own_making_keeps_the_frameworks_answer() {
        let request = Request::builder()
            .uri("/items/7")
            .body(())
            .unwrap_or_default();
        let (mut parts, ()) = request.into_parts();
        let Err(response) = ValidatedPath::<u32>::from_request_parts(&mut parts, &()).await else {
            panic!("a request no route matched carries no path parameters");
        };
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("");
        assert!(content_type.starts_with("text/plain"), "{content_type}");
    }
}

#[cfg(all(test, feature = "axum"))]
mod pool_tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize, Validate)]
    struct ReadOn {
        #[serde(deserialize_with = "this_thread")]
        parsed: Option<std::thread::ThreadId>,
        #[serde(skip)]
        normalized: Option<std::thread::ThreadId>,
        #[validate(length(max = 3))]
        tag: String,
        pad: String,
    }

    fn this_thread<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<std::thread::ThreadId>, D::Error> {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(Some(std::thread::current().id()))
    }

    impl Normalizable for ReadOn {
        fn normalize(&mut self) {
            self.normalized = Some(std::thread::current().id());
        }
    }

    fn padded(head: &str, len: usize) -> String {
        let open = format!(r#"{{{head},"pad":""#);
        let pad = "a".repeat(len - open.len() - 2);
        format!(r#"{open}{pad}"}}"#)
    }

    async fn read_on(body: String) -> Result<ReadOn, (StatusCode, Vec<u8>)> {
        read_as(body).await
    }

    async fn read_as<T>(body: String) -> Result<T, (StatusCode, Vec<u8>)>
    where
        T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    {
        read_under("application/json", body).await
    }

    async fn read_under<T>(content_type: &str, body: String) -> Result<T, (StatusCode, Vec<u8>)>
    where
        T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    {
        let mut request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", content_type)
            .body(Body::from(body))
            .unwrap_or_default();
        axum::extract::DefaultBodyLimit::max(2 * PARSE_OFFLOAD_MIN_BYTES).apply(&mut request);
        match ValidatedJson::<T>::from_request(request, &()).await {
            Ok(ValidatedJson(read)) => Ok(read),
            Err(response) => {
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                Err((status, bytes.to_vec()))
            }
        }
    }

    #[tokio::test]
    async fn a_body_is_read_on_the_blocking_pool_from_the_bound_on_and_answers_the_same() {
        let here = std::thread::current().id();
        let (under, at) = (PARSE_OFFLOAD_MIN_BYTES - 1, PARSE_OFFLOAD_MIN_BYTES);
        let valid = r#""parsed":0,"tag":"ok""#;

        let Ok(read) = read_on(padded(valid, under)).await else {
            panic!("a body under the bound is read");
        };
        assert_eq!((read.parsed, read.normalized), (Some(here), Some(here)));
        assert_eq!(
            (read.tag.as_str(), read.pad.len()),
            ("ok", under - valid.len() - 11)
        );

        let Ok(read) = read_on(padded(valid, at)).await else {
            panic!("a body at the bound is read");
        };
        assert!(read.parsed.is_some_and(|thread| thread != here));
        assert_eq!(read.normalized, read.parsed, "one job reads the body");
        assert_eq!(
            (read.tag.as_str(), read.pad.len()),
            ("ok", at - valid.len() - 11)
        );

        for refused in [r#""parsed":0,"tag":7"#, r#""parsed":0,"tag":"long""#] {
            let (Err(in_place), Err(pooled)) = (
                read_on(padded(refused, under)).await,
                read_on(padded(refused, at)).await,
            ) else {
                panic!("{refused} is refused on both sides of the bound");
            };
            assert_eq!(in_place.0, StatusCode::BAD_REQUEST, "{refused}");
            assert_eq!(in_place, pooled, "{refused}");
        }
    }

    #[tokio::test]
    async fn a_body_of_another_json_type_is_read_on_the_blocking_pool_from_the_bound_on() {
        const SUFFIXED: &str = "application/vnd.api+json";
        let here = std::thread::current().id();
        let (under, at) = (PARSE_OFFLOAD_MIN_BYTES - 1, PARSE_OFFLOAD_MIN_BYTES);
        let valid = r#""parsed":0,"tag":"ok""#;

        let Ok(read) = read_under::<ReadOn>(SUFFIXED, padded(valid, under)).await else {
            panic!("a body under the bound is read");
        };
        assert_eq!((read.parsed, read.normalized), (Some(here), Some(here)));

        let Ok(read) = read_under::<ReadOn>(SUFFIXED, padded(valid, at)).await else {
            panic!("a body at the bound is read");
        };
        assert!(read.parsed.is_some_and(|thread| thread != here));
        assert_eq!(read.normalized, read.parsed, "one job reads the body");
        assert_eq!(
            (read.tag.as_str(), read.pad.len()),
            ("ok", at - valid.len() - 11)
        );

        for refused in [r#""parsed":0,"tag":7"#, r#""parsed":0,"tag":"long""#] {
            let (Err(in_place), Err(pooled)) = (
                read_under::<ReadOn>(SUFFIXED, padded(refused, under)).await,
                read_under::<ReadOn>(SUFFIXED, padded(refused, at)).await,
            ) else {
                panic!("{refused} is refused on both sides of the bound");
            };
            assert_eq!(in_place.0, StatusCode::BAD_REQUEST, "{refused}");
            assert_eq!(in_place, pooled, "{refused}");
        }

        let past_the_limit = padded(valid, 2 * PARSE_OFFLOAD_MIN_BYTES + 1);
        let Err((status, body)) = read_under::<ReadOn>("text/plain", past_the_limit).await else {
            panic!("a type the extractor refuses is refused");
        };
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("Missing Content-Type"));
    }

    #[derive(Debug, Deserialize, Validate)]
    struct FreePermits {
        #[serde(deserialize_with = "free_permits")]
        free: usize,
        pad: String,
    }

    fn free_permits<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Ok(parse_permits().available_permits())
    }

    impl Normalizable for FreePermits {}

    /// Two cases that each took all permits but one would wait for each other.
    static PERMIT_CASES: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn a_read_on_the_blocking_pool_holds_a_permit_while_it_runs() {
        let _alone = PERMIT_CASES.lock().await;
        let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        let Ok(others) = u32::try_from(all - 1) else {
            panic!("the permits are counted in 32 bits");
        };
        let Ok(_others) = parse_permits().acquire_many(others).await else {
            panic!("the permits are never closed");
        };
        let head = r#""free":7"#;
        let Ok(read) = read_as::<FreePermits>(padded(head, PARSE_OFFLOAD_MIN_BYTES)).await else {
            panic!("a body at the bound is read");
        };
        assert_eq!(read.free, 0, "the job holds the one permit left");
        assert_eq!(read.pad.len(), PARSE_OFFLOAD_MIN_BYTES - head.len() - 11);
    }

    #[test]
    fn a_body_at_the_bound_waits_while_every_permit_is_taken() {
        let _alone = PERMIT_CASES.blocking_lock();
        let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
        else {
            panic!("a runtime is built");
        };
        runtime.block_on(async {
            let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
            let Ok(all) = u32::try_from(all) else {
                panic!("the permits are counted in 32 bits");
            };
            let Ok(taken) = parse_permits().acquire_many(all).await else {
                panic!("the permits are never closed");
            };
            let head = r#""free":7"#;
            let mut read = std::pin::pin!(read_as::<FreePermits>(padded(
                head,
                PARSE_OFFLOAD_MIN_BYTES
            )));
            for _ in 0..2 {
                let pending = std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(
                        std::future::Future::poll(read.as_mut(), cx).is_pending(),
                    )
                })
                .await;
                assert!(pending, "no job reads the body while every permit is taken");
                assert!(tokio::task::spawn_blocking(|| ()).await.is_ok());
            }
            drop(taken);
            let Ok(read) = read.await else {
                panic!("a body at the bound is read once a permit is free");
            };
            assert_eq!(read.pad.len(), PARSE_OFFLOAD_MIN_BYTES - head.len() - 11);
        });
    }

    static PARKED_BEGAN: AtomicBool = AtomicBool::new(false);
    static PARKED_GOES: AtomicBool = AtomicBool::new(false);

    fn parked<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        PARKED_BEGAN.store(true, Ordering::SeqCst);
        let waits = std::time::Instant::now();
        while !PARKED_GOES.load(Ordering::SeqCst)
            && waits.elapsed() < std::time::Duration::from_secs(10)
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(true)
    }

    #[derive(Debug, Deserialize, Validate)]
    #[expect(dead_code, reason = "the case drops the read before it answers")]
    struct Parked {
        #[serde(deserialize_with = "parked")]
        parked: bool,
        pad: String,
    }

    impl Normalizable for Parked {}

    #[tokio::test]
    async fn a_request_dropped_while_its_body_is_parsed_holds_its_permit_until_the_parse_ends() {
        let _alone = PERMIT_CASES.lock().await;
        let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        let Ok(others) = u32::try_from(all - 1) else {
            panic!("the permits are counted in 32 bits");
        };
        let Ok(_others) = parse_permits().acquire_many(others).await else {
            panic!("the permits are never closed");
        };
        let began = {
            let mut read = std::pin::pin!(read_as::<Parked>(padded(
                r#""parked":0"#,
                PARSE_OFFLOAD_MIN_BYTES
            )));
            let waits = std::time::Instant::now();
            while !PARKED_BEGAN.load(Ordering::SeqCst)
                && waits.elapsed() < std::time::Duration::from_secs(10)
            {
                let pending = std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(
                        std::future::Future::poll(read.as_mut(), cx).is_pending(),
                    )
                })
                .await;
                assert!(pending, "the read waits for its parked parse");
                tokio::task::yield_now().await;
            }
            PARKED_BEGAN.load(Ordering::SeqCst)
        };
        let free_behind_the_drop = parse_permits().available_permits();
        PARKED_GOES.store(true, Ordering::SeqCst);
        assert!(began, "the parse began");
        assert_eq!(
            free_behind_the_drop, 0,
            "the permit came back before the parse ended"
        );
    }

    static PROBE_ANSWERED: AtomicBool = AtomicBool::new(false);

    fn probe_answered<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        let waits = std::time::Instant::now();
        while !PROBE_ANSWERED.load(Ordering::SeqCst)
            && waits.elapsed() < std::time::Duration::from_secs(2)
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(PROBE_ANSWERED.load(Ordering::SeqCst))
    }

    #[derive(Debug, Deserialize, Validate)]
    struct Stalls {
        #[serde(deserialize_with = "probe_answered")]
        answered: bool,
        pad: String,
    }

    impl Normalizable for Stalls {}

    #[tokio::test]
    async fn a_probe_is_answered_while_a_route_parses_a_long_body_on_one_runtime_thread() {
        async fn route(ValidatedJson(body): ValidatedJson<Stalls>) -> String {
            format!("{} {}", body.answered, body.pad.len())
        }

        let body = padded(r#""answered":0"#, PARSE_OFFLOAD_MIN_BYTES);
        let mut request = Request::builder()
            .method("POST")
            .uri("/")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap_or_default();
        axum::extract::DefaultBodyLimit::max(2 * PARSE_OFFLOAD_MIN_BYTES).apply(&mut request);
        let probe = async { PROBE_ANSWERED.store(true, Ordering::SeqCst) };
        let (response, ()) = tokio::join!(axum::handler::Handler::call(route, request, ()), probe);
        let answer = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        assert_eq!(
            String::from_utf8_lossy(&answer),
            format!("true {}", PARSE_OFFLOAD_MIN_BYTES - 23),
            "the probe waited for the parse"
        );
    }

    #[derive(Deserialize, Validate)]
    struct Panics {
        pad: String,
    }

    impl Normalizable for Panics {
        fn normalize(&mut self) {
            std::panic::resume_unwind(Box::new(format!(
                "the read of {} bytes of pad panics on {:?}",
                self.pad.len(),
                std::thread::current().id()
            )));
        }
    }

    #[test]
    fn a_read_that_panics_unwinds_in_the_task_that_asked_on_both_sides_of_the_bound() {
        let here = std::thread::current().id();
        for (len, pooled) in [
            (PARSE_OFFLOAD_MIN_BYTES - 1, false),
            (PARSE_OFFLOAD_MIN_BYTES, true),
        ] {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                panic!("a runtime is built");
            };
            let pad = len - r#"{"pad":""}"#.len();
            let mut request = Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(Body::from(format!(r#"{{"pad":"{}"}}"#, "a".repeat(pad))))
                .unwrap_or_default();
            axum::extract::DefaultBodyLimit::max(2 * PARSE_OFFLOAD_MIN_BYTES).apply(&mut request);
            let Err(raised) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                runtime
                    .block_on(ValidatedJson::<Panics>::from_request(request, &()))
                    .is_ok()
            })) else {
                panic!("a read of {len} bytes that panics ends its task");
            };
            let message = raised.downcast_ref::<String>().map_or("", String::as_str);
            let in_place = format!("the read of {pad} bytes of pad panics on {here:?}");
            assert!(
                message.starts_with(&format!("the read of {pad} bytes of pad panics on ")),
                "{len} bytes: {message}"
            );
            assert_eq!(message != in_place, pooled, "{len} bytes: {message}");
        }
    }

    #[test]
    fn a_body_the_pool_never_ran_is_read_in_place() {
        let runtime = || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
        };
        let (Ok(ended), Ok(serves)) = (runtime(), runtime()) else {
            panic!("two runtimes are built");
        };
        let pool_of_the_ended = ended.handle().clone();
        drop(ended);
        let here = std::thread::current().id();
        let valid = r#""parsed":0,"tag":"ok""#;
        let read = serves.block_on(async {
            let _entered = pool_of_the_ended.enter();
            read_on(padded(valid, PARSE_OFFLOAD_MIN_BYTES)).await
        });
        let Ok(read) = read else {
            panic!("a body the pool never ran is read");
        };
        assert_eq!((read.parsed, read.normalized), (Some(here), Some(here)));
        assert_eq!(
            (read.tag.as_str(), read.pad.len()),
            ("ok", PARSE_OFFLOAD_MIN_BYTES - valid.len() - 11)
        );
    }

    #[tokio::test]
    async fn in_place_typed_poll_matches_stock_parity_for_chat_and_generate() {
        use crate::{chat::ChatCompletionRequest, generate::GenerateRequest};

        let run_chat = |body: Vec<u8>| async move {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request builds");
            ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await
        };
        let run_gen = |body: Vec<u8>| async move {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request builds");
            ValidatedJson::<GenerateRequest>::from_request(req, &()).await
        };

        let ok_chat = run_chat(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"extra_k":1}"#.to_vec(),
        )
        .await;
        let Ok(ValidatedJson(chat)) = ok_chat else {
            panic!("valid chat request must succeed");
        };
        assert_eq!(chat.model, "m");
        assert_eq!(chat.messages.len(), 1);
        assert!(chat.skip_special_tokens);
        assert!(chat.separate_reasoning);
        assert!(chat.stream_reasoning);
        assert_eq!(chat.other.get("extra_k"), Some(&serde_json::json!(1)));

        let ok_gen = run_gen(
            br#"{"text":"hi","sampling_params":{"max_new_tokens":8,"temperature":0}}"#.to_vec(),
        )
        .await;
        let Ok(ValidatedJson(gen)) = ok_gen else {
            panic!("valid generate request must succeed");
        };
        assert_eq!(gen.text.as_deref(), Some("hi"));
        assert_eq!(gen.model, "unknown");

        for bad in [
            vec![0xff, 0xfe],
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]} trailing"#.to_vec(),
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"model":"m2"}"#.to_vec(),
            br#"{"model":"m","messages":[]}"#.to_vec(),
            br#"{"model":"m"}"#.to_vec(),
        ] {
            let direct_err = match run_chat(bad.clone()).await {
                Err(resp) => resp,
                Ok(_) => panic!("malformed/invalid chat body must fail"),
            };
            let stock_err = match stock::<ChatCompletionRequest>(Bytes::from(bad)) {
                Err(resp) => resp,
                Ok(_) => panic!("stock chat read must fail"),
            };
            assert_eq!(direct_err.status(), stock_err.status());
            let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(db, sb);
        }

        for bad in [
            vec![0xff, 0xfe],
            br#"{"text":"hi"} trailing"#.to_vec(),
            br#"{"text":"hi","text":"dup"}"#.to_vec(),
            b"{}".to_vec(),
        ] {
            let direct_err = match run_gen(bad.clone()).await {
                Err(resp) => resp,
                Ok(_) => panic!("malformed/invalid generate body must fail"),
            };
            let stock_err = match stock::<GenerateRequest>(Bytes::from(bad)) {
                Err(resp) => resp,
                Ok(_) => panic!("stock generate read must fail"),
            };
            assert_eq!(direct_err.status(), stock_err.status());
            let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(db, sb);
        }
    }

    #[tokio::test]
    async fn typed_poll_chat_hot_and_cold_spill_matches_stock_parity() {
        use crate::chat::ChatCompletionRequest;

        let run_chat = |body: &'static [u8]| async move {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request builds");
            ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await
        };

        let accepted: &[&[u8]] = &[
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.7,"top_p":0.9,"max_tokens":16,"max_completion_tokens":32,"stream":true}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"Return JSON."}],"response_format":{"type":"json_object"}}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":1,"stop":["END"],"seed":42,"user":"u1","frequency_penalty":0.1}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.5,"lora_path":"a","rid":"r1","extra_b":2}"#,
            br#"{"extra_a":1,"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.5,"extra_b":2}"#,
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"deepseek-v4-pro","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"kimi-k2","messages":[{"role":"user","content":"hi"}]}"#,
        ];
        for body in accepted {
            let Ok(ValidatedJson(direct)) = run_chat(body).await else {
                panic!(
                    "direct chat read failed for {}",
                    String::from_utf8_lossy(body)
                );
            };
            let Ok(ValidatedJson(stock_req)) =
                stock::<ChatCompletionRequest>(Bytes::from_static(body))
            else {
                panic!(
                    "stock chat read failed for {}",
                    String::from_utf8_lossy(body)
                );
            };
            if direct.model == "deepseek-v4-pro" {
                assert_eq!(
                    direct
                        .chat_template_kwargs
                        .as_ref()
                        .and_then(|kw| kw.get("thinking")),
                    Some(&Value::Bool(true))
                );
            }
            assert_eq!(
                serde_json::to_value(&direct).expect("serialize direct"),
                serde_json::to_value(&stock_req).expect("serialize stock"),
                "accepted body mismatch for {}",
                String::from_utf8_lossy(body)
            );
        }

        let rejected: &[&[u8]] = &[
            br#"{"model":"m","messages":[]}"#,
            br#"{"model":"m","messages":[{"role":"root","content":"hi"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":2.5}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream_options":{"include_usage":true}}"#,
            br#"{"extra_a":1,"model":"m","messages":[{"role":"user","content":"hi"}],"model":"dup"}"#,
            br#"{"model":"m","lora_path":"a","messages":[{"role":"user","content":"hi"}],"temperature":0.5,"temperature":0.6}"#,
            br#"{"model":"m","lora_path":"a"}"#,
            br#"{"extra_a":1,"messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":10,"max_completion_tokens":20}"#,
            br#"{"model":"gpt-4o","messages":[{"role":"tool","tool_call_id":"call_1","content":"ok"}]}"#,
        ];
        for body in rejected {
            let Err(direct_err) = run_chat(body).await else {
                panic!(
                    "direct chat read must fail for {}",
                    String::from_utf8_lossy(body)
                );
            };
            let Err(stock_err) = stock::<ChatCompletionRequest>(Bytes::from_static(body)) else {
                panic!(
                    "stock chat read must fail for {}",
                    String::from_utf8_lossy(body)
                );
            };
            assert_eq!(direct_err.status(), stock_err.status());
            let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(
                db,
                sb,
                "rejection body mismatch for {}",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[tokio::test]
    async fn pending_and_multiframe_chat_bodies_use_direct_poll_path() {
        use crate::chat::ChatCompletionRequest;

        struct PendingFrames(std::collections::VecDeque<Option<Bytes>>);

        impl http_body::Body for PendingFrames {
            type Data = Bytes;
            type Error = std::io::Error;

            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.0.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(data)) => {
                        std::task::Poll::Ready(Some(Ok(http_body::Frame::data(data))))
                    }
                    None => std::task::Poll::Ready(None),
                }
            }
        }

        let run_frames = |frames: &[Option<&'static [u8]>]| {
            let queued: std::collections::VecDeque<Option<Bytes>> = frames
                .iter()
                .map(|frame| frame.map(Bytes::from_static))
                .collect();
            async move {
                let req = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::new(PendingFrames(queued)))
                    .expect("request builds");
                ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await
            }
        };

        type FrameCase<'a> = (&'static [u8], &'a [Option<&'static [u8]>]);
        const PLAIN: &[u8] = br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        const COLD: &[u8] =
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.5}"#;
        let cases: &[FrameCase<'_>] = &[
            (PLAIN, &[Some(&PLAIN[..16]), None, Some(&PLAIN[16..])]),
            (COLD, &[Some(&COLD[..16]), None, Some(&COLD[16..])]),
            (
                PLAIN,
                &[
                    Some(&PLAIN[..12]),
                    Some(&PLAIN[12..28]),
                    None,
                    Some(&PLAIN[28..]),
                ],
            ),
            (
                COLD,
                &[
                    Some(&COLD[..12]),
                    Some(&COLD[12..32]),
                    None,
                    Some(&COLD[32..]),
                ],
            ),
        ];

        for (full, frames) in cases {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let Ok(ValidatedJson(direct)) = run_frames(frames).await else {
                panic!("pending/multi-frame chat read must succeed");
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                0,
                "valid plain-JSON chat body must not fall through to poll_stock_ready"
            );
            let Ok(ValidatedJson(stock_req)) =
                stock::<ChatCompletionRequest>(Bytes::from_static(full))
            else {
                panic!("stock chat read must succeed");
            };
            assert_eq!(
                serde_json::to_value(&direct).expect("serialize direct"),
                serde_json::to_value(&stock_req).expect("serialize stock")
            );
        }

        const BAD: &[u8] = br#"{"model":"m","messages":[{"role":"user","content":]}"#;
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let Err(direct_err) = run_frames(&[Some(&BAD[..16]), None, Some(&BAD[16..])]).await else {
            panic!("invalid pending-frame chat body must fail");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        let Err(stock_err) = stock::<ChatCompletionRequest>(Bytes::from_static(BAD)) else {
            panic!("stock read of invalid chat body must fail");
        };
        assert_eq!(direct_err.status(), stock_err.status());
        let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        assert_eq!(db, sb);
    }

    #[tokio::test]
    async fn rerank_and_tokenize_fast_json_matches_stock_across_all_shapes_and_depths() {
        use crate::{rerank::RerankRequest, tokenize::TokenizeRequest};

        async fn check_parity<T>(raw: &[u8], expect_fallback: usize)
        where
            T: serde::Serialize + DeserializeOwned + Validate + Normalizable + Send + 'static,
        {
            let bytes = Bytes::copy_from_slice(raw);
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(bytes.clone()))
                .expect("request builds");
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let direct = ValidatedJson::<T>::from_request(req, &()).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expect_fallback,
                "single-frame fallback count raw={:?}",
                String::from_utf8_lossy(raw)
            );
            let expected = stock::<T>(bytes.clone());
            match (direct, expected) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    assert_eq!(
                        serde_json::to_value(&a).expect("direct ser"),
                        serde_json::to_value(&b).expect("stock ser"),
                        "raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(
                        a.status(),
                        b.status(),
                        "raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                    let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(ab, bb, "raw={:?}", String::from_utf8_lossy(raw));
                }
                (d, e) => panic!(
                    "parity mismatch ok=({},{}) raw={:?}",
                    d.is_ok(),
                    e.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
            if raw.len() >= 4 {
                struct PendingPair(std::collections::VecDeque<Option<Bytes>>);
                impl http_body::Body for PendingPair {
                    type Data = Bytes;
                    type Error = std::convert::Infallible;
                    fn poll_frame(
                        mut self: std::pin::Pin<&mut Self>,
                        cx: &mut std::task::Context<'_>,
                    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
                    {
                        match self.0.pop_front() {
                            Some(None) => {
                                cx.waker().wake_by_ref();
                                std::task::Poll::Pending
                            }
                            Some(Some(d)) => {
                                std::task::Poll::Ready(Some(Ok(http_body::Frame::data(d))))
                            }
                            None => std::task::Poll::Ready(None),
                        }
                    }
                }
                let mid = raw.len() / 2;
                let steps = [
                    Some(Bytes::copy_from_slice(&raw[..mid])),
                    None,
                    Some(Bytes::copy_from_slice(&raw[mid..])),
                ]
                .into();
                let preq = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::new(PendingPair(steps)))
                    .expect("pending request builds");
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let pending = ValidatedJson::<T>::from_request(preq, &()).await;
                assert_eq!(
                    STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                    expect_fallback,
                    "pending-frame fallback count raw={:?}",
                    String::from_utf8_lossy(raw)
                );
                let expected = stock::<T>(bytes);
                assert_eq!(
                    pending.is_ok(),
                    expected.is_ok(),
                    "pending parity mismatch raw={:?}",
                    String::from_utf8_lossy(raw)
                );
            }
        }

        let flat_130 = format!(
            "[{}]",
            (0..130)
                .map(|i| format!(r#"{{"k":{i}}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let str_130 = format!("{}{}", "[".repeat(130), "]".repeat(130));

        let rerank_cases: &[(&[u8], usize)] = &[
            (br#"{"model":"m","query":"q","documents":["a"]}"#, 0),
            (
                br#"{"model":"m","query":"What is the capital of France?","documents":["Paris.","Berlin."]}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a","b","c","d","e"]}"#,
                0,
            ),
            (
                br#"{"\u006dodel":"m","\u0071uery":"q","documents":["a","b"]}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a","b"],"\u0075ser":"u1"}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"\"caf\u00e9\"\n\t\\\/\b\f\r\uD83D\uDE00","documents":["d1 \"x\"","d2 \u00e9"]}"#,
                0,
            ),
            (
                "{\"model\":\"m\",\"query\":\"東京 café\",\"documents\":[\"大阪\",\"パリ\"]}"
                    .as_bytes(),
                0,
            ),
            (
                b"{\n  \"model\" : \"m\",\n  \"query\" : \"q\",\n  \"documents\" : [ \"a\" , \"b\" ],\n  \"top_k\" : 2 ,\n  \"return_documents\" : false ,\n  \"user\" : \"u\" ,\n  \"rid\" : [\"r1\", \"r2\"]\n}",
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":null,"user":null,"rid":null}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"rid":"single-rid","extra":{"a":[1,2,-3,1.5]},"extra":true}"#,
                0,
            ),
            (br#"{"model":"m","query":"q","documents":["a"],"rid":[]}"#, 0),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":0}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":99}"#,
                0,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":01}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":-1}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":1e2}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":99999999999999999999999}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"return_documents":null}"#,
                1,
            ),
            (br#"{"model":"m","query":"q","documents":[]}"#, 0),
            (
                br#"{"model":"m","query":"  \t\n ","documents":["a"]}"#,
                0,
            ),
            (
                br#"{"model":"m","model":"m2","query":"q","documents":["a"]}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","query":123,"documents":["a"]}"#,
                1,
            ),
            (
                br#"{"model":"m","query":"q","documents":["a"],"top_k":1,"top_k":2}"#,
                1,
            ),
            (br#"{"model":"m","query":"q"}"#, 1),
            (br#"{"query":"q","documents":["a"]}"#, 1),
            (b"{}", 1),
            (br#"{"model":"m","query":"q","documents":["a"],}"#, 1),
            (
                br#"{"model":"m","query":"q","documents":["a"]} trailing"#,
                1,
            ),
            (
                br#"{"model":"m","query":"bad\xescape","documents":["a"]}"#,
                1,
            ),
            (br#"{"model":"m","query":"\u+041","documents":["a"]}"#, 1),
            (br#"{"model":"\u+041","query":"q","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"q","documents":["\u+041"]}"#, 1),
            (br#"{"\u+06dodel":"m","query":"q","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"\u+d80","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"\u-001","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"\u 041","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"\uD800","documents":["a"]}"#, 1),
            (br#"{"model":"m","query":"\uDC00","documents":["a"]}"#, 1),
            (
                br#"{"model":"m","query":"\uD83D\u0041","documents":["a"]}"#,
                1,
            ),
            (
                b"{\"model\":\"m\",\"query\":\"ctrl\x01\",\"documents\":[\"a\"]}",
                1,
            ),
            (
                b"{\"model\":\"m\",\"query\":\"bad\xff\",\"documents\":[\"a\"]}",
                1,
            ),
            (br#"["q",["a"],"m",null,true,null,null]"#, 1),
            (b"123", 1),
        ];
        for &(raw, fb) in rerank_cases {
            check_parity::<RerankRequest>(raw, fb).await;
        }
        let rr_flat =
            format!(r#"{{"model":"m","query":"q","documents":["a"],"extra":{flat_130}}}"#);
        check_parity::<RerankRequest>(rr_flat.as_bytes(), 0).await;
        let rr_str =
            format!(r#"{{"model":"m","query":"q","documents":["a"],"extra":"{str_130}"}}"#);
        check_parity::<RerankRequest>(rr_str.as_bytes(), 0).await;
        for depth in 125..=129 {
            let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let raw = format!(r#"{{"model":"m","query":"q","documents":["a"],"extra":{nested}}}"#);
            check_parity::<RerankRequest>(raw.as_bytes(), 1).await;
        }

        let tok_cases: &[(&[u8], usize)] = &[
            (br#"{"model":"m","prompt":"Hello, world"}"#, 0),
            (br#"{"model":"m","prompt":""}"#, 0),
            (br#"{"model":"m","prompt":[]}"#, 0),
            (br#"{"model":"m","prompt":["a"]}"#, 0),
            (br#"{"model":"m","prompt":["a","b"]}"#, 0),
            (br#"{"model":"m","prompt":["a","b","c","d"]}"#, 0),
            (br#"{"\u006dodel":"m","prompt":"hi"}"#, 0),
            (br#"{"model":"m","\u0070rompt":"hi"}"#, 0),
            (
                br#"{"model":"m","prompt":"\"caf\u00e9\"\n\t\\\/\b\f\r\uD83D\uDE00"}"#,
                0,
            ),
            ("{\"model\":\"m\",\"prompt\":\"東京 café\"}".as_bytes(), 0),
            (
                b"{\n  \"model\" : \"m\",\n  \"prompt\" : [ \"a\" , \"b\" ]\n}",
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","extra":{"k":[1,true,null,-2,1.5]},"extra":2}"#,
                0,
            ),
            (br#"{"model":"m","model":"m2","prompt":"hi"}"#, 1),
            (br#"{"model":"m","prompt":"a","prompt":"b"}"#, 1),
            (br#"{"model":"m"}"#, 1),
            (br#"{"prompt":"hi"}"#, 1),
            (b"{}", 1),
            (br#"{"model":"m","prompt":null}"#, 1),
            (br#"{"model":"m","prompt":123}"#, 1),
            (br#"{"model":"m","prompt":[1]}"#, 1),
            (br#"{"model":"m","prompt":"hi",}"#, 1),
            (br#"{"model":"m","prompt":"hi"} 123"#, 1),
            (br#"{"model":"m","prompt":"\x"}"#, 1),
            (br#"{"model":"m","prompt":"\u+041"}"#, 1),
            (br#"{"model":"\u+041","prompt":"hi"}"#, 1),
            (br#"{"model":"m","prompt":["\u+041"]}"#, 1),
            (br#"{"model":"m","\u+070rompt":"hi"}"#, 1),
            (br#"{"model":"m","prompt":"\uD800"}"#, 1),
            (b"{\"model\":\"m\",\"prompt\":\"ctrl\x01\"}", 1),
            (b"{\"model\":\"m\",\"prompt\":\"bad\xff\"}", 1),
            (br#"["m","hi"]"#, 1),
            (b"null", 1),
        ];
        for &(raw, fb) in tok_cases {
            check_parity::<TokenizeRequest>(raw, fb).await;
        }
        let tok_flat = format!(r#"{{"model":"m","prompt":"hi","extra":{flat_130}}}"#);
        check_parity::<TokenizeRequest>(tok_flat.as_bytes(), 0).await;
        for depth in 125..=129 {
            let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let raw = format!(r#"{{"model":"m","prompt":"hi","extra":{nested}}}"#);
            check_parity::<TokenizeRequest>(raw.as_bytes(), 1).await;
        }
    }

    #[tokio::test]
    async fn embedding_and_classify_fast_json_match_stock_parity_and_pending_frames() {
        use std::{
            pin::Pin,
            task::{Context, Poll},
        };

        use crate::{classify::ClassifyRequest, embedding::EmbeddingRequest};

        struct ChunkedBody {
            chunks: std::collections::VecDeque<Option<Bytes>>,
        }

        impl http_body::Body for ChunkedBody {
            type Data = Bytes;
            type Error = std::convert::Infallible;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
                match self.chunks.pop_front() {
                    Some(Some(chunk)) => Poll::Ready(Some(Ok(http_body::Frame::data(chunk)))),
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                    None => Poll::Ready(None),
                }
            }
        }

        async fn assert_parity<T>(raw: &[u8], chunked: bool)
        where
            T: std::fmt::Debug
                + DeserializeOwned
                + serde::Serialize
                + Validate
                + Normalizable
                + Send
                + 'static,
        {
            let body = if chunked && raw.len() >= 2 {
                let mid = raw.len() / 2;
                let mut chunks = std::collections::VecDeque::new();
                chunks.push_back(Some(Bytes::copy_from_slice(&raw[..mid])));
                chunks.push_back(None);
                chunks.push_back(Some(Bytes::copy_from_slice(&raw[mid..])));
                Body::new(ChunkedBody { chunks })
            } else {
                Body::from(Bytes::copy_from_slice(raw))
            };
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(body)
                .unwrap_or_default();
            let fast = ValidatedJson::<T>::from_request(req, &()).await;
            let base = stock::<T>(Bytes::copy_from_slice(raw));
            match (fast, base) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    assert_eq!(
                        format!("{a:?}"),
                        format!("{b:?}"),
                        "accepted struct mismatch on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    assert_eq!(
                        serde_json::to_string(&a).unwrap_or_default(),
                        serde_json::to_string(&b).unwrap_or_default(),
                        "accepted wire mismatch on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(
                        a.status(),
                        b.status(),
                        "status mismatch on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    let ac = a.extensions().get::<RejectionCode>();
                    let bc = b.extensions().get::<RejectionCode>();
                    assert!(
                        ac.is_some(),
                        "missing RejectionCode extension on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    assert_eq!(
                        ac,
                        bc,
                        "RejectionCode mismatch on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(
                        ab,
                        bb,
                        "rejection body mismatch on {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (a, b) => panic!(
                    "outcome mismatch (fast_ok={}, base_ok={}) on {:?}",
                    a.is_ok(),
                    b.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }

        async fn check_fb<T>(raw: &[u8], chunked: bool, expected: usize)
        where
            T: std::fmt::Debug
                + DeserializeOwned
                + serde::Serialize
                + Validate
                + Normalizable
                + Send
                + 'static,
        {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            assert_parity::<T>(raw, chunked).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expected,
                "fallback count mismatch (chunked={chunked}) on {:?}",
                String::from_utf8_lossy(raw)
            );
        }

        let depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 1), "]".repeat(depth - 1));
            format!(r#"{{"model":"m","input":"hi","ext":{open}{close}}}"#)
        };
        let depth_ok = depth_body(127);
        let depth_err = depth_body(128);
        let mixed_depth = |inner: usize| -> String {
            let (open, close) = ("[".repeat(inner), "]".repeat(inner));
            format!(r#"{{"model":"m","input":["a",{open}{close}]}}"#)
        };
        let mixed_depth_ok = mixed_depth(125);
        let mixed_depth_err = mixed_depth(126);
        let dup_ext_ok = format!(
            r#"{{"model":"m","input":"hi","ext":{{"a":{}{},"a":0}}}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let dup_ext_err = format!(
            r#"{{"model":"m","input":"hi","ext":{{"a":{}{},"a":0}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let dup_input_err = format!(
            r#"{{"model":"m","input":[{{"a":{}{},"a":0}}]}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let dup_mixed_err = format!(
            r#"{{"model":"m","input":["x",{{"a":{}{},"a":0}}]}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let raw_val_sentinel = format!(
            r#"{{"model":"m","input":"hi","ext":{{"$serde_json::private::RawValue":"{}{}"}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let flat_130_input = format!(
            r#"{{"model":"m","input":[{}]}}"#,
            (0..130)
                .map(|i| format!(r#"{{"text":"item_{i}"}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let flat_130_ext = format!(
            r#"{{"model":"m","input":"hi","ext":{{{}}}}}"#,
            (0..130)
                .map(|i| format!(r#""k{i}":{{}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );

        let emb_cases: &[&[u8]] = &[
            br#"{"model":"m","input":"The food was delicious and the waiter was friendly.","encoding_format":"float"}"#,
            br#"{"\u006dod\u0065l":"m","input":"hi","\u0075ser":"u1","ext\u005fk":1}"#,
            br#"{"\u006dod\u0065l":"a","model":"b","input":"hi"}"#,
            br#"{"model":"m","input":["a","b","c","d",123,"e"]}"#,
            br#"{"model":"m","input":"hi","dimension\u0073":16}"#,
            mixed_depth_ok.as_bytes(),
            mixed_depth_err.as_bytes(),
            dup_ext_ok.as_bytes(),
            dup_ext_err.as_bytes(),
            dup_input_err.as_bytes(),
            dup_mixed_err.as_bytes(),
            raw_val_sentinel.as_bytes(),
            flat_130_input.as_bytes(),
            flat_130_ext.as_bytes(),
            br#"{"model":"m","input":"\u+041"}"#,
            "{\"model\":\"m\",\"input\":\"\\é\"}".as_bytes(),
            "{\"model\":\"m\",\"input\":\"\\🚀\"}".as_bytes(),
            br#"{"model":"m","input":"hi","encoding_format":"base64","user":"u1","dimensions":256,"rid":"r1"}"#,
            br#"{"model":"m","input":"hi","encoding_format":null,"user":null,"dimensions":null,"rid":null}"#,
            br#"{"model":"m","input":"hi","dimensions":1}"#,
            br#"{"model":"m","input":"hi","dimensions":4294967295}"#,
            br#"{"model":"m","input":"hi","dimensions":0}"#,
            br#"{"model":"m","input":"hi","dimensions":4294967296}"#,
            br#"{"model":"m","input":"hi","dimensions":-1}"#,
            br#"{"model":"m","input":"hi","dimensions":01}"#,
            br#"{"model":"m","input":"hi","dimensions":1.5}"#,
            br#"{"model":"m","input":"hi","dimensions":1e2}"#,
            br#"{"model":"m","input":["alpha","beta","gamma"]}"#,
            br#"{"model":"m","input":["line1\nline2","\"quoted\" \ud83d\ude80"]}"#,
            br#"{"model":"m","input":["a",123]}"#,
            br#"{"model":"m","input":["a",]}"#,
            br#"{"model":"m","input":["a" "b"]}"#,
            br#"{"model":"m","input":[1,2,3,4]}"#,
            br#"{"model":"m","input":[[1,2],[3,4]]}"#,
            br#"{"model":"m","input":[{"text":"hello"},{"image":"https://example.com/a.png"}]}"#,
            br#"{"model":"m","input":[]}"#,
            br#"{"model":"m","input":""}"#,
            br#"{"model":"m","input":123}"#,
            br#"{"model":"m","input":null}"#,
            "{\"model\":\"m\",\"input\":\"你好世界 🚀 café\",\"user\":\"üser\"}".as_bytes(),
            br#"{"model":"gpt\u002d4","input":"line1\n\"quoted\"\t\\end \ud83d\ude80","encoding_format":"fl\u006fat","rid":"r\u0031"}"#,
            br#"{"model":"m","input":"hi","truncate":true,"custom_a":1,"custom_b":[true,null],"custom_a":2}"#,
            br#"  { "input" : "hi" , "model" : "m" , "dimensions" : 64 }  "#,
            depth_ok.as_bytes(),
            depth_err.as_bytes(),
            b"\xff\xfe",
            b"\xef\xbb\xbf{\"model\":\"m\",\"input\":\"hi\"}",
            br"{broken",
            br"{}",
            br#"{"model":"m"}"#,
            br#"{"input":"hi"}"#,
            br#"{"model":null,"input":"hi"}"#,
            br#"{"model":"m","input":"hi",}"#,
            br#"{"model":"m","input":"hi"} trailing"#,
            br#"{"model":"a","model":"b","input":"hi"}"#,
            br#"{"model":"a","mod\u0065l":"b","input":"hi"}"#,
            br#"{"model":"m","input":"a","input":"b"}"#,
            br#"{"model":"m","input":"a","encoding_format":"float","encoding_format":null}"#,
            br#"{"model":"m","input":"a","dimensions":8,"dimensions":16}"#,
            b"{\"model\":\"m\",\"input\":\"a\x01b\"}",
            br#"{"model":"m","input":"\udc00"}"#,
            br#"{"model":"m","input":"hi","extra":1e400}"#,
            b"\x0c{\"model\":\"m\",\"input\":\"hi\"}",
        ];

        for &raw in emb_cases {
            assert_parity::<EmbeddingRequest>(raw, false).await;
        }
        for &raw in &emb_cases[..6] {
            assert_parity::<EmbeddingRequest>(raw, true).await;
        }

        let cls_cases: &[&[u8]] = &[
            br#"{"model":"m","input":"I loved this film."}"#,
            br#"{"model":"m","input":"I loved this film.","encoding_format":"float"}"#,
            br#"{"model":"m","input":"text","user":"u1","rid":"r1","priority":0}"#,
            br#"{"model":"m","input":"text","user":null,"rid":null,"priority":null}"#,
            br#"{"model":"m","input":"text","priority":2147483647}"#,
            br#"{"model":"m","input":"text","priority":-2147483648}"#,
            br#"{"model":"m","input":"text","priority":-0}"#,
            br#"{"model":"m","input":"text","priority":2147483648}"#,
            br#"{"model":"m","input":"text","priority":-2147483649}"#,
            br#"{"model":"m","input":"text","priority":01}"#,
            br#"{"model":"m","input":"text","priority":1.5}"#,
            br#"{"model":"m","input":"text","priority":-}"#,
            br#"{"model":"m","input":["pos","neg"]}"#,
            br#"{"model":"m","input":[10,20,30]}"#,
            br#"{"model":"m","input":[[1,2],[3,4]]}"#,
            br#"{"model":"m","input":[{"text":"disallowed_on_classify"}]}"#,
            br#"{"model":"m","input":""}"#,
            br#"{"model":"m","input":[]}"#,
            "{\"model\":\"m\",\"input\":\"素晴らしい映画 🎬\"}".as_bytes(),
            br#"{"model":"m","input":"a\nb\"c\\d","rid":"r\n1"}"#,
            br#"{"model":"m","input":"hi","extra_a":1,"extra_a":2,"extra_b":{"k":[1,false]}}"#,
            depth_ok.as_bytes(),
            depth_err.as_bytes(),
            dup_ext_ok.as_bytes(),
            dup_ext_err.as_bytes(),
            raw_val_sentinel.as_bytes(),
            b"\xff\xfe",
            br"{}",
            br#"{"model":"m"}"#,
            br#"{"input":"hi"}"#,
            br#"{"model":"m","input":"hi"} trailing"#,
            br#"{"model":"a","model":"b","input":"hi"}"#,
            br#"{"model":"a","mod\u0065l":"b","input":"hi"}"#,
            br#"{"model":"m","input":"hi","priority":1,"priority":2}"#,
            br#"{"model":"m","input":"\udc00"}"#,
            b"\x0c{\"model\":\"m\",\"input\":\"hi\"}",
        ];

        for &raw in cls_cases {
            assert_parity::<ClassifyRequest>(raw, false).await;
        }
        for &raw in &cls_cases[..5] {
            assert_parity::<ClassifyRequest>(raw, true).await;
        }

        // Exercise SWAR chunk and tail escape/control-byte checks at offsets 8..=24.
        for offset in 8..=24 {
            let pad = "a".repeat(offset);
            for tok in [r"\n", r#"\""#, r"\\", r"\u0041", "\x01", "\x1f"] {
                let s_body = format!(r#"{{"model":"m","input":"{pad}{tok}z"}}"#);
                let arr_body = format!(r#"{{"model":"m","input":["{pad}{tok}z"]}}"#);
                let key_body = format!(r#"{{"model":"m","input":"hi","{pad}{tok}z":1}}"#);
                assert_parity::<EmbeddingRequest>(s_body.as_bytes(), false).await;
                assert_parity::<EmbeddingRequest>(arr_body.as_bytes(), false).await;
                assert_parity::<EmbeddingRequest>(key_body.as_bytes(), false).await;
            }
        }

        for &(raw, chunked, expected) in &[
            (
                br#"{"model":"m","input":"hello","encoding_format":"float"}"#.as_slice(),
                false,
                0,
            ),
            (
                br#"{"model":"m","input":"hello","encoding_format":"float"}"#.as_slice(),
                true,
                0,
            ),
            (
                br#"{"\u006dod\u0065l":"m","input":["a","b",123],"\u0075ser":"u1"}"#.as_slice(),
                false,
                0,
            ),
            (br#"{"model":"m","input":"\u+041"}"#.as_slice(), false, 1),
            ("{\"model\":\"m\",\"input\":\"\\é\"}".as_bytes(), false, 1),
            ("{\"model\":\"m\",\"input\":\"\\🚀\"}".as_bytes(), false, 1),
            (b"\xff\xfe".as_slice(), false, 1),
            (
                br#"{"model":"m","input":"hi"} trailing"#.as_slice(),
                true,
                1,
            ),
        ] {
            check_fb::<EmbeddingRequest>(raw, chunked, expected).await;
        }
        for &(raw, expected) in &[
            (flat_130_input.as_bytes(), 0),
            (flat_130_ext.as_bytes(), 0),
            (depth_ok.as_bytes(), 0),
            (depth_err.as_bytes(), 1),
            (mixed_depth_ok.as_bytes(), 0),
            (mixed_depth_err.as_bytes(), 1),
            (dup_ext_ok.as_bytes(), 0),
            (dup_ext_err.as_bytes(), 1),
            (dup_input_err.as_bytes(), 1),
            (dup_mixed_err.as_bytes(), 1),
            (raw_val_sentinel.as_bytes(), 1),
        ] {
            check_fb::<EmbeddingRequest>(raw, false, expected).await;
        }
        for &(raw, chunked, expected) in &[
            (
                br#"{"model":"m","input":"I loved this film."}"#.as_slice(),
                false,
                0,
            ),
            (
                br#"{"model":"m","input":"I loved this film."}"#.as_slice(),
                true,
                0,
            ),
            (
                br#"{"model":"m","input":"I loved this film.","encoding_format":"float"}"#
                    .as_slice(),
                false,
                0,
            ),
            (br#"{"model":"m","input":"hi",}"#.as_slice(), false, 1),
            (
                br#"{"model":"m","input":"hi"} trailing"#.as_slice(),
                true,
                1,
            ),
            (dup_ext_err.as_bytes(), false, 1),
            (raw_val_sentinel.as_bytes(), false, 1),
        ] {
            check_fb::<ClassifyRequest>(raw, chunked, expected).await;
        }
    }

    #[tokio::test]
    async fn completion_fast_json_matches_stock_parity_across_plain_resumed_multiframe_and_error_cases(
    ) {
        use crate::completion::CompletionRequest;

        let depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 1), "]".repeat(depth - 1));
            format!(r#"{{"model":"m","prompt":"hi","ext":{open}{close}}}"#)
        };
        let session_depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 2), "]".repeat(depth - 2));
            format!(r#"{{"model":"m","prompt":"hi","session_params":{{"k":{open}{close}}}}}"#)
        };
        let stream_opts_depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 2), "]".repeat(depth - 2));
            format!(
                r#"{{"model":"m","prompt":"hi","stream":true,"stream_options":{{"k":{open}{close}}}}}"#
            )
        };
        let depth_127 = depth_body(127);
        let depth_128 = depth_body(128);
        let depth_129 = depth_body(129);
        let session_127 = session_depth_body(127);
        let session_128 = session_depth_body(128);
        let stream_opts_126 = stream_opts_depth_body(126);
        let stream_opts_127 = stream_opts_depth_body(127);
        let stream_opts_128 = stream_opts_depth_body(128);
        let stream_opts_129 = stream_opts_depth_body(129);
        let mut flat_150 = String::from(r#"{"model":"m","prompt":"hi","ext":["#);
        for i in 0..150 {
            if i > 0 {
                flat_150.push(',');
            }
            flat_150.push_str(r#"{"a":1,"b":"x"}"#);
        }
        flat_150.push_str("]}");

        // (payload, expected STOCK_FALLBACK_CALLS)
        let cases: &[(&[u8], usize)] = &[
            (
                br#"{"model":"m","prompt":"Say this is a test","max_tokens":7,"temperature":0}"#,
                0,
            ),
            (br#"{"model":"m","prompt":"hi"}"#, 0),
            (br#"{"model":"m","prompt":"hi" }"#, 0),
            (
                br#"{"model":"m","prompt":"hi","max_tokens":0,"temperature":0.7}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","max_tokens":4294967295,"temperature":1.9999999,"top_k":-1,"seed":-42,"sampling_seed":18446744073709551615}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","max_tokens":null,"temperature":null}"#,
                0,
            ),
            (br#"{"model":"m","prompt":"hi","temperature":0.0}"#, 0),
            (br#"{"model":"m","prompt":"hi","temperature":-0.0}"#, 0),
            (br#"{"model":"m","prompt":"hi","temperature":1e-2}"#, 0),
            (br#"{"model":"m","prompt":"hi","temperature":0.1234567}"#, 0),
            (
                br#"{"model":"m","prompt":"hi","temperature":0.12345678}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":["a","b"],"stop":["\n","END"],"stream":true,"echo":true,"skip_special_tokens":false}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":[1,2,3],"echo":null,"stream":null,"no_stop_trim":null,"ignore_eos":null,"skip_special_tokens":null,"return_hidden_states":null}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":[[1,2],[3,4]],"best_of":2,"n":1,"logprobs":5,"top_p":0.95,"top_k":40,"min_p":0.05,"min_tokens":1,"max_tokens":16,"repetition_penalty":1.1,"frequency_penalty":0.1,"presence_penalty":-0.1,"seed":42,"sampling_seed":99,"suffix":"!","user":"u1","rid":"r1","lora_path":"p","stop":"."}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","logit_bias":{"12":1.5,"34":-2.0},"stream":true,"stream_options":{"include_usage":true},"stop_token_ids":[1,2],"regex":"[a-z]+","session_params":{"k":"v"},"custom_a":1,"custom_b":[true,null],"custom_a":2}"#,
                0,
            ),
            (
                "{\"model\":\"m\",\"prompt\":\"你好世界 🚀 café\",\"max_tokens\":8,\"temperature\":0.5}".as_bytes(),
                0,
            ),
            (
                br#"{"model":"gpt\u002d4","prompt":"line1\n\"quoted\"\t\\end \ud83d\ude80"}"#,
                0,
            ),
            (
                br#"{"mod\u0065l":"m","pro\u006dpt":"hi","tem\u0070erature":0.25,"custom\u005fa":1}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","an_extension_field_name_over_32_bytes\u005fx":1,"k\ud83d\ude80a":2}"#,
                0,
            ),
            (
                br#"  { "prompt" : "hi" , "model" : "m" , "max_tokens" : 4 , "temperature" : 1.5 }  "#,
                0,
            ),
            (flat_150.as_bytes(), 0),
            (depth_127.as_bytes(), 0),
            (session_127.as_bytes(), 0),
            (stream_opts_126.as_bytes(), 0),
            (stream_opts_127.as_bytes(), 0),
            (br#"{"model":"m","prompt":"hi","stream_options":null}"#, 0),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{}}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":null,"continuous_usage_stats":true,"include_obfuscation":false,"extra":1,"extra":2}}"#,
                0,
            ),
            (depth_128.as_bytes(), 1),
            (depth_129.as_bytes(), 1),
            (session_128.as_bytes(), 1),
            (stream_opts_128.as_bytes(), 1),
            (stream_opts_129.as_bytes(), 1),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":true,"include_usage":false}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":1}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":[1,2,3]}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":true1}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"include_usage":true,"include_usage":[1,2,3]}}"#,
                1,
            ),
            (br#"{"model":"m","ext":[1,2,3]}"#, 1),
            (
                br#"{"model":"m","prompt":"hi","ext":{"$serde_json::private::RawValue":"[]"}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","session_params":{"k":{"$serde_json::private::RawValue":"[]"}}}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream_options":{"k":{"$serde_json::private::RawValue":"[]"}}}"#,
                1,
            ),
            // Validation refusals (parsed on fast path, rejected by check)
            (br#"{"model":"m","prompt":[]}"#, 0),
            (br#"{"model":"m","prompt":"hi","temperature":9.0}"#, 0),
            (br#"{"model":"m","prompt":"hi","temperature":-0.1}"#, 0),
            (br#"{"model":"m","prompt":"hi","best_of":21}"#, 0),
            (br#"{"model":"m","prompt":"hi","n":0}"#, 0),
            (br#"{"model":"m","prompt":"hi","regex":"a","ebnf":"b"}"#, 0),
            (
                br#"{"model":"m","prompt":"hi","stream_options":{"include_usage":true}}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","min_tokens":10,"max_tokens":5}"#,
                0,
            ),
            (
                br#"{"model":"m","prompt":"hi","logit_bias":{"bad":1.0}}"#,
                0,
            ),
            // Syntax, UTF-8, duplicate, and missing-field refusals (stock fallback)
            (b"\xff\xfe", 1),
            (b"{\"model\":\"m\",\"prompt\":\"bad\xffutf8\"}", 1),
            (b"{\"model\":\"m\",\"prompt\":\"hi\",\"bad\xffkey\":1}", 1),
            (br"{broken", 1),
            (br"{}", 1),
            (br#"{"model":"m"}"#, 1),
            (br#"{"prompt":"hi"}"#, 1),
            (br#"{"model":"m","prompt":"hi""#, 1),
            (br#"{"model":"m","prompt":"hi",}"#, 1),
            (br#"{"model":"m","prompt":"hi"} trailing"#, 1),
            (br#"{"model":"a","model":"b","prompt":"hi"}"#, 1),
            (br#"{"model":"a","mod\u0065l":"b","prompt":"hi"}"#, 1),
            (
                br#"{"model":"m","prompt":"hi","max_tokens":1,"max_tokens":2}"#,
                1,
            ),
            (
                br#"{"model":"m","prompt":"hi","stream":true,"stream":false}"#,
                1,
            ),
            (br#"{"model":"m","prompt":"hi","max_tokens":4294967296}"#, 1),
            (br#"{"model":"m","prompt":"hi","max_tokens":-1}"#, 1),
            (br#"{"model":"m","prompt":"hi","max_tokens":1.5}"#, 1),
            (br#"{"model":"m","prompt":"hi","max_tokens":07}"#, 1),
            (br#"{"model":"m","prompt":"hi","max_tokens":7abc}"#, 1),
            (br#"{"model":"m","prompt":"hi","temperature":01.5}"#, 1),
            (br#"{"model":"m","prompt":"hi","temperature":1.}"#, 1),
            (br#"{"model":"m","prompt":"hi","temperature":1.2.3}"#, 1),
            (br#"{"model":"m","prompt":"hi","temperature":1e400}"#, 1),
            (br#"{"model":"m","prompt":"hi","temperature":"bad"}"#, 1),
            (br#"{"model":"m","prompt":"hi","stream":"bad"}"#, 1),
            (br#"{"model":"m","prompt":"hi","stream":true1}"#, 1),
            (b"{\"model\":\"m\",\"prompt\":\"a\x01b\"}", 1),
            (br#"{"model":"m","prompt":"\udc00"}"#, 1),
            (b"\x0c{\"model\":\"m\",\"prompt\":\"hi\"}", 1),
        ];

        for &(raw, want_fallback) in cases {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .unwrap_or_default();
            let fast = ValidatedJson::<CompletionRequest>::from_request(req, &()).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                want_fallback,
                "fallback count mismatch for {}",
                String::from_utf8_lossy(raw)
            );
            let base = stock::<CompletionRequest>(Bytes::copy_from_slice(raw));
            match (fast, base) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    assert_eq!(
                        a.temperature.map(f32::to_bits),
                        b.temperature.map(f32::to_bits)
                    );
                    assert_eq!(
                        serde_json::to_value(&a).unwrap_or_default(),
                        serde_json::to_value(&b).unwrap_or_default(),
                        "accepted mismatch for {}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a.status(), b.status(), "status mismatch for {raw:?}");
                    let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(ab, bb, "body mismatch for {raw:?}");
                }
                (a, b) => panic!(
                    "verdict mismatch for {:?}: fast={}, stock={}",
                    String::from_utf8_lossy(raw),
                    a.is_ok(),
                    b.is_ok()
                ),
            }
        }

        // Verify bit-identical f32 rounding across tricky decimals and multi-frame `finish_bytes`.
        struct TwoChunkPending {
            first: Option<Bytes>,
            paused: bool,
            second: Option<Bytes>,
        }
        impl http_body::Body for TwoChunkPending {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                if let Some(chunk) = self.first.take() {
                    return std::task::Poll::Ready(Some(Ok(http_body::Frame::data(chunk))));
                }
                if !self.paused {
                    self.paused = true;
                    cx.waker().wake_by_ref();
                    return std::task::Poll::Pending;
                }
                std::task::Poll::Ready(
                    self.second
                        .take()
                        .map(|chunk| Ok(http_body::Frame::data(chunk))),
                )
            }
        }
        for dec in [
            "0.1",
            "0.2",
            "0.3",
            "0.05",
            "0.15",
            "0.35",
            "0.65",
            "0.75",
            "1.234567",
            "0.0000001",
            "1.999999",
            "2.0",
        ] {
            let body = format!(r#"{{"model":"m","prompt":"hi","temperature":{dec}}}"#);
            let split = body.len() / 2;
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::new(TwoChunkPending {
                    first: Some(Bytes::copy_from_slice(&body.as_bytes()[..split])),
                    paused: false,
                    second: Some(Bytes::copy_from_slice(&body.as_bytes()[split..])),
                }))
                .unwrap_or_default();
            let ValidatedJson(fast) = ValidatedJson::<CompletionRequest>::from_request(req, &())
                .await
                .expect("multi-frame decimal accepted");
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
            let ValidatedJson(base) =
                stock::<CompletionRequest>(Bytes::copy_from_slice(body.as_bytes()))
                    .expect("stock decimal accepted");
            assert_eq!(
                fast.temperature.map(f32::to_bits),
                base.temperature.map(f32::to_bits),
                "f32 bit mismatch on {dec}"
            );
            let ValidatedJson(offload) =
                typed::<CompletionRequest>(Bytes::copy_from_slice(body.as_bytes()))
                    .expect("typed offload path accepted");
            assert_eq!(
                offload.temperature.map(f32::to_bits),
                base.temperature.map(f32::to_bits)
            );
        }

        const BAD_MULTI: &[u8] = br#"{"model":"m","prompt":}"#;
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(TwoChunkPending {
                first: Some(Bytes::from_static(&BAD_MULTI[..12])),
                paused: false,
                second: Some(Bytes::from_static(&BAD_MULTI[12..])),
            }))
            .unwrap_or_default();
        let Err(fast_err) = ValidatedJson::<CompletionRequest>::from_request(req, &()).await else {
            panic!("invalid multi-frame completion body must fail");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        let Err(base_err) = stock::<CompletionRequest>(Bytes::from_static(BAD_MULTI)) else {
            panic!("stock read of invalid completion body must fail");
        };
        assert_eq!(fast_err.status(), base_err.status());
        let fb = axum::body::to_bytes(fast_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let bb = axum::body::to_bytes(base_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        assert_eq!(fb, bb);
    }

    #[tokio::test]
    async fn decisions_and_systemone_fast_json_matches_stock_and_pending_frames() {
        use std::collections::VecDeque;

        use serde::Serialize;

        use crate::{decisions::DecisionsRequest, systemone::SystemOneRequest};

        async fn check_type<T>(valid: &[&'static [u8]], invalid: &[&'static [u8]])
        where
            T: DeserializeOwned + Serialize + Validate + Normalizable + Send + 'static,
        {
            for &body in valid {
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let req = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(Bytes::from_static(body)))
                    .expect("request builds");
                let Ok(ValidatedJson(fast)) = ValidatedJson::<T>::from_request(req, &()).await
                else {
                    panic!(
                        "fast path rejected valid body: {:?}",
                        String::from_utf8_lossy(body)
                    );
                };
                assert_eq!(
                    STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                    0,
                    "valid body fell back to stock: {:?}",
                    String::from_utf8_lossy(body)
                );
                let Ok(ValidatedJson(ref_val)) = stock::<T>(Bytes::from_static(body)) else {
                    panic!("stock rejected valid body");
                };
                assert_eq!(
                    serde_json::to_string(&fast).expect("ser fast"),
                    serde_json::to_string(&ref_val).expect("ser stock")
                );
            }
            for &body in invalid {
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let req = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(Bytes::from_static(body)))
                    .expect("request builds");
                let Err(fast_err) = ValidatedJson::<T>::from_request(req, &()).await else {
                    panic!(
                        "fast path accepted invalid body: {:?}",
                        String::from_utf8_lossy(body)
                    );
                };
                assert_eq!(
                    STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                    1,
                    "invalid body must fall back to stock once: {:?}",
                    String::from_utf8_lossy(body)
                );
                let Err(stock_err) = stock::<T>(Bytes::from_static(body)) else {
                    panic!("stock accepted invalid body");
                };
                assert_eq!(fast_err.status(), stock_err.status());
                let fb = axum::body::to_bytes(fast_err.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                assert_eq!(fb, sb);
            }
        }

        let dec_valid: &[&'static [u8]] = &[
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]}"#,
            br#"{"\u006dodel":"a\/b\n\t\r\b\f\"\\","in\u0070ut":"hi \ud83d\ude80","questions":[{"type":"predicate","instructions":"\u0041?","name":"q1"},{"type":"choice","instructions":"pick","choices":[{"value":"a"},{"value":"b"}]}],"safety_identifier":null,"extra":1}"#,
            br#"{"model":"m","input":[{"role":"user","content":"hi"}],"questions":[{"type":"score","instructions":"rate","levels":[{"label":"low"},{"label":"high"}]}],"safety_identifier":"s-1"}"#,
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"ext":{"a":1,"$serde_json::private::RawValue":"[]"}}"#,
        ];
        let dec_invalid: &[&'static [u8]] = &[
            br#"{"model":"m","mod\u0065l":"m2","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]}"#,
            br#"{"model":"\u+041","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]}"#,
            br#"{"model":"\udc00","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]}"#,
            b"{\"model\":\"a\x01b\",\"input\":\"hi\",\"questions\":[{\"type\":\"predicate\",\"instructions\":\"ok?\"}]}",
            "{\"model\":\"\\\u{00e9}\",\"input\":\"hi\",\"questions\":[{\"type\":\"predicate\",\"instructions\":\"ok?\"}]}".as_bytes(),
            "{\"model\":\"\\🚀\",\"input\":\"hi\",\"questions\":[{\"type\":\"predicate\",\"instructions\":\"ok?\"}]}".as_bytes(),
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"ext":{"$serde_json::private::RawValue":"not-json"}}"#,
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]} trailing"#,
            b"\xff\xfe",
        ];
        check_type::<DecisionsRequest>(dec_valid, dec_invalid).await;

        for (body, is_sys) in [
            (
                br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"ext":{"$serde_json::private::RawValue":"[]"}}"#.as_slice(),
                false,
            ),
            (
                br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"ext":{"\u0024serde_json::private::RawValue":"[]"}}"#.as_slice(),
                false,
            ),
            (
                br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"ext":{"$serde_json::private::Number":"1"}}"#.as_slice(),
                false,
            ),
            (
                br#"{"model":"m","state":{"a":{"$serde_json::private::RawValue":"[]"}},"questions":{"q":{"type":"noul","instructions":"ok?"}}}"#.as_slice(),
                true,
            ),
            (
                br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":"ok?"}},"ext":{"$serde_json::private::RawValue":"[]"}}"#.as_slice(),
                true,
            ),
        ] {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from_static(body)))
                .expect("request builds");
            if is_sys {
                let Ok(ValidatedJson(fast)) =
                    ValidatedJson::<SystemOneRequest>::from_request(req, &()).await
                else {
                    panic!("raw_value systemone sentinel rejected");
                };
                let Ok(ValidatedJson(ref_val)) = stock::<SystemOneRequest>(Bytes::from_static(body))
                else {
                    panic!("stock rejected raw_value systemone sentinel");
                };
                assert_eq!(
                    serde_json::to_string(&fast).expect("ser"),
                    serde_json::to_string(&ref_val).expect("ser")
                );
            } else {
                let Ok(ValidatedJson(fast)) =
                    ValidatedJson::<DecisionsRequest>::from_request(req, &()).await
                else {
                    panic!("raw_value decisions sentinel rejected");
                };
                let Ok(ValidatedJson(ref_val)) = stock::<DecisionsRequest>(Bytes::from_static(body))
                else {
                    panic!("stock rejected raw_value decisions sentinel");
                };
                assert_eq!(
                    serde_json::to_string(&fast).expect("ser"),
                    serde_json::to_string(&ref_val).expect("ser")
                );
            }
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        }

        let sys_valid: &[&'static [u8]] = &[
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":"ok?","criteria":null}}}"#,
            br#"{"\u006dodel":"m\n\u0031","st\u0061te":[1,2],"questions":{"q\u0031":{"type":"noul","instructions":"check \"x\" \ud83d\ude80","criteria":{"true":"yes","false":"no"}},"q2":{"type":"score","instructions":"rate","criteria":["low","high"]}},"extra":{"k":1}}"#,
            br#"{"model":"m","state":{"k":"v"},"questions":{"q":{"type":"choice","instructions":"pick","criteria":{"a":"A","b":null}}}}"#,
        ];
        let sys_invalid: &[&'static [u8]] = &[
            br#"{"model":"m","mod\u0065l":"m2","state":"s","questions":{"q":{"type":"noul"}}}"#,
            br#"{"model":"\u+041","state":"s","questions":{"q":{"type":"noul"}}}"#,
            br#"{"model":"\udc00","state":"s","questions":{"q":{"type":"noul"}}}"#,
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul"}}} trailing"#,
            b"\xff\xfe",
        ];
        check_type::<SystemOneRequest>(sys_valid, sys_invalid).await;

        let objs130 = format!(
            "[{}]",
            (0..130)
                .map(|i| format!(r#"{{"i":{i},"name":"item","ok":true}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        for (body, is_sys) in [
            (
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?"}}],"ext":{objs130}}}"#
                ),
                false,
            ),
            (
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?","ext":{objs130}}}]}}"#
                ),
                false,
            ),
            (
                format!(
                    r#"{{"model":"m","state":{objs130},"questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}"#
                ),
                true,
            ),
        ] {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from(body.clone())))
                .expect("request builds");
            if is_sys {
                let Ok(ValidatedJson(fast)) =
                    ValidatedJson::<SystemOneRequest>::from_request(req, &()).await
                else {
                    panic!("fast path rejected 130-object systemone body");
                };
                let Ok(ValidatedJson(ref_val)) = stock::<SystemOneRequest>(Bytes::from(body))
                else {
                    panic!("stock rejected 130-object systemone body");
                };
                assert_eq!(
                    serde_json::to_string(&fast).expect("ser"),
                    serde_json::to_string(&ref_val).expect("ser")
                );
            } else {
                let Ok(ValidatedJson(fast)) =
                    ValidatedJson::<DecisionsRequest>::from_request(req, &()).await
                else {
                    panic!("fast path rejected 130-object decisions body");
                };
                let Ok(ValidatedJson(ref_val)) = stock::<DecisionsRequest>(Bytes::from(body))
                else {
                    panic!("stock rejected 130-object decisions body");
                };
                assert_eq!(
                    serde_json::to_string(&fast).expect("ser"),
                    serde_json::to_string(&ref_val).expect("ser")
                );
            }
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
        }

        let nest = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        let dec_depth_pairs: &[(String, String)] = &[
            (
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?"}}],"x":{}}}"#,
                    nest(126)
                ),
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?"}}],"x":{}}}"#,
                    nest(127)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?"}}],"x":{{"a":{},"a":1}}}}"#,
                    nest(125)
                ),
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?"}}],"x":{{"a":{},"a":1}}}}"#,
                    nest(126)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","input":[{{"role":"user","content":"hi","x":{}}}],"questions":[{{"type":"predicate","instructions":"ok?"}}]}}"#,
                    nest(124)
                ),
                format!(
                    r#"{{"model":"m","input":[{{"role":"user","content":"hi","x":{}}}],"questions":[{{"type":"predicate","instructions":"ok?"}}]}}"#,
                    nest(125)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?","x":{}}}]}}"#,
                    nest(124)
                ),
                format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"ok?","x":{}}}]}}"#,
                    nest(125)
                ),
            ),
        ];
        for (ok_body, bad_body) in dec_depth_pairs {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req_ok = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from(ok_body.clone())))
                .expect("request builds");
            assert!(ValidatedJson::<DecisionsRequest>::from_request(req_ok, &())
                .await
                .is_ok());
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);

            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req_bad = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from(bad_body.clone())))
                .expect("request builds");
            let Err(fast_deep) =
                ValidatedJson::<DecisionsRequest>::from_request(req_bad, &()).await
            else {
                panic!("depth 128 must fail");
            };
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
            let Err(stock_deep) = stock::<DecisionsRequest>(Bytes::from(bad_body.clone())) else {
                panic!("stock depth 128 must fail");
            };
            assert_eq!(fast_deep.status(), stock_deep.status());
        }

        let sys_depth_pairs: &[(String, String)] = &[
            (
                format!(
                    r#"{{"model":"m","state":{},"questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}"#,
                    nest(126)
                ),
                format!(
                    r#"{{"model":"m","state":{},"questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}"#,
                    nest(127)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":{}}}}}}}"#,
                    nest(124)
                ),
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":{}}}}}}}"#,
                    nest(125)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"ok?","criteria":{{"x":{}}}}}}}}}"#,
                    nest(123)
                ),
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"ok?","criteria":{{"x":{}}}}}}}}}"#,
                    nest(124)
                ),
            ),
        ];
        for (ok_body, bad_body) in sys_depth_pairs {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req_ok = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from(ok_body.clone())))
                .expect("request builds");
            assert!(ValidatedJson::<SystemOneRequest>::from_request(req_ok, &())
                .await
                .is_ok());
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);

            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let req_bad = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::from(bad_body.clone())))
                .expect("request builds");
            let Err(fast_deep) =
                ValidatedJson::<SystemOneRequest>::from_request(req_bad, &()).await
            else {
                panic!("depth 128 must fail");
            };
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
            let Err(stock_deep) = stock::<SystemOneRequest>(Bytes::from(bad_body.clone())) else {
                panic!("stock depth 128 must fail");
            };
            assert_eq!(fast_deep.status(), stock_deep.status());
        }

        struct PendingFrames(VecDeque<Option<Bytes>>);
        impl axum::body::HttpBody for PendingFrames {
            type Data = Bytes;
            type Error = std::io::Error;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.0.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(d)) => std::task::Poll::Ready(Some(Ok(http_body::Frame::data(d)))),
                    None => std::task::Poll::Ready(None),
                }
            }
        }

        for (body, is_sys) in [(dec_valid[0], false), (sys_valid[0], true)] {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let queued = VecDeque::from([
                Some(Bytes::from_static(&body[..12])),
                None,
                Some(Bytes::from_static(&body[12..])),
            ]);
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::new(PendingFrames(queued)))
                .expect("request builds");
            if is_sys {
                assert!(ValidatedJson::<SystemOneRequest>::from_request(req, &())
                    .await
                    .is_ok());
            } else {
                assert!(ValidatedJson::<DecisionsRequest>::from_request(req, &())
                    .await
                    .is_ok());
            }
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
        }
    }

    #[tokio::test]
    async fn decisions_and_systemone_fast_json_swar_offsets_typed_direct_and_edge_parity() {
        use serde::Serialize;

        use crate::{decisions::DecisionsRequest, systemone::SystemOneRequest};

        fn check_typed_ok<T>(body: &[u8])
        where
            T: DeserializeOwned + Serialize + Validate + Normalizable + Send + 'static,
        {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Ok(ValidatedJson(fast)) = typed::<T>(Bytes::copy_from_slice(body)) else {
                panic!(
                    "typed fast path rejected valid body: {:?}",
                    String::from_utf8_lossy(body)
                );
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                0,
                "typed valid body fell back to stock: {:?}",
                String::from_utf8_lossy(body)
            );
            let Ok(ValidatedJson(ref_val)) = stock::<T>(Bytes::copy_from_slice(body)) else {
                panic!("stock rejected valid body");
            };
            assert_eq!(
                serde_json::to_string(&fast).expect("ser fast"),
                serde_json::to_string(&ref_val).expect("ser stock")
            );
        }

        async fn check_typed_err<T>(body: &[u8], expected_fallbacks: usize)
        where
            T: DeserializeOwned + Serialize + Validate + Normalizable + Send + 'static,
        {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Err(fast_err) = typed::<T>(Bytes::copy_from_slice(body)) else {
                panic!(
                    "typed fast path accepted invalid body: {:?}",
                    String::from_utf8_lossy(body)
                );
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expected_fallbacks,
                "unexpected stock fallback count for {:?}",
                String::from_utf8_lossy(body)
            );
            let Err(stock_err) = stock::<T>(Bytes::copy_from_slice(body)) else {
                panic!("stock accepted invalid body");
            };
            assert_eq!(fast_err.status(), stock_err.status());
            let fb = axum::body::to_bytes(fast_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(fb, sb);
        }

        for body in [
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?","name":"q1"}]}"#.as_slice(),
            br#"{ "model" : "m" , "input" : "hi" , "questions" : [ { "type" : "predicate" , "instructions" : "ok?" } ] }"#,
            br#"{"mod\u0065l":"m","in\u0070ut":"hi","qu\u0065stions":[{"ty\u0070e":"predicate","in\u0073tructions":"\ud83d\ude80?"}],"safety_id\u0065ntifier":"s-1"}"#,
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"},{"type":"predicate","instructions":"two?","name":"q2"}]}"#,
        ] {
            check_typed_ok::<DecisionsRequest>(body);
        }

        for body in [
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul"}}}"#.as_slice(),
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":null,"criteria":null}}}"#,
            br#"{ "model" : "m" , "state" : "s" , "questions" : { "q1" : { "type" : "noul" , "instructions" : "a?" } , "q2" : { "type" : "noul" , "instructions" : "b?" , "criteria" : { "true" : "yes" } } } }"#,
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":"first"},"q":{"type":"noul","instructions":"second"}}}"#,
            br#"{"mod\u0065l":"m","st\u0061te":"s","qu\u0065stions":{"q":{"ty\u0070e":"noul","in\u0073tructions":"\ud83d\ude80?"}}}"#,
        ] {
            check_typed_ok::<SystemOneRequest>(body);
        }

        check_typed_ok::<DecisionsRequest>(br#"{"model":"m","input":"hi","questions":[]}"#);
        check_typed_ok::<DecisionsRequest>(
            br#"{"model":"","input":"","questions":[{"type":"predicate","instructions":""}]}"#,
        );
        check_typed_ok::<SystemOneRequest>(
            br#"{"model":"","state":"","questions":{"":{"type":"noul","instructions":""}}}"#,
        );
        let sid_128_mb = format!(
            r#"{{"model":"m","input":"hi","questions":[],"safety_identifier":"{}"}}"#,
            "é".repeat(128)
        );
        let sid_129_mb = format!(
            r#"{{"model":"m","input":"hi","questions":[],"safety_identifier":"{}"}}"#,
            "é".repeat(129)
        );
        check_typed_ok::<DecisionsRequest>(sid_128_mb.as_bytes());
        check_typed_err::<DecisionsRequest>(sid_129_mb.as_bytes(), 0).await;
        check_typed_err::<DecisionsRequest>(
            br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/a.png"}]}],"questions":[{"type":"predicate","instructions":"ok?"}]}"#,
            0,
        )
        .await;
        check_typed_err::<SystemOneRequest>(br#"{"model":"m","state":"s","questions":{}}"#, 0)
            .await;
        check_typed_err::<SystemOneRequest>(
            br#"{"model":"m","state":"s","questions":{"sev":{"type":"score","instructions":"r","criteria":[]}}}"#,
            0,
        )
        .await;
        check_typed_ok::<SystemOneRequest>(
            br#"{"model":"m","state":"s","questions":{"sev":{"type":"score","instructions":"r","criteria":[]},"sev":{"type":"noul"}}}"#,
        );
        check_typed_ok::<DecisionsRequest>(
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"},{"type":"choice","instructions":"pick","choices":[{"value":"a"},{"value":"b"}]}],"extra":1}"#,
        );
        check_typed_ok::<SystemOneRequest>(
            br#"{"model":"m","state":"s","questions":{"a":{"type":"noul","instructions":"ok?"},"b":{"type":"score","instructions":"r","criteria":["hi"]}},"extra":1}"#,
        );
        for (dec, body) in [
            (
                true,
                br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"x":{"$serde_json::private::RawValue":"1"}}"#.as_slice(),
            ),
            (
                false,
                br#"{"model":"m","state":"s","questions":{"a":{"type":"noul","instructions":"ok?"}},"x":{"$serde_json::private::RawValue":"1"}}"#.as_slice(),
            ),
        ] {
            let b = Bytes::copy_from_slice(body);
            if dec {
                assert_eq!(
                    typed::<DecisionsRequest>(b.clone())
                        .ok()
                        .and_then(|v| serde_json::to_value(v.0).ok()),
                    stock::<DecisionsRequest>(b)
                        .ok()
                        .and_then(|v| serde_json::to_value(v.0).ok()),
                );
            } else {
                assert_eq!(
                    typed::<SystemOneRequest>(b.clone())
                        .ok()
                        .and_then(|v| serde_json::to_value(v.0).ok()),
                    stock::<SystemOneRequest>(b)
                        .ok()
                        .and_then(|v| serde_json::to_value(v.0).ok()),
                );
            }
        }
        for n in 0..=24 {
            let p = "a".repeat(n);
            let ok = format!(
                r#"{{"model":"{p}","input":"{p}","questions":[{{"type":"predicate","instructions":"{p}","name":"{p}"}}]}}"#
            );
            check_typed_ok::<DecisionsRequest>(ok.as_bytes());
            let esc = format!(
                r#"{{"model":"m","state":"{p}\n","questions":{{"{p}":{{"type":"noul","instructions":"{p}\""}}}}}}"#
            );
            check_typed_ok::<SystemOneRequest>(esc.as_bytes());
            let ctrl = format!(
                "{{\"model\":\"m\",\"input\":\"{p}\x01\",\"questions\":[{{\"type\":\"predicate\",\"instructions\":\"ok?\"}}]}}"
            );
            check_typed_err::<DecisionsRequest>(ctrl.as_bytes(), 1).await;
        }

        for body in [
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?","name":null}]}"#.as_slice(),
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","type":"predicate","instructions":"ok?"}]}"#,
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"\u+041"}]}"#,
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"\ud83d\u0041"}]}"#,
            "{\"model\":\"m\",\"input\":\"hi\",\"questions\":[{\"type\":\"predicate\",\"instructions\":\"\\\u{00e9}\"}]}".as_bytes(),
            "{\"model\":\"m\",\"input\":\"hi\",\"questions\":[{\"type\":\"predicate\",\"instructions\":\"\\🚀\"}]}".as_bytes(),
            br#"{"model":"m","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}],"safety_identifier":nullx}"#,
        ] {
            check_typed_err::<DecisionsRequest>(body, 1).await;
        }

        for body in [
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","type":"noul","instructions":"ok?"}}}"#.as_slice(),
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":"\u+041"}}}"#,
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":"\ud83d\u0041"}}}"#,
            "{\"model\":\"m\",\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"\\\u{00e9}\"}}}".as_bytes(),
            "{\"model\":\"m\",\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"\\🚀\"}}}".as_bytes(),
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":nullx}}}"#,
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","criteria":nullx}}}"#,
        ] {
            check_typed_err::<SystemOneRequest>(body, 1).await;
        }

        for body in [
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":{"k":[1,"x\n",null]},"criteria":null}}}"#.as_slice(),
            br#"{"model":"m","state":"s","questions":{"q":{"instructions":["a",{"b":true}],"type":"noul"}}}"#,
        ] {
            check_typed_ok::<SystemOneRequest>(body);
        }
        check_typed_err::<SystemOneRequest>(
            br#"{"model":"m","state":"s","questions":{"q":{"type":"noul","instructions":5}}}"#,
            1,
        )
        .await;

        for offset in 0..=24usize {
            let prefix = "a".repeat(offset);
            let dec_plain = format!(
                r#"{{"model":"m","input":"{prefix}","questions":[{{"type":"predicate","instructions":"{prefix}"}}],"safety_identifier":"{prefix}"}}"#
            );
            check_typed_ok::<DecisionsRequest>(dec_plain.as_bytes());
            let dec_esc = format!(
                r#"{{"model":"m","input":"{prefix}\n","questions":[{{"type":"predicate","instructions":"{prefix}\n"}}]}}"#
            );
            check_typed_ok::<DecisionsRequest>(dec_esc.as_bytes());
            let sys_plain = format!(
                r#"{{"model":"m","state":"{prefix}","questions":{{"q":{{"type":"noul","instructions":"{prefix}"}}}}}}"#
            );
            check_typed_ok::<SystemOneRequest>(sys_plain.as_bytes());
            let sys_esc = format!(
                r#"{{"model":"m","state":"{prefix}\n","questions":{{"q":{{"type":"noul","instructions":"{prefix}\n"}}}}}}"#
            );
            check_typed_ok::<SystemOneRequest>(sys_esc.as_bytes());

            let sys_q_ok = format!(
                r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"{prefix}Xtail"}}}}}}"#
            );
            check_typed_ok::<SystemOneRequest>(sys_q_ok.as_bytes());

            for ctrl in [0x01u8, 0x1fu8] {
                let mut dec = format!(r#"{{"model":"m","input":"{prefix}"#).into_bytes();
                dec.push(ctrl);
                dec.extend_from_slice(
                    br#"tail","questions":[{"type":"predicate","instructions":"ok?"}]}"#,
                );
                check_typed_err::<DecisionsRequest>(&dec, 1).await;

                let mut dec_q = format!(
                    r#"{{"model":"m","input":"hi","questions":[{{"type":"predicate","instructions":"{prefix}"#
                )
                .into_bytes();
                dec_q.push(ctrl);
                dec_q.extend_from_slice(br#"tail"}]}"#);
                check_typed_err::<DecisionsRequest>(&dec_q, 1).await;

                let mut sys = format!(r#"{{"model":"m","state":"{prefix}"#).into_bytes();
                sys.push(ctrl);
                sys.extend_from_slice(
                    br#"tail","questions":{"q":{"type":"noul","instructions":"ok?"}}}"#,
                );
                check_typed_err::<SystemOneRequest>(&sys, 1).await;

                let mut sys_q = format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"{prefix}"#
                )
                .into_bytes();
                sys_q.push(ctrl);
                sys_q.extend_from_slice(br#"tail"}}}"#);
                check_typed_err::<SystemOneRequest>(&sys_q, 1).await;
            }
        }

        let nest = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        for (ok_body, bad_body) in [
            (
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"ok?"}}}},"ext":{{"a":{},"a":1}}}}"#,
                    nest(125)
                ),
                format!(
                    r#"{{"model":"m","state":"s","questions":{{"q":{{"type":"noul","instructions":"ok?"}}}},"ext":{{"a":{},"a":1}}}}"#,
                    nest(126)
                ),
            ),
            (
                format!(
                    r#"{{"model":"m","state":{{"a":{},"a":1}},"questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}"#,
                    nest(125)
                ),
                format!(
                    r#"{{"model":"m","state":{{"a":{},"a":1}},"questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}"#,
                    nest(126)
                ),
            ),
        ] {
            check_typed_ok::<SystemOneRequest>(ok_body.as_bytes());
            check_typed_err::<SystemOneRequest>(bad_body.as_bytes(), 1).await;
        }
    }

    #[tokio::test]
    async fn messages_fast_json_matches_stock_parity_across_plain_resumed_and_error_cases() {
        use crate::messages::{fast_json, CreateMessageRequest};

        let depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 1), "]".repeat(depth - 1));
            format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"hi"}}],"ext":{open}{close}}}"#
            )
        };
        let depth_ok = depth_body(127);
        let depth_err = depth_body(128);
        let elem_depth_body = |key: &str, depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 6), "]".repeat(depth - 6));
            format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{"{key}":{open}{close}}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#
            )
        };
        let elem_depth_ok = elem_depth_body("x", 127);
        let elem_depth_err = elem_depth_body("x", 128);
        let elem_depth_esc_ok = elem_depth_body(r"\u0078", 127);
        let elem_depth_esc_err = elem_depth_body(r"\u0078", 128);
        assert!(
            stock::<CreateMessageRequest>(Bytes::copy_from_slice(elem_depth_ok.as_bytes())).is_ok()
        );
        assert!(
            stock::<CreateMessageRequest>(Bytes::copy_from_slice(elem_depth_err.as_bytes()))
                .is_err()
        );
        let large_ok = format!(
            r#"{{"model":"m","max_tokens":1024,"messages":[{{"role":"user","content":"{}"}}]}}"#,
            "a".repeat(5000)
        );
        let large_err = format!(
            r#"{{"model":"m","max_tokens":1024,"messages":[{{"role":"user","content":"{}"}}"#,
            "a".repeat(5000)
        );
        let deferred_ok = format!(
            r#"{{"model":"m","max_tokens":1024,"system":[{{"type":"text","text":"{}"}}],"messages":[{{"role":"user","content":"hi"}}]}}"#,
            "s".repeat(2500)
        );
        let deferred_invalid = format!(
            r#"{{"model":"m","max_tokens":1024,"temperature":2.5,"system":[{{"type":"text","text":"{}"}}],"messages":[{{"role":"user","content":"hi"}}]}}"#,
            "s".repeat(2500)
        );
        let deferred_trailing = format!(
            r#"{{"model":"m","max_tokens":1024,"system":[{{"type":"text","text":"{}"}}],"messages":[{{"role":"user","content":"hi"}}]}} trailing"#,
            "s".repeat(2500)
        );
        let long_plain_system = format!(
            r#"{{"model":"m","max_tokens":1024,"system":"{}","messages":[{{"role":"user","content":"hi"}}]}}"#,
            "s".repeat(2500)
        );
        let plain_first_long_text = format!(
            r#"{{"model":"m","max_tokens":1024,"messages":[{{"role":"user","content":"hi"}},{{"role":"assistant","content":[{{"type":"text","text":"{}"}}]}}]}}"#,
            "b".repeat(2500)
        );
        let plain_first_big_image = format!(
            r#"{{"model":"m","max_tokens":1024,"messages":[{{"role":"user","content":"hi"}},{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{}"}}}}]}}]}}"#,
            "A".repeat(2500)
        );
        let singleton_rows: String = (0..130).map(|_| "[0]").collect::<Vec<_>>().join(",");
        let pair_rows: String = (0..130).map(|_| "[0,1]").collect::<Vec<_>>().join(",");
        let tool_use_singletons = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"m","input":{{"rows":[{singleton_rows}],"pairs":[{pair_rows}]}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#
        );
        let many_reversed_msgs = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"{}"}},{}]}}"#,
            "p".repeat(8000),
            (0..200)
                .map(|_| r#"{"content":"hi","role":"user"}"#)
                .collect::<Vec<_>>()
                .join(",")
        );
        let deferred_reversed_msgs = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"{}"}},{}]}}"#,
            "p".repeat(4000),
            (0..200)
                .map(|_| r#"{"content":"hi","role":"user"}"#)
                .collect::<Vec<_>>()
                .join(",")
        );
        let numeric_cc_tag = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":0}}]}]}"#;
        let two_text_tool_result = r#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"a":1,"b":2,"c":3,"d":4}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"one"},{"type":"text","text":"two"}]}]}]}"#;
        let many_unknown_objs = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"{}"}}],{}}}"#,
            "p".repeat(4000),
            (0..500)
                .map(|i| format!(r#""k{i}":{{}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let k0_suffix =
            many_unknown_objs.len() - many_unknown_objs.find(r#""k0":{}"#).expect("k0 present") - 5;
        assert!(k0_suffix > 2048);
        assert!(k0_suffix >= many_unknown_objs.len() / 2);
        let structured_blocks = r#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"text","text":"Check Boston\n\"now\"","cache_control":{"type":"ephemeral"}}]},{"role":"assistant","content":[{"type":"thinking","thinking":"step 1","signature":"sig"},{"type":"thinking","thinking":"step 2","signature":null},{"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"location":"Boston, MA","unit":"celsius","nums":[0,42,-1,0.5,1e2],"flags":{"a":true,"b":false,"c":null}}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","is_error":false,"content":[{"type":"text","text":"18 C"}]}]},{"role":"assistant","content":[{"type":"text","text":"Done."}]}]}"#;
        let objs130: String = (0..130)
            .map(|i| format!(r#"{{"k":{i},"v":"x{i}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        let tool_use_130 = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"bulk","input":{{"items":[{objs130}]}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#
        );
        let dup_key_depth_128 = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{"a":{}{},"a":1}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#,
            "[".repeat(122),
            "]".repeat(122)
        );
        let cold_block_depth_ok = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"input":{{"x":{}{}}},"id":"t1","name":"f","type":"tool_use"}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#,
            "[".repeat(121),
            "]".repeat(121)
        );
        let cold_block_depth_err = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"input":{{"x":{}{}}},"id":"t1","name":"f","type":"tool_use"}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":"ok"}}]}}]}}"#,
            "[".repeat(122),
            "]".repeat(122)
        );
        let tr_inner_cc_depth_ok = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{{"type":"text","text":"a","cache_control":{{"type":"ephemeral","x":{}{}}}}}]}}]}}]}}"#,
            "[".repeat(119),
            "]".repeat(119)
        );
        let tr_inner_cc_depth_err = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{{"type":"text","text":"a","cache_control":{{"type":"ephemeral","x":{}{}}}}}]}}]}}]}}"#,
            "[".repeat(120),
            "]".repeat(120)
        );
        let text_space_after_colon = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text": "hello world"}]}]}"#;
        let escaped_raw_sentinel = r#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"\u0024serde_json::private::RawValue":"[]"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#;
        let escaped_non_sentinel = r#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"\u0024price":10}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#;
        let multi_escaped_sentinel = {
            let uses = (0..16)
                .map(|i| format!(r#"{{"type":"tool_use","id":"t{i}","name":"f","input":{{"$\u0073erde_json::private::RawValue":"{{}}"}}}}"#))
                .collect::<Vec<_>>()
                .join(",");
            let res = (0..16)
                .map(|i| format!(r#"{{"type":"tool_result","tool_use_id":"t{i}","content":"ok"}}"#))
                .collect::<Vec<_>>()
                .join(",");
            format!(
                r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"assistant","content":[{uses}]}},{{"role":"user","content":[{res},{{"type":"text","text":"{}serde_json::private::tail"}}]}}],"ext":"ok"}}"#,
                "x".repeat(4000)
            )
        };
        let mixed_plain_block = format!(
            r#"{{"model":"m","max_tokens":1024,"messages":[{{"role":"user","content":"{}"}},{{"role":"assistant","content":[{{"type":"text","text":"blocks second"}}]}}]}}"#,
            "p".repeat(4000)
        );
        let large_plain_then_deep_ext = format!(
            r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"{}"}}],"ext":{}"{}"{}}}"#,
            "p".repeat(6000),
            "[".repeat(127),
            "x".repeat(2500),
            "]".repeat(127),
        );
        for fast_ok in [
            large_ok.as_str(),
            long_plain_system.as_str(),
            mixed_plain_block.as_str(),
            plain_first_long_text.as_str(),
            plain_first_big_image.as_str(),
            structured_blocks,
            tool_use_130.as_str(),
            tool_use_singletons.as_str(),
            many_reversed_msgs.as_str(),
            many_unknown_objs.as_str(),
            numeric_cc_tag,
            two_text_tool_result,
            elem_depth_ok.as_str(),
            elem_depth_esc_ok.as_str(),
            cold_block_depth_ok.as_str(),
            tr_inner_cc_depth_ok.as_str(),
            text_space_after_colon,
            escaped_raw_sentinel,
            escaped_non_sentinel,
            multi_escaped_sentinel.as_str(),
        ] {
            let mut slot = CreateMessageRequest::wire_default();
            assert_eq!(fast_json::try_deserialize(fast_ok, &mut slot), Some(true));
        }
        let mut singleton_slot = CreateMessageRequest::wire_default();
        assert_eq!(
            fast_json::try_deserialize(&tool_use_singletons, &mut singleton_slot),
            Some(true)
        );
        if let crate::messages::InputContent::Blocks(blocks) = &singleton_slot.messages[0].content {
            if let crate::messages::InputContentBlock::ToolUse(tu) = &blocks[0] {
                let rows = tu.input["rows"].as_array().expect("rows array");
                assert_eq!(rows.len(), 130);
                assert!(rows
                    .iter()
                    .all(|r| r.as_array().is_some_and(|a| a.capacity() == 1)));
                let pairs = tu.input["pairs"].as_array().expect("pairs array");
                assert_eq!(pairs.len(), 130);
                assert!(pairs
                    .iter()
                    .all(|r| r.as_array().is_some_and(|a| a.capacity() == 2)));
            } else {
                panic!("expected ToolUse block");
            }
        } else {
            panic!("expected Blocks content");
        }
        let mut two_tr_slot = CreateMessageRequest::wire_default();
        assert_eq!(
            fast_json::try_deserialize(two_text_tool_result, &mut two_tr_slot),
            Some(true)
        );
        if let crate::messages::InputContent::Blocks(blocks) = &two_tr_slot.messages[1].content {
            if let crate::messages::InputContentBlock::ToolResult(tr) = &blocks[0] {
                if let Some(crate::messages::ToolResultContent::Blocks(inner)) = &tr.content {
                    assert_eq!(inner.len(), 2);
                    assert_eq!(inner.capacity(), 2);
                } else {
                    panic!("expected ToolResultContent::Blocks");
                }
            } else {
                panic!("expected ToolResult block");
            }
        } else {
            panic!("expected Blocks content");
        }
        for deferred in [
            &deferred_ok,
            &deferred_invalid,
            &deferred_trailing,
            &deferred_reversed_msgs,
        ] {
            let mut slot = CreateMessageRequest::wire_default();
            assert_eq!(fast_json::try_deserialize(deferred, &mut slot), Some(false));
        }
        for fall_none in [
            &large_plain_then_deep_ext,
            &elem_depth_err,
            &elem_depth_esc_err,
            &dup_key_depth_128,
            &cold_block_depth_err,
            &tr_inner_cc_depth_err,
        ] {
            assert_eq!(
                fast_json::try_deserialize(fall_none, &mut CreateMessageRequest::wire_default()),
                None
            );
        }
        assert!(
            stock::<CreateMessageRequest>(Bytes::copy_from_slice(deferred_ok.as_bytes())).is_ok()
        );
        assert!(
            stock::<CreateMessageRequest>(Bytes::copy_from_slice(deferred_invalid.as_bytes()))
                .is_err()
        );
        assert!(stock::<CreateMessageRequest>(Bytes::copy_from_slice(
            deferred_trailing.as_bytes()
        ))
        .is_err());
        let cases: &[(&[u8], usize)] = &[
            (large_ok.as_bytes(), 0),
            (large_err.as_bytes(), 1),
            (mixed_plain_block.as_bytes(), 0),
            (long_plain_system.as_bytes(), 0),
            (plain_first_long_text.as_bytes(), 0),
            (plain_first_big_image.as_bytes(), 0),
            (tool_use_singletons.as_bytes(), 0),
            (elem_depth_esc_ok.as_bytes(), 0),
            (elem_depth_esc_err.as_bytes(), 1),
            (many_reversed_msgs.as_bytes(), 0),
            (deferred_reversed_msgs.as_bytes(), 0),
            (many_unknown_objs.as_bytes(), 0),
            (numeric_cc_tag.as_bytes(), 0),
            (two_text_tool_result.as_bytes(), 0),
            (structured_blocks.as_bytes(), 0),
            (tool_use_130.as_bytes(), 0),
            (dup_key_depth_128.as_bytes(), 1),
            (cold_block_depth_ok.as_bytes(), 0),
            (cold_block_depth_err.as_bytes(), 1),
            (tr_inner_cc_depth_ok.as_bytes(), 0),
            (tr_inner_cc_depth_err.as_bytes(), 1),
            (text_space_after_colon.as_bytes(), 0),
            (escaped_raw_sentinel.as_bytes(), 0),
            (escaped_non_sentinel.as_bytes(), 0),
            (multi_escaped_sentinel.as_bytes(), 0),
            (large_plain_then_deep_ext.as_bytes(), 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"$serde_json::private::RawValue":"[]"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#, 0),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"a":{"$serde_json::private::RawValue":"[1,2]"}}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#, 0),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"$serde_json::private::RawValue":"[bad"}}]}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"$serde_json::private::Number":"123"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#, 0),
            ("{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"\\é\"}]}]}".as_bytes(), 1),
            ("{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"\\🚀\"}]}]}".as_bytes(), 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"\u+041"}]}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"\udc00"}]}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"content":[{"type":"text","text":"rev"}],"role":"user"}]}"#, 0),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}"#, 0),
            (deferred_ok.as_bytes(), 0),
            (deferred_invalid.as_bytes(), 0),
            (deferred_trailing.as_bytes(), 1),
            (elem_depth_ok.as_bytes(), 0),
            (elem_depth_err.as_bytes(), 1),
            (br#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"Hello, world"}]}"#, 0),
            (br#"{"model":"m","max_tokens":0,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"},{"role":"assistant","content":"hello there!"}]}"#, 0),
            (br#"{"model":"m","max_tokens":4294967295,"messages":[{"role":"user","content":"a very long plain ascii string well past sixteen bytes to exercise SWAR scanning"}]}"#, 0),
            ("{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"你好世界 🚀 café\"}]}".as_bytes(), 0),
            (br#"{"model":"claude\u002d3","max_tokens":64,"messages":[{"role":"user","content":"line1\n\"quoted\"\t\\end \ud83d\ude80"}]}"#, 0),
            (br#"{"\u006dodel":"m","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}"#, 0),
            (br#"{"model":"m","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"ext\u005fa":1,"ext_a":2}"#, 0),
            (br#"{"model":"m","max_tokens":128,"stream":true,"temperature":0.5,"top_p":0.9,"top_k":40,"system":"sys","stop_sequences":["END"],"metadata":{"user_id":"u1"},"thinking":{"type":"enabled","budget_tokens":1024},"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto"},"custom_a":1,"custom_b":[true,null],"custom_a":2,"messages":[{"role":"user","content":"hi"}]}"#, 0),
            (br#"{"model":"m","max_tokens":64,"stream":false,"messages":[{"role":"user","content":"hi"}]}"#, 0),
            (br#"{"model":"m","max_tokens":64,"stream":null,"messages":[{"role":"user","content":"hi"}]}"#, 0),
            (br#"{"model":"m","max_tokens":64,"tools":null,"messages":[{"role":"user","content":"hello" }]}"#, 0),
            (br#"{"model":"m","max_tokens":64,"tools":[],"messages":[{"role":"user","content":"hello" }]}"#, 0),
            (br#"  { "messages" : [ { "content" : "hi" , "role" : "user" } , { "role" : "assistant" , "content" : "ok" } ] , "max_tokens" : 64 , "model" : "m" }  "#, 0),
            (br#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{"a":1}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#, 0),
            (br#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"plain first"},{"role":"assistant","content":[{"type":"text","text":"blocks second"}]}]}"#, 0),
            (depth_ok.as_bytes(), 0),
            (depth_err.as_bytes(), 1),
            (br#"{"model":"m","max_tokens":16,"messages":[]}"#, 0),
            (br#"{"model":"","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#, 0),
            (br#"{"model":"m","max_tokens":4294967296,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":-1,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":1.0,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":1e2,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":01,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":"16","messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":null,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"stream":"bad","messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"stream":true1,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (b"\xff\xfe", 1),
            (br"{broken", 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi""#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"},]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]} trailing"#, 1),
            (br#"{"model":"a","model":"b","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"a","\u006dodel":"b","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":1,"max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","max_tokens":16}"#, 1),
            (br#"{"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#, 1),
            (br#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#, 1),
            (b"{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}", 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"0123456789abcdefgh\n0123456789abcdef"}]}"#, 0),
            (b"{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"0123456789abcdefgh\x010123456789abcdef\"}]}", 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"\udc00"}]}"#, 1),
            (br#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi","extra":1}]}"#, 1),
            (b"\x0c{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", 1),
        ];

        for &(raw, expected_fallbacks) in cases {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .unwrap_or_default();
            let fast = ValidatedJson::<CreateMessageRequest>::from_request(req, &()).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expected_fallbacks,
                "fallback dispatch mismatch for {:?}",
                String::from_utf8_lossy(raw)
            );
            let base = stock::<CreateMessageRequest>(Bytes::copy_from_slice(raw));
            match (fast, base) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    assert_eq!(
                        serde_json::to_value(&a).ok(),
                        serde_json::to_value(&b).ok(),
                        "accepted mismatch for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a.status(), b.status(), "status mismatch");
                    assert_eq!(
                        a.extensions().get::<RejectionCode>(),
                        b.extensions().get::<RejectionCode>(),
                        "rejection code mismatch"
                    );
                    let ba = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(
                        ba,
                        bb,
                        "error body mismatch for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (a, b) => panic!(
                    "outcome mismatch ({} vs {}) for {:?}",
                    a.is_ok(),
                    b.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }

        // Yield `Pending` between two frames to exercise `PendingOne` and `finish_bytes`.
        struct PendingBetween {
            steps: std::collections::VecDeque<Option<Bytes>>,
        }
        impl http_body::Body for PendingBetween {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.steps.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(chunk)) => {
                        std::task::Poll::Ready(Some(Ok(http_body::Frame::data(chunk))))
                    }
                    None => std::task::Poll::Ready(None),
                }
            }
        }
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let chunked_body = Body::new(PendingBetween {
            steps: std::collections::VecDeque::from([
                Some(Bytes::from_static(br#"{"model":"m","max_tokens":1024,"#)),
                None,
                Some(Bytes::from_static(
                    br#""messages":[{"role":"user","content":"Hello, world"}]}"#,
                )),
            ]),
        });
        let chunked_req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(chunked_body)
            .unwrap_or_default();
        let Ok(ValidatedJson(chunked)) =
            ValidatedJson::<CreateMessageRequest>::from_request(chunked_req, &()).await
        else {
            panic!("multi-frame messages body must succeed");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
        assert_eq!(chunked.model, "m");
        assert_eq!(chunked.max_tokens, 1024);
        assert_eq!(chunked.messages.len(), 1);

        const BAD_SPLIT: &[u8] =
            br#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":]}"#;
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let bad_chunked = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(PendingBetween {
                steps: std::collections::VecDeque::from([
                    Some(Bytes::from_static(&BAD_SPLIT[..24])),
                    None,
                    Some(Bytes::from_static(&BAD_SPLIT[24..])),
                ]),
            }))
            .unwrap_or_default();
        let Err(bad_fast) =
            ValidatedJson::<CreateMessageRequest>::from_request(bad_chunked, &()).await
        else {
            panic!("malformed multi-frame messages body must fail");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        let Err(bad_stock) = stock::<CreateMessageRequest>(Bytes::from_static(BAD_SPLIT)) else {
            panic!("stock malformed messages body must fail");
        };
        assert_eq!(bad_fast.status(), bad_stock.status());
        assert_eq!(
            axum::body::to_bytes(bad_fast.into_body(), usize::MAX)
                .await
                .unwrap_or_default(),
            axum::body::to_bytes(bad_stock.into_body(), usize::MAX)
                .await
                .unwrap_or_default()
        );

        for raw in [
            br#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"Hello, world"}]}"#
                .as_slice(),
            deferred_ok.as_bytes(),
        ] {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let ValidatedJson(fast_typed) =
                typed::<CreateMessageRequest>(Bytes::copy_from_slice(raw))
                    .expect("typed offload valid messages body must succeed");
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
            let ValidatedJson(stock_typed) =
                stock::<CreateMessageRequest>(Bytes::copy_from_slice(raw))
                    .expect("stock valid messages body must succeed");
            assert_eq!(
                serde_json::to_value(&fast_typed).unwrap_or_default(),
                serde_json::to_value(&stock_typed).unwrap_or_default()
            );
        }

        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let Err(bad_typed) = typed::<CreateMessageRequest>(Bytes::from_static(BAD_SPLIT)) else {
            panic!("typed offload malformed messages body must fail");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        let Err(bad_typed_stock) = stock::<CreateMessageRequest>(Bytes::from_static(BAD_SPLIT))
        else {
            panic!("stock malformed messages body must fail");
        };
        assert_eq!(bad_typed.status(), bad_typed_stock.status());
        assert_eq!(
            axum::body::to_bytes(bad_typed.into_body(), usize::MAX)
                .await
                .unwrap_or_default(),
            axum::body::to_bytes(bad_typed_stock.into_body(), usize::MAX)
                .await
                .unwrap_or_default()
        );
    }

    #[tokio::test]
    async fn value_body_empty_fast_path_and_presized_map_match_stock_parity() {
        async fn assert_parity(
            raw: &[u8],
            label: &str,
            actual: Result<ValidatedJson<ValueBody>, Response>,
            expected: Result<ValidatedJson<ValueBody>, Response>,
            exact_wire: Option<&str>,
        ) {
            match (actual, expected) {
                (Ok(ValidatedJson(ValueBody(a))), Ok(ValidatedJson(ValueBody(b)))) => {
                    let actual_str = a.to_string();
                    assert_eq!(
                        actual_str,
                        b.to_string(),
                        "{label} wire mismatch raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                    if let Some(expected_wire) = exact_wire {
                        assert_eq!(actual_str, expected_wire, "{label} explicit wire mismatch");
                    }
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a.status(), b.status());
                    assert_eq!(
                        a.extensions().get::<RejectionCode>(),
                        b.extensions().get::<RejectionCode>()
                    );
                    let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(
                        ab,
                        bb,
                        "{label} err body raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (d, e) => panic!(
                    "{label} ok/err mismatch ({},{}) raw={:?}",
                    d.is_ok(),
                    e.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }

        async fn check_vb(raw: &[u8], expect_fb: usize, exact_wire: Option<&str>) {
            let bytes = Bytes::copy_from_slice(raw);
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(bytes.clone()))
                .expect("request builds");
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let direct = ValidatedJson::<ValueBody>::from_request(req, &()).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expect_fb,
                "single-frame fallback mismatch raw={:?}",
                String::from_utf8_lossy(raw)
            );
            assert_parity(
                raw,
                "single",
                direct,
                stock::<ValueBody>(bytes.clone()),
                exact_wire,
            )
            .await;
            if raw.len() >= 2 {
                struct PendingPair(std::collections::VecDeque<Option<Bytes>>);
                impl http_body::Body for PendingPair {
                    type Data = Bytes;
                    type Error = std::convert::Infallible;
                    fn poll_frame(
                        mut self: std::pin::Pin<&mut Self>,
                        cx: &mut std::task::Context<'_>,
                    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
                    {
                        match self.0.pop_front() {
                            Some(None) => {
                                cx.waker().wake_by_ref();
                                std::task::Poll::Pending
                            }
                            Some(Some(d)) => {
                                std::task::Poll::Ready(Some(Ok(http_body::Frame::data(d))))
                            }
                            None => std::task::Poll::Ready(None),
                        }
                    }
                }
                let mid = raw.len() / 2;
                let steps = [
                    Some(Bytes::copy_from_slice(&raw[..mid])),
                    None,
                    Some(Bytes::copy_from_slice(&raw[mid..])),
                ]
                .into();
                let preq = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::new(PendingPair(steps)))
                    .expect("pending request builds");
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let pending = ValidatedJson::<ValueBody>::from_request(preq, &()).await;
                assert_eq!(
                    STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                    expect_fb,
                    "pending-frame fallback mismatch raw={:?}",
                    String::from_utf8_lossy(raw)
                );
                assert_parity(
                    raw,
                    "pending",
                    pending,
                    stock::<ValueBody>(bytes),
                    exact_wire,
                )
                .await;
            }
        }

        let cases: &[(&[u8], usize, Option<&str>)] = &[
            (b"{}", 0, Some("{}")),
            (b"[]", 0, Some("[]")),
            (b"  { \t\r\n } \n ", 0, Some("{}")),
            (b"{  }", 0, Some("{}")),
            (br#"{"a":1}"#, 0, Some(r#"{"a":1}"#)),
            (br#"{"a":1,"b":"two"}"#, 0, Some(r#"{"a":1,"b":"two"}"#)),
            (br#"{"a":1,"b":2,"c":3}"#, 0, Some(r#"{"a":1,"b":2,"c":3}"#)),
            (
                br#"{"a":1,"b":2,"c":3,"d":4}"#,
                0,
                Some(r#"{"a":1,"b":2,"c":3,"d":4}"#),
            ),
            (
                br#"{"a":1,"b":2,"c":3,"d":4,"e":5}"#,
                0,
                Some(r#"{"a":1,"b":2,"c":3,"d":4,"e":5}"#),
            ),
            (
                br#"{"k0":0,"k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8}"#,
                0,
                Some(r#"{"k0":0,"k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8}"#),
            ),
            (br#"{"metadata":{"a":1,"a":2},"other":{"x":1}}"#, 0, None),
            (
                br#"{"metadata":{"$serde_json::private::RawValue":"[]"}}"#,
                0,
                None,
            ),
            (
                br#"{"metadata":{"$serde_json::private::Number":"123"}}"#,
                0,
                None,
            ),
            (br#"{"$serde_json::private::RawValue":"[]"}"#, 0, None),
            (
                br#"{"other":{"$serde_json::private::RawValue":"[]"}}"#,
                0,
                None,
            ),
            (br#"[1,"two",true,false,null,{"a":1}]"#, 0, None),
            (b"  [\n  1,\n  2,\n  3\n]", 0, Some("[1,2,3]")),
            (br#""hello\n\"world\"\tcaf\u00e9""#, 0, None),
            (b"123456789", 0, Some("123456789")),
            (b"null", 0, Some("null")),
            (b"", 1, None),
            (b"   \t\n ", 1, None),
            (b"{", 1, None),
            (b"}", 1, None),
            (b"{}{}", 1, None),
            (b"{} trailing", 1, None),
            (b"{\x0b}", 1, None),
            (b"{\x0c}", 1, None),
            ("\u{FEFF}{}".as_bytes(), 1, None),
            (b"{\xff}", 1, None),
            (b"{\"a\":\"bad\xff\"}", 1, None),
            (br#"{"a":1,"a":2}"#, 1, None),
            (br#"{"a":1,"a":bad}"#, 1, None),
            (br#"{"a":1,"b":2,"a":3}"#, 1, None),
            (br#"{"a":1,"b":2,"b":3}"#, 1, None),
            (br#"{"a":1,"b":2,"c":3,"a":4}"#, 1, None),
            (br#"{"a":1,"b":2,"c":3,"c":4}"#, 1, None),
            (br#"{"a":1,"b":2,"c":3,"d":4,"b":5}"#, 1, None),
            (br#"{"metadata":{},"metadata":{}}"#, 1, None),
            (br#"{"other":{"x":1,"x":2}}"#, 1, None),
            (
                br#"{"metadata":{"$serde_json::private::RawValue":"not_json"}}"#,
                1,
                None,
            ),
            (
                br#"{"metadata":{"$serde_json::private::RawValue":123}}"#,
                1,
                None,
            ),
            (
                br#"{"metadata":{"$serde_json::private::RawValue":"[]","x":1}}"#,
                1,
                None,
            ),
        ];
        for &(raw, fb, exact_wire) in cases {
            check_vb(raw, fb, exact_wire).await;
        }
        for depth in 126..=129 {
            let nested = format!("{}{}", "[".repeat(depth), "]".repeat(depth));
            let raw = format!(r#"{{"a":{nested}}}"#);
            let expect_fb = usize::from(stock::<ValueBody>(Bytes::from(raw.clone())).is_err());
            check_vb(raw.as_bytes(), expect_fb, None).await;
        }
        let nine_keys = json!({
            "z": 0, "a": 1, "m": 2, "b": 3, "k": 4, "c": 5, "d": 6, "e": 7, "f": 8
        });
        let expected_nine = nine_keys.to_string();
        let ValueBody(from_val) =
            serde_json::from_value(nine_keys.clone()).expect("9-key from_value succeeds");
        assert_eq!(from_val, nine_keys);
        assert_eq!(from_val.to_string(), expected_nine);
        assert!(matches!(
            typed::<ValueBody>(Bytes::from_static(b"{}")),
            Ok(ValidatedJson(ValueBody(Value::Object(m)))) if m.is_empty()
        ));
        assert!(matches!(
            typed::<ValueBody>(Bytes::from_static(b"[]")),
            Ok(ValidatedJson(ValueBody(Value::Array(a)))) if a.is_empty()
        ));
        // Large (>= PARSE_OFFLOAD_MIN_BYTES) whitespace-padded empty object exercises `typed`.
        let mut big_empty = vec![b' '; PARSE_OFFLOAD_MIN_BYTES];
        big_empty.extend_from_slice(b"{}");
        let big_res = typed::<ValueBody>(Bytes::from(big_empty));
        assert!(matches!(
            big_res,
            Ok(ValidatedJson(ValueBody(Value::Object(m)))) if m.is_empty()
        ));
    }

    #[tokio::test]
    async fn generate_fast_json_matches_stock_parity_across_plain_resumed_and_error_cases() {
        use crate::generate::GenerateRequest;

        let depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 1), "]".repeat(depth - 1));
            format!(r#"{{"model":"m","text":"hi","ext":{open}{close}}}"#)
        };
        let depth_ok = depth_body(127);
        let depth_err = depth_body(128);
        let dup_depth_err = format!(
            r#"{{"model":"m","text":"hi","ext":{{"a":{}{},"a":0}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let img_depth_ok = format!(
            r#"{{"text":"hi","image_data":{}{}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let img_depth_err = format!(
            r#"{{"text":"hi","image_data":{}{}}}"#,
            "[".repeat(127),
            "]".repeat(127)
        );
        let sess_depth_ok = format!(
            r#"{{"text":"hi","session_params":{{"a":{}{}}}}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let sess_depth_err = format!(
            r#"{{"text":"hi","session_params":{{"a":{}{}}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let sp_depth_ok = {
            let (open, close) = ("[".repeat(124), "]".repeat(124));
            format!(
                r#"{{"text":"hi","sampling_params":{{"custom_params":{{"a":{open}{close}}}}}}}"#
            )
        };
        let sp_depth_err = {
            let (open, close) = ("[".repeat(125), "]".repeat(125));
            format!(
                r#"{{"text":"hi","sampling_params":{{"custom_params":{{"a":{open}{close}}}}}}}"#
            )
        };
        let sp_dup_depth_err = format!(
            r#"{{"text":"hi","sampling_params":{{"custom_params":{{"a":{}{},"a":0}}}}}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let sp_seq_depth_ok = format!(
            r#"{{"text":"hi","sampling_params":[null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,{{"a":{}{}}}]}}"#,
            "[".repeat(124),
            "]".repeat(124)
        );
        let sp_seq_depth_err = format!(
            r#"{{"text":"hi","sampling_params":[null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,{{"a":{}{}}}]}}"#,
            "[".repeat(125),
            "]".repeat(125)
        );
        let stop_nested_obj = format!(
            r#"{{"text":"hi","sampling_params":{{"stop":{}"a\nb"{}}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let stop_nested_seq = format!(
            r#"{{"text":"hi","sampling_params":[null,null,null,null,null,null,null,{}"a\nb"{},null,null,null,null,null,null,null,null,null,null,null,null]}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let flat_130 = {
            let items = std::iter::repeat_n(r#"{"a":1}"#, 130)
                .collect::<Vec<_>>()
                .join(",");
            format!(r#"{{"model":"m","text":"hi","ext":[{items}]}}"#)
        };
        let cases: &[&[u8]] = &[
            br#"{"model":"m","text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
            br#"{"text":"no model defaults to unknown","sampling_params":{"temperature":0.7,"max_new_tokens":128}}"#,
            br#"{"model":"m","text":"temp decimal","sampling_params":{"temperature":0.95,"max_new_tokens":0}}"#,
            br#"{"model":"m","text":"null sp","sampling_params":null}"#,
            br#"{"model":"m","text":"empty sp","sampling_params":{}}"#,
            br#"{"model":"m","text":"full sp","sampling_params":{"temperature":0.75,"max_new_tokens":64,"top_p":0.9,"top_k":40,"repetition_penalty":1.05,"ignore_eos":true,"skip_special_tokens":false,"stop":["\n","END"],"unknown_sp":{"k":[1,2]}}}"#,
            br#"{"model":"m","text":"sci temp","sampling_params":{"temperature":1e-2,"max_new_tokens":null}}"#,
            br#"{"model":"m","text":"neg zero","sampling_params":{"temperature":-0.0}}"#,
            br#"{"model":"m","input_ids":[1,2,3],"sampling_params":{"max_new_tokens":8}}"#,
            br#"{"model":"m","text":null,"input_ids":[1,2,3],"stream":true,"return_logprob":true,"lora_path":"adapter-a","return_prompt_token_ids":null}"#,
            br#"{"model":"m","text":"flags","stream":null,"log_metrics":false,"return_hidden_states":true,"background":true,"no_logs":true,"return_bytes":true,"return_entropy":true,"return_text_in_logprobs":true,"rid":"r1","extra_key":"k1","priority":5}"#,
            "{\"model\":\"m\",\"text\":\"你好世界 🚀 café\",\"sampling_params\":{\"max_new_tokens\":4,\"temperature\":0.5}}".as_bytes(),
            br#"{"model":"gpt\u002d4","text":"line1\n\"quoted\"\t\\end \ud83d\ude80","sampling_params":{"max_new_tokens":4}}"#,
            br#"{"model":"m","\u0074ext":"esc early","sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
            br#"{"model":"m","text":"esc late","sampling_params":{"max_new_tokens":16,"temperature":0.7},"str\u0065am":true,"ext\u005fa":1,"ext\u005fb":[true,null],"ext\u005fa":2}"#,
            br#"{"model":"m","text":"hi","k\ud83d\ude80a":1,"k\ud83d\ude80b":2}"#,
            br#"{"model":"m","text":"bad hex","ext\u+041":1}"#,
            "{\"model\":\"m\",\"text\":\"\\é\"}".as_bytes(),
            "{\"model\":\"m\",\"text\":\"\\🚀\"}".as_bytes(),
            "{\"model\":\"m\",\"\\é\":1,\"text\":\"hi\"}".as_bytes(),
            "{\"model\":\"\\é\",\"text\":\"hi\"}".as_bytes(),
            "{\"model\":\"m\",\"text\":\"\\ué\"}".as_bytes(),
            br#"{"model":"m","text":"a\u0000b"}"#,
            br#"{"model":"m","text":"hi","ext":{"$serde_json::private::RawValue":"[]"}}"#,
            br#"{"model":"m","text":"hi","ext":{"a":{"$serde_json::private::RawValue":"[1,2]"}}}"#,
            br#"{"model":"m","text":"hi","ext":{"$serde_json::private::Number":"1"}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"custom_params":{"$serde_json::private::RawValue":"[]"}}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"custom_params":{"a":{"$serde_json::private::RawValue":"[]"}}}}"#,
            br#"{"model":"m","text":"hi","session_params":{"a":{"$serde_json::private::RawValue":"[]"}}}"#,
            br#"{"model":"m","text":"hi","image_data":{"$serde_json::private::RawValue":"[]"}}"#,
            flat_130.as_bytes(),
            br#"{"model":"m","text":"sp esc key","sampling_params":{"temperat\u0075re":0.5,"max_new_tokens":4,"top_\u0070":0.9}}"#,
            b"{\n  \"model\" : \"m\",\n  \"text\" : \"pretty\",\n  \"sampling_params\" : {\n    \"max_new_tokens\" : 16,\n    \"temperature\" : 0.7\n  }\n}",
            br#"{"model":"m","text":"seq sp","sampling_params":[0.5,16,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null]}"#,
            br#"{"model":"m","text":"populated seq sp","sampling_params":[0.5,16,0.9,20,0.0,0.0,1.0,"END",false,true,null,"[a-z]+",null,0.1,2,[1],false,1,7,{"k":1}]}"#,
            br#"{"model":"m","text":"seq sp stop array","sampling_params":[0.5,16,0.9,20,0.0,0.0,1.0,["\n","END"],true,false,null,null,null,0.1,2,[1],true,1,7,null]}"#,
            br#"{"model":"m","text":"stop forms","sampling_params":{"stop":"END"}}"#,
            br#"{"model":"m","text":"stop empty","sampling_params":{"stop":[]}}"#,
            br#"{"model":"m","text":"stop null","sampling_params":{"stop":null}}"#,
            br#"{"model":"m","text":"stop trailing comma","sampling_params":{"stop":["a",]}}"#,
            br#"{"model":"m","text":"stop non-str elem","sampling_params":{"stop":["a",1]}}"#,
            br#"{"model":"m","text":"stop obj","sampling_params":{"stop":{"a":1}}}"#,
            stop_nested_obj.as_bytes(),
            stop_nested_seq.as_bytes(),
            depth_ok.as_bytes(),
            depth_err.as_bytes(),
            dup_depth_err.as_bytes(),
            img_depth_ok.as_bytes(),
            img_depth_err.as_bytes(),
            sess_depth_ok.as_bytes(),
            sess_depth_err.as_bytes(),
            sp_depth_ok.as_bytes(),
            sp_depth_err.as_bytes(),
            sp_dup_depth_err.as_bytes(),
            sp_seq_depth_ok.as_bytes(),
            sp_seq_depth_err.as_bytes(),
            b"{}",
            br#"{"model":"m","text":""}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":-1}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":-1}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":1.5}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":01}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":4294967295}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"max_new_tokens":4294967296}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":1e400}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":0.5,"temperature":0.6}}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"temperature":0.5,"temperat\u0075re":0.6}}"#,
            br#"{"model":"m","text":"hi","log_metrics":null}"#,
            br#"{"model":"m","text":"hi","stream":"bad"}"#,
            br#"{"model":null,"text":"hi"}"#,
            br#"{"model":"a","model":"b","text":"hi"}"#,
            br#"{"model":"a","mod\u0065l":"b","text":"hi"}"#,
            br#"{"model":"m","text":"a","text":"b"}"#,
            br#"{"model":"m","text":"hi"} trailing"#,
            br#"{"text":"hi"} {}"#,
            br#"{"model":"m","text":"hi","session_params":[1,2,3]}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"custom_params":[1,2,3]}}"#,
            br#"{"model":"m","text":"hi","session_params":123}"#,
            br#"{"model":"m","text":"hi","sampling_params":{"custom_params":"bad"}}"#,
            br#"{"model":"m","text":"hi","session_params":null,"sampling_params":{"custom_params":null}}"#,
            br#"{"model":"m","text":"hi",}"#,
            b"{broken",
            b"\xff\xfe",
            b"{\"model\":\"m\",\"text\":\"a\xffb\"}",
            b"{\"model\":\"m\",\"text\":\"a\x01b\"}",
            b"{\"model\":\"m\",\"text\":\"abcdefg\x01hij\"}",
            br#"{"model":"m","text":"hi","sampling_params":[null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,null,[1,2,3]]}"#,
            br#"{"model":"m","text":"\udc00"}"#,
            br#"{"mod\udc00l":"m","text":"hi"}"#,
            b"\x0c{\"model\":\"m\",\"text\":\"hi\"}",
        ];

        for &raw in cases {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .unwrap_or_default();
            let fast = ValidatedJson::<GenerateRequest>::from_request(req, &()).await;
            let fast_fallbacks = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let via_typed = typed::<GenerateRequest>(Bytes::copy_from_slice(raw));
            let typed_fallbacks = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
            for (label, got, fallbacks) in [
                ("from_request", fast, fast_fallbacks),
                ("typed", via_typed, typed_fallbacks),
            ] {
                let base = stock::<GenerateRequest>(Bytes::copy_from_slice(raw));
                match (got, base) {
                    (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                        let expected_fb =
                            usize::from(raw.windows(22).any(|w| w == b"$serde_json::private::"));
                        assert_eq!(
                            fallbacks,
                            expected_fb,
                            "{label} unexpected fallback count for {:?}",
                            String::from_utf8_lossy(raw)
                        );
                        assert_eq!(
                            serde_json::to_value(&a).ok(),
                            serde_json::to_value(&b).ok(),
                            "{label} mismatch for {:?}",
                            String::from_utf8_lossy(raw)
                        );
                    }
                    (Err(a), Err(b)) => {
                        if raw == br#"{"text":"hi"} {}"#
                            || raw == stop_nested_obj.as_bytes()
                            || raw == stop_nested_seq.as_bytes()
                        {
                            assert_eq!(fallbacks, 1, "{label} expected fallback");
                        }
                        assert_eq!(a.status(), b.status(), "{label} status mismatch");
                        assert_eq!(
                            a.extensions().get::<RejectionCode>(),
                            b.extensions().get::<RejectionCode>(),
                            "{label} code mismatch"
                        );
                        let ba = axum::body::to_bytes(a.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        assert_eq!(
                            ba,
                            bb,
                            "{label} error body mismatch for {:?}",
                            String::from_utf8_lossy(raw)
                        );
                    }
                    (a, b) => panic!(
                        "{label} outcome mismatch ({} vs {}) for {:?}",
                        a.is_ok(),
                        b.is_ok(),
                        String::from_utf8_lossy(raw)
                    ),
                }
            }
        }

        // Multi-frame pending resume through `finish_bytes` shares the exact same fast path.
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
        let body = br#"{"model":"m","text":"multi-frame","sampling_params":{"max_new_tokens":16,"temperature":0.7}}"#;
        let split = body.len() / 2;
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let mf_req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(TwoChunkBody {
                first: Some(Bytes::copy_from_slice(&body[..split])),
                yielded: false,
                second: Some(Bytes::copy_from_slice(&body[split..])),
            }))
            .unwrap_or_default();
        let mf = ValidatedJson::<GenerateRequest>::from_request(mf_req, &())
            .await
            .expect("multi-frame generate body accepted");
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
        let st = stock::<GenerateRequest>(Bytes::copy_from_slice(body))
            .expect("stock generate body accepted");
        assert_eq!(
            serde_json::to_value(&mf.0).ok(),
            serde_json::to_value(&st.0).ok()
        );
        let trailing_body = br#"{"text":"hi"} {}"#;
        let tsplit = trailing_body.len() / 2;
        STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
        let mf_err_req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(TwoChunkBody {
                first: Some(Bytes::copy_from_slice(&trailing_body[..tsplit])),
                yielded: false,
                second: Some(Bytes::copy_from_slice(&trailing_body[tsplit..])),
            }))
            .unwrap_or_default();
        let mf_err = ValidatedJson::<GenerateRequest>::from_request(mf_err_req, &())
            .await
            .err()
            .expect("multi-frame trailing object rejected");
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
        let st_err = stock::<GenerateRequest>(Bytes::copy_from_slice(trailing_body))
            .err()
            .expect("stock trailing object rejected");
        assert_eq!(mf_err.status(), st_err.status());
        assert_eq!(
            mf_err.extensions().get::<RejectionCode>(),
            st_err.extensions().get::<RejectionCode>()
        );
        let mf_err_bytes = axum::body::to_bytes(mf_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        let st_err_bytes = axum::body::to_bytes(st_err.into_body(), usize::MAX)
            .await
            .unwrap_or_default();
        assert_eq!(mf_err_bytes, st_err_bytes);

        // Exhaustive bit-exact f32 parity across 0.00..=2.00 hundredths against both stock and
        // single-rounding str::parse::<f32>() (matching serde_json/float_roundtrip).
        for k in 0..=200u32 {
            let dec = format!("{}.{:02}", k / 100, k % 100);
            let s =
                format!(r#"{{"model":"m","text":"x","sampling_params":{{"temperature":{dec}}}}}"#,);
            let a = typed::<GenerateRequest>(Bytes::from(s.clone())).expect("fast");
            let b = stock::<GenerateRequest>(Bytes::from(s)).expect("stock");
            let got =
                a.0.sampling_params
                    .and_then(|p| p.temperature)
                    .map(f32::to_bits);
            assert_eq!(
                got,
                b.0.sampling_params
                    .and_then(|p| p.temperature)
                    .map(f32::to_bits)
            );
            assert_eq!(got, dec.parse::<f32>().ok().map(f32::to_bits));
        }
    }

    #[tokio::test]
    async fn typed_poll_responses_parity_and_pending_frames() {
        use crate::responses::ResponsesRequest;

        let run_resp = |body: Vec<u8>| async move {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request builds");
            ValidatedJson::<ResponsesRequest>::from_request(req, &()).await
        };

        let accepted: &[&[u8]] = &[
            br#"{"model":"m","input":"Tell me a bedtime story."}"#,
            br#"{"input":"reversed order","model":"m"}"#,
            br#"{"stream":true,"model":"m","input":"hi"}"#,
            b" {\n  \"model\" : \"m\" ,\n  \"input\" : \"pretty json\"\n} \n",
            br#"{"\u006dodel":"m","input":"escaped key first"}"#,
            br#"{"model":"m","input":"escaped key late","temp\u0065rature":0.5}"#,
            br#"{"model":"m","input":"line1\n\"quoted\"\\slash\u0021 \uD83D\uDE00"}"#,
            "{\"model\":\"m\",\"input\":\"h\u{00e9}llo \u{1f30d}\"}".as_bytes(),
            br#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}]}"#,
            br#"{"model":"m","input":"hi","instructions":"Be brief.","max_output_tokens":64,"temperature":0.7,"top_p":0.9,"store":false,"stream":true}"#,
            br#"{"model":"m","input":"hi","temperature":null,"instructions":null,"max_output_tokens":null,"store":null,"stream":null}"#,
            br#"{"model":"m","input":"hi","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}],"tool_choice":"auto","text":{"format":{"type":"text"}},"reasoning":{"effort":"medium"},"metadata":{"k":"v"}}"#,
            br#"{"model":"m","input":"Return json.","text":{"format":{"type":"json_object"}}}"#,
            br#"{"model":"m","input":"hi","background":true,"parallel_tool_calls":false,"top_k":40,"min_p":0.1,"repetition_penalty":1.1}"#,
        ];

        for body in accepted {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Ok(ValidatedJson(direct)) = run_resp(body.to_vec()).await else {
                panic!(
                    "direct responses read failed for {}",
                    String::from_utf8_lossy(body)
                );
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                0,
                "valid responses body bailed to fallback: {}",
                String::from_utf8_lossy(body)
            );
            let Ok(ValidatedJson(stock_req)) = stock::<ResponsesRequest>(Bytes::from_static(body))
            else {
                panic!(
                    "stock responses read failed for {}",
                    String::from_utf8_lossy(body)
                );
            };
            assert_eq!(
                serde_json::to_value(&direct).expect("serialize direct"),
                serde_json::to_value(&stock_req).expect("serialize stock"),
                "accepted responses mismatch for {}",
                String::from_utf8_lossy(body)
            );
        }

        // Depth parity across serde_json's 128-level limit on both `poll_serde_direct` (brace in
        // leading/trailing 255 B) and buried `scan_poll` -> `finish_cold` -> `exceeds_depth`.
        for (lead_pad, tail_pad) in [(0usize, 0usize), (300usize, 300usize)] {
            for total_depth in 125..=129usize {
                let inner = total_depth - 1;
                let mut body = Vec::with_capacity(96 + lead_pad + tail_pad + inner * 2);
                body.extend_from_slice(br#"{"model":"m","input":"hi"#);
                body.resize(body.len() + lead_pad, b'x');
                body.extend_from_slice(br#"","image":"#);
                body.resize(body.len() + inner, b'[');
                body.resize(body.len() + inner, b']');
                if tail_pad > 0 {
                    body.extend_from_slice(br#","instructions":""#);
                    body.resize(body.len() + tail_pad, b'y');
                    body.push(b'"');
                }
                body.push(b'}');
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let direct = run_resp(body.clone()).await;
                let fallbacks = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
                let stock_res = stock::<ResponsesRequest>(Bytes::from(body));
                match (direct, stock_res) {
                    (Ok(ValidatedJson(d)), Ok(ValidatedJson(s))) => {
                        assert_eq!(
                            fallbacks, 0,
                            "depth {total_depth} ({lead_pad},{tail_pad}) unexpected fallback"
                        );
                        assert_eq!(
                            serde_json::to_value(&d).expect("serialize direct"),
                            serde_json::to_value(&s).expect("serialize stock"),
                            "depth {total_depth} ({lead_pad},{tail_pad}) accepted mismatch"
                        );
                    }
                    (Err(de), Err(se)) => {
                        assert_eq!(
                            fallbacks, 1,
                            "depth {total_depth} ({lead_pad},{tail_pad}) expected fallback"
                        );
                        assert_eq!(de.status(), se.status(), "depth {total_depth} status");
                        let db = axum::body::to_bytes(de.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        let sb = axum::body::to_bytes(se.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        assert_eq!(
                            db, sb,
                            "depth {total_depth} ({lead_pad},{tail_pad}) refusal mismatch"
                        );
                    }
                    (d, s) => panic!(
                        "depth {total_depth} ({lead_pad},{tail_pad}) outcome mismatch: direct={}, stock={}",
                        d.is_ok(),
                        s.is_ok()
                    ),
                }
            }
        }

        // Buried `{` + chunk-boundary escaped-string depth parity after a scalar or container.
        for prefix in [
            br#"","temperature":0.5,"image":{"aaaaaaaaaaaaaaa\"]":"#.as_slice(),
            br#"","metadata":{},"image":{"aaaaaaaaaaaaaaa\"]":"#.as_slice(),
        ] {
            for total_depth in [127usize, 128usize, 129usize] {
                let mut body = br#"{"model":"m","input":"hi"#.to_vec();
                body.resize(body.len() + 300, b'x');
                body.extend_from_slice(prefix);
                for _ in 0..total_depth - 2 {
                    body.extend_from_slice(br#"{"k\"]}":"#);
                }
                body.push(b'0');
                body.resize(body.len() + total_depth - 1, b'}');
                body.extend_from_slice(br#","instructions":""#);
                body.resize(body.len() + 300, b'y');
                body.extend_from_slice(br#""}"#);
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let direct = run_resp(body.clone()).await;
                let fallbacks = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
                let stock_res = stock::<ResponsesRequest>(Bytes::from(body));
                match (direct, stock_res) {
                    (Ok(ValidatedJson(d)), Ok(ValidatedJson(s))) => {
                        assert_eq!(total_depth, 127, "only depth 127 should be accepted");
                        assert_eq!(fallbacks, 0, "buried obj depth {total_depth} fallback");
                        assert_eq!(
                            serde_json::to_value(&d).expect("serialize direct"),
                            serde_json::to_value(&s).expect("serialize stock"),
                            "buried obj depth {total_depth} mismatch"
                        );
                    }
                    (Err(de), Err(se)) => {
                        assert!(
                            total_depth >= 128,
                            "depth {total_depth} must not be rejected"
                        );
                        assert_eq!(fallbacks, 1, "buried obj depth {total_depth} fallback");
                        assert_eq!(de.status(), se.status());
                        let db = axum::body::to_bytes(de.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        let sb = axum::body::to_bytes(se.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        assert!(
                            String::from_utf8_lossy(&db).contains("recursion limit exceeded"),
                            "depth {total_depth} expected recursion limit error, got {}",
                            String::from_utf8_lossy(&db)
                        );
                        assert_eq!(db, sb, "buried obj depth {total_depth} refusal mismatch");
                    }
                    (d, s) => panic!(
                        "buried obj depth {total_depth} outcome mismatch: direct={}, stock={}",
                        d.is_ok(),
                        s.is_ok()
                    ),
                }
            }
        }

        let rejected: &[&[u8]] = &[
            b"{}",
            br#"{"model":"m"}"#,
            br#"{"input":"hi"}"#,
            br#"{"input":"hi","stream":true}"#,
            br#"{"model":"m","temperature":0.5}"#,
            br#"{"model":"m","input":""}"#,
            br#"{"model":"m","input":[]}"#,
            br#"{"model":"m","input":"hi","unknown_param":1}"#,
            br#"{"model":"m","model":"m2","input":"hi"}"#,
            br#"{"model":"m","\u006dodel":"m2","input":"hi"}"#,
            br#"{"model":"m","input":"a","input":"b"}"#,
            br#"{"model":"m","input":"hi","store":true,"store":false}"#,
            br#"{"model":"m","input":"hi",}"#,
            br#"{"model":"m","input":"hi"} trailing"#,
            br#"{"model":"m","input":"hi","temperature":0.5"store":true}"#,
            b"{\"model\":\"m\",\"input\":\"raw\x01ctrl\"}",
            b"{\"model\":\"m\",\"input\":\"line one\nline two is long\"}",
            br#"{"model":"m","input":"\uD83D"}"#,
            br#"{"model":"m","input":"\u+041"}"#,
            "{\"model\":\"m\",\"input\":\"\\\u{00e9}\"}".as_bytes(),
            "{\"model\":\"m\",\"input\":\"\\\u{1f680}\"}".as_bytes(),
            "{\"\\\u{00e9}\":\"m\",\"input\":\"hi\"}".as_bytes(),
            b"{\"model\":\"m\",\"input\":\"\xff\xfe\"}",
            br#"{"model":"m","input":"hi","temperature":3.0}"#,
            br#"{"model":"m","input":"hi","max_output_tokens":0}"#,
            br#"["model":"m","input":"hi"}"#,
            br#"{"model":"m","input":"hi",xstore":true}"#,
            br#"{"model":"m","input":"hi","store"=true}"#,
            br#"{"model":"m","input":"hi"]"#,
            br#"{"model":'m","input":"hi"}"#,
            b"{\"model\":\"m\",\x0c\"input\":\"hi\"}",
        ];
        let large_bad_val = format!(
            r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{{"type":"input_text","text":"hi"}}]}}],"temperature":3.0,"instructions":"{}"}}"#,
            "z".repeat(240)
        );
        let large_trailing = format!("{large_bad_val} trailing");
        for (body, expect_fb, expect_substr) in rejected
            .iter()
            .map(|&b| (b.to_vec(), None, None))
            .chain([
                (
                    br#"{"model":"m","input":"hi","conversation":"conv_1","previous_response_id":"r1"}"#
                        .to_vec(),
                    Some(0),
                    Some("mutually_exclusive_parameters"),
                ),
                (large_bad_val.into_bytes(), Some(0), None),
                (large_trailing.into_bytes(), Some(1), None),
            ])
        {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Err(direct_err) = run_resp(body.clone()).await else {
                panic!(
                    "direct responses read must fail for {}",
                    String::from_utf8_lossy(&body)
                );
            };
            if let Some(fb) = expect_fb {
                assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), fb);
            }
            let Err(stock_err) = stock::<ResponsesRequest>(Bytes::from(body.clone())) else {
                panic!(
                    "stock responses read must fail for {}",
                    String::from_utf8_lossy(&body)
                );
            };
            assert_eq!(direct_err.status(), stock_err.status());
            let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            if let Some(sub) = expect_substr {
                assert!(
                    String::from_utf8_lossy(&db).contains(sub),
                    "expected `{sub}` in {}",
                    String::from_utf8_lossy(&db)
                );
            }
            assert_eq!(
                db,
                sb,
                "rejection mismatch for {}",
                String::from_utf8_lossy(&body)
            );
        }

        // PendingOne and MultiFrame plain-JSON Responses uploads must stay on direct path.
        struct PendingFrames(std::collections::VecDeque<Option<Bytes>>);
        impl http_body::Body for PendingFrames {
            type Data = Bytes;
            type Error = std::io::Error;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.0.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(data)) => {
                        std::task::Poll::Ready(Some(Ok(http_body::Frame::data(data))))
                    }
                    None => std::task::Poll::Ready(None),
                }
            }
        }
        const PLAIN: &[u8] = br#"{"model":"m","input":"Tell me a story."}"#;
        const OPT: &[u8] =
            br#"{"model":"m","input":"hi","instructions":"ok","max_output_tokens":16}"#;
        type FrameCase<'a> = (&'static [u8], &'a [Option<&'static [u8]>]);
        let frame_cases: &[FrameCase<'_>] = &[
            (PLAIN, &[Some(&PLAIN[..14]), None, Some(&PLAIN[14..])]),
            (
                OPT,
                &[Some(&OPT[..12]), Some(&OPT[12..26]), None, Some(&OPT[26..])],
            ),
        ];
        for (full, frames) in frame_cases {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let queued = frames.iter().map(|f| f.map(Bytes::from_static)).collect();
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::new(PendingFrames(queued)))
                .expect("request builds");
            let Ok(ValidatedJson(direct)) =
                ValidatedJson::<ResponsesRequest>::from_request(req, &()).await
            else {
                panic!("pending/multi-frame responses read must succeed");
            };
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
            let Ok(ValidatedJson(stock_req)) = stock::<ResponsesRequest>(Bytes::from_static(full))
            else {
                panic!("stock responses read must succeed");
            };
            assert_eq!(
                serde_json::to_value(&direct).expect("serialize direct"),
                serde_json::to_value(&stock_req).expect("serialize stock")
            );
        }

        const BAD_OPT: &[u8] = br#"{"input":"hi","temperature":0.5}"#;
        let bad_frame_cases: &[FrameCase<'_>] = &[
            (BAD_OPT, &[Some(&BAD_OPT[..12]), None, Some(&BAD_OPT[12..])]),
            (
                BAD_OPT,
                &[
                    Some(&BAD_OPT[..10]),
                    Some(&BAD_OPT[10..20]),
                    None,
                    Some(&BAD_OPT[20..]),
                ],
            ),
        ];
        for (full, frames) in bad_frame_cases {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let queued = frames.iter().map(|f| f.map(Bytes::from_static)).collect();
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::new(PendingFrames(queued)))
                .expect("request builds");
            let Err(direct_err) = ValidatedJson::<ResponsesRequest>::from_request(req, &()).await
            else {
                panic!("invalid pending/multi-frame responses read must fail");
            };
            assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 1);
            let Err(stock_err) = stock::<ResponsesRequest>(Bytes::from_static(full)) else {
                panic!("stock responses read must fail");
            };
            assert_eq!(direct_err.status(), stock_err.status());
            let db = axum::body::to_bytes(direct_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(stock_err.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(db, sb);
        }
    }

    #[tokio::test]
    async fn chat_fast_json_matches_stock_parity_across_plain_resumed_and_error_cases() {
        use crate::chat::ChatCompletionRequest;

        let depth_body = |depth: usize| -> String {
            let (open, close) = ("[".repeat(depth - 1), "]".repeat(depth - 1));
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"ext":{open}{close}}}"#
            )
        };
        let depth_ok = depth_body(127);
        let depth_err = depth_body(128);
        let lead_depth = |depth: usize| -> String {
            let n = depth.saturating_sub(5);
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"text","text":"x","e":{}{}}}]}}]}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        let lead_d127 = lead_depth(127);
        let lead_d128 = lead_depth(128);
        let mid_depth = |depth: usize| -> String {
            let n = depth.saturating_sub(5);
            format!(
                r#"{{"model":"m","messages":[{{"role":"system","content":"s"}},{{"role":"user","content":[{{"type":"text","text":"x","e":{}{}}}]}}]}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        let mid_d127 = mid_depth(127);
        let mid_d128 = mid_depth(128);
        let mid_nonlast_depth = |depth: usize| -> String {
            let n = depth.saturating_sub(5);
            format!(
                r#"{{"model":"m","messages":[{{"role":"system","content":"s"}},{{"role":"user","content":[{{"type":"text","text":"x","e":{}{}}}]}},{{"role":"user","content":"after"}}]}}"#,
                "[".repeat(n),
                "]".repeat(n)
            )
        };
        let mid_nl_d127 = mid_nonlast_depth(127);
        let mid_nl_d128 = mid_nonlast_depth(128);
        let dup_depth_128 = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"ext":{{"a":{}{},"a":0}}}}"#,
            "[".repeat(126),
            "]".repeat(126)
        );
        let large_fallback = format!(
            r#"{{"model":"gpt\u002d4","messages":[{{"role":"user","content":"hi"}}],"ext":[{}0]}}"#,
            "0,".repeat(1250)
        );
        let esc_turns_10 = {
            let turn = format!(
                r#"{{"role":"user","content":"line1\nline2\t\"q\"\\end {}"}}"#,
                "a".repeat(480)
            );
            format!(
                r#"{{"model":"m","messages":[{}]}}"#,
                vec![turn; 10].join(",")
            )
        };
        let esc_turns_18 = {
            let turn = r#"{"role":"user","content":"a\nb\tc\"d\\e\/f\bg\fh\ri"}"#;
            format!(
                r#"{{"model":"m","messages":[{}]}}"#,
                vec![turn; 18].join(",")
            )
        };
        let multi_opt = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"stop":["\n","END"],"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"medium","thinking":{"type":"enabled"},"metadata":{"k":"v"},"modalities":["text"],"logit_bias":{"1":0.5},"stop_token_ids":[1,2]}"#;
        let esc_opt =
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"\u0074op_p":0.5}"#;
        let esc_unknown =
            br#"{"model":"gpt\u002d4","messages":[{"role":"user","content":"hi"}],"\u0061":1}"#;
        let esc_with_name =
            br#"{"model":"m","messages":[{"role":"user","content":"a\nb","name":"alice"}]}"#;
        let seq_after_plain =
            br#"{"model":"m","messages":[{"role":"user","content":"hi"},["tool","result","c1"]]}"#;
        let sys_img_parts = br#"{"model":"m","messages":[{"role":"system","content":"You are a helpful vision assistant."},{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"https://example.com/a.jpg","detail":"auto"}}]}]}"#;
        let sys_two_tc = br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{\"a\":1}"}},{"id":"c2","type":"function","function":{"name":"f2","arguments":"{\"b\":2}"}}]},{"role":"tool","tool_call_id":"c1","content":"1"},{"role":"tool","tool_call_id":"c2","content":"2"}]}"#;
        let sys_three_tc = br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"f2","arguments":"{}"}},{"id":"c3","type":"function","function":{"name":"f3","arguments":"{}"}}]}]}"#;
        let tc_then_reasoning = br#"{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{\"k\":\"v\"}"}}],"reasoning_content":"step 1\nstep 2"}]}"#;
        let sys_name = br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"hi","name":"alice"}]}"#;
        let sys_reasoning = br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"assistant","content":"done","reasoning_content":"step 1\nstep 2"}]}"#;
        let mid_name_then_plain = br#"{"model":"m","messages":[{"role":"system","content":"You are a long enough prefix to trigger single-turn resume cleanly."},{"role":"user","content":"x","name":"a"},{"role":"user","content":"y"}]}"#;
        let mid_img_then_plain = br#"{"model":"m","messages":[{"role":"system","content":"You are a vision assistant with a prefix longer than the trailing turns so resume_one runs mid-array."},{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.jpg"}}]},{"role":"user","content":"y"}]}"#;
        let mid_list_from_then_plain = br#"{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.jpg"}}]},{"role":"assistant","refusal":"no"},{"role":"user","content":"y"}]}"#;
        let interleaved_agent = br#"{"model":"m","messages":[{"role":"system","content":"sys\nline2"},{"role":"user","content":[{"type":"text","text":"part\n1"}]},{"role":"assistant","content":null,"reasoning_content":"think\nmore","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]},{"role":"tool","content":"{\"ok\":true}","tool_call_id":"c1"},{"role":"user","content":"plain follow-up"},{"role":"assistant","content":"plain reply"}]}"#;
        let ten_plain_stop_large_regex = {
            let turns = [r#"{"role":"user","content":"plain"}"#; 10].join(",");
            format!(
                r#"{{"model":"m","messages":[{turns}],"stop":"END","regex":"{}"}}"#,
                "a".repeat(4096)
            )
        };
        let ten_plain_late_name = {
            let mut turns = vec![r#"{"role":"user","content":"plain turn"}"#.to_string(); 10];
            turns.push(r#"{"role":"user","content":"final","name":"alice"}"#.to_string());
            format!(r#"{{"model":"m","messages":[{}]}}"#, turns.join(","))
        };
        let cases: &[&[u8]] = &[
            br#"{"model":"m","messages":[{"role":"system","content":"You are helpful."},{"role":"developer","content":"Be brief."},{"role":"user","content":"Hello!"},{"role":"assistant","content":"Hi there!"}]}"#,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"你好世界 🚀 café\"}]}".as_bytes(),
            br#"{"model":"gpt\u002d4","messages":[{"role":"user","content":"line1\n\"quoted\"\t\\end \ud83d\ude80"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto","stream":true,"temperature":0.5,"custom_a":1,"custom_b":[true,null],"custom_a":2}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"none","stream":null}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required","stream":false}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}}"#,
            multi_opt,
            esc_opt,
            esc_unknown,
            esc_with_name,
            seq_after_plain,
            sys_img_parts,
            sys_two_tc,
            sys_three_tc,
            tc_then_reasoning,
            sys_name,
            sys_reasoning,
            mid_name_then_plain,
            mid_img_then_plain,
            mid_list_from_then_plain,
            interleaved_agent,
            ten_plain_stop_large_regex.as_bytes(),
            ten_plain_late_name.as_bytes(),
            large_fallback.as_bytes(),
            esc_turns_10.as_bytes(),
            esc_turns_18.as_bytes(),
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":1024,"tool_choice":null}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stop":"a","stop":"b"}"#,
            "{\n  \"model\": \"m\",\n  \"messages\": [\n    {\n      \"role\": \"system\",\n      \"content\": \"s\"\n    },\n    {\n      \"role\": \"user\",\n      \"content\": \"hi\"\n    }\n  ]\n}".as_bytes(),
            br#"  { "messages" : [ { "content" : "hi" , "role" : "user" , "name" : "alice" } , { "role" : "assistant" , "content" : null } ] , "model" : "m" }  "#,
            br#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]}"#,
            br#"{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"},{"role":"user","content":"thanks"}]}"#,
            depth_ok.as_bytes(),
            depth_err.as_bytes(),
            dup_depth_128.as_bytes(),
            lead_d127.as_bytes(),
            lead_d128.as_bytes(),
            mid_d127.as_bytes(),
            mid_d128.as_bytes(),
            mid_nl_d127.as_bytes(),
            mid_nl_d128.as_bytes(),
            br#"{"model":"m","messages":[]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":9.0}"#,
            b"\xff\xfe",
            br"{broken",
            br#"{"model":"m","messages":[{"role":"user","content":"hi""#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"},]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}]} trailing"#,
            br#"{"model":"a","model":"b","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"a","mod\u0065l":"b","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream":false}"#,
            br#"{"model":"m"}"#,
            br#"{"messages":[{"role":"user","content":"hi"}]}"#,
            b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}",
            br#"{"model":"m","messages":[{"role":"user","content":"\udc00"}]}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"\u+0041"}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"\é"}]}"#.as_bytes(),
            r#"{"model":"m","messages":[{"role":"user","content":"\🚀"}]}"#.as_bytes(),
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1e400}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"Summarize."}],"temperature":0.7,"max_tokens":128,"stream":true,"skip_special_tokens":null,"chat_template_kwargs":{"enable_thinking":true}}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":1.5}"#,
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":"bad"}"#,
            b"\x0c{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        ];

        let must_accept: &[&[u8]] = &[
            multi_opt,
            esc_opt,
            esc_unknown,
            esc_with_name,
            seq_after_plain,
            sys_img_parts,
            sys_two_tc,
            sys_three_tc,
            tc_then_reasoning,
            sys_name,
            sys_reasoning,
            mid_name_then_plain,
            mid_img_then_plain,
            mid_list_from_then_plain,
            interleaved_agent,
            ten_plain_stop_large_regex.as_bytes(),
            ten_plain_late_name.as_bytes(),
            lead_d127.as_bytes(),
            mid_d127.as_bytes(),
            mid_nl_d127.as_bytes(),
            large_fallback.as_bytes(),
            esc_turns_10.as_bytes(),
            esc_turns_18.as_bytes(),
        ];
        let must_reject_recursion: &[&[u8]] = &[
            depth_err.as_bytes(),
            lead_d128.as_bytes(),
            mid_d128.as_bytes(),
            mid_nl_d128.as_bytes(),
        ];
        let mut accepted_count = 0usize;
        for &raw in cases {
            STOCK_FALLBACK_CALLS.with(|calls| calls.set(0));
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(Bytes::copy_from_slice(raw)))
                .unwrap_or_default();
            let fast = ValidatedJson::<ChatCompletionRequest>::from_request(req, &()).await;
            let fallback_calls = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
            let base = stock::<ChatCompletionRequest>(Bytes::copy_from_slice(raw));
            if must_accept.contains(&raw) {
                assert!(
                    fast.is_ok() && base.is_ok(),
                    "expected acceptance for {:?}",
                    String::from_utf8_lossy(raw)
                );
            }
            if must_reject_recursion.contains(&raw) {
                assert!(
                    fast.is_err() && base.is_err(),
                    "expected recursion-limit rejection for {:?}",
                    String::from_utf8_lossy(raw)
                );
            }
            match (fast, base) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    accepted_count += 1;
                    assert_eq!(
                        fallback_calls,
                        0,
                        "accepted case fell back to stock for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    assert_eq!(
                        serde_json::to_value(&a).ok(),
                        serde_json::to_value(&b).ok(),
                        "accepted mismatch for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a.status(), b.status(), "status mismatch");
                    assert_eq!(
                        a.extensions().get::<RejectionCode>(),
                        b.extensions().get::<RejectionCode>(),
                        "rejection code mismatch"
                    );
                    let ba = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(
                        ba,
                        bb,
                        "error body mismatch for {:?}",
                        String::from_utf8_lossy(raw)
                    );
                    if must_reject_recursion.contains(&raw) {
                        assert!(
                            String::from_utf8_lossy(&ba).contains("recursion limit exceeded"),
                            "expected recursion limit error, got {:?}",
                            String::from_utf8_lossy(&ba)
                        );
                    }
                }
                (a, b) => panic!(
                    "outcome mismatch ({} vs {}) for {:?}",
                    a.is_ok(),
                    b.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
        }
        assert!(accepted_count >= 22);
    }

    #[tokio::test]
    async fn interactions_and_realtime_fast_json_matches_stock_across_all_shapes_and_depths() {
        use crate::{
            interactions::InteractionsRequest, realtime_session::RealtimeSessionCreateRequest,
        };

        async fn check_parity<T>(raw: &[u8], expect_fallback: usize)
        where
            T: serde::Serialize + DeserializeOwned + Validate + Normalizable + Send + 'static,
        {
            check_parity_with_reparse::<T>(raw, expect_fallback, None).await;
        }

        async fn check_parity_with_reparse<T>(
            raw: &[u8],
            expect_fallback: usize,
            expect_reparse: Option<usize>,
        ) -> usize
        where
            T: serde::Serialize + DeserializeOwned + Validate + Normalizable + Send + 'static,
        {
            use crate::interactions::direct_json::REPARSE_CALLS;
            let bytes = Bytes::copy_from_slice(raw);
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(bytes.clone()))
                .expect("request builds");
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            REPARSE_CALLS.with(|c| c.set((0, 0)));
            let direct = ValidatedJson::<T>::from_request(req, &()).await;
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expect_fallback,
                "single-frame fallback count raw={:?}",
                String::from_utf8_lossy(raw)
            );
            let (calls, last_off) = REPARSE_CALLS.with(std::cell::Cell::get);
            if let Some(exp) = expect_reparse {
                assert_eq!(
                    calls,
                    exp,
                    "single-frame in-place reparse count raw={:?}",
                    String::from_utf8_lossy(raw)
                );
            }
            let expected = stock::<T>(bytes.clone());
            match (direct, expected) {
                (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => {
                    assert_eq!(
                        serde_json::to_value(&a).expect("direct ser"),
                        serde_json::to_value(&b).expect("stock ser"),
                        "raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                (Err(a), Err(b)) => {
                    assert_eq!(
                        a.status(),
                        b.status(),
                        "raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                    let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                        .await
                        .unwrap_or_default();
                    assert_eq!(ab, bb, "raw={:?}", String::from_utf8_lossy(raw));
                }
                (d, e) => panic!(
                    "parity mismatch ok=({},{}) raw={:?}",
                    d.is_ok(),
                    e.is_ok(),
                    String::from_utf8_lossy(raw)
                ),
            }
            if raw.len() >= 4 {
                struct PendingPair(std::collections::VecDeque<Option<Bytes>>);
                impl http_body::Body for PendingPair {
                    type Data = Bytes;
                    type Error = std::convert::Infallible;
                    fn poll_frame(
                        mut self: std::pin::Pin<&mut Self>,
                        cx: &mut std::task::Context<'_>,
                    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
                    {
                        match self.0.pop_front() {
                            Some(None) => {
                                cx.waker().wake_by_ref();
                                std::task::Poll::Pending
                            }
                            Some(Some(d)) => {
                                std::task::Poll::Ready(Some(Ok(http_body::Frame::data(d))))
                            }
                            None => std::task::Poll::Ready(None),
                        }
                    }
                }
                let mid = raw.len() / 2;
                let steps = [
                    Some(Bytes::copy_from_slice(&raw[..mid])),
                    None,
                    Some(Bytes::copy_from_slice(&raw[mid..])),
                ]
                .into();
                let preq = Request::builder()
                    .method("POST")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::new(PendingPair(steps)))
                    .expect("pending request builds");
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                REPARSE_CALLS.with(|c| c.set((0, 0)));
                let pending = ValidatedJson::<T>::from_request(preq, &()).await;
                assert_eq!(
                    STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                    expect_fallback,
                    "pending-frame fallback count raw={:?}",
                    String::from_utf8_lossy(raw)
                );
                if let Some(exp) = expect_reparse {
                    assert_eq!(
                        REPARSE_CALLS.with(std::cell::Cell::get).0,
                        exp,
                        "pending-frame in-place reparse count raw={:?}",
                        String::from_utf8_lossy(raw)
                    );
                }
                let expected = stock::<T>(bytes);
                match (pending, expected) {
                    (Ok(ValidatedJson(a)), Ok(ValidatedJson(b))) => assert_eq!(
                        serde_json::to_value(&a).expect("pending ser"),
                        serde_json::to_value(&b).expect("stock ser"),
                        "pending decoded mismatch raw={:?}",
                        String::from_utf8_lossy(raw)
                    ),
                    (Err(a), Err(b)) => {
                        assert_eq!(
                            a.status(),
                            b.status(),
                            "pending status mismatch raw={:?}",
                            String::from_utf8_lossy(raw)
                        );
                        let ab = axum::body::to_bytes(a.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        let bb = axum::body::to_bytes(b.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        assert_eq!(
                            ab,
                            bb,
                            "pending body mismatch raw={:?}",
                            String::from_utf8_lossy(raw)
                        );
                    }
                    (d, e) => panic!(
                        "pending parity mismatch ok=({},{}) raw={:?}",
                        d.is_ok(),
                        e.is_ok(),
                        String::from_utf8_lossy(raw)
                    ),
                }
            }
            last_off
        }

        let flat_130_items = format!(
            "[{}]",
            (0..130)
                .map(|i| format!(r#"{{"k":"v{i}","n":{i}}}"#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let flat_130_tools = format!(
            "[{}]",
            (0..130)
                .map(|i| format!(
                    r#"{{"type":"function","name":"fn_{i}","description":"tool {i}","parameters":{{"type":"object","properties":{{"x":{{"type":"string"}}}}}}}}"#
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        let arr = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));

        let int_cases: &[(&[u8], usize)] = &[
            (br#"{"model":"m","input":"Tell me a short joke."}"#, 0),
            (br#"{"model":"m","input":"Hi","system_instruction":"Be brief.","previous_interaction_id":"i1","response_mime_type":"text/plain","stream":true,"store":false,"background":false}"#, 0),
            (br#"{"model":"m","input":"Hi","systemInstruction":"Be brief.","previousInteractionId":"i1","responseMimeType":"text/plain"}"#, 0),
            (br#"{"agent":"research","input":"Deep dive","background":true,"store":false,"stream":null}"#, 0),
            (br#"{"model":"m\n1","input":"line1\n\"quoted\"\t\\\u00e9\uD83D\uDE00","system_instruction":"a\/b\b\f\r"}"#, 0),
            ("{\"model\":\"モデル\",\"input\":\"こんにちは世界 🚀 café résumé\"}".as_bytes(), 0),
            (br#"{"\u006dod\u0065l":"m","input":"Tell me a short joke."}"#, 0),
            (br#"{"model":"m","input":"Hi","system\u0049nstruction":"Be brief.","\u0073tream":true}"#, 0),
            (b"{\n  \"model\" : \"m\",\n  \"input\" : \"Hi\",\n  \"stream\" : false\n}\n", 0),
            (br#"{"model":"m","input":"hi","x":{"$serde_json::private::RawValue":"[]"}}"#, 0),
            (br#"{"model":"m","input":"hi","response_format":{"$serde_json::private::RawValue":"[]"},"response_mime_type":"application/json"}"#, 0),
            (br#"{"model":"  ","input":"hi"}"#, 0),
            (br#"{"model":"m","input":"   "}"#, 0),
            (br#"{"model":"m","input":"hi","background":true}"#, 0),
            (br#"{"model":"m","input":"hi","extra_key":42}"#, 0),
            (br#"{"model":"m","input":"a","input":"b"}"#, 1),
            (br#"{"model":"m","input":"\uD800\u0041"}"#, 1),
            (br#"{"model":"m","input":"\uD800\u0000"}"#, 1),
            (br#"{"\uD800\u0041":"m","input":"hi"}"#, 1),
            (br#"{"model":"m","input":"\u+041"}"#, 1),
            (br#"{"model":"m","input":"\u-041"}"#, 1),
            ("{\"model\":\"m\",\"input\":\"\\é\"}".as_bytes(), 1),
            ("{\"model\":\"m\",\"input\":\"\\🚀\"}".as_bytes(), 1),
            (br#"{"model":"a","model":"b","input":"hi"}"#, 1),
            (br#"{"model":"m"}"#, 1),
            (br#"{"model":"m","stream":true}"#, 1),
            (b"{}", 1),
            (br#"{"model":"m","input":"hi"} trailing"#, 1),
            (b"{\"model\":\"m\",\"input\":\"bad\xffbyte\"}", 1),
        ];
        for &(raw, fb) in int_cases {
            check_parity::<InteractionsRequest>(raw, fb).await;
        }
        let flat_20_tools = format!(
            "[{}]",
            (0..20)
                .map(|i| format!(
                    r#"{{"type":"function","name":"fn_{i}","description":"tool {i}","parameters":{{"type":"object","properties":{{"a":{{"type":"string"}},"b":{{"type":"integer"}},"c":{{"type":"boolean"}},"d":{{"type":"number"}}}}}}}}"#
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        let flat_10_tools = format!(
            "[{}]",
            (0..10)
                .map(|i| format!(
                    r#"{{"type":"function","name":"fn_{i}","description":"tool {i}","parameters":{{"type":"object","properties":{{"a":{{"type":"string"}},"b":{{"type":"integer"}},"c":{{"type":"boolean"}},"d":{{"type":"number"}}}}}}}}"#
                ))
                .collect::<Vec<_>>()
                .join(",")
        );
        let pad_4k = "a".repeat(4096);
        check_parity_with_reparse::<InteractionsRequest>(
            format!(
                r#"{{"model":"m","input":"{}","stream":true}}"#,
                "line1\\n\\\"quoted\\\"\\t\\\\\\u00e9 ".repeat(10)
            )
            .as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"{pad_4k}\n"}}"#).as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"{pad_4k}","stream":false,"tools":{flat_10_tools}}}"#)
                .as_bytes(),
            0,
            Some(0),
        )
        .await;
        let suffix_off = check_parity_with_reparse::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"{pad_4k}","stream":true,"tools":{flat_20_tools}}}"#)
                .as_bytes(),
            0,
            Some(1),
        )
        .await;
        assert!(
            suffix_off >= 256,
            "4k prefix must take suffix resume, got {suffix_off}"
        );
        let dup_off = check_parity_with_reparse::<InteractionsRequest>(
            format!(
                r#"{{"model":"m","input":"{pad_4k}","stream":true,"tools":{flat_20_tools},"stream":false}}"#
            )
            .as_bytes(),
            1,
            Some(1),
        )
        .await;
        assert!(
            dup_off >= 256,
            "suffix resume must detect duplicate stream field, got {dup_off}"
        );
        let full_off = check_parity_with_reparse::<InteractionsRequest>(
            format!(
                r#"{{"model":"m","input":"{}","tools":{flat_20_tools},"system_instruction":"{}"}}"#,
                "a".repeat(300),
                "b".repeat(32768)
            )
            .as_bytes(),
            0,
            Some(1),
        )
        .await;
        assert_eq!(
            full_off, 0,
            "short prefix with huge tail must restart at offset 0"
        );
        for pad in [123usize, 124, 125] {
            check_parity_with_reparse::<InteractionsRequest>(
                format!(r#"{{"model":"m","input":"{}\n"}}"#, "a".repeat(pad)).as_bytes(),
                0,
                Some(0),
            )
            .await;
        }
        let embedded_json = r#"{\"k\":\"v\",\"n\":1,\"ok\":true},"#.repeat(130);
        check_parity_with_reparse::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"{embedded_json}"}}"#).as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity::<crate::completion::CompletionRequest>(
            format!(r#"{{"model":"m","prompt":"{embedded_json}"}}"#).as_bytes(),
            0,
        )
        .await;
        check_parity_with_reparse::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"{pad_4k}","stream":true,"extra":{flat_130_items}}}"#)
                .as_bytes(),
            0,
            Some(1),
        )
        .await;
        check_parity::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"hi","stream":false,"tools":{flat_130_tools}}}"#)
                .as_bytes(),
            0,
        )
        .await;
        check_parity::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"hi","stream":false,"extra":{flat_130_items}}}"#)
                .as_bytes(),
            0,
        )
        .await;
        check_parity::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"hi","tools":{flat_130_tools}}}"#).as_bytes(),
            0,
        )
        .await;
        check_parity::<InteractionsRequest>(
            format!(r#"{{"model":"m","input":"hi","extra":{flat_130_items}}}"#).as_bytes(),
            0,
        )
        .await;
        check_parity::<InteractionsRequest>(
            format!(
                r#"{{"model":"m","input":"hi","x":{{"a":{},"a":0}}}}"#,
                arr(126)
            )
            .as_bytes(),
            1,
        )
        .await;
        for depth in 125..=129 {
            let raw = format!(r#"{{"model":"m","input":"hi","x":{}}}"#, arr(depth));
            check_parity::<InteractionsRequest>(raw.as_bytes(), usize::from(depth >= 127)).await;
        }

        let rt_cases: &[(&[u8], usize)] = &[
            (br#"{"type":"realtime","model":"m"}"#, 0),
            (br#"{"type":"realtime","model":"gpt-4o-realtime","instructions":"Be concise."}"#, 0),
            (br#"{"type":"realtime","model":"m","output_modalities":null}"#, 0),
            (br#"{"extra":1,"model":"gpt-4o-realtime","type":"realtime","extra2":{"a":[1,2]},"extra3":"str"}"#, 0),
            (br#"{"type":"r\u0065altime","model":"m\n1","instructions":"line1\n\"hi\"\u00e9\uD83D\uDE00"}"#, 0),
            ("{\"type\":\"realtime\",\"model\":\"モデル\",\"instructions\":\"こんにちは 🚀\"}".as_bytes(), 0),
            (br#"{"\u0074ype":"realtime","model":"m"}"#, 0),
            (br#"{"type":"realtime","model":"m","inst\u0072uctions":"Be brief."}"#, 0),
            (b"{\n  \"type\" : \"realtime\",\n  \"model\" : \"m\",\n  \"instructions\" : \"Hi\"\n}\n", 0),
            (br#"{"type":"realtime","model":"m","x":"\uD800\u0041"}"#, 0),
            (br#"{"type":"realtime","model":"m","x":{"$serde_json::private::RawValue":"[]"}}"#, 0),
            (br#"{"type":"realtime","model":"   "}"#, 0),
            (br#"{"type":"realtime","instructions":"hi"}"#, 0),
            (br#"{"type":"realtime","model":"\uD800\u0041"}"#, 1),
            (br#"{"type":"realtime","model":"\u+041"}"#, 1),
            ("{\"type\":\"realtime\",\"model\":\"\\é\"}".as_bytes(), 1),
            ("{\"type\":\"realtime\",\"model\":\"\\🚀\"}".as_bytes(), 1),
            (br#"{"type":"realtime","model":"a","model":"b"}"#, 1),
            (br#"{"type":"realtime"}"#, 1),
            (br#"{"model":"m"}"#, 1),
            (b"{}", 1),
            (br#"{"type":"realtime","model":"m"} trailing"#, 1),
            (b"{\"type\":\"realtime\",\"model\":\"bad\xffbyte\"}", 1),
        ];
        for &(raw, fb) in rt_cases {
            check_parity::<RealtimeSessionCreateRequest>(raw, fb).await;
        }
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","instructions":"{}","tracing":"auto"}}"#,
                "line1\\n\\\"hi\\\"\\t\\\\\\u00e9 ".repeat(10)
            )
            .as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            br#"{"type":"realtime","model":"m","extra":"hello\n\"world\"\u00e9","extra2":{"k":"a\tb"}}"#,
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            format!(r#"{{"type":"realtime","model":"m","extra":{flat_130_items}}}"#).as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity::<RealtimeSessionCreateRequest>(
            format!(r#"{{"type":"realtime","model":"m","tools":{flat_130_tools}}}"#).as_bytes(),
            1,
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            br#"{"model":"m","type":"realtime"}"#,
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            br#"{"model":"m","type":"r\u0065altime"}"#,
            0,
            Some(0),
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","tools":{{"type":"function","name":"f","parameters":{{"a":{}}}}}}}"#,
                arr(124)
            )
            .as_bytes(),
            0,
            Some(0),
        )
        .await;
        check_parity::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","tools":{{"type":"function","name":"f","parameters":{{"a":{}}}}}}}"#,
                arr(125)
            )
            .as_bytes(),
            1,
        )
        .await;
        check_parity_with_reparse::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","instructions":"{pad_4k}","tools":{{"type":"function","name":"fn_0","description":"tool","parameters":{{"items":{flat_130_items}}}}}}}"#
            )
            .as_bytes(),
            0,
            Some(1),
        )
        .await;
        check_parity::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","instructions":"hi","tools":{{"type":"function","name":"fn_0","description":"tool","parameters":{{"items":{flat_130_items}}}}}}}"#
            )
            .as_bytes(),
            0,
        )
        .await;
        check_parity::<RealtimeSessionCreateRequest>(
            format!(
                r#"{{"type":"realtime","model":"m","tools":{{"type":"function","name":"fn_0","description":"tool","parameters":{{"items":{flat_130_items}}}}}}}"#
            )
            .as_bytes(),
            0,
        )
        .await;
        for depth in 125..=129 {
            let raw = format!(r#"{{"type":"realtime","model":"m","x":{}}}"#, arr(depth));
            check_parity::<RealtimeSessionCreateRequest>(raw.as_bytes(), 0).await;
        }
        for (depth, fb) in [(125, 0), (126, 1)] {
            for prefix in ["", r#""instructions":"hi","#] {
                let raw = format!(
                    r#"{{"type":"realtime","model":"m",{prefix}"tool_choice":{{"type":"function","name":"f","x":{}}}}}"#,
                    arr(depth)
                );
                check_parity::<RealtimeSessionCreateRequest>(raw.as_bytes(), fb).await;
            }
        }
    }

    #[tokio::test]
    async fn typed_poll_responses_input_items_array_parity() {
        use crate::responses::ResponsesRequest;

        let run_resp = |body: Vec<u8>| async move {
            let req = Request::builder()
                .method("POST")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request builds");
            ValidatedJson::<ResponsesRequest>::from_request(req, &()).await
        };

        let assert_accepted = |body: Vec<u8>, label: &'static str| async move {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Ok(ValidatedJson(direct)) = run_resp(body.clone()).await else {
                panic!("direct responses array read failed for {label}");
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                0,
                "valid responses array body bailed to stock for {label}"
            );
            let Ok(ValidatedJson(stock_req)) = stock::<ResponsesRequest>(Bytes::from(body)) else {
                panic!("stock responses array read failed for {label}");
            };
            assert_eq!(
                serde_json::to_value(&direct).expect("serialize direct"),
                serde_json::to_value(&stock_req).expect("serialize stock"),
                "accepted responses array mismatch for {label}"
            );
        };

        let assert_refused = |body: Vec<u8>, label: &'static str, expected_fb: usize| async move {
            STOCK_FALLBACK_CALLS.with(|c| c.set(0));
            let Err(de) = run_resp(body.clone()).await else {
                panic!("invalid responses array body must be refused for {label}");
            };
            assert_eq!(
                STOCK_FALLBACK_CALLS.with(std::cell::Cell::get),
                expected_fb,
                "unexpected stock fallback count for {label}"
            );
            let Err(se) = stock::<ResponsesRequest>(Bytes::from(body)) else {
                panic!("stock responses array body must be refused for {label}");
            };
            assert_eq!(de.status(), se.status(), "status mismatch for {label}");
            let db = axum::body::to_bytes(de.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            let sb = axum::body::to_bytes(se.into_body(), usize::MAX)
                .await
                .unwrap_or_default();
            assert_eq!(db, sb, "refusal body mismatch for {label}");
        };

        let accepted: &[(&str, &[u8])] = &[
            (
                "structured_6_items",
                br#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"What city?"},{"type":"input_image","image_url":"https://example.com/a.jpg","detail":"auto"}]},{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Think."}],"status":"completed"},{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}","status":"completed"},{"type":"function_call_output","call_id":"call_1","output":"{\"temp_c\":18,\"condition\":\"sunny\"}"},{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Boston is 18 C.","annotations":[]}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"Thanks!"}]}]}"#,
            ),
            (
                "reversed_top_keys_with_optionals",
                br#"{"input":[{"role":"user","content":"hi","phase":"commentary"},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"ok"},{"type":"input_image","file_id":"f1","detail":"original"}]}],"model":"m","store":false,"temperature":0.25}"#,
            ),
            (
                "pretty_whitespace_everywhere",
                b" { \n \"model\" : \"m\" , \n \"input\" : [ \n { \"type\" : \"message\" , \"id\" : \"m1\" , \"role\" : \"assistant\" , \"phase\" : \"final_answer\" , \"status\" : null , \"content\" : [ { \"type\" : \"output_text\" , \"text\" : \"hi\" , \"annotations\" : [ \n ] } ] } , { \"type\" : \"reasoning\" , \"id\" : null , \"summary\" : null , \"content\" : null } , { \"type\" : \"function_call\" , \"id\" : null , \"call_id\" : \"c1\" , \"name\" : \"f\" , \"arguments\" : \"{}\" , \"output\" : null , \"status\" : null } ] } \n",
            ),
            (
                "sorted_item_and_part_keys",
                br#"{"model":"m","input":[{"content":[{"text":"a","type":"input_text"},{"detail":"high","image_url":"https://example.com/x.png","type":"input_image"}],"phase":null,"role":"user","type":"message"},{"arguments":"{\"k\":\"v\"}","call_id":"c1","name":"fn1","output":"res","status":"completed","type":"function_call"}]}"#,
            ),
            (
                "escaped_keys_surrogate_and_utf8",
                "{\"model\":\"m\",\"input\":[{\"\\u0074ype\":\"message\",\"role\":\"us\\u0065r\",\"content\":[{\"type\":\"input_text\",\"text\":\"caf\\u00e9 \\uD83D\\uDE00 \\\"ok\\\" \u{00e9}\u{1f680}\"}]},{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"f\",\"ar\\u0067uments\":\"{\\\"a\\\":\\\"\\uD83D\\uDE00\\\"}\"}],\"temp\\u0065rature\":0.5}".as_bytes(),
            ),
            (
                "mixed_hot_then_cold_variants_preserved",
                br#"{"model":"m","input":[{"type":"message","role":"user","content":"first"},{"type":"item_reference","id":"ir_1"},{"type":"message","id":"m2","role":"assistant","phase":"final_answer","content":[{"type":"output_text","text":"ans","annotations":[{"type":"file_path","file_id":"f1","index":0}]}]},{"type":"message","id":null,"role":"user","content":[{"type":"input_text","text":"null id"}]},{"type":"message","id":"m3","role":"user","content":"id with string content"},{"type":"reasoning","id":"r2","summary":[{"type":"summary_text","text":"s1"},{"type":"summary_text","text":"s2"}],"content":[{"type":"reasoning_text","text":"step"}]},{"type":"function_call","call_id":"c2","name":"f","arguments":"{}","caller":{"type":"direct"}}]}"#,
            ),
            (
                "escaped_dollar_raw_value_valid_json_in_cold_item",
                br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"tool_search_call","arguments":{"\u0024serde_json::private::RawValue":"[1,2]"}}]}"#,
            ),
            (
                "raw_value_sentinel_in_cold_item_value",
                br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"tool_search_call","arguments":{"$serde_json::private::RawValue":"[1,2]"}}]}"#,
            ),
            (
                "number_sentinel_in_cold_item_value",
                br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"tool_search_call","arguments":{"$serde_json::private::Number":"42"}}]}"#,
            ),
            (
                "three_parts_array_and_empty_reasoning_arrays",
                br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"1"},{"type":"input_text","text":"2"},{"type":"input_text","text":"3"},{"type":"input_image","image_url":null,"detail":null}]},{"type":"reasoning","summary":[],"content":[]}]}"#,
            ),
            (
                "detail_object_forms",
                br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":null}},{"type":"input_image","image_url":"https://b","detail":{"low":{}}},{"type":"input_file","file_id":"f1","detail":{"auto":null}},{"type":"input_file","file_id":"f2","detail":{"high":{}}}]}]}"#,
            ),
        ];
        for (label, body) in accepted {
            assert_accepted(body.to_vec(), label).await;
        }

        // SWAR/SIMD string boundary lengths (1..=80), 4 KiB escaped newlines, and 2 KiB base64 image + phase.
        for len in [1usize, 7, 8, 9, 15, 16, 17, 63, 64, 65, 79, 80] {
            let s = "x".repeat(len);
            assert_accepted(
                format!(r#"{{"model":"m","input":[{{"role":"user","content":"{s}"}}]}}"#)
                    .into_bytes(),
                "swar_simd_boundary_len",
            )
            .await;
        }
        let esc4k = "hello world\\n".repeat(320);
        assert_accepted(
            format!(r#"{{"model":"m","input":[{{"role":"user","content":"{esc4k}"}}]}}"#)
                .into_bytes(),
            "large_4kb_escaped_nl",
        )
        .await;
        let b64 = "QUFB".repeat(512);
        assert_accepted(
            format!(r#"{{"model":"m","input":[{{"type":"message","id":"m1","role":"assistant","content":[{{"type":"input_image","image_url":"data:image/png;base64,{b64}","detail":"auto"}}],"phase":"commentary"}}]}}"#).into_bytes(),
            "b64_image_with_phase",
        )
        .await;

        let flat_input: String = (0..130)
            .map(|i| format!(r#"{{"role":"user","content":"m{i}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        assert_accepted(
            format!(r#"{{"model":"m","input":[{flat_input}]}}"#).into_bytes(),
            "flat_130_input_items",
        )
        .await;
        let flat_tools: String = (0..130)
            .map(|i| format!(r#"{{"type":"function","name":"f{i}"}}"#))
            .collect::<Vec<_>>()
            .join(",");
        assert_accepted(
            format!(r#"{{"model":"m","input":"hi","tools":[{flat_tools}]}}"#).into_bytes(),
            "flat_130_tools",
        )
        .await;

        let refused: &[(&str, &[u8], usize)] = &[
            ("empty_input_array", br#"{"model":"m","input":[]}"#, 0),
            ("empty_content_parts", br#"{"model":"m","input":[{"role":"user","content":[]}]}"#, 0),
            ("empty_content_str", br#"{"model":"m","input":[{"role":"user","content":""}]}"#, 0),
            ("invalid_role", br#"{"model":"m","input":[{"role":"bogus","content":"hi"}]}"#, 0),
            ("invalid_phase", br#"{"model":"m","input":[{"role":"user","content":"hi","phase":"bogus"}]}"#, 1),
            ("dup_key_item", br#"{"model":"m","input":[{"role":"user","content":"a","role":"user"}]}"#, 1),
            ("dup_key_late_item", br#"{"model":"m","input":[{"role":"user","content":"a"},{"type":"function_call","call_id":"c","name":"n","arguments":"{}","name":"n2"}]}"#, 1),
            ("dup_key_part", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"a","text":"b"}]}]}"#, 1),
            ("dup_key_summary", br#"{"model":"m","input":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a","text":"b"}]}]}"#, 1),
            ("trailing_comma_items", br#"{"model":"m","input":[{"role":"user","content":"a"},]}"#, 1),
            ("trailing_comma_parts", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"a"},]}]}"#, 1),
            ("annotations_null", br#"{"model":"m","input":[{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"a","annotations":null}]}]}"#, 1),
            ("bad_detail", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":"ultra"}]}]}"#, 1),
            ("detail_brace_null", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{null}}]}]}"#, 1),
            ("detail_high_brace_null", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":{null}}}]}]}"#, 1),
            ("detail_file_auto_brace_null", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_file","file_id":"f1","detail":{"auto":{null}}}]}]}"#, 1),
            ("detail_high_brace_null_first", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","detail":{"high":{null},"image_url":"https://a"}}]}]}"#, 1),
            ("detail_high_nonempty_obj", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":{"a":1}}}]}]}"#, 1),
            ("detail_two_keys", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":null,"low":null}}]}]}"#, 1),
            ("detail_high_str_val", br#"{"model":"m","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://a","detail":{"high":"x"}}]}]}"#, 1),
            ("call_id_null_on_call", br#"{"model":"m","input":[{"type":"function_call","call_id":null,"name":"f","arguments":"{}"}]}"#, 1),
            ("u_plus_escape", br#"{"model":"m","input":[{"role":"user","content":"a\u+041"}]}"#, 1),
            ("lone_high_surrogate", br#"{"model":"m","input":[{"role":"user","content":"a\uD800"}]}"#, 1),
            ("bad_low_surrogate", br#"{"model":"m","input":[{"role":"user","content":"a\uD83D\u0041"}]}"#, 1),
            ("lone_low_surrogate", br#"{"model":"m","input":[{"role":"user","content":"a\uDC00"}]}"#, 1),
            ("escape_multibyte_e", "{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"\\é\"}]}".as_bytes(), 1),
            ("escape_multibyte_rocket", "{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"\\🚀\"}]}".as_bytes(), 1),
            ("raw_newline_in_str", b"{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"a\nb\"}]}", 1),
            ("invalid_utf8", b"{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"\xff\"}]}", 1),
            ("bad_item_after_valid", br#"{"model":"m","input":[{"role":"user","content":"ok"},{"role":"user","content":123}]}"#, 1),
            ("missing_model_with_array", br#"{"input":[{"role":"user","content":"ok"}]}"#, 1),
            ("trailing_chars", br#"{"model":"m","input":[{"role":"user","content":"ok"}]}x"#, 1),
            ("raw_value_sentinel_in_annotations", br#"{"model":"m","input":[{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"a","annotations":{"$serde_json::private::RawValue":"[]"}}]}]}"#, 1),
            ("escaped_dollar_raw_value_bad_json_in_cold_item", br#"{"model":"m","input":[{"role":"user","content":"hi"},{"type":"tool_search_call","arguments":{"\u0024serde_json::private::RawValue":"x"}}]}"#, 1),
        ];
        for (label, body, fb) in refused {
            assert_refused(body.to_vec(), label, *fb).await;
        }
        // Phase + >64B SIMD / SWAR unescape boundary parity.
        for (label, body) in [
            ("phase_simple_commentary", br#"{"model":"m","input":[{"role":"assistant","content":"hi","phase":"commentary"}]}"#.to_vec()),
            ("phase_msg_final_null", br#"{"model":"m","input":[{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"ok"}],"phase":"final_answer"},{"role":"user","content":"q","phase":null}]}"#.to_vec()),
            ("escaped_4kb_nl", format!(r#"{{"model":"m","input":[{{"role":"user","content":"{}"}}]}}"#, "hello world\\n".repeat(320)).into_bytes()),
        ] {
            assert_accepted(body, label).await;
        }
        for len in [61usize, 62, 63, 64, 65, 79, 80, 81, 500] {
            let pad = "a".repeat(len);
            assert_accepted(
                format!(r#"{{"model":"m","input":[{{"role":"user","content":"{pad}🚀"}}]}}"#)
                    .into_bytes(),
                "simd_utf8_boundary",
            )
            .await;
            assert_accepted(
                format!(r#"{{"model":"m","input":[{{"role":"user","content":"{pad}"}}]}}"#)
                    .into_bytes(),
                "simd_plain",
            )
            .await;
            assert_accepted(
                format!(r#"{{"model":"m","input":[{{"role":"user","content":"{pad}\\n{pad}"}}]}}"#)
                    .into_bytes(),
                "simd_esc",
            )
            .await;
            assert_refused(format!("{{\"model\":\"m\",\"input\":[{{\"role\":\"user\",\"content\":\"{pad}\x01z\"}}]}}").into_bytes(), "simd_ctrl", 1).await;
        }
        for (label, body) in [
            ("phase_invalid", br#"{"model":"m","input":[{"role":"assistant","content":"hi","phase":"other"}]}"#.as_slice()),
            ("phase_dup", br#"{"model":"m","input":[{"role":"assistant","content":"hi","phase":"commentary","phase":"final_answer"}]}"#),
        ] {
            assert_refused(body.to_vec(), label, 1).await;
        }

        // Exact depth-127 vs depth-128/129 parity on item 0 and resumed item 1.
        for (label_prefix, item0) in [
            ("item0", ""),
            ("resumed_item1", r#"{"role":"user","content":"ok"},"#),
        ] {
            for total_depth in 126..=129usize {
                let inner = total_depth - 3;
                let mut body = format!(
                    r#"{{"model":"m","input":[{item0}{{"type":"tool_search_call","arguments":"#
                )
                .into_bytes();
                body.resize(body.len() + inner, b'[');
                body.resize(body.len() + inner, b']');
                body.extend_from_slice(b"}]}");
                STOCK_FALLBACK_CALLS.with(|c| c.set(0));
                let direct = run_resp(body.clone()).await;
                let fallbacks = STOCK_FALLBACK_CALLS.with(std::cell::Cell::get);
                let stock_res = stock::<ResponsesRequest>(Bytes::from(body));
                match (direct, stock_res) {
                    (Ok(ValidatedJson(d)), Ok(ValidatedJson(s))) => {
                        assert_eq!(fallbacks, 0, "{label_prefix} depth {total_depth} fallback");
                        assert_eq!(
                            serde_json::to_value(&d).expect("serialize direct"),
                            serde_json::to_value(&s).expect("serialize stock"),
                            "{label_prefix} depth {total_depth} mismatch"
                        );
                    }
                    (Err(de), Err(se)) => {
                        assert_eq!(fallbacks, 1, "{label_prefix} depth {total_depth} fallback");
                        assert_eq!(de.status(), se.status());
                        let db = axum::body::to_bytes(de.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        let sb = axum::body::to_bytes(se.into_body(), usize::MAX)
                            .await
                            .unwrap_or_default();
                        assert_eq!(
                            db, sb,
                            "{label_prefix} depth {total_depth} refusal mismatch"
                        );
                    }
                    (d, s) => panic!(
                        "{label_prefix} depth {total_depth} outcome mismatch: direct={}, stock={}",
                        d.is_ok(),
                        s.is_ok()
                    ),
                }
            }
        }

        struct PendingChunked(std::collections::VecDeque<Option<Bytes>>);
        impl http_body::Body for PendingChunked {
            type Data = Bytes;
            type Error = std::io::Error;
            fn poll_frame(
                mut self: std::pin::Pin<&mut Self>,
                cx: &mut std::task::Context<'_>,
            ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>>
            {
                match self.0.pop_front() {
                    Some(None) => {
                        cx.waker().wake_by_ref();
                        std::task::Poll::Pending
                    }
                    Some(Some(d)) => std::task::Poll::Ready(Some(Ok(http_body::Frame::data(d)))),
                    None => std::task::Poll::Ready(None),
                }
            }
        }
        const STRUCT_BODY: &[u8] = br#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},{"type":"function_call","call_id":"c1","name":"f","arguments":"{\"a\":1}"}]}"#;
        STOCK_FALLBACK_CALLS.with(|c| c.set(0));
        let queued = std::collections::VecDeque::from([
            Some(Bytes::from_static(&STRUCT_BODY[..30])),
            None,
            Some(Bytes::from_static(&STRUCT_BODY[30..])),
        ]);
        let req = Request::builder()
            .method("POST")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::new(PendingChunked(queued)))
            .expect("request builds");
        let Ok(ValidatedJson(direct)) =
            ValidatedJson::<ResponsesRequest>::from_request(req, &()).await
        else {
            panic!("pending structured responses read must succeed");
        };
        assert_eq!(STOCK_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
        let Ok(ValidatedJson(stock_req)) =
            stock::<ResponsesRequest>(Bytes::from_static(STRUCT_BODY))
        else {
            panic!("stock structured responses read must succeed");
        };
        assert_eq!(
            serde_json::to_value(&direct).expect("serialize direct"),
            serde_json::to_value(&stock_req).expect("serialize stock")
        );
    }
}
