// Validated JSON extractor for automatic request validation
//
// This module provides a ValidatedJson extractor that automatically validates
// requests using the validator crate's Validate trait.

/// Trait for request types that need post-deserialization normalization
pub trait Normalizable {
    /// Normalize the request by applying defaults and transformations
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
use serde_json::{json, Value};
#[cfg(feature = "axum")]
use validator::{Validate, ValidationError, ValidationErrors, ValidationErrorsKind};

#[cfg(feature = "axum")]
use crate::{
    common::FIELD_PARAM,
    strict_value::{entries_with, StrictValue},
};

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

/// A body a route reads as a JSON value and checks itself (the Conversations
/// routes): it rides the validated extractor for the envelope its refusals
/// take, with nothing to validate or normalize before the handler sees it.
/// A repeated key is refused as a typed body's is, at the body's own keys
/// and at any depth below them; the keys of `metadata` keep the last value,
/// as that map's do in a typed body.
#[cfg(feature = "axum")]
#[derive(Debug)]
pub struct ValueBody(pub Value);

#[cfg(feature = "axum")]
impl<'de> serde::Deserialize<'de> for ValueBody {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(BodyVisitor).map(ValueBody)
    }
}

/// [`ValueBody`]'s reader. The `metadata` member of the body's own object is
/// left to [`Value`]'s own reader, as a typed body's `metadata` map is read:
/// a repeated key of that map answers the same on every route.
#[cfg(feature = "axum")]
struct BodyVisitor;

#[cfg(feature = "axum")]
impl<'de> Visitor<'de> for BodyVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        StrictValue.expecting(formatter)
    }

    fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Value, E> {
        StrictValue.visit_bool(value)
    }

    fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Value, E> {
        StrictValue.visit_i64(value)
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Value, E> {
        StrictValue.visit_u64(value)
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Value, E> {
        StrictValue.visit_f64(value)
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Value, E> {
        StrictValue.visit_str(value)
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
        StrictValue.visit_unit()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, elements: A) -> Result<Value, A::Error> {
        StrictValue.visit_seq(elements)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
        entries_with(&mut entries, |key, entries| {
            if key == "metadata" {
                entries.next_value()
            } else {
                entries.next_value_seed(StrictValue)
            }
        })
        .map(Value::Object)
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

/// The `error.code` of a body this extractor refused, carried as a response
/// extension: the gateway's HTTP metrics read it when a response did not come
/// from the gateway's own error builder, so the `error_code` label records the
/// code the client sees (`json_parse_error`, `integer_below_min_value`, ...).
/// The codes are the extractor's own fixed set, never client input.
#[cfg(feature = "axum")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectionCode(pub String);

/// The gateway's JSON error envelope for a rejected request body: the public
/// API's shape (`message`, `type`, `param`, `code`), `code` a string and
/// `param` the offending field when one is known; the code also rides on the
/// response as a [`RejectionCode`] extension.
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

/// The axum prefix of a body that deserialized into the wrong shape; the rest
/// is serde's message, with the path to the offending value in front when the
/// value is nested (`messages[0].content: invalid type ...`).
#[cfg(feature = "axum")]
const DESERIALIZE_PREFIX: &str = "Failed to deserialize the JSON body into the target type: ";

/// The words serde opens a reason with, in the order the public API's `code`
/// is read from them (the longer `invalid value: integer `-` before `invalid
/// value`): `missing_required_parameter` for a field that is not there,
/// `unknown_parameter` for one the type does not know, `invalid_value` for a
/// value outside an enumeration, `integer_below_min_value` for a negative
/// integer where the field cannot be negative, `invalid_type` for a value of
/// the wrong shape (a body that is not an object included; a JSON array
/// where an object was expected is a wrong type too, whether serde reports
/// the type or the length of the sequence).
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

/// Whether `text` opens with one of serde's reasons.
#[cfg(feature = "axum")]
fn opens_a_reason(text: &str) -> bool {
    SERDE_REASONS
        .iter()
        .any(|(words, _)| text.starts_with(words))
}

/// Serde's message without axum's prefix (split at the prefix's first copy:
/// axum's comes before serde's text, a client's value after it), as the path
/// serde puts in front of a nested value (`messages[0].content`) and the
/// reason. The path is the first `: ` split's head when that head reads as a
/// path (field names and indexes); the reason is the rest, serde's own words
/// or a custom error's, and a value a custom error repeats cannot move the
/// split, whatever it says. A key that is no plain path (a space, a colon, a
/// letter outside ASCII) is a path all the same: the reason is then found by
/// serde's own words, at the first split whose remainder opens with one
/// (serde quotes the value it refused after its words, never before). This
/// order cuts a key with a colon and a space in it at the colon and folds
/// its parts into a path (`a: b` reads as `a.b`); serde's words then name
/// the key whole and the param reads it back from them. One case it reads
/// wrong: a key that is no plain path, in front of a custom error, keeps no
/// path.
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
            // A reader that read a buffered value itself (an item's message,
            // a message's part) puts the path it tracked in front of the
            // reason, under serde's: the two fold into one path, extended in
            // place.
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

/// The public API's `code` for a body the deserializer refused: the code of
/// the first of [`SERDE_REASONS`] its reason opens with (see
/// [`deserialize_detail`]), `json_parse_error` for anything else.
#[cfg(feature = "axum")]
fn deserialize_code(message: &str) -> &'static str {
    let (_, reason) = deserialize_detail(message);
    SERDE_REASONS
        .iter()
        .find(|(words, _)| reason.starts_with(words))
        .map_or("json_parse_error", |(_, code)| code)
}

/// The field a deserialization error is about, as the public API's `param`:
/// the path serde recorded, the field a `missing field` / `unknown field`
/// reason names, or both (`items[0].role`); None for a syntax error.
#[cfg(feature = "axum")]
fn param_from_deserialize_message(message: &str) -> Option<String> {
    let (path, reason) = deserialize_detail(message);
    let field = ["missing field `", "unknown field `"]
        .iter()
        .find_map(|marker| reason.strip_prefix(marker))
        .and_then(|rest| rest.split_once('`'))
        .map(|(field, _)| field);
    match (path.as_deref(), field) {
        // A refused unknown key is already the last segment of serde's path.
        (Some(path), Some(field)) if path == field || path.ends_with(&format!(".{field}")) => {
            Some(path.to_string())
        }
        // A key with a colon and a space in it folded into the path; serde's
        // words name it whole.
        (Some(path), Some(field)) if field.contains(": ") && path == field.replace(": ", ".") => {
            Some(field.to_string())
        }
        (Some(path), Some(field)) => Some(format!("{path}.{field}")),
        (Some(path), None) => Some(path.to_string()),
        (None, Some(field)) => Some(field.to_string()),
        (None, None) => None,
    }
}

/// The key the validator crate files a rule over the whole request under
/// (and a rule over one nested value, under that value's path). It is the
/// crate's own and names no field of the public API: it is never printed
/// and never a `param`.
#[cfg(feature = "axum")]
const WHOLE_REQUEST_KEY: &str = "__all__";

/// `key` under `prefix`: the key alone at the top, else `prefix.key`.
#[cfg(feature = "axum")]
fn join(prefix: &str, key: &str) -> String {
    if prefix.is_empty() {
        key.to_string()
    } else {
        format!("{prefix}.{key}")
    }
}

/// The path of a report entry: a field's key under its prefix; the prefix
/// itself for a rule over the whole value.
#[cfg(feature = "axum")]
fn path_of(prefix: &str, key: &str) -> String {
    if key == WHOLE_REQUEST_KEY {
        prefix.to_string()
    } else {
        join(prefix, key)
    }
}

/// The report's entries in sorted key order, so that the same report always
/// reads the same way.
#[cfg(feature = "axum")]
fn sorted_entries(errors: &ValidationErrors) -> Vec<(&Cow<'static, str>, &ValidationErrorsKind)> {
    let mut entries: Vec<_> = errors.errors().iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    entries
}

/// The first violation of a validation report, as the public API's
/// (`param`, `code`): the path of the field (`items[1].role`; the field a
/// rule checked across fields names for itself, `FIELD_PARAM`; None for a
/// rule over the whole request that names none) and the code of the rule,
/// validator's built-in rules named the way the public API names them. Keys
/// are visited in sorted order, so the same report always yields the same
/// pair.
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

/// The refusal's message for a validation report: the violations each on a
/// line of their own, in the order [`first_violation`] visits them (the
/// first line is the violation whose `param` and `code` the envelope
/// carries); `field: message` for a field's rule with a message of its own,
/// a nested field by its path (`items[1].role: ...`), the sentence alone for
/// a built-in rule without one (it names the field itself, [`sentence_of`]),
/// and the message alone for a rule over the whole
/// request, whose key in the report is the validator crate's own
/// (`WHOLE_REQUEST_KEY`) and no field of the public API.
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
                    // A built-in rule's sentence names the field itself; a
                    // message of a rule's own (or the library's rendering of
                    // a rule the sentence cannot read) stands under the path.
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

/// The sentence for a built-in `range` or `length` rule that carries no
/// message of its own, in the form the routes' own rules use (`Invalid
/// 'top_p': decimal above maximum value. Expected a value <= 1, but got 2
/// instead.`) instead of the validator crate's rendering of the rule's name
/// and parameters (`Validation error: range [{"min": Number(1), "value":
/// Number(0)}]`); `None` for a rule with a message of its own, or one whose
/// value or bound the report does not carry, which print as before.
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
                    // A decimal field (an `f32` throughout the crate) reaches
                    // the report widened to `f64` (`2.1` as
                    // `2.0999999046325684`): a value that round-trips through
                    // `f32` prints as one.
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
                // The routes' form for a property count.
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

/// The public API's code for a validation error: a custom rule's own code
/// passes through (`tool_choice_requires_tools`), validator's built-in rules
/// get the public API's names for the same conditions.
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

/// `integer_below_min_value`, `decimal_above_max_value`, ...: the kind of the
/// value and the bound it crossed.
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

/// `string_above_max_length`, `empty_array`, `object_above_max_properties`,
/// ...: the kind of the value and the bound its length crossed.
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

/// Whether the request declares the plain `application/json` content type,
/// bare or with well-formed `name=value` parameters (a token name; a token
/// or a non-empty quoted string as the value; a parameter may follow its `;`
/// after spaces, nothing else): a strict subset of what axum's extractor
/// accepts, parsed directly. A `+json` suffix, a parameter the check doubts,
/// whitespace where the MIME grammar has none, or anything else is left to
/// axum's extractor, which decides as before.
#[cfg(feature = "axum")]
fn has_plain_json_content_type(req: &Request) -> bool {
    let Some(value) = req
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let mut parts = value.split(';');
    let mime = parts.next().unwrap_or("");
    mime.eq_ignore_ascii_case("application/json") && parts.all(is_mime_parameter)
}

/// `name=value` after the spaces that may follow the `;`: a token name and a
/// token or non-empty quoted-string value, with no whitespace of its own.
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
    // A quoted value: non-empty, printable ASCII and spaces only (no tab, no
    // control character, no inner quote, no backslash escape), the part of
    // the grammar axum's parser and this check read alike.
    let quoted = value.len() >= 3
        && value.starts_with('"')
        && value.ends_with('"')
        && value[1..value.len() - 1]
            .bytes()
            .all(|byte| (b' '..=b'~').contains(&byte) && byte != b'"' && byte != b'\\');
    is_token(name) && (is_token(value) || quoted)
}

/// The first `Content-Encoding` of a request that is not `identity`, in
/// whichever field of a repeated header or position of a comma-separated
/// list it stands (a list is read coding by coding, as a combined field is
/// one). A JSON extractor reads a body under `gzip` alone through
/// [`gunzipped`]; under any other coding, or more than one, the compressed
/// bytes would be parsed as JSON and refused as one, so the header is
/// answered first, as the 415 [`gunzipped`] words, by both JSON extractors.
#[cfg(feature = "axum")]
pub fn undecodable_content_encoding(req: &Request) -> Option<String> {
    req.headers()
        .get_all(CONTENT_ENCODING)
        .iter()
        .flat_map(|value| {
            String::from_utf8_lossy(value.as_bytes())
                .split(',')
                .map(|coding| coding.trim().to_string())
                .collect::<Vec<_>>()
        })
        .find(|encoding| !encoding.is_empty() && !encoding.eq_ignore_ascii_case("identity"))
}

/// The most of a client's header value a refusal's message echoes: the
/// value is the client's own text, cut here so that the message stays one
/// line.
#[cfg(feature = "axum")]
const HEADER_ECHO_CHARS: usize = 64;

/// A header value as a refusal's message echoes it: a value longer than the
/// echo bound, counted in characters, is cut there and the cut marked.
#[cfg(feature = "axum")]
pub fn header_echo(value: &str) -> String {
    let mut chars = value.chars();
    let mut shown: String = chars.by_ref().take(HEADER_ECHO_CHARS).collect();
    if chars.next().is_some() {
        shown.push_str("...");
    }
    shown
}

/// The message of the 415 a JSON body under an encoding the gateway does
/// not decode is answered with; the coding is echoed as [`header_echo`]
/// shows it.
#[cfg(feature = "axum")]
pub fn content_encoding_message(encoding: &str) -> String {
    let echo = header_echo(encoding);
    format!("Content-Encoding `{echo}` is not decoded: send the JSON body unencoded")
}

/// The 415 with its `Accept-Encoding: identity`, the header by which a
/// client that compresses its requests tells an encoding refusal from a
/// media-type one (RFC 9110, sections 12.5.3 and 15.5.16).
#[cfg(feature = "axum")]
pub fn with_accept_encoding_identity(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(ACCEPT_ENCODING, HeaderValue::from_static("identity"));
    response
}

/// Every coding a request's `Content-Encoding` names but `identity`, read
/// as [`undecodable_content_encoding`] reads the first of them.
#[cfg(feature = "axum")]
fn content_codings(req: &Request) -> impl Iterator<Item = String> + '_ {
    req.headers()
        .get_all(CONTENT_ENCODING)
        .iter()
        .flat_map(|value| {
            String::from_utf8_lossy(value.as_bytes())
                .split(',')
                .map(|coding| coding.trim().to_string())
                .collect::<Vec<_>>()
        })
        .filter(|coding| !coding.is_empty() && !coding.eq_ignore_ascii_case("identity"))
}

/// The message of the 415 for a `Content-Encoding` that names `gzip` more
/// than once and no other coding: each name is a coding the gateway reads,
/// a body under more than one is not.
#[cfg(feature = "axum")]
const MORE_THAN_ONE_CODING: &str =
    "A body under more than one Content-Encoding is not decoded: send the JSON body unencoded";

/// How many times a request's `Content-Encoding` names `gzip` (`x-gzip` is
/// the same coding), or the message of the 415 for the first coding that is
/// neither `identity` nor `gzip`.
#[cfg(feature = "axum")]
fn gzip_codings(req: &Request) -> Result<usize, String> {
    let mut gzips = 0_usize;
    for coding in content_codings(req) {
        if !coding.eq_ignore_ascii_case("gzip") && !coding.eq_ignore_ascii_case("x-gzip") {
            return Err(content_encoding_message(&coding));
        }
        gzips += 1;
    }
    Ok(gzips)
}

/// Whether a request's body is one [`gunzipped`] decodes: its
/// `Content-Encoding` names `gzip` once and no other coding but `identity`.
/// It is `false` for `gzip` beside another coding and for `gzip` named more
/// than once, the headers [`gunzipped`] refuses: a caller that passes a body
/// on unread asks this before it hands a request to a JSON extractor.
#[cfg(feature = "axum")]
pub fn under_gzip_alone(req: &Request) -> bool {
    matches!(gzip_codings(req), Ok(1))
}

/// A body that is not the gzip stream its header names: the decoder's reason.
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

/// The most members one gzip body may hold. A gzip stream may be a run of
/// members, and a member costs the gateway a decoder of its own however few
/// bytes it holds: a run of members that hold next to nothing costs far more
/// than a plain body of its size and is counted by no limit on the bytes. A
/// body of more members is refused as a broken stream.
#[cfg(feature = "axum")]
const MOST_GZIP_MEMBERS: usize = 64;

/// The most a gzip body may have decoded to for each byte of its wire read
/// so far. Deflate makes about a thousand bytes of one, so the limit of the
/// body, sized for bodies whose every byte is sent, would let a small upload
/// be held as a large body; text compresses to a third or a tenth, far
/// inside this.
#[cfg(feature = "axum")]
const MOST_INFLATE_RATIO: usize = 200;

/// The decoded bytes a gzip body may hold above [`MOST_INFLATE_RATIO`] times
/// the wire read so far: room for a small body of one repeated run.
#[cfg(feature = "axum")]
const INFLATE_SLACK: usize = 1024 * 1024;

/// A gzip body decoded as its bytes arrive: each read of the wire is handed
/// to the decoder a step at a time, and what the decoder gives back is the
/// next frame of this body. Whoever reads the body under a limit therefore
/// counts the decoded bytes while they are made: a body that decodes past
/// the limit is stopped a step past it, and neither the bytes of the wire
/// nor the whole decoded body is held here.
///
/// It is a body of its own, not a stream handed to [`Body::from_stream`]:
/// the framework boxes the error of a body once and the error of a stream
/// twice, and its extractors look for the payload limit's error at the
/// depth of a body.
#[cfg(feature = "axum")]
struct Gunzipped {
    wire: Body,
    /// What is left of the last read of the wire.
    read: Bytes,
    /// The decoder of the member being read; `None` once the body ended
    /// or failed.
    decoder: Option<flate2::write::GzDecoder<Vec<u8>>>,
    /// The members that ended with bytes behind them.
    members: usize,
    /// The bytes of the wire read so far.
    sent: usize,
    /// The decoded bytes handed on so far.
    decoded: usize,
}

#[cfg(feature = "axum")]
impl Gunzipped {
    /// The frame that hands `chunk` on, or the failure of a body that has
    /// decoded past [`MOST_INFLATE_RATIO`] times the wire read so far plus
    /// [`INFLATE_SLACK`]: it is refused as a broken stream, whatever the
    /// limit of the body would still read.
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
                        // A frame of trailers holds no byte of the stream.
                        if let Ok(read) = frame.into_data() {
                            this.sent = this.sent.saturating_add(read.len());
                            this.read = read;
                        }
                        continue;
                    }
                    // The wire's own failure, handed on as the wire gave it:
                    // this body's error is boxed once, as the wire's was, so
                    // a wire over the payload limit reads as a plain body
                    // over it does.
                    Some(Err(err)) => {
                        this.decoder = None;
                        return Poll::Ready(Some(Err(err.into_inner())));
                    }
                    // A wire of no byte is a body of no byte, whatever its
                    // header names: a request with no body is not a broken
                    // stream.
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
                // The decoder takes no byte of a read that is not empty
                // once its member has ended: the bytes left are a next
                // member's, read by a decoder of its own (bytes that are no
                // member fail as its head). A member costs that decoder
                // however few bytes it holds, so the members of one body
                // are counted and held to a bound.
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

/// The request a JSON extractor reads: `req` itself where it names no
/// content encoding, and under `gzip` alone the same request with a body
/// that decodes as it is read and without its `Content-Encoding` and
/// `Content-Length` headers. The decoded bytes are counted by the limit
/// the extractor reads a plain body under, so a body that decodes past it
/// is refused as a plain body over it is, and so is one whose wire crosses
/// the limit first; a wire of no byte is read as a body of no byte, so a
/// request with no body reads what it reads without the header; a body of
/// one byte or more that is not a gzip stream, one of more than
/// 64 members, or one that at any point of the read has decoded to more
/// than 200 times the wire read so far plus 1 MiB (a body within that as a
/// whole too, where its first reads decode past it), fails that read, see
/// [`broken_gzip_message`]. The error is the message of the 415 for a
/// header the gateway does not decode: [`content_encoding_message`] of the
/// first coding that is neither `identity` nor `gzip` (`x-gzip` is `gzip`),
/// or, where `gzip` alone is named more than once, that a body under more
/// than one coding is not decoded.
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

/// The message of the 400 for a body that is not the gzip stream its
/// `Content-Encoding` names, where `error` is the failed read of a body
/// [`gunzipped`] decodes (an extractor's rejection, or the error of whoever
/// else read that body): the decoder's reason is named.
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

/// The gateway's answer to a body axum's extractor refused.
#[cfg(feature = "axum")]
fn json_rejection(err: JsonRejection) -> Response {
    if let Some(message) = broken_gzip_message(&err) {
        return rejection(StatusCode::BAD_REQUEST, "json_parse_error", None, message);
    }
    // A body that crosses the payload limit is a size error,
    // not a client JSON error: a declared Content-Length over
    // the limit is already refused with 413 before the body,
    // and a chunked upload must get the same answer the moment
    // it crosses the limit (reading stops there; the frames
    // after it are never pulled in).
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
            // A path a reader tracked under serde's reads as one path.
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
impl<S, T> FromRequest<S> for ValidatedJson<T>
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    S: Send + Sync,
{
    type Rejection = Response;

    // A plain fn that returns its block: the block holds the request once,
    // where an async fn holds the request argument and its binding both, in
    // the future axum allocates for every call.
    #[expect(
        clippy::manual_async_fn,
        reason = "an async fn keeps a by-value argument twice in its state machine (the captured argument and the rebound local); the async move block holds each once"
    )]
    fn from_request(
        mut req: Request,
        _state: &S,
    ) -> impl std::future::Future<Output = Result<Self, Self::Rejection>> + Send {
        async move {
            // A body under `gzip` alone is decoded as it is read below, see
            // [`gunzipped`]; any other coding, or more than one, is the 415.
            // The request is bound anew only here: a request without the
            // header is not moved.
            if undecodable_content_encoding(&req).is_some() {
                req = gunzipped(req).map_err(|message| {
                    with_accept_encoding_identity(rejection(
                        StatusCode::UNSUPPORTED_MEDIA_TYPE,
                        "json_parse_error",
                        None,
                        message,
                    ))
                })?;
            }
            // A body under the plain `application/json` content type is read
            // and parsed once, directly; axum's extractor parses it a second
            // time only when that fails, so that the rejection names the path
            // of the failing field as before. (axum's extractor always parses
            // with path tracking, a chain of allocations per nested value: 118
            // of a tool-heavy chat request's 2,652 allocation calls, measured
            // 2026-10-21.) Any other content type is decided, read and parsed
            // as axum's extractor does, which decides what it accepts and how
            // it refuses.
            let data = if has_plain_json_content_type(&req) {
                let bytes = read_body_bytes(axum::RequestExt::into_limited_body(req))
                    .await
                    .map_err(json_rejection)?;
                // A body long enough to hold this thread for milliseconds is
                // read on the blocking pool; every other one here, as before.
                if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
                    return read_on_pool(bytes, typed::<T>).await;
                }
                typed(&bytes)?
            } else {
                // Boxed: axum's extractor future is the largest of the three
                // here, and only a body under another content type takes it.
                Box::pin(json_type_taken(req.headers().get(CONTENT_TYPE).cloned()))
                    .await
                    .map_err(json_rejection)?;
                let bytes = read_body_bytes(axum::RequestExt::into_limited_body(req))
                    .await
                    .map_err(json_rejection)?;
                // From the same bound on the blocking pool, as above.
                if bytes.len() >= PARSE_OFFLOAD_MIN_BYTES {
                    return read_on_pool(bytes, stock::<T>).await;
                }
                stock(&bytes)?
            };
            checked(data)
        }
    }
}

/// A one-shot body that immediately fails with its carried error, so the
/// cold error path of [`read_body_bytes`] delegates rejection classification
/// (`LengthLimitError`, `UnknownBodyError`) to axum's own `Bytes` extractor
/// without duplicating `axum-core`'s private downcasting, while preserving the
/// error's source chain (including `BrokenGzip`) for [`json_rejection`].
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

/// Turns a body polling error into the exact [`JsonRejection`] produced by
/// `Bytes::from_request`, boxed out of the hot future at the call site.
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

/// Reads a limited body into one [`Bytes`] without allocating a frame queue on
/// the common empty or single-frame body.
///
/// Callers convert the request with `axum::RequestExt::into_limited_body`
/// before awaiting this future so the extractor future does not hold a second
/// `Request` slot while polling frames.
///
/// `Bytes::from_request` (`axum-core` 0.5.6) buffers through
/// `http_body_util::BodyExt::collect`, whose `BufList` allocates a 128-byte
/// `VecDeque<Bytes>` on the first data frame even when the body arrives in
/// one frame and `.to_bytes()` immediately pops it. Polling frames directly
/// returns 0- and 1-frame bodies with zero extra allocations and coalesces
/// multi-frame bodies into one exact-sized [`bytes::BytesMut`].
#[cfg(feature = "axum")]
#[inline]
fn read_body_bytes(body: Body) -> ReadBodyBytes {
    ReadBodyBytes {
        body: Some(body),
        state: ReadState::First,
    }
}

/// The least body, in bytes, that is parsed on the blocking pool.
///
/// A parse holds the thread it runs on for the body's length: 0.24 ns per
/// byte of plain text and 0.80 ns per byte where the text holds an escape
/// every 20 bytes (a chat body of one long message, release build, measured
/// 2026-12-01). A runtime thread that parses 16 MiB answers nothing else for
/// 4 to 14 ms, and the body limit is far above that. The pool's round trip
/// costs the request 15 us at 16 KiB (four times the parse), 31 to 34 us at
/// 1 MiB (4 to 14 percent) and 84 to 273 us at 16 MiB (2 percent): a body
/// under this bound holds its thread for 7 ms at most and never pays the
/// trip; from the bound on the trip is a few percent of the parse it moves.
#[cfg(feature = "axum")]
const PARSE_OFFLOAD_MIN_BYTES: usize = 8 * 1024 * 1024;

/// Bounds how many bodies are parsed on the blocking pool at once, to the
/// host's parallelism: the pool itself grows to hundreds of threads, and a
/// burst of long bodies parsed all at once would take the CPU from the
/// runtime threads the offload frees.
#[cfg(feature = "axum")]
fn parse_permits() -> &'static tokio::sync::Semaphore {
    static PERMITS: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();
    PERMITS.get_or_init(|| {
        let jobs = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        tokio::sync::Semaphore::new(jobs)
    })
}

/// A body under the plain JSON content type, parsed as `T`.
#[cfg(feature = "axum")]
fn typed<T: DeserializeOwned + 'static>(bytes: &[u8]) -> Result<T, Response> {
    // The body is checked as text once, as a whole: a parse from bytes
    // checks every key and every string on its own.
    let direct = std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| crate::kind_read::direct::<T, _>(|| serde_json::from_str::<T>(text)).ok());
    match direct {
        Some(data) => Ok(data),
        None => Json::<T>::from_bytes(bytes)
            .map(|Json(data)| data)
            .map_err(json_rejection),
    }
}

/// Whether axum's extractor takes a body under `content_type`, answered by
/// that extractor: it decides by this header alone before it reads a body,
/// so a request that carries the header and no body gets its decision, and
/// a request's own body is read only where the extractor would read it.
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

/// A body under another content type axum's extractor takes, parsed as
/// that extractor parses it.
#[cfg(feature = "axum")]
fn stock<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, Response> {
    Json::<T>::from_bytes(bytes)
        .map(|Json(data)| data)
        .map_err(json_rejection)
}

/// A parsed body, normalized and then validated.
#[cfg(feature = "axum")]
fn checked<T: Validate + Normalizable>(mut data: T) -> Result<ValidatedJson<T>, Response> {
    // Normalize the request (apply defaults based on other fields)
    data.normalize();

    // Then, automatically validate the data
    data.validate().map_err(|validation_errors| {
        let (param, code) = first_violation(&validation_errors);
        rejection(
            StatusCode::BAD_REQUEST,
            &code,
            param,
            message_of(&validation_errors),
        )
    })?;

    Ok(ValidatedJson(data))
}

/// `parse` ([`typed`] or [`stock`]) and [`checked`] of a body of
/// [`PARSE_OFFLOAD_MIN_BYTES`] or more, as one job on the blocking pool
/// behind one of the [`parse_permits`]:
/// the request's task waits for the job and the runtime thread serves other
/// requests meanwhile. The job reads the body's own bytes, shared by count.
/// The permit rides in the job, so a request dropped while it waits still
/// counts its running parse against the bound. The job runs inside the span
/// the request's task is in, so a line the read logs (a normalize that
/// warns) names its request as a read in place does. A parse that panics
/// goes on unwinding in the request's task, where a parse in place would
/// have raised it; a job the pool ends before it ran (a runtime that shuts
/// down) is read in place.
#[cfg(feature = "axum")]
async fn read_on_pool<T>(
    bytes: Bytes,
    parse: fn(&[u8]) -> Result<T, Response>,
) -> Result<ValidatedJson<T>, Response>
where
    T: Validate + Normalizable + Send + 'static,
{
    // The semaphore is never closed, so a permit is always handed.
    let permit = parse_permits().acquire().await.ok();
    let shared = bytes.clone();
    let span = tracing::Span::current();
    let job = tokio::task::spawn_blocking(move || {
        let _entered = span.enter();
        let _permit = permit;
        parse(&shared).and_then(checked)
    });
    match job.await {
        Ok(read) => read,
        Err(failed) => match failed.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            Err(_) => parse(&bytes).and_then(checked),
        },
    }
}

// Implement Deref to allow transparent access to the inner value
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

/// A query string a route reads as `T` (the Conversations list route, the
/// realtime routes): a value the type does not take is refused in the
/// envelope, with the code the body extractor gives the same serde reason
/// (`unknown_parameter`, `invalid_type`, ...) and `invalid_value` for a
/// value that does not parse, where the framework answers text/plain.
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

/// A path segment a route reads as `T` (`/v1/models/{*id}`, the
/// Conversations and Responses ids): a segment that is not UTF-8 or does not
/// parse as the type is refused in the envelope as `invalid_value`, `param`
/// the segment's name, where the framework answers text/plain. A rejection
/// the route itself causes (no such parameter, a shape the extractor cannot
/// fill) keeps the framework's answer: a 500 of the route's making, never a
/// client's.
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

/// The framework's prefix on a query string the type did not take.
#[cfg(feature = "axum")]
const QUERY_PREFIX: &str = "Failed to deserialize query string: ";

#[cfg(feature = "axum")]
fn query_rejection(err: &QueryRejection) -> Response {
    let message = err.body_text();
    let reason = message.strip_prefix(QUERY_PREFIX).unwrap_or(&message);
    // The body extractor's code for the same serde reason; its fallback
    // names JSON parsing, which a query string never had: a value that does
    // not parse is `invalid_value`.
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
        // axum allocates the future of every handler call, and this future
        // is one state of it: axum's extractor, which decides another content
        // type, is boxed, so its future is paid on that branch alone.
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
        let axums = size_of_val(&Json::<ChatCompletionRequest>::from_request(request(), &()));
        assert!(
            ours < axums,
            "the extractor future holds {ours} bytes, the axum Json future {axums}"
        );
    }

    #[tokio::test]
    async fn test_validated_json_valid() {
        // This test is conceptual - actual testing would require Axum test harness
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

    // The envelope of a rejected body, through the extractor itself.

    #[derive(Debug, Deserialize, Serialize, Validate)]
    struct Item {
        #[validate(length(min = 1))]
        role: String,
    }

    /// A plain field whose type refuses unknown keys: serde's path to such a
    /// key already ends with it, so the param must not repeat it.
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

    /// The status and body of a rejected body; an accepted body shows up as
    /// a 200 with a null body (and fails the caller's assertions).
    async fn reject(body: &str) -> (StatusCode, Value) {
        rejected::<BodyRequest>(body).await
    }

    /// The body of a request under `content_type`, through the extractor.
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

    /// A good body under `application/json` is parsed once, directly; one that
    /// fails is parsed again by axum's extractor, whose rejection names the
    /// failing field as before; a content type that is not the plain one goes
    /// to axum's extractor as a whole. A byte that is not UTF-8 inside a string
    /// the type skips refuses no body under either.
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

    /// A body under a `Content-Encoding` the gateway does not decode is a
    /// 415 in the envelope (`json_parse_error`, the header in the message,
    /// `Accept-Encoding: identity` on the answer) before the body is read, in
    /// whichever field of a repeated header or position of a comma-separated
    /// list the encoding stands (the first coding that is neither `identity`
    /// nor `gzip` is the one named, and `gzip` named more than once is told
    /// that a body under more than one coding is not decoded); `identity`,
    /// the one encoding that is none, alone or repeated in a list, is read as
    /// the plain body it is.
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

    /// `text` as the gzip stream a client sends under `Content-Encoding: gzip`.
    fn gzip(text: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(text).unwrap_or_default();
        encoder.finish().unwrap_or_default()
    }

    /// The extractor's reading of `body` under the `Content-Encoding` fields `encodings`.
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

    /// The extractor's reading of `request`: the body it holds, or the
    /// status and body of the answer that refuses it.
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

    /// [`under_gzip_alone`] is true for each header [`gunzipped`] decodes a
    /// body under and for no other: not without a coding, not for a header
    /// it refuses (`gzip` beside another coding, `gzip` named twice).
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
            // As the decoder itself reads the header: a request it decodes
            // has lost the header it named the coding in.
            let read_decoded = gunzipped(request).is_ok_and(|read| {
                !encodings.is_empty() && !read.headers().contains_key("content-encoding")
            });
            assert_eq!(
                read_decoded, decoded,
                "{encodings:?}: as gunzipped reads it"
            );
        }
    }

    /// A body under `gzip` alone (`x-gzip` is the same coding, `identity` is
    /// none) is decoded and read as the JSON it holds, validated as a plain
    /// body is; the members of one stream are one body.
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

    /// A body that is not the gzip stream its header names (plain text, a
    /// stream cut short, a stream whose checksum does not match, a stream
    /// with bytes behind its end) is a 400 that says so.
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

    /// A wire of no byte under `gzip` is a body of no byte, not a broken
    /// stream: it reads the answer an empty plain body reads, the 400 of a
    /// body that is no JSON, so a request that names the coding and sends
    /// no body is refused for the body it lacks and for nothing else.
    #[tokio::test]
    async fn a_gzip_body_of_no_byte_reads_the_answer_of_an_empty_plain_body() {
        let plain = extract("application/json", "").await.err();
        let (status, body) = plain.clone().unwrap_or_default();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_json", "{body}");
        assert_eq!(extract_encoded(&["gzip"], Vec::new()).await.err(), plain);
    }

    /// A member of a gzip stream costs the gateway a decoder however few
    /// bytes it holds, so the members of one body are held to
    /// [`MOST_GZIP_MEMBERS`]: a body of that many is read, and one member
    /// more is the 400 of a broken stream that names the bound.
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

    /// Deflate makes about a thousand bytes of one, so the decoded bytes of
    /// a gzip body are held to [`MOST_INFLATE_RATIO`] times the wire read so
    /// far plus [`INFLATE_SLACK`]: a body past it is the 400 of a broken
    /// stream that names the bound, although it stays within the limit of
    /// the body and its plain twin is read.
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

    /// A JSON body of numbered tags: text that compresses far less than
    /// the ratio bound allows.
    fn numbered_tags(tags: usize) -> (Vec<String>, String) {
        let tags: Vec<String> = (0..tags).map(|tag| format!("tag-{tag:07}")).collect();
        let text = serde_json::json!({"value": 0.5, "name": "x", "tags": tags}).to_string();
        (tags, text)
    }

    /// The ratio bound leaves ordinary JSON alone: a body of text far larger
    /// than [`INFLATE_SLACK`] is read under gzip as it was sent.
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

    /// A body whose wire comes in the reads it is given, a frame each, as
    /// the body of a connection comes.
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

    /// The ratio bound is held at every point of the read, against the wire
    /// read so far: a body whose first megabytes are one run has decoded
    /// past it while those are read and is the 400 of the bound, although
    /// the whole body is within [`MOST_INFLATE_RATIO`] times its whole wire
    /// plus [`INFLATE_SLACK`] and the limit of the body would read all of it.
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

    /// The decoded bytes are held to the limit a plain body is held to (no
    /// limit is set on these requests, so the framework's default of 2 MiB
    /// is the limit): a body whose wire is within it and whose decoded bytes
    /// are past it reads the 413 of a plain body of that size, and a body
    /// within the limit, far larger decoded than on the wire, is read.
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

    /// The 415 message echoes at most the echo bound of a refused coding,
    /// counted in characters, and marks the cut: a header value is the
    /// client's text, not the message's.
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
        // The bound counts characters, not bytes: an obs-text byte of the header
        // reaches the helper as the three-byte replacement character.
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

    /// A rejection carries its code as the `RejectionCode` extension (the
    /// gateway's metrics read it), the same code the envelope shows.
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

    /// A Messages body whose `thinking.display` is outside the documented
    /// set is refused in place: `code` `invalid_value`, `param` the path
    /// serde recorded, a message that names the field and lists the set.
    /// One with a documented value goes through.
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

    /// (status, type, code, param) of a rejection; `code` must be a string
    /// and `param` present (a string or null), as in the public API. A
    /// field of the wrong shape is reported in place, so the assertion that
    /// follows names it.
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

    /// The code names the deserializer's reason, as the public API's does:
    /// a wrong type, a value outside an enumeration, a negative integer
    /// where the field cannot be negative, a body that is not an object.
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

    /// `Dependency` refuses unknown keys, and serde's path to such a key
    /// already ends with it (`dependency.nope`): the param names it once.
    #[tokio::test]
    async fn an_unknown_key_of_a_nested_object_is_named_once() {
        let body = r#"{"value": 0.5, "name": "x", "dependency": {"version": "1", "nope": true}}"#;
        let (status, kind, code, param) = envelope(body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(kind, "invalid_request_error");
        assert_eq!(code, "unknown_parameter");
        assert_eq!(param.as_deref(), Some("dependency.nope"));
    }

    /// A Messages content block the gateway cannot read is refused by its
    /// position and its own reason, which the envelope's `param` and `code`
    /// follow: the `param` is serde's path, ending in the tag's key or the
    /// missing field, as the module names fields (the unknown `type` is a
    /// value, not a shape).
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

    /// A body is read by a JSON parser with a depth limit: a chat request
    /// whose free-form `chat_template_kwargs` value brings the body to 127
    /// nested arrays and objects is read, and one level more is refused with
    /// the 400 of a syntax error that names the limit.
    #[tokio::test]
    async fn a_body_nested_past_the_parser_depth_limit_is_a_400() {
        // The request object and the `chat_template_kwargs` map are two of
        // the `depth` levels; the arrays under its key are the rest.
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

    /// A request whose rule checked across fields names its field
    /// (`invalid_at`), and one whose rule over the whole request names none.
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

    /// The status and body of a rejected body of type `T`.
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

    /// A rule checked across fields names its field, which the envelope
    /// reports as `param`; a rule over the whole request that names none
    /// keeps `param` null; neither prints the key the validator crate files
    /// them under. A field's rule with a message of its own prints
    /// `field: message` as before, a nested one by its path, a built-in rule's
    /// sentence names the field itself; several violations each on a line in
    /// key order.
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

    /// A content part whose `type` the gateway knows but whose body does not
    /// fit it is refused at serde's reason for the field: the code is the
    /// reason's, the param the message serde's path stops at, with the part's
    /// place and the missing field under it when a field is the one missing;
    /// never the gRPC routes' `unsupported_content_part`.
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

    /// A key repeated inside a chat content part is refused with serde's
    /// words: the param is the message serde's path stops at and the part's
    /// place is in the words, as for any part refusal that is no missing
    /// field; the legacy `function_call` object answers at its own path. The
    /// code is `json_parse_error`: the reason table names no duplicate field.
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

    /// A repeated key below an input item's own keys is refused at its
    /// place: serde's words, the path the extractor's tracker recorded
    /// through the nested read; the item's own keys answer `input[0]`. The
    /// code is `json_parse_error`: the reason table names no duplicate field.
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

    /// A Conversations body refuses a repeated key as the Responses door
    /// refuses one: at the body's own keys (no place to name, as for a typed
    /// body's own), at an item's keys and at any depth below them (the place
    /// the extractor's tracker recorded). The keys of `metadata` keep the
    /// last value, as that map's do on every door, and a body that is no
    /// object is read whole for the handler to refuse.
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

    /// The Chat Completions rules checked across fields name their field;
    /// a provider profile's rule keeps its code and message with nothing in
    /// front; the Messages rules print the public API's words alone.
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
            // The deprecated `functions` list is judged where its migration put it.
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

        // A function declared with an empty name on the two surfaces that name it flat: the
        // refusal is the `tools` field's, and its message says which tool.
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

    /// A refusal inside a Responses `input` item names the item, the part
    /// and the field under the route's own code, as every other field's
    /// refusal on this door does: a message with or without its `type` or
    /// its `id`, a part inside a typed item, a field inside a part's own
    /// array, a typed item's own field or the element of one of its arrays,
    /// a field sent an array it does not take (the field, not the array's
    /// first element), the kind of a typed item; the accepted shapes are
    /// unchanged.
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
            // A part's field that takes no array, sent one, is refused
            // itself, not at the array's first element.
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
            // A typed item's own field: a missing one by serde's words at the
            // item, an invalid one at the field, a kind the door has no
            // variant for at `type`, a field inside one of the item's arrays
            // at the element.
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
            // The same for an item's field: `arguments` takes a string, so
            // an array there is the field's refusal.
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
            // A field missing inside an array element whose name is an
            // optional field of the item too (the safety check's `id`, the
            // output's own `id`) is named at the element.
            (
                r#"{"model":"m","input":[{"type":"computer_call_output","call_id":"call_1","output":{"type":"computer_screenshot"},"acknowledged_safety_checks":[{}]}],"max_output_tokens":2}"#.to_string(),
                "missing_required_parameter",
                "input[0].acknowledged_safety_checks[0].id",
                "input[0].acknowledged_safety_checks[0]: missing field `id`",
            ),
            // An item reference is refused for its `id` alone, never for its
            // kind, which the door takes.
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
            // A `message` with an `id` and a string `content` is the untagged
            // shape (the `id` dropped); a refused field beside them is named,
            // not the `content` the shape takes.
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
            // A custom error that opens with serde's words takes their code:
            // a `thinking.display` outside its set is refused as a value.
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: thinking: unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates` at line 1 column 71",
                "invalid_value",
            ),
            // Both reasoning keys with different text are refused as a value too.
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
            // A value that repeats serde's words does not steer the code: the
            // reason is read at its start, after the path.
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
            // Nor does a value that repeats axum's prefix: the prefix is split
            // at its first copy.
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: truncation: unknown variant `Failed to deserialize the JSON body into the target type: missing field `x``, expected `auto` or `disabled` at line 1 column 110",
                "invalid_value",
            ),
            // A key with a space, a colon or a letter outside ASCII is a path
            // like any other: the reason is found by serde's words.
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
            // A custom error opens with none of serde's words: no code of
            // the table, as before.
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: reasoning_effort: reasoning_effort must be a string, number, or null at line 1 column 42",
                "json_parse_error",
            ),
            // A custom error that repeats the client's value does not hand
            // the value the code: the reason starts after the path.
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: invalid type\" at line 1 column 44",
                "json_parse_error",
            ),
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: function_call: unknown function_call value: \"x: missing field `y`\" at line 1 column 48",
                "json_parse_error",
            ),
            // A key with a colon and a space in it is cut at the colon and its
            // parts fold into the path; serde's words after them keep their code.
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
            // A field inside a tagged enum keeps the enum's path: the message
            // names the field, the param is the path serde recorded.
            (
                "Failed to deserialize the JSON body into the target type: thinking: unknown variant `full` for `thinking.display`, expected one of `summarized`, `omitted`, `updates` at line 1 column 71",
                Some("thinking"),
            ),
            // A custom error inside a message keeps the message's path as the param.
            (
                "Failed to deserialize the JSON body into the target type: messages[1]: invalid value: `reasoning_content` and `reasoning` disagree; send one of them, or the same text in both at line 1 column 312",
                Some("messages[1]"),
            ),
            (
                "Failed to deserialize the JSON body into the target type: invalid type: integer `5`, expected a string at line 1 column 10",
                None,
            ),
            // A value that repeats a field marker does not steer the param.
            (
                "Failed to deserialize the JSON body into the target type: reasoning_effort: unknown variant `missing field `x`, expected one of `low`, `medium`, `high` at line 1 column 60",
                Some("reasoning_effort"),
            ),
            // Nor one that repeats axum's prefix.
            (
                "Invalid JSON data: Failed to deserialize the JSON body into the target type: truncation: unknown variant `Failed to deserialize the JSON body into the target type: missing field `x``, expected `auto` or `disabled` at line 1 column 110",
                Some("truncation"),
            ),
            // Keys with a space, a colon or a letter outside ASCII.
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
            // A custom error keeps its path, and a value it repeats cannot
            // move the split that reads the path.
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
            // A key with a colon and a space in it is cut at the colon and folds
            // into the path; serde's words name it whole, and the param reads it
            // back from them.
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

    /// The request of issue #5092: an agent client's second request, with the
    /// model's reasoning under both keys.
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

    /// Reads a chat completion body through the extractor, as the gateway does.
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

    /// Omitted, null and true all keep Flash's sampling defaults and explicit values.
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

    /// A registered Flash alias takes the same greedy override and validation as its model.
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

    /// Flash-specific sampling rules leave neighboring models and their extensions alone.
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

    /// Both keys with the same text make a request, as before the alias. Both
    /// keys with different text are refused as a value, and the param names
    /// the message.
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

    /// A built-in `range` or `length` rule without a message of its own
    /// answers a sentence in the routes' form, naming the field itself (no
    /// `field: ` prefix), the code and param as before; a rule with its own
    /// message keeps it under the field's path.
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

    /// A scripted frame body yielding data frames, trailer frames, pending
    /// polls, or an error in exact order.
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

    /// Empty bodies and bodies that emit only zero-length data frames read as
    /// empty `Bytes` and refuse through `ValidatedJson` with the same 400.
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

    /// A single non-empty frame (even surrounded by empty frames) is returned
    /// without copying, and both content-type branches of `ValidatedJson` read it.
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

    /// A body arriving across multiple frames and pending polls is coalesced in
    /// order into one contiguous buffer and parsed by `ValidatedJson`.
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

    /// Interleaved and trailing trailer frames are skipped without dropping
    /// subsequent data frames; a trailer-only body reads as empty.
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

    /// A body that crosses `DefaultBodyLimit` produces the exact 413 response
    /// produced by axum's `Bytes::from_request` on single- and multi-frame
    /// inputs, both with a single limit layer and with a stacked inner limit
    /// (`with_limited_body`, matching the gateway's `RequestBodyLimit`), under
    /// both content-type branches of `ValidatedJson`, each of which applies
    /// the limit itself.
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

    /// A mid-stream body error produces the exact 400 rejection response
    /// produced by axum's `Bytes::from_request`.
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
}

#[cfg(all(test, feature = "axum"))]
mod query_tests {
    use serde::Deserialize;

    use super::*;

    #[derive(Debug, Deserialize)]
    struct Page {
        limit: Option<usize>,
    }

    /// The limit the extractor read from `uri`, or the status and the body of
    /// its refusal.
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

    /// A query string the type takes reaches the handler; a value the type
    /// does not take is a 400 in the envelope, `invalid_value`, with the
    /// framework's message.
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

    /// A path parameter the route did not declare is a rejection of the
    /// route's own making: the framework's answer (a 500, text/plain)
    /// reaches the client as it is, not as a 400 in the envelope.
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

    /// A body type that records the thread it was parsed on and the thread
    /// it was normalized on.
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

    /// A JSON object of `len` bytes: the fields of `head`, then a pad that
    /// fills the rest.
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

    /// A body under [`PARSE_OFFLOAD_MIN_BYTES`] is parsed, normalized and
    /// validated on the thread that runs the request; a body of that length
    /// is read by one job on the blocking pool. Both answer the same: the
    /// value, and the refusal of a wrong type and of a failed validation.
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

    /// A body under a JSON type that the plain check leaves to axum's
    /// extractor (a `+json` suffix) is read as a plain one is: under
    /// [`PARSE_OFFLOAD_MIN_BYTES`] on the thread that runs the request, from
    /// that length on by one job on the blocking pool, and both answer the
    /// same. A type that extractor refuses is still refused ahead of its
    /// body: a body past the limit is not read.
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

    /// A body type that reads, from inside its parse, how many of the
    /// [`parse_permits`] are free.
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

    /// The cases that take permits of the one parse semaphore of the process
    /// run one at a time: two that each took all permits but one would wait
    /// for each other.
    static PERMIT_CASES: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// A read on the blocking pool holds one of the [`parse_permits`] for as
    /// long as it runs: with all but one of them taken, the job reads none
    /// free from inside its parse.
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

    /// A body at the bound waits for a permit: with every permit taken no
    /// job reads it. The pool of the case has one thread, so its empty job
    /// ends behind every job handed to the pool before it.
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

    /// Set by the parse of [`Parked`] when it begins, and by the case when it
    /// lets that parse go.
    static PARKED_BEGAN: AtomicBool = AtomicBool::new(false);
    static PARKED_GOES: AtomicBool = AtomicBool::new(false);

    /// Parks the parse that reads it until the case lets it go, ten seconds
    /// at most.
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

    /// The permit of a read rides in its job: a request dropped while the
    /// pool parses its body counts that parse against the bound until the
    /// parse ends. The bound is read behind the drop and judged once the
    /// parse is let go, so a regression fails the case and parks no thread.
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
            // The polls hand the body to the pool, where its parse parks at
            // the first field.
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
        // The request is gone while its parse still runs.
        let free_behind_the_drop = parse_permits().available_permits();
        PARKED_GOES.store(true, Ordering::SeqCst);
        assert!(began, "the parse began");
        assert_eq!(
            free_behind_the_drop, 0,
            "the permit came back before the parse ended"
        );
    }

    /// Set by the probe of the stall case when the runtime thread runs it.
    static PROBE_ANSWERED: AtomicBool = AtomicBool::new(false);

    /// Reads, from inside the parse, whether the probe is answered: the
    /// parse waits for it up to two seconds.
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

    /// On one runtime thread, a second future (the probe, where a served
    /// gateway holds a second request) runs while a route parses a long
    /// body: the parse does not hold the thread. The body goes through the
    /// route's handler, as a served request does.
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

    /// A body type whose normalize panics; the panic's message names the
    /// thread it was raised on.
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

    /// A read that panics ends the task that asked for it with its own panic
    /// on both sides of [`PARSE_OFFLOAD_MIN_BYTES`]: raised on the blocking
    /// pool, it goes on unwinding where a read in place raises it.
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

    /// A body whose job the blocking pool ends before it ran (a runtime that
    /// shuts down) is read in place: parsed, normalized and validated on the
    /// thread that runs the request, to the value of a body under the bound.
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
}
