//! symphony's value hook shares the parser and casts of [`parse_response`](crate::parse_response).

use serde_json::Value;
use symphony::shape::{Duplicates, Schema, ValueParser, ValueRead};

use crate::{
    content_parsers::{Content, ContentParser},
    error::{PyResult, Taint},
    response_parser::{coerce, coerce_argument, schema_types},
};

/// transformers 5.18.0 semantics for [`symphony::Format::reads_values_with`].
/// Tagged values use `value_parser`, including transformers' `int`, `float` and `bool` rules.
/// Strings take the first schema type they fit or stay strings. This includes JSON strings
/// passed to `member` and strings in lists unless `array` is among the types.
/// `type` (single or list), `anyOf`, `oneOf` and `nullable` supply types. Missing or unreadable
/// types skip casts. Ignore `$ref`, `allOf`, `enum` and `const`. Repeated keys keep the last value.
/// On parse or coercion errors or values JSON cannot represent, tagged values revert
/// to the input as a JSON string and JSON members keep the model's bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Transformers;

/// For use outside compiled tables, which share a reader by identity.
pub static TRANSFORMERS: Transformers = Transformers;

/// The types a string can be cast to: a member of one of them waits until it is whole.
const CASTS: [&str; 6] = ["integer", "number", "boolean", "null", "object", "array"];

impl ValueRead for Transformers {
    fn read(&self, parser: &ValueParser, text: &str, schema: Option<Schema<'_>>) -> String {
        let mut taint = None;
        let Ok(mut value) = sub_parse(parser, text, &mut taint) else {
            return string(text);
        };
        if let Some(types) = types(schema) {
            if coerce_argument(&mut value, &types, &mut taint).is_err() {
                return string(text);
            }
        }
        if taint.is_some() {
            return string(text);
        }
        serde_json::to_string(&value).unwrap_or_else(|_| string(text))
    }

    fn streams(&self, _parser: &ValueParser, schema: Option<Schema<'_>>) -> bool {
        types(schema).is_none_or(|types| !types.iter().any(|t| CASTS.contains(&t.as_str())))
    }

    fn member(&self, raw: &str, schema: Option<Schema<'_>>) -> Option<String> {
        let text: String = serde_json::from_str(raw).ok()?;
        let types = types(schema)?;
        let mut taint: Taint = None;
        let value = coerce(&text, &types, &mut taint).ok()?;
        if taint.is_some() || value == Value::String(text) {
            return None;
        }
        serde_json::to_string(&value).ok()
    }

    fn duplicates(&self) -> Duplicates {
        Duplicates::Last
    }
}

fn types(schema: Option<Schema<'_>>) -> Option<Vec<String>> {
    schema_types(schema?.property)
        .ok()
        .filter(|types| !types.is_empty())
}

/// Raw preserves input. Text uses Python's `str.strip` unless `strip: false`.
/// With `allow_non_json`, JSON in the template's dialect falls back to text on decode errors.
fn sub_parse(parser: &ValueParser, text: &str, taint: &mut Taint) -> PyResult<Value> {
    let content = match parser {
        ValueParser::Raw => return Ok(Value::String(text.to_owned())),
        ValueParser::Text { strip } => {
            Content::value(ContentParser::Text, *strip, false, false, Vec::new())
        }
        ValueParser::Json {
            dialect,
            allow_non_json,
            strip,
        } => Content::value(
            ContentParser::Json,
            *strip,
            dialect.bare_keys,
            *allow_non_json,
            dialect
                .string_delims
                .iter()
                .map(|(open, close)| (open.to_string(), close.to_string()))
                .collect(),
        ),
        ValueParser::Int => Content::value(ContentParser::Int, true, false, false, Vec::new()),
        ValueParser::Float => Content::value(ContentParser::Float, true, false, false, Vec::new()),
        ValueParser::Bool { strip } => {
            Content::value(ContentParser::Bool, *strip, false, false, Vec::new())
        }
    };
    content.parse(text, taint)
}

fn string(text: &str) -> String {
    Value::String(text.to_owned()).to_string()
}
