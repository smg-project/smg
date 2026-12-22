use serde_json::Value;
use symphony::shape::{Duplicates, Schema, ValueParser, ValueRead};

use crate::{
    content_parsers::{Content, ContentParser},
    error::{PyResult, Taint},
    response_parser::{coerce, coerce_argument, schema_types},
};

/// transformers 5.18.0 semantics: strings take the first schema type they fit; on parse or coercion
/// errors, tagged values revert to the input as a JSON string.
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

/// Text uses Python's `str.strip` unless `strip: false`.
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
