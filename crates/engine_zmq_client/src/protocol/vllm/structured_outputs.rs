// Ported from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): protocol/structured_outputs.rs.

use std::{borrow::Cow, fmt::Write as _, sync::OnceLock};

use memchr::memmem;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::error::{Error, Result};

/// The engine compiles every request on the backend built from its first structured request;
/// triggered-tags structural tags compile only on xgrammar, so the default is stamped on every
/// constraint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StructuredOutputBackend {
    #[default]
    Xgrammar,
    Guidance,
    Outlines,
    LmFormatEnforcer,
}

/// The single structured-output constraint selected for a request.
#[derive(Debug, Clone, PartialEq)]
pub enum StructuredOutputConstraint {
    Json(Value),
    Regex(String),
    Choice(Vec<String>),
    Grammar(String),
    JsonObject,
    StructuralTag(String),
}

/// Additional structured-output options that do not select the constraint mode.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StructuredOutputOptions {
    pub disable_any_whitespace: bool,
    pub disable_additional_properties: bool,
    pub whitespace_pattern: Option<String>,
}

/// Parameters for configuring structured outputs (guided decoding).
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredOutputsParams {
    pub constraint: StructuredOutputConstraint,
    pub options: StructuredOutputOptions,
    pub backend: StructuredOutputBackend,
}

impl StructuredOutputsParams {
    pub fn json(json: Value) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Json(json))
    }

    pub fn regex(regex: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Regex(regex.into()))
    }

    pub fn choice(choice: Vec<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Choice(choice))
    }

    pub fn grammar(grammar: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::Grammar(grammar.into()))
    }

    pub fn json_object() -> Self {
        Self::from_constraint(StructuredOutputConstraint::JsonObject)
    }

    pub fn structural_tag(structural_tag: impl Into<String>) -> Self {
        Self::from_constraint(StructuredOutputConstraint::StructuralTag(
            structural_tag.into(),
        ))
    }

    /// A choice stays a choice until [`with_backend`](Self::with_backend), which a sender calls
    /// before it sends: lowering it here would hand a backend that serves choices itself (guidance)
    /// a grammar it does not parse.
    fn from_constraint(constraint: StructuredOutputConstraint) -> Self {
        Self {
            constraint,
            options: StructuredOutputOptions::default(),
            backend: StructuredOutputBackend::default(),
        }
    }

    /// A choice headed for xgrammar becomes the equivalent grammar; the engine's xgrammar backend
    /// compiles no choice of its own.
    pub fn with_backend(mut self, backend: StructuredOutputBackend) -> Self {
        if backend == StructuredOutputBackend::Xgrammar {
            if let StructuredOutputConstraint::Choice(choices) = &self.constraint {
                self.constraint = StructuredOutputConstraint::Grammar(choice_as_grammar(choices));
            }
        }
        self.backend = backend;
        self
    }
}

/// vLLM's `choice_as_grammar` (`v1/structured_output/utils.py`): the EBNF the frontend
/// substitutes for a `choice` constraint xgrammar is to compile.
pub fn choice_as_grammar(choices: &[String]) -> String {
    fn escaped_len(choice: &str) -> usize {
        choice
            .bytes()
            .map(|b| match b {
                b'\\' | b'"' | b'\n' | b'\r' | b'\t' => 2,
                ..0x20 | 0x7F => 6,
                _ => 1,
            })
            .sum()
    }
    fn push_escaped(out: &mut String, choice: &str) {
        for ch in choice.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                ch if (ch as u32) < 0x20 || ch as u32 == 0x7F => {
                    let _ = write!(out, "\\u{:04x}", ch as u32);
                }
                ch => out.push(ch),
            }
        }
    }
    let sep_len = choices.len().saturating_sub(1) * 3;
    let body_len: usize = choices.iter().map(|choice| 2 + escaped_len(choice)).sum();
    let mut out = String::with_capacity("root ::= ".len() + sep_len + body_len);
    out.push_str("root ::= ");
    for (i, choice) in choices.iter().enumerate() {
        if i > 0 {
            out.push_str(" | ");
        }
        out.push('"');
        push_escaped(&mut out, choice);
        out.push('"');
    }
    out
}

/// A schema keyword xgrammar cannot enforce, with its JSON pointer and, in a structural tag, the
/// `begin` of each tag around it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XgrammarUnsupportedFeature {
    pub keyword: Cow<'static, str>,
    pub pointer: String,
    pub openers: Vec<String>,
}

/// vLLM's `has_xgrammar_unsupported_json_features`, keyword for keyword: features xgrammar's
/// converter drops instead of refusing, which vLLM's frontend refuses with a 400.
pub fn has_xgrammar_unsupported_json_features(schema: &Value) -> bool {
    xgrammar_unsupported_json_feature(schema).is_some()
}

/// The first feature of `schema` xgrammar cannot enforce, in the order of vLLM's rules, with where
/// it stands; `None` for a schema xgrammar compiles whole.
pub fn xgrammar_unsupported_json_feature(schema: &Value) -> Option<XgrammarUnsupportedFeature> {
    let parsed: Value;
    let schema = match schema {
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(value) => {
                parsed = value;
                &parsed
            }
            Err(_) => return None,
        },
        other => other,
    };
    let mut pointer = String::new();
    let keyword = unsupported_in(schema, &mut pointer, unsupported_keyword_of, Places::Every)?;
    Some(XgrammarUnsupportedFeature {
        keyword,
        pointer,
        openers: Vec::new(),
    })
}

/// [`xgrammar_unsupported_json_feature`] for a schema given as text; `None` also for text
/// that is not JSON.
pub fn xgrammar_unsupported_feature_in_schema_text(
    schema: &str,
) -> Option<XgrammarUnsupportedFeature> {
    if !text_names_an_xgrammar_unsupported_keyword(schema) {
        return None;
    }
    let schema: Value = serde_json::from_str(schema).ok()?;
    xgrammar_unsupported_json_feature(&schema)
}

/// The first feature xgrammar cannot enforce in the `json_schema` elements of structural tag `tag`,
/// with where it stands; `None` when there is none or the tag is not JSON.
pub fn xgrammar_unsupported_feature_in_structural_tag(
    tag: &str,
) -> Option<XgrammarUnsupportedFeature> {
    if !text_names_an_xgrammar_unsupported_keyword(tag) {
        return None;
    }
    let tag: Value = serde_json::from_str(tag).ok()?;
    let mut pointer = String::new();
    let mut openers = Vec::new();
    let keyword = unsupported_in_tag(
        &tag,
        &mut pointer,
        &mut openers,
        unsupported_keyword_of,
        Places::Every,
    )?;
    Some(XgrammarUnsupportedFeature {
        keyword,
        pointer,
        openers,
    })
}

/// What xgrammar refuses in a schema, by the rule it breaks ([`xgrammar_refusal_in_text`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XgrammarRefusal {
    Unsupported(XgrammarUnsupportedFeature),
    ConflictingBounds(XgrammarUnsupportedFeature),
}

/// What xgrammar refuses in `text`, a JSON schema or with `structural_tag` a structural tag: a
/// feature it drops, else bounds that leave no value; `None` for neither or for text not JSON.
pub fn xgrammar_refusal_in_text(text: &str, structural_tag: bool) -> Option<XgrammarRefusal> {
    xgrammar_refusal_in_text_for(text, structural_tag, true)
}

/// [`xgrammar_refusal_in_text`], which assumes an xgrammar before 0.2.7, for a known one: 0.2.7
/// enforces an `additionalProperties` schema beside `propertyNames` (mlc-ai/xgrammar#836).
pub fn xgrammar_refusal_in_text_for(
    text: &str,
    structural_tag: bool,
    before_0_2_7: bool,
) -> Option<XgrammarRefusal> {
    let names_a_keyword = text_names_an_xgrammar_unsupported_keyword(text);
    let names_a_pair = text_names_a_bounds_pair(text);
    if !names_a_keyword && !names_a_pair {
        return None;
    }
    let value: Value = serde_json::from_str(text).ok()?;
    let first_hit = |rule: ObjectRule, places: Places| {
        let mut pointer = String::new();
        let mut openers = Vec::new();
        let keyword = if structural_tag {
            unsupported_in_tag(&value, &mut pointer, &mut openers, rule, places)
        } else {
            unsupported_in(&value, &mut pointer, rule, places)
        }?;
        Some(XgrammarUnsupportedFeature {
            keyword,
            pointer,
            openers,
        })
    };
    if names_a_keyword {
        let unsupported = if before_0_2_7 {
            unsupported_keyword_of
        } else {
            unsupported_keyword_since_0_2_7_of
        };
        if let Some(feature) = first_hit(unsupported, Places::Every) {
            return Some(XgrammarRefusal::Unsupported(feature));
        }
    }
    if names_a_pair {
        return first_hit(conflicting_bounds_of, Places::Schemas)
            .map(XgrammarRefusal::ConflictingBounds);
    }
    None
}

const STRING_SUPPORTED_FORMATS: [&str; 14] = [
    "email",
    "date",
    "time",
    "date-time",
    "duration",
    "ipv4",
    "ipv6",
    "hostname",
    "uuid",
    "uri",
    "uri-reference",
    "uri-template",
    "json-pointer",
    "relative-json-pointer",
];

type ObjectRule = fn(&serde_json::Map<String, Value>) -> Option<Cow<'static, str>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Places {
    Every,
    /// Only values the converter compiles as schemas; an object holding one of [`SOLE_KEYWORDS`] is
    /// read through it alone, and a fallback beside its preferred keyword is not read.
    Schemas,
    Names,
}

/// Keywords xgrammar's converter compiles as schemas, with the type the parent must name (`None`
/// for any); `items` only in its object form.
const SCHEMA_KEYWORDS: [(&str, Option<&str>); 8] = [
    ("additionalProperties", Some("object")),
    ("allOf", None),
    ("anyOf", None),
    ("items", Some("array")),
    ("oneOf", None),
    ("prefixItems", Some("array")),
    ("unevaluatedItems", Some("array")),
    ("unevaluatedProperties", Some("object")),
];

const NAMED_SCHEMA_KEYWORDS: [&str; 2] = ["patternProperties", "properties"];

/// The converter compiles an object holding one of these from the first it holds alone, in this
/// order; its own bounds and typed children are unread.
const SOLE_KEYWORDS: [&str; 6] = ["$ref", "const", "enum", "anyOf", "oneOf", "allOf"];

const FALLBACK_KEYWORDS: [(&str, &str); 2] = [
    ("unevaluatedItems", "items"),
    ("unevaluatedProperties", "additionalProperties"),
];

impl Places {
    fn below(self, key: &str, parent: &serde_json::Map<String, Value>) -> Option<Self> {
        match self {
            Self::Every => Some(Self::Every),
            Self::Names => Some(Self::Schemas),
            Self::Schemas if NAMED_SCHEMA_KEYWORDS.contains(&key) => {
                names_type(parent, "object").then_some(Self::Names)
            }
            Self::Schemas => match SCHEMA_KEYWORDS.iter().find(|(keyword, _)| *keyword == key) {
                Some((_, None)) => Some(Self::Schemas),
                Some((_, Some(wanted))) => {
                    let yields = FALLBACK_KEYWORDS.iter().any(|(fallback, preferred)| {
                        *fallback == key && parent.contains_key(*preferred)
                    });
                    (names_type(parent, wanted) && !yields).then_some(Self::Schemas)
                }
                None => None,
            },
        }
    }
}

fn unsupported_in(
    value: &Value,
    pointer: &mut String,
    rule: ObjectRule,
    places: Places,
) -> Option<Cow<'static, str>> {
    let Value::Object(obj) = value else {
        return None;
    };
    let sole = match places {
        Places::Schemas => SOLE_KEYWORDS
            .into_iter()
            .find(|keyword| obj.contains_key(*keyword)),
        Places::Every | Places::Names => None,
    };
    if places != Places::Names && sole.is_none() {
        if let Some(keyword) = rule(obj) {
            return Some(keyword);
        }
    }
    for (key, nested) in obj {
        if sole.is_some_and(|sole| sole != key) {
            continue;
        }
        let Some(below) = places.below(key, obj) else {
            continue;
        };
        match nested {
            Value::Object(_) => {
                let len = pointer.len();
                push_segment(pointer, key);
                if let Some(keyword) = unsupported_in(nested, pointer, rule, below) {
                    return Some(keyword);
                }
                pointer.truncate(len);
            }
            // The converter refuses `items` in its array form with another error.
            Value::Array(_) if places == Places::Schemas && key == "items" => {}
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    if !item.is_object() {
                        continue;
                    }
                    let len = pointer.len();
                    push_segment(pointer, key);
                    let _ = write!(pointer, "/{index}");
                    if let Some(keyword) = unsupported_in(item, pointer, rule, below) {
                        return Some(keyword);
                    }
                    pointer.truncate(len);
                }
            }
            _ => {}
        }
    }
    None
}

/// The rule one schema object breaks, as its keyword (a `format` with the value xgrammar does not
/// know): vLLM's checks in their order, or `None`.
fn unsupported_keyword_since_0_2_7_of(
    obj: &serde_json::Map<String, Value>,
) -> Option<Cow<'static, str>> {
    let has = |wanted: &str| names_type(obj, wanted);
    if (has("integer") || has("number")) && obj.contains_key("multipleOf") {
        return Some("multipleOf".into());
    }
    if has("array") {
        for key in ["uniqueItems", "contains", "minContains", "maxContains"] {
            if obj.contains_key(key) {
                return Some(key.into());
            }
        }
    }
    if has("string") {
        if let Some(format) = obj.get("format") {
            if !format
                .as_str()
                .is_some_and(|format| STRING_SUPPORTED_FORMATS.contains(&format))
            {
                return Some(format!("format: {format}").into());
            }
        }
        if has_pattern_and_length_bounds(obj) {
            return Some("minLength/maxLength beside pattern or format".into());
        }
    }
    if has("object") {
        if obj
            .get("propertyNames")
            .and_then(Value::as_object)
            .is_some_and(has_pattern_and_length_bounds)
        {
            return Some("propertyNames with minLength/maxLength beside pattern or format".into());
        }
        if obj.contains_key("propertyNames")
            && (obj.contains_key("properties")
                || obj.contains_key("patternProperties")
                || obj
                    .get("unevaluatedProperties")
                    .is_some_and(|value| *value != Value::Bool(true)))
        {
            return Some("propertyNames beside other property keywords".into());
        }
        if obj
            .get("patternProperties")
            .and_then(Value::as_object)
            .is_some_and(|patterns| obj.contains_key("properties") || patterns.len() > 1)
        {
            return Some("patternProperties beside properties, or more than one".into());
        }
    }
    None
}

fn unsupported_keyword_of(obj: &serde_json::Map<String, Value>) -> Option<Cow<'static, str>> {
    unsupported_keyword_since_0_2_7_of(obj).or_else(|| {
        let drops_the_values = names_type(obj, "object")
            && obj.contains_key("propertyNames")
            && obj
                .get("additionalProperties")
                .is_some_and(Value::is_object);
        drops_the_values.then(|| {
            "additionalProperties beside propertyNames (enforced from xgrammar 0.2.7)".into()
        })
    })
}

fn has_pattern_and_length_bounds(obj: &serde_json::Map<String, Value>) -> bool {
    (obj.contains_key("pattern") || obj.contains_key("format"))
        && (obj.contains_key("minLength") || obj.contains_key("maxLength"))
}

fn names_type(obj: &serde_json::Map<String, Value>, wanted: &str) -> bool {
    match obj.get("type") {
        Some(Value::String(one)) => one == wanted,
        Some(Value::Array(items)) => items.iter().any(|item| item.as_str() == Some(wanted)),
        _ => false,
    }
}

/// A type that names `number` is read as a number, so the integer reading applies only to a type
/// that names `integer` alone.
fn conflicting_bounds_of(obj: &serde_json::Map<String, Value>) -> Option<Cow<'static, str>> {
    if names_type(obj, "integer") || names_type(obj, "number") {
        let lower = [("minimum", false), ("exclusiveMinimum", true)];
        let upper = [("maximum", false), ("exclusiveMaximum", true)];
        let pair = if names_type(obj, "number") {
            no_value_between(obj, &lower, &upper)
        } else {
            no_integer_between(obj, &lower, &upper, integer_bound)
        };
        if pair.is_some() {
            return pair;
        }
    }
    if names_type(obj, "array") {
        return no_integer_between(
            obj,
            &[("minItems", false)],
            &[("maxItems", false)],
            integer_written,
        );
    }
    None
}

/// Bounds are read as doubles, as the converter reads them; a non-number bound (an older schema's
/// boolean `exclusiveMinimum`) is ignored.
fn no_value_between(
    obj: &serde_json::Map<String, Value>,
    lower: &[(&'static str, bool)],
    upper: &[(&'static str, bool)],
) -> Option<Cow<'static, str>> {
    let bound = |&(key, exclusive): &(&'static str, bool)| {
        let value = obj.get(key)?;
        Some((key, value.as_f64()?, exclusive, value))
    };
    let (low_key, low, low_exclusive, low_value) = lower
        .iter()
        .filter_map(bound)
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))?;
    let (high_key, high, high_exclusive, high_value) = upper
        .iter()
        .filter_map(bound)
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)))?;
    if low > high {
        return Some(format!("{low_key} {low_value} above {high_key} {high_value}").into());
    }
    if low == high && (low_exclusive || high_exclusive) {
        return Some(format!("{low_key} {low_value} at or above {high_key} {high_value}").into());
    }
    None
}

fn no_integer_between(
    obj: &serde_json::Map<String, Value>,
    lower: &[(&'static str, bool)],
    upper: &[(&'static str, bool)],
    read: fn(&Value) -> Option<i128>,
) -> Option<Cow<'static, str>> {
    let whole = |keys: &[(&'static str, bool)]| {
        keys.iter()
            .filter_map(|&(key, exclusive)| {
                let value = obj.get(key).filter(|value| value.is_number())?;
                Some((key, value, exclusive))
            })
            .map(|(key, value, exclusive)| Some((key, read(value)?, exclusive, value)))
            .collect::<Option<Vec<_>>>()
    };
    let (low_key, low, low_exclusive, low_value) = whole(lower)?
        .into_iter()
        .min_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)))?;
    let (high_key, high, high_exclusive, high_value) = whole(upper)?
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)))?;
    if low + i128::from(low_exclusive) <= high - i128::from(high_exclusive) {
        return None;
    }
    Some(if low > high {
        format!("{low_key} {low_value} above {high_key} {high_value}").into()
    } else if low == high {
        format!("{low_key} {low_value} at or above {high_key} {high_value}").into()
    } else {
        format!("{low_key} {low_value} and {high_key} {high_value} leave no integer").into()
    })
}

/// The only spelling of an item count the converter takes; `3.0` it refuses with another error.
fn integer_written(value: &Value) -> Option<i128> {
    value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
}

const WHOLE_DOUBLE_LIMIT: f64 = 9_007_199_254_740_992.0;

/// The converter casts a whole double such as `10.0` to an integer, up to [`WHOLE_DOUBLE_LIMIT`] in
/// magnitude; any other double is not taken.
fn integer_bound(value: &Value) -> Option<i128> {
    integer_written(value).or_else(|| {
        value
            .as_f64()
            .filter(|double| double.fract() == 0.0 && double.abs() <= WHOLE_DOUBLE_LIMIT)
            .map(|double| double as i128)
    })
}

fn text_names_a_bounds_pair(text: &str) -> bool {
    static FINDERS: OnceLock<[memmem::Finder<'static>; 4]> = OnceLock::new();
    const PAIRS: [&[u8]; 4] = [b"inimum\"", b"aximum\"", b"\"minItems\"", b"\"maxItems\""];
    let [lower, upper, min_items, max_items] =
        FINDERS.get_or_init(|| PAIRS.map(memmem::Finder::new));
    let bytes = text.as_bytes();
    (lower.find(bytes).is_some() && upper.find(bytes).is_some())
        || (min_items.find(bytes).is_some() && max_items.find(bytes).is_some())
}

fn unsupported_in_tag(
    value: &Value,
    pointer: &mut String,
    openers: &mut Vec<String>,
    rule: ObjectRule,
    places: Places,
) -> Option<Cow<'static, str>> {
    match value {
        Value::Object(obj) => {
            if matches!(
                obj.get("type").and_then(Value::as_str),
                Some("json_schema" | "qwen_xml_parameter")
            ) {
                let schema = obj.get("json_schema")?;
                push_segment(pointer, "json_schema");
                return unsupported_in(schema, pointer, rule, places);
            }
            let opens = obj.get("begin").and_then(Value::as_str);
            if let Some(begin) = opens {
                openers.push(begin.to_string());
            }
            if let Some(schema) = obj.get("schema") {
                push_segment(pointer, "schema");
                let found = unsupported_in(schema, pointer, rule, places);
                if found.is_none() && opens.is_some() {
                    openers.pop();
                }
                return found;
            }
            for (key, nested) in obj {
                let len = pointer.len();
                push_segment(pointer, key);
                if let Some(keyword) = unsupported_in_tag(nested, pointer, openers, rule, places) {
                    return Some(keyword);
                }
                pointer.truncate(len);
            }
            if opens.is_some() {
                openers.pop();
            }
            None
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                let len = pointer.len();
                let _ = write!(pointer, "/{index}");
                if let Some(keyword) = unsupported_in_tag(item, pointer, openers, rule, places) {
                    return Some(keyword);
                }
                pointer.truncate(len);
            }
            None
        }
        _ => None,
    }
}

fn push_segment(pointer: &mut String, key: &str) {
    pointer.push('/');
    if !key.contains(['~', '/']) {
        pointer.push_str(key);
        return;
    }
    for ch in key.chars() {
        match ch {
            '~' => pointer.push_str("~0"),
            '/' => pointer.push_str("~1"),
            other => pointer.push(other),
        }
    }
}

/// A `format` with an object value is not looked for, since a structural tag's `format` key holds
/// an object; a string schema with an object `format` is left to the engine.
fn text_names_an_xgrammar_unsupported_keyword(text: &str) -> bool {
    static KEYWORDS: OnceLock<Vec<memmem::Finder<'static>>> = OnceLock::new();
    static FORMAT: OnceLock<memmem::Finder<'static>> = OnceLock::new();
    let bytes = text.as_bytes();
    const NAMED: [&[u8]; 7] = [
        b"\"multipleOf\"",
        b"\"uniqueItems\"",
        b"\"contains\"",
        b"Contains\"",
        b"Length\"",
        b"\"propertyNames\"",
        b"\"patternProperties\"",
    ];
    let keywords = KEYWORDS.get_or_init(|| {
        NAMED
            .iter()
            .map(|name| memmem::Finder::new(*name))
            .collect()
    });
    if keywords.iter().any(|keyword| keyword.find(bytes).is_some()) {
        return true;
    }
    let format = FORMAT.get_or_init(|| memmem::Finder::new(b"\"format\""));
    let mut rest = bytes;
    while let Some(at) = format.find(rest) {
        rest = &rest[at + b"\"format\"".len()..];
        let Some(value) = json_whitespace_trimmed(rest).strip_prefix(b":") else {
            continue;
        };
        if !matches!(json_whitespace_trimmed(value).first(), None | Some(b'{')) {
            return true;
        }
    }
    false
}

fn json_whitespace_trimmed(bytes: &[u8]) -> &[u8] {
    let blank = bytes
        .iter()
        .take_while(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        .count();
    &bytes[blank..]
}

/// Dropping `false` flags matches the sparse `omit_defaults` wire shape.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if takes a by-reference predicate"
)]
fn is_false(v: &bool) -> bool {
    !*v
}

/// Python models `StructuredOutputsParams` with several optional constraint fields and validates
/// that exactly one is present.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
struct WireStructuredOutputsParams {
    json: Option<Value>,
    regex: Option<String>,
    choice: Option<Vec<String>>,
    grammar: Option<String>,
    json_object: Option<bool>,
    disable_any_whitespace: bool,
    disable_additional_properties: bool,
    whitespace_pattern: Option<String>,
    structural_tag: Option<String>,
    /// The engine reads `_backend` as is; absent falls back to the default.
    #[serde(default, rename = "_backend")]
    backend: Option<StructuredOutputBackend>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Serialize)]
struct WireStructuredOutputsParamsRef<'a> {
    json: Option<&'a Value>,
    regex: Option<&'a str>,
    choice: Option<&'a [String]>,
    grammar: Option<&'a str>,
    json_object: Option<bool>,
    #[serde(skip_serializing_if = "is_false")]
    disable_any_whitespace: bool,
    #[serde(skip_serializing_if = "is_false")]
    disable_additional_properties: bool,
    whitespace_pattern: Option<&'a str>,
    structural_tag: Option<&'a str>,
    #[serde(rename = "_backend")]
    backend: StructuredOutputBackend,
}

impl TryFrom<WireStructuredOutputsParams> for StructuredOutputsParams {
    type Error = Error;

    fn try_from(raw: WireStructuredOutputsParams) -> Result<Self> {
        use StructuredOutputConstraint::*;

        let mut constraint = None;

        macro_rules! insert_constraint {
            ($name:literal, $value:expr) => {
                if let Some(value) = $value {
                    if let Some((existing, _)) = constraint {
                        return Err(Error::InvalidStructuredOutputsParams {
                            message: format!(
                                "multiple structured output constraints specified: {existing}, {}",
                                $name
                            ),
                        });
                    }
                    constraint = Some(($name, value));
                }
            };
        }

        insert_constraint!("json", raw.json.map(Json));
        insert_constraint!("regex", raw.regex.map(Regex));
        insert_constraint!("choice", raw.choice.map(Choice));
        insert_constraint!("grammar", raw.grammar.map(Grammar));
        match raw.json_object {
            Some(true) => {
                insert_constraint!("json_object", Some(JsonObject));
            }
            Some(false) => {
                return Err(Error::InvalidStructuredOutputsParams {
                    message: "structured_outputs.json_object must be true if set; omit structured_outputs to disable structured outputs".to_string(),
                });
            }
            None => {}
        }
        insert_constraint!("structural_tag", raw.structural_tag.map(StructuralTag));

        let constraint_ref =
            constraint
                .map(|(_, c)| c)
                .ok_or_else(|| Error::InvalidStructuredOutputsParams {
                    message: "missing structured output constraint".to_string(),
                })?;
        Ok(Self {
            options: StructuredOutputOptions {
                disable_any_whitespace: raw.disable_any_whitespace,
                disable_additional_properties: raw.disable_additional_properties,
                whitespace_pattern: raw.whitespace_pattern,
            },
            backend: raw.backend.unwrap_or_default(),
            constraint: constraint_ref,
        })
    }
}

impl<'a> From<&'a StructuredOutputsParams> for WireStructuredOutputsParamsRef<'a> {
    fn from(params: &'a StructuredOutputsParams) -> Self {
        let mut raw = Self {
            json: None,
            regex: None,
            choice: None,
            grammar: None,
            json_object: None,
            disable_any_whitespace: params.options.disable_any_whitespace,
            disable_additional_properties: params.options.disable_additional_properties,
            whitespace_pattern: params.options.whitespace_pattern.as_deref(),
            structural_tag: None,
            backend: params.backend,
        };

        match &params.constraint {
            StructuredOutputConstraint::Json(json) => raw.json = Some(json),
            StructuredOutputConstraint::Regex(regex) => raw.regex = Some(regex.as_str()),
            StructuredOutputConstraint::Choice(choice) => raw.choice = Some(choice.as_slice()),
            StructuredOutputConstraint::Grammar(grammar) => raw.grammar = Some(grammar.as_str()),
            StructuredOutputConstraint::JsonObject => raw.json_object = Some(true),
            StructuredOutputConstraint::StructuralTag(structural_tag) => {
                raw.structural_tag = Some(structural_tag.as_str());
            }
        }

        raw
    }
}

impl Serialize for StructuredOutputsParams {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        WireStructuredOutputsParamsRef::from(self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StructuredOutputsParams {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        WireStructuredOutputsParams::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_that_leave_no_value_are_found_with_their_place() {
        let minimum =
            r#"{"type":"object","properties":{"a":{"type":"integer","minimum":10,"maximum":2}}}"#;
        let items = r#"{"type":"object","properties":{"a":{"type":"array","minItems":10,"maxItems":2,"items":{"type":"string"}}}}"#;
        for (schema, pair) in [
            (minimum, "minimum 10 above maximum 2"),
            (items, "minItems 10 above maxItems 2"),
            (
                r#"{"type":["number","null"],"exclusiveMinimum":5,"minimum":3,"exclusiveMaximum":1.5}"#,
                "minimum 3 above exclusiveMaximum 1.5",
            ),
        ] {
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(schema, false)
            else {
                panic!("no pair found in {schema}");
            };
            assert_eq!(found.keyword, pair, "{schema}");
        }
        assert_eq!(
            xgrammar_refusal_in_text(minimum, false),
            Some(XgrammarRefusal::ConflictingBounds(
                XgrammarUnsupportedFeature {
                    keyword: "minimum 10 above maximum 2".into(),
                    pointer: "/properties/a".to_string(),
                    openers: Vec::new(),
                }
            ))
        );
        for schema in [
            r#"{"type":"integer","minimum":2,"maximum":2}"#,
            r#"{"minimum":10,"maximum":2}"#,
            r#"{"type":"string","minItems":10,"maxItems":2}"#,
            r#"{"type":"number","minimum":10,"exclusiveMaximum":true,"maximum":20}"#,
            r#"{"type":"integer","minimum":3,"exclusiveMinimum":12,"maximum":5}"#,
        ] {
            assert_eq!(xgrammar_refusal_in_text(schema, false), None, "{schema}");
        }
        let tag = format!(
            r#"{{"format":{{"type":"triggered_tags","triggers":["<call>"],"tags":[{{"begin":"<call>f","content":{{"type":"json_schema","json_schema":{items}}},"end":"</call>"}}]}}}}"#
        );
        assert_eq!(
            xgrammar_refusal_in_text(&tag, true),
            Some(XgrammarRefusal::ConflictingBounds(
                XgrammarUnsupportedFeature {
                    keyword: "minItems 10 above maxItems 2".into(),
                    pointer: "/format/tags/0/content/json_schema/properties/a".to_string(),
                    openers: vec!["<call>f".to_string()],
                }
            ))
        );
        assert_eq!(xgrammar_unsupported_feature_in_structural_tag(&tag), None);
        let both = r#"{"type":"object","properties":{"a":{"type":"integer","minimum":10,"maximum":2},"b":{"type":"integer","multipleOf":2}}}"#;
        assert_eq!(
            xgrammar_refusal_in_text(both, false),
            Some(XgrammarRefusal::Unsupported(XgrammarUnsupportedFeature {
                keyword: "multipleOf".into(),
                pointer: "/properties/b".to_string(),
                openers: Vec::new(),
            }))
        );
    }

    #[test]
    fn the_bounds_rule_reads_the_places_that_hold_schemas_alone() {
        let pair = r#"{"type":"integer","minimum":10,"maximum":2}"#;
        for schema in [
            format!(r#"{{"type":"object","const":{pair}}}"#),
            format!(r#"{{"type":"object","enum":[{pair}]}}"#),
            format!(r#"{{"type":"object","default":{pair}}}"#),
            format!(r#"{{"type":"object","examples":[{pair}]}}"#),
            format!(r#"{{"type":"object","x-note":{pair}}}"#),
            format!(r#"{{"not":{pair}}}"#),
            format!(r#"{{"if":{pair},"then":{pair},"else":{pair}}}"#),
            format!(r#"{{"contains":{pair}}}"#),
            format!(r#"{{"dependencies":{{"a":{pair}}},"dependentSchemas":{{"b":{pair}}}}}"#),
            format!(r#"{{"$defs":{{"a":{pair}}},"definitions":{{"b":{pair}}}}}"#),
            format!(r#"{{"type":"object","propertyNames":{pair}}}"#),
            format!(r#"{{"type":"array","items":[{{"type":"string"}}],"additionalItems":{pair}}}"#),
            format!(r#"{{"type":"array","items":[{{"type":"string"}},{pair}]}}"#),
            format!(r#"{{"type":"string","properties":{{"a":{pair}}},"items":{pair}}}"#),
            format!(r#"{{"type":"integer","additionalProperties":{pair},"prefixItems":[{pair}]}}"#),
            format!(r#"{{"type":"object","items":{pair},"unevaluatedItems":{pair}}}"#),
            format!(r#"{{"type":"array","patternProperties":{{"a":{pair}}}}}"#),
            format!(r#"{{"properties":{{"a":{pair}}},"items":{pair}}}"#),
        ] {
            assert_eq!(xgrammar_refusal_in_text(&schema, false), None, "{schema}");
        }
        for (schema, pointer) in [
            (
                format!(r#"{{"type":"object","properties":{{"const":{pair}}}}}"#),
                "/properties/const",
            ),
            (format!(r#"{{"type":"array","items":{pair}}}"#), "/items"),
            (
                format!(r#"{{"type":["object","null"],"properties":{{"a":{pair}}}}}"#),
                "/properties/a",
            ),
            (
                format!(r#"{{"anyOf":[{{"type":"string"}},{pair}]}}"#),
                "/anyOf/1",
            ),
        ] {
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(&schema, false)
            else {
                panic!("no pair found in {schema}");
            };
            assert_eq!(found.pointer, pointer, "{schema}");
        }
        let dropped = r#"{"type":"object","const":{"type":"number","multipleOf":2}}"#;
        assert!(matches!(
            xgrammar_refusal_in_text(dropped, false),
            Some(XgrammarRefusal::Unsupported(_))
        ));
    }

    #[test]
    fn the_bounds_rule_reads_a_schema_by_the_keyword_the_converter_takes() {
        use serde_json::json;
        let pair = json!({"type": "integer", "minimum": 10, "maximum": 2});
        let defs = json!({"a": {"type": "integer"}});
        for (schema, keyword, pointer) in [
            (
                json!({"type": "array", "items": true, "unevaluatedItems": pair}),
                "items",
                "/unevaluatedItems",
            ),
            (
                json!({"type": "array", "items": {"type": "string"}, "unevaluatedItems": pair}),
                "items",
                "/unevaluatedItems",
            ),
            (
                json!({"type": "object", "additionalProperties": true, "unevaluatedProperties": pair}),
                "additionalProperties",
                "/unevaluatedProperties",
            ),
            (
                json!({"$defs": defs, "$ref": "#/$defs/a", "type": "integer", "minimum": 10, "maximum": 2}),
                "$ref",
                "",
            ),
            (
                json!({"$defs": defs, "$ref": "#/$defs/a", "type": "object", "properties": {"b": pair}}),
                "$ref",
                "/properties/b",
            ),
            (
                json!({"type": ["integer", "null"], "const": null, "minimum": 10, "maximum": 2}),
                "const",
                "",
            ),
            (
                json!({"type": "object", "const": {}, "properties": {"a": pair}}),
                "const",
                "/properties/a",
            ),
            (
                json!({"type": "array", "const": [], "minItems": 3, "maxItems": 1}),
                "const",
                "",
            ),
            (
                json!({"type": "integer", "enum": [1, 2], "minimum": 10, "maximum": 2}),
                "enum",
                "",
            ),
            (
                json!({"type": "object", "enum": [{}], "properties": {"a": pair}}),
                "enum",
                "/properties/a",
            ),
            (
                json!({"type": "integer", "anyOf": [{"type": "integer"}], "minimum": 10, "maximum": 2}),
                "anyOf",
                "",
            ),
            (
                json!({"type": "array", "anyOf": [{"type": "array"}], "items": pair}),
                "anyOf",
                "/items",
            ),
            (
                json!({"type": "integer", "oneOf": [{"type": "integer"}], "minimum": 10, "maximum": 2}),
                "oneOf",
                "",
            ),
            (
                json!({"type": "object", "allOf": [{"type": "object"}], "properties": {"a": pair}}),
                "allOf",
                "/properties/a",
            ),
        ] {
            let text = schema.to_string();
            assert_eq!(xgrammar_refusal_in_text(&text, false), None, "{text}");
            let mut control = schema;
            control.as_object_mut().unwrap().remove(keyword);
            let text = control.to_string();
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(&text, false)
            else {
                panic!("no pair found in {text}");
            };
            assert_eq!(found.pointer, pointer, "{text}");
        }
        for (schema, pointer) in [
            (json!({"anyOf": [pair]}), "/anyOf/0"),
            (json!({"oneOf": [{"type": "string"}, pair]}), "/oneOf/1"),
            (json!({"allOf": [pair]}), "/allOf/0"),
        ] {
            let text = schema.to_string();
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(&text, false)
            else {
                panic!("no pair found in {text}");
            };
            assert_eq!(found.pointer, pointer, "{text}");
        }
    }

    #[test]
    fn exclusive_bounds_that_leave_no_value_are_refused_and_the_rest_served() {
        for (schema, pair) in [
            (
                r#"{"type":"number","minimum":5,"exclusiveMaximum":5}"#,
                "minimum 5 at or above exclusiveMaximum 5",
            ),
            (
                r#"{"type":"number","exclusiveMinimum":5,"maximum":5}"#,
                "exclusiveMinimum 5 at or above maximum 5",
            ),
            (
                r#"{"type":"number","exclusiveMinimum":2,"exclusiveMaximum":2}"#,
                "exclusiveMinimum 2 at or above exclusiveMaximum 2",
            ),
            (
                r#"{"type":"integer","exclusiveMinimum":5,"exclusiveMaximum":6}"#,
                "exclusiveMinimum 5 and exclusiveMaximum 6 leave no integer",
            ),
            (
                r#"{"type":"integer","minimum":5,"exclusiveMaximum":5}"#,
                "minimum 5 at or above exclusiveMaximum 5",
            ),
            (
                r#"{"type":"integer","exclusiveMinimum":5,"maximum":5}"#,
                "exclusiveMinimum 5 at or above maximum 5",
            ),
            // Integer bounds are compared exactly, a number's as doubles.
            (
                r#"{"type":"integer","minimum":9007199254740993,"maximum":9007199254740992}"#,
                "minimum 9007199254740993 above maximum 9007199254740992",
            ),
            (
                r#"{"type":"integer","exclusiveMinimum":9007199254740992,"exclusiveMaximum":9007199254740993}"#,
                "exclusiveMinimum 9007199254740992 and exclusiveMaximum 9007199254740993 leave no integer",
            ),
            (
                r#"{"type":"number","minimum":9007199254740992,"exclusiveMaximum":9007199254740993}"#,
                "minimum 9007199254740992 at or above exclusiveMaximum 9007199254740993",
            ),
        ] {
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(schema, false)
            else {
                panic!("no pair found in {schema}");
            };
            assert_eq!(found.keyword, pair, "{schema}");
        }
        for schema in [
            r#"{"type":"number","exclusiveMinimum":5,"exclusiveMaximum":6}"#,
            r#"{"type":"integer","exclusiveMinimum":5,"maximum":6}"#,
            r#"{"type":"integer","minimum":5,"exclusiveMaximum":6}"#,
            r#"{"type":"number","minimum":5,"maximum":5}"#,
            r#"{"type":"integer","minimum":5,"exclusiveMinimum":5,"maximum":5}"#,
            r#"{"type":"integer","minimum":5,"maximum":5,"exclusiveMaximum":5}"#,
            r#"{"type":"integer","minimum":5.5,"exclusiveMaximum":5.5}"#,
            r#"{"type":"integer","minimum":2.5,"maximum":1}"#,
            r#"{"type":"integer","minimum":9007199254740992,"exclusiveMaximum":9007199254740993}"#,
            r#"{"type":"integer","minimum":9007199254740993,"maximum":9007199254740993}"#,
        ] {
            assert_eq!(xgrammar_refusal_in_text(schema, false), None, "{schema}");
        }
    }

    #[test]
    fn whole_doubles_bound_an_integer_schema_as_integers() {
        for (schema, pair) in [
            (
                r#"{"type":"integer","minimum":10.0,"maximum":2.0}"#,
                "minimum 10.0 above maximum 2.0",
            ),
            (
                r#"{"type":"integer","minimum":10,"maximum":2.0}"#,
                "minimum 10 above maximum 2.0",
            ),
            (
                r#"{"type":"integer","minimum":10.0,"maximum":2}"#,
                "minimum 10.0 above maximum 2",
            ),
            (
                r#"{"type":"integer","minimum":5.0,"exclusiveMaximum":5.0}"#,
                "minimum 5.0 at or above exclusiveMaximum 5.0",
            ),
            (
                r#"{"type":"integer","exclusiveMinimum":2.0,"exclusiveMaximum":3.0}"#,
                "exclusiveMinimum 2.0 and exclusiveMaximum 3.0 leave no integer",
            ),
            (
                r#"{"type":"integer","minimum":100.0,"maximum":50.0}"#,
                "minimum 100.0 above maximum 50.0",
            ),
            (
                r#"{"type":"integer","minimum":9007199254740992.0,"maximum":2}"#,
                "minimum 9007199254740992.0 above maximum 2",
            ),
        ] {
            let Some(XgrammarRefusal::ConflictingBounds(found)) =
                xgrammar_refusal_in_text(schema, false)
            else {
                panic!("no pair found in {schema}");
            };
            assert_eq!(found.keyword, pair, "{schema}");
        }
        for schema in [
            r#"{"type":"integer","minimum":2.0,"maximum":2.0}"#,
            r#"{"type":"integer","minimum":2.0,"maximum":10.0}"#,
            r#"{"type":"integer","minimum":100.0,"maximum":200.0}"#,
            r#"{"type":"integer","minimum":1e300,"maximum":2}"#,
            r#"{"type":"integer","minimum":9007199254740994.0,"maximum":2}"#,
            r#"{"type":"array","minItems":3.0,"maxItems":2}"#,
        ] {
            assert_eq!(xgrammar_refusal_in_text(schema, false), None, "{schema}");
        }
    }

    #[test]
    fn the_bounds_scan_spares_the_parse_of_a_text_without_a_pair() {
        let pair = text_names_a_bounds_pair;
        for text in [
            r#"{"type":"integer","minimum":10,"maximum":2}"#,
            r#"{"type":"number","exclusiveMinimum":1,"exclusiveMaximum":0}"#,
            r#"{"type":"array","minItems":3,"maxItems":1}"#,
        ] {
            assert!(pair(text), "{text}");
        }
        for text in [
            r#"{"type":"integer","maximum":2}"#,
            r#"{"type":"integer","minimum":10}"#,
            r#"{"type":"array","maxItems":1}"#,
            r#"{"type":"integer","minimum":10,"maxItems":2}"#,
            r#"{"type":"string","description":"between the minimum and the maximum"}"#,
        ] {
            assert!(!pair(text), "{text}");
        }
    }

    #[test]
    fn structured_outputs_backend_honours_a_pinned_value() {
        let raw = serde_json::json!({
            "json_object": true,
            "_backend": "guidance",
        });
        let params: StructuredOutputsParams = serde_json::from_value(raw).unwrap();
        assert_eq!(params.backend, StructuredOutputBackend::Guidance);
        assert_eq!(params.constraint, StructuredOutputConstraint::JsonObject);
        let value = serde_json::to_value(&params).unwrap();
        assert_eq!(value["_backend"], "guidance");

        let raw = serde_json::json!({ "json_object": true });
        let params: StructuredOutputsParams = serde_json::from_value(raw).unwrap();
        assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
    }

    #[test]
    fn with_backend_lowers_a_choice_for_xgrammar() {
        let choices = vec![
            "yes".to_string(),
            "no \"way\"\n".to_string(),
            "\u{1}".to_string(),
        ];
        let params = StructuredOutputsParams::choice(choices.clone())
            .with_backend(StructuredOutputBackend::Xgrammar);
        assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
        assert_eq!(
            params.constraint,
            StructuredOutputConstraint::Grammar(
                "root ::= \"yes\" | \"no \\\"way\\\"\\n\" | \"\\u0001\"".to_string()
            )
        );
        let value = serde_json::to_value(&params).unwrap();
        assert!(value.get("choice").is_none());
        assert_eq!(value["_backend"], "xgrammar");

        let params = StructuredOutputsParams::choice(choices.clone())
            .with_backend(StructuredOutputBackend::Guidance);
        assert_eq!(
            params.constraint,
            StructuredOutputConstraint::Choice(choices)
        );
        assert_eq!(params.backend, StructuredOutputBackend::Guidance);

        let params = StructuredOutputsParams::grammar("start: \"a\" | \"b\"")
            .with_backend(StructuredOutputBackend::Xgrammar);
        assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
        assert_eq!(
            params.constraint,
            StructuredOutputConstraint::Grammar("start: \"a\" | \"b\"".to_string())
        );
    }

    #[test]
    fn choice_as_grammar_escapes_every_case_with_exact_capacity() {
        let cases: &[(&[&str], &str)] = &[
            (&[], "root ::= "),
            (&[""], "root ::= \"\""),
            (&["yes"], "root ::= \"yes\""),
            (
                &["positive", "negative", "neutral"],
                "root ::= \"positive\" | \"negative\" | \"neutral\"",
            ),
            (
                &[
                    "a\\b\"c\nd\re\tf",
                    "\x00\x1f ~\x7f\u{80}café日本語",
                ],
                "root ::= \"a\\\\b\\\"c\\nd\\re\\tf\" | \"\\u0000\\u001f ~\\u007f\u{80}café日本語\"",
            ),
        ];

        for &(raw, expected) in cases {
            let owned: Vec<String> = raw.iter().map(|s| (*s).to_string()).collect();
            let got = choice_as_grammar(&owned);
            assert_eq!(got, expected, "{raw:?}");
            assert_eq!(
                got.capacity(),
                got.len(),
                "choice_as_grammar must size exact capacity for {raw:?}"
            );
        }
    }

    #[test]
    fn every_constraint_defaults_to_xgrammar() {
        for params in [
            StructuredOutputsParams::json(serde_json::json!({"type": "object"})),
            StructuredOutputsParams::json(serde_json::json!({"type": "integer", "multipleOf": 3})),
            StructuredOutputsParams::json_object(),
            StructuredOutputsParams::regex("[a-z]+"),
            StructuredOutputsParams::grammar("root ::= \"a\""),
            StructuredOutputsParams::choice(vec!["a".into()]),
            StructuredOutputsParams::structural_tag(r#"{"format":{}}"#),
        ] {
            assert_eq!(
                params.backend,
                StructuredOutputBackend::Xgrammar,
                "{params:?}"
            );
            let value = serde_json::to_value(&params).unwrap();
            assert_eq!(value["_backend"], "xgrammar", "{params:?}");
        }
        let value =
            serde_json::to_value(StructuredOutputsParams::structural_tag(r#"{"format":{}}"#))
                .unwrap();
        assert_eq!(value["structural_tag"], r#"{"format":{}}"#);
    }

    #[test]
    fn xgrammar_unsupported_features_are_detected() {
        let lacks = |schema: Value| has_xgrammar_unsupported_json_features(&schema);
        assert!(!lacks(
            serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}})
        ));
        assert!(lacks(
            serde_json::json!({"type": "integer", "multipleOf": 5})
        ));
        assert!(lacks(
            serde_json::json!({"type": "object", "properties": {"tags": {
            "type": ["array", "null"], "uniqueItems": true}}})
        ));
        assert!(!lacks(
            serde_json::json!({"type": "string", "format": "email"})
        ));
        assert!(lacks(
            serde_json::json!({"type": "string", "format": "iri"})
        ));
        assert!(lacks(
            serde_json::json!({"type": "string", "pattern": "^a", "maxLength": 3})
        ));
        assert!(lacks(serde_json::json!({"type": "object",
            "propertyNames": {"pattern": "^x"}, "properties": {"x": {}}})));
        assert!(lacks(serde_json::json!({"type": "object",
            "patternProperties": {"^a": {}, "^b": {}}})));
        assert!(lacks(Value::String(
            r#"{"type":"number","multipleOf":0.5}"#.into()
        )));
        assert!(!lacks(Value::String("not json".into())));
    }

    #[test]
    fn a_value_schema_beside_property_names_is_refused_before_0_2_7_alone() {
        let others = Some("propertyNames beside other property keywords");
        let values =
            Some("additionalProperties beside propertyNames (enforced from xgrammar 0.2.7)");
        for (beside, before, since) in [
            (r#""additionalProperties":{"type":"integer"}"#, values, None),
            (r#""properties":{"A":{}}"#, others, others),
            (r#""patternProperties":{"^A":{}}"#, others, others),
            (
                r#""unevaluatedProperties":{"type":"integer"}"#,
                others,
                others,
            ),
            (r#""unevaluatedProperties":false"#, others, others),
        ] {
            let schema =
                format!(r#"{{"type":"object","propertyNames":{{"pattern":"^[a-z]+$"}},{beside}}}"#);
            let refused = |keyword: &str| {
                XgrammarRefusal::Unsupported(XgrammarUnsupportedFeature {
                    keyword: keyword.to_string().into(),
                    pointer: String::new(),
                    openers: Vec::new(),
                })
            };
            for (before_0_2_7, keyword) in [(true, before), (false, since)] {
                assert_eq!(
                    xgrammar_refusal_in_text_for(&schema, false, before_0_2_7),
                    keyword.map(refused),
                    "{schema}"
                );
            }
            assert_eq!(
                xgrammar_refusal_in_text(&schema, false),
                before.map(refused),
                "{schema}"
            );
            assert_eq!(
                xgrammar_unsupported_feature_in_schema_text(&schema)
                    .map(XgrammarRefusal::Unsupported),
                before.map(refused),
                "{schema}"
            );
        }
    }

    #[test]
    fn structured_outputs_json_roundtrips_through_wire_shape() {
        let mut params = StructuredOutputsParams::json(serde_json::json!({"type": "object"}));
        params.options.disable_any_whitespace = true;
        params.options.whitespace_pattern = Some(" ".to_string());

        let value = serde_json::to_value(&params).unwrap();
        assert_eq!(value["json"], serde_json::json!({"type": "object"}));
        assert_eq!(value["disable_any_whitespace"], true);
        assert_eq!(value["whitespace_pattern"], " ");
        assert!(value.get("disable_additional_properties").is_none());
        assert_eq!(
            serde_json::from_value::<StructuredOutputsParams>(value).unwrap(),
            params
        );
    }

    #[test]
    fn structured_outputs_rejects_missing_constraint() {
        let error =
            serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({})).unwrap_err();

        assert!(error
            .to_string()
            .contains("missing structured output constraint"));
    }

    #[test]
    fn structured_outputs_rejects_multiple_constraints() {
        let error = serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({
            "json": {"type": "object"},
            "regex": ".*",
        }))
        .unwrap_err();

        assert!(error
            .to_string()
            .contains("multiple structured output constraints specified: json, regex"));
    }

    #[test]
    fn structured_outputs_rejects_json_object_false() {
        let error = serde_json::from_value::<StructuredOutputsParams>(serde_json::json!({
            "json_object": false,
        }))
        .unwrap_err();

        assert!(error.to_string().contains("json_object must be true"));
    }

    #[test]
    fn structured_outputs_serializes_through_raw_shape() {
        let params = StructuredOutputsParams {
            constraint: StructuredOutputConstraint::StructuralTag(
                r#"{"type":"structural_tag"}"#.to_string(),
            ),
            options: StructuredOutputOptions::default(),
            backend: StructuredOutputBackend::Xgrammar,
        };

        let value = serde_json::to_value(params).unwrap();

        assert_eq!(value["structural_tag"], r#"{"type":"structural_tag"}"#);
        assert_eq!(value["_backend"], "xgrammar");
        assert!(value.get("json").is_none());
    }

    #[test]
    fn an_unsupported_feature_is_named_with_its_place() {
        let feature = |schema: Value| xgrammar_unsupported_json_feature(&schema);
        let found = |keyword: &str, pointer: &str| {
            Some(XgrammarUnsupportedFeature {
                keyword: keyword.to_string().into(),
                pointer: pointer.to_string(),
                openers: Vec::new(),
            })
        };
        assert_eq!(
            feature(serde_json::json!({"type": "object", "properties": {
                "days": {"type": "array", "items": {"type": "string", "enum": ["mon", "tue"]},
                         "uniqueItems": true}}, "required": ["days"]})),
            found("uniqueItems", "/properties/days")
        );
        assert_eq!(
            feature(
                serde_json::json!({"type": "object", "properties": {"listings": {
                "type": "array", "items": {"type": "object", "properties": {
                    "amenities": {"type": "array", "items": {"type": "string"},
                                  "uniqueItems": true}}}}}})
            ),
            found(
                "uniqueItems",
                "/properties/listings/items/properties/amenities"
            )
        );
        assert_eq!(
            feature(
                serde_json::json!({"type": "string", "minLength": 1, "maxLength": 100,
                "pattern": "^[a-z]+$", "default": "hello"})
            ),
            found("minLength/maxLength beside pattern or format", "")
        );
        assert_eq!(
            feature(serde_json::json!({"type": "object", "properties": {
                "n": {"type": "integer", "multipleOf": 3}}})),
            found("multipleOf", "/properties/n")
        );
        for key in ["contains", "minContains", "maxContains"] {
            assert_eq!(
                feature(serde_json::json!({"type": "object", "properties": {
                    "xs": {"type": ["array", "null"], key: {"type": "string"}}}})),
                found(key, "/properties/xs"),
                "{key}"
            );
        }
        assert_eq!(
            feature(serde_json::json!({"type": "object", "properties": {
                "data": {"type": "string", "format": "binary"}}})),
            found("format: \"binary\"", "/properties/data")
        );
        assert_eq!(
            feature(serde_json::json!({"type": "object", "properties": {
                "when": {"type": "string", "format": "date-time"}}})),
            None
        );
        assert_eq!(
            feature(serde_json::json!({"type": "object", "propertyNames": {
                "pattern": "^x", "maxLength": 3}})),
            found(
                "propertyNames with minLength/maxLength beside pattern or format",
                ""
            )
        );
        assert_eq!(
            feature(
                serde_json::json!({"type": "object", "propertyNames": {"pattern": "^x"},
                "properties": {"x": {}}})
            ),
            found("propertyNames beside other property keywords", "")
        );
        assert_eq!(
            feature(
                serde_json::json!({"type": "object", "properties": {"m": {"type": "object",
                "patternProperties": {"^a": {}, "^b": {}}}}})
            ),
            found(
                "patternProperties beside properties, or more than one",
                "/properties/m"
            )
        );
        assert_eq!(
            feature(serde_json::json!({"anyOf": [{"type": "string"},
                {"type": "object", "properties": {"a/b~c": {"type": "integer", "multipleOf": 2}}}]})),
            found("multipleOf", "/anyOf/1/properties/a~1b~0c")
        );
        assert_eq!(
            feature(Value::String(
                r#"{"type":"number","multipleOf":0.5}"#.into()
            )),
            found("multipleOf", "")
        );
        assert_eq!(feature(Value::String("not json".into())), None);
        assert_eq!(
            xgrammar_unsupported_feature_in_schema_text(
                r#"{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"},"uniqueItems":true}}}"#
            ),
            found("uniqueItems", "/properties/tags")
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_schema_text(
                r#"{"type":"object","properties":{"city":{"type":"string"}}}"#
            ),
            None
        );
    }

    #[test]
    fn a_structural_tag_is_checked_at_its_json_schema_elements() {
        let found = |keyword: &str, pointer: &str, openers: &[&str]| {
            Some(XgrammarUnsupportedFeature {
                keyword: keyword.to_string().into(),
                pointer: pointer.to_string(),
                openers: openers.iter().map(|begin| begin.to_string()).collect(),
            })
        };
        let call = |name: &str, parameters: Value| {
            serde_json::json!({
                "begin": format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": "),
                "content": {"type": "json_schema", "json_schema": parameters,
                            "excludes": ["</tool_call>"], "max_whitespace_cnt": 8},
                "end": "}\n</tool_call>",
            })
        };
        let plain =
            serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}});
        let unique = serde_json::json!({"type": "object", "properties": {
            "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": true}}});
        let calls = |tags: Vec<Value>| {
            serde_json::json!({"format": {"type": "triggered_tags", "triggers": ["<tool_call>"],
                "tags": tags, "at_least_one": true}})
            .to_string()
        };
        let opens_tagged = "<tool_call>\n{\"name\": \"tagged\", \"arguments\": ";
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&calls(vec![
                call("plain", plain.clone()),
                call("tagged", unique.clone()),
            ])),
            found(
                "uniqueItems",
                "/format/tags/1/content/json_schema/properties/tags",
                &[opens_tagged]
            )
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&calls(vec![call(
                "plain",
                plain.clone()
            )])),
            None
        );
        let wrapped = serde_json::json!({"format": {"type": "sequence", "elements": [
            {"type": "any_text", "excludes": ["<tool_call>"]},
            {"type": "const_string", "value": "</think>"},
            {"type": "regex", "pattern": "[ \n]{0,8}"},
            {"type": "triggered_tags", "triggers": ["<tool_call>"],
             "tags": [call("tagged", unique.clone())], "at_least_one": true},
        ]}})
        .to_string();
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&wrapped),
            found(
                "uniqueItems",
                "/format/elements/3/tags/0/content/json_schema/properties/tags",
                &[opens_tagged]
            )
        );
        let parameter = |name: &str, schema: Value| {
            serde_json::json!({"type": "tag", "begin": format!("<param name=\"{name}\">"),
                "content": {"type": "json_schema", "json_schema": schema}, "end": "</param>\n"})
        };
        let per_parameter = serde_json::json!({"format": {"type": "tags_with_separator",
            "tags": [{"type": "tag", "begin": "<invoke name=\"plan\">\n",
                      "content": {"type": "sequence", "elements": [
                          parameter("city", serde_json::json!({"type": "string"})),
                          parameter("days", serde_json::json!({"type": "array",
                              "items": {"type": "string"}, "uniqueItems": true}))]},
                      "end": "</invoke>\n"}],
            "separator": "", "at_least_one": true}})
        .to_string();
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&per_parameter),
            found(
                "uniqueItems",
                "/format/tags/0/content/elements/1/content/json_schema",
                &["<invoke name=\"plan\">\n", "<param name=\"days\">"]
            )
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(
                &serde_json::json!({"format": {"type": "json_schema",
                    "json_schema": {"type": "integer", "multipleOf": 3}}})
                .to_string()
            ),
            found("multipleOf", "/format/json_schema", &[])
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag("<not json>"),
            None
        );
    }

    #[test]
    fn the_older_spelling_is_checked_at_each_structures_schema() {
        let tag = |schema: Value| {
            serde_json::json!({"type": "structural_tag", "structures": [
                {"begin": "<w>", "schema": {"type": "object"}, "end": "</w>"},
                {"begin": "<n>", "schema": schema, "end": "</n>"}],
                "triggers": ["<w>", "<n>"]})
            .to_string()
        };
        let found = |keyword: &str, pointer: &str| {
            Some(XgrammarUnsupportedFeature {
                keyword: keyword.to_string().into(),
                pointer: pointer.to_string(),
                openers: vec!["<n>".to_string()],
            })
        };
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&tag(
                serde_json::json!({"type": "integer", "multipleOf": 3})
            )),
            found("multipleOf", "/structures/1/schema")
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&tag(serde_json::json!({
                "type": "object",
                "properties": {"days": {"type": "array", "items": {"type": "string"},
                                        "uniqueItems": true}}
            }))),
            found("uniqueItems", "/structures/1/schema/properties/days")
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&tag(
                serde_json::json!({"type": "integer"})
            )),
            None
        );
    }

    #[test]
    fn a_qwen_xml_parameter_element_is_checked_at_its_json_schema() {
        let tag = |schema: Value| {
            serde_json::json!({"type": "structural_tag", "format": {"type": "tag",
                "begin": "<tool_call>", "end": "</tool_call>",
                "content": {"type": "qwen_xml_parameter", "json_schema": schema}}})
            .to_string()
        };
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&tag(serde_json::json!({
                "type": "object", "properties": {"n": {"type": "integer", "multipleOf": 3}}
            }))),
            Some(XgrammarUnsupportedFeature {
                keyword: "multipleOf".into(),
                pointer: "/format/content/json_schema/properties/n".to_string(),
                openers: vec!["<tool_call>".to_string()],
            })
        );
        assert_eq!(
            xgrammar_unsupported_feature_in_structural_tag(&tag(
                serde_json::json!({"type": "object"})
            )),
            None
        );
    }

    #[test]
    fn the_keyword_scan_spares_the_parse_of_a_text_that_names_none() {
        let names = text_names_an_xgrammar_unsupported_keyword;
        assert!(!names(
            r#"{"format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{"begin":"<tool_call>","content":{"type":"json_schema","json_schema":{"type":"object","properties":{"q":{"type":"string","pattern":"^a"}}}},"end":"</tool_call>"}]}}"#
        ));
        assert!(!names(
            r#"{"type":"object","properties":{"city":{"type":"string","description":"the city"}}}"#
        ));
        for text in [
            r#"{"type":"integer","multipleOf":3}"#,
            r#"{"type":"array","uniqueItems":true}"#,
            r#"{"type":"array","contains":{}}"#,
            r#"{"type":"array","maxContains":1}"#,
            r#"{"type":"string","pattern":"^a","maxLength":3}"#,
            r#"{"type":"string","minLength":1,"format":"email"}"#,
            r#"{"type":"object","propertyNames":{}}"#,
            r#"{"type":"object","patternProperties":{}}"#,
            r#"{"type":"string","format":"binary"}"#,
            r#"{"type": "string", "format" : "binary"}"#,
            r#"{"format":{"type":"json_schema","json_schema":{"type":"string","format":"iri"}}}"#,
            r#"{"type":"string","description":"the given maxLength"}"#,
        ] {
            assert!(names(text), "{text}");
        }
        assert!(!names(
            r#"{"format":{"type":"json_schema","json_schema":{"type":"string"}}}"#
        ));
        assert!(!names(
            r#"{"type":"object","properties":{"format":{"type":"string"}}}"#
        ));
        assert!(!names(
            r#"{"type":"string","description":"what the box contains"}"#
        ));
        assert!(names(r#"{"type":"string","format":["email"]}"#));
        assert!(names(r#"{"type":"string","format":null}"#));
        assert!(!names(r#"{"type":"string","format":{}}"#));
    }
}
