//! Template validation from transformers' `response_templates.py`. See [`read_response_template`]
//! and [`load_response_template`] for the two levels of support.

use std::{cmp::Reverse, collections::HashSet, sync::Arc};

use serde_json::{Map, Value};

use crate::{
    content_parsers::{self, Content, ContentParser},
    error::{LoadError, Unsupported},
    py,
    pyre::{Pattern, Regex, Role},
};

/// An open, close or start anchor. Literals have no `regex`. A pattern the matcher
/// cannot run has no `pattern`. For literals, `texts` follows match order (longest
/// first) and `can_extend` marks a strict prefix among them.
#[derive(Debug)]
pub(crate) struct Delimiter {
    pub(crate) regex: Option<Regex>,
    pub(crate) pattern: Option<Pattern>,
    pub(crate) literals: bool,
    #[cfg(feature = "symphony")]
    pub(crate) texts: Vec<String>,
    pub(crate) can_extend: bool,
}

impl Delimiter {
    pub(crate) fn group_names(&self) -> impl Iterator<Item = &str> {
        self.regex.iter().flat_map(Regex::group_names)
    }
}

#[derive(Debug)]
pub(crate) struct ResponseTemplateField {
    pub(crate) name: String,
    pub(crate) open: Option<Delimiter>,
    pub(crate) close: Option<Delimiter>,
    pub(crate) content: Content,
    pub(crate) repeats: bool,
    pub(crate) join: Option<String>,
    pub(crate) optional: bool,
    pub(crate) transform: Option<Value>,
    pub(crate) transform_each: bool,
}

#[derive(Debug)]
pub(crate) struct Template {
    pub(crate) defaults: Map<String, Value>,
    pub(crate) fields: Vec<ResponseTemplateField>,
    pub(crate) implicit: Option<usize>,
    pub(crate) start_anchor: Delimiter,
    unsupported: Option<LoadError>,
}

/// transformers: `ResponseTemplate`, a loaded template. Cheap to clone.
#[derive(Debug, Clone)]
pub struct ResponseTemplate(pub(crate) Arc<Template>);

impl ResponseTemplate {
    /// Suffix after the last start anchor, or all `text` if [`Self::last_anchor_end`] is `None`.
    pub fn truncate_past_last_anchor<'a>(&self, text: &'a str) -> &'a str {
        &text[self.last_anchor_end(text).unwrap_or(0)..]
    }

    /// Byte offset after the last start anchor, including `text.len()` for a final anchor.
    /// Returns `None` if no anchor matched or the matcher cannot run the anchor pattern
    /// (see [`Self::unsupported`]).
    pub fn last_anchor_end(&self, text: &str) -> Option<usize> {
        let anchor = self.0.start_anchor.pattern.as_ref()?;
        anchor.finditer(text).last().map(|m| m.end)
    }

    /// The first `LoadError::Unsupported` preventing parsing, or `None` if the template runs.
    /// [`load_response_template`] guarantees `None`. [`read_response_template`] may not.
    pub fn unsupported(&self) -> Option<&LoadError> {
        self.0.unsupported.as_ref()
    }
}

fn invalid(scope: &str, message: impl Into<String>) -> LoadError {
    LoadError::Invalid {
        scope: scope.to_owned(),
        message: message.into(),
    }
}

fn unsupported(scope: &str, feature: Unsupported) -> LoadError {
    LoadError::Unsupported {
        scope: scope.to_owned(),
        feature,
    }
}

fn refuse(refusal: &mut Option<LoadError>, scope: &str, feature: Unsupported) {
    refusal.get_or_insert_with(|| unsupported(scope, feature));
}

fn compile_anchor(
    scope: &str,
    spec: &Map<String, Value>,
    literal_key: &str,
    pattern_key: &str,
    role: Role,
    refusal: &mut Option<LoadError>,
) -> Result<Option<Delimiter>, LoadError> {
    if spec.contains_key(literal_key) && spec.contains_key(pattern_key) {
        return Err(invalid(
            scope,
            format!("cannot specify both '{literal_key}' and '{pattern_key}'"),
        ));
    }
    if let Some(raw) = spec.get(literal_key) {
        return literal_delimiter(scope, literal_key, raw).map(Some);
    }
    let Some(raw) = spec.get(pattern_key) else {
        return Ok(None);
    };
    pattern_delimiter(scope, pattern_key, raw, role, refusal).map(Some)
}

fn literal_delimiter(scope: &str, literal_key: &str, raw: &Value) -> Result<Delimiter, LoadError> {
    let mut literals: Vec<String> = Vec::new();
    match raw {
        Value::String(s) => literals.push(s.clone()),
        Value::Array(items) if items.is_empty() => {
            return Err(invalid(
                scope,
                format!("'{literal_key}' list must contain at least one literal"),
            ));
        }
        Value::Array(items) => {
            let mut seen = HashSet::new();
            for item in items {
                let Value::String(s) = item else {
                    return Err(invalid(
                        scope,
                        format!("'{literal_key}' list must contain only strings"),
                    ));
                };
                if seen.insert(s.as_str()) {
                    literals.push(s.clone());
                }
            }
        }
        other => {
            return Err(invalid(
                scope,
                format!(
                    "'{literal_key}' must be a string or list of strings, got {}",
                    py::type_name(other)
                ),
            ))
        }
    }
    if literals.iter().any(String::is_empty) {
        return Err(invalid(
            scope,
            format!("'{literal_key}' literals cannot be empty strings"),
        ));
    }
    // After deduplication and sorting, a strict prefix must also prefix its neighbor.
    let mut sorted: Vec<&str> = literals.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let can_extend = sorted.windows(2).any(|pair| pair[1].starts_with(pair[0]));
    // Longest first (in characters, stable), as transformers sorts them.
    literals.sort_by_key(|s| Reverse(s.chars().count()));
    Ok(Delimiter {
        regex: None,
        pattern: Some(Pattern::literals(&literals)),
        literals: true,
        #[cfg(feature = "symphony")]
        texts: literals,
        can_extend,
    })
}

/// An unreadable pattern fails the read. A matcher limitation goes in `refusal`.
fn pattern_delimiter(
    scope: &str,
    pattern_key: &str,
    raw: &Value,
    role: Role,
    refusal: &mut Option<LoadError>,
) -> Result<Delimiter, LoadError> {
    let Value::String(source) = raw else {
        return Err(invalid(
            scope,
            format!("invalid {pattern_key} regex: not a string"),
        ));
    };
    let regex =
        Regex::parse(source).map_err(|e| unsupported(scope, Unsupported::Regex(e.to_string())))?;
    let pattern = Pattern::compile(&regex, role)
        .map_err(|feature| refuse(refusal, scope, feature))
        .ok();
    Ok(Delimiter {
        regex: Some(regex),
        pattern,
        literals: false,
        #[cfg(feature = "symphony")]
        texts: Vec::new(),
        can_extend: false,
    })
}

fn validate_template_shape(spec: &Value) -> Result<&Map<String, Value>, LoadError> {
    let scope = "response_template";
    let Value::Object(spec) = spec else {
        return Err(invalid(
            scope,
            format!(
                "response_template must be a dict, got {}",
                py::type_name(spec)
            ),
        ));
    };
    if spec.get("version").is_some_and(|v| !py::equals_one(v)) {
        return Err(invalid(scope, "Unsupported response_template version"));
    }
    let allowed = [
        "version",
        "defaults",
        "fields",
        "start_anchor",
        "start_anchor_pattern",
    ];
    if let Some(key) = spec.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(invalid(
            scope,
            format!("Unknown keys in response_template: {key:?}"),
        ));
    }
    if spec.get("defaults").is_some_and(|d| !d.is_object()) {
        return Err(invalid(scope, "response_template.defaults must be a dict"));
    }
    match spec.get("fields") {
        Some(Value::Object(fields)) if !fields.is_empty() => Ok(spec),
        _ => Err(invalid(
            scope,
            "response_template.fields must be a non-empty dict",
        )),
    }
}

const ALLOWED_FIELD_KEYS: [&str; 11] = [
    "open",
    "open_pattern",
    "close",
    "close_pattern",
    "content",
    "content_args",
    "repeats",
    "join",
    "optional",
    "transform",
    "transform_each",
];

fn build_field(
    name: &str,
    field: &Value,
    refusal: &mut Option<LoadError>,
) -> Result<ResponseTemplateField, LoadError> {
    let scope = format!("Field '{name}'");
    let Value::Object(field) = field else {
        return Err(invalid(&scope, format!("{scope} must be a dict")));
    };
    if let Some(key) = field
        .keys()
        .find(|k| !ALLOWED_FIELD_KEYS.contains(&k.as_str()))
    {
        return Err(invalid(&scope, format!("unknown keys [{key:?}]")));
    }
    let parser = field_content_parser(&scope, field)?;
    let open = compile_anchor(
        &scope,
        field,
        "open",
        "open_pattern",
        Role::Delimiter,
        refusal,
    )?;
    let close = compile_anchor(
        &scope,
        field,
        "close",
        "close_pattern",
        Role::Delimiter,
        refusal,
    )?;
    let repeats = field.get("repeats").is_some_and(py::truthy);
    let join = field_join(&scope, field, repeats)?;
    let (transform, transform_each) = field_transform(&scope, field, [&open, &close])?;
    // transformers reads `content_args` only while parsing.
    let content = Content::new(parser, field.get("content_args")).unwrap_or_else(|feature| {
        refuse(refusal, &scope, feature);
        Content::plain(parser)
    });
    let nullable = |d: &Option<Delimiter>| {
        d.as_ref()
            .and_then(|d| d.pattern.as_ref())
            .is_some_and(Pattern::nullable)
    };
    if nullable(&open) && nullable(&close) {
        refuse(refusal, &scope, Unsupported::EmptyMatch);
    }
    if transform
        .as_ref()
        .is_some_and(|t| content_parsers::shares_values(t, transform_each, parser))
    {
        refuse(refusal, &scope, Unsupported::SharedValue);
    }
    Ok(ResponseTemplateField {
        name: name.to_owned(),
        open,
        close,
        content,
        repeats,
        join,
        optional: field.get("optional").is_none_or(py::truthy),
        transform,
        transform_each,
    })
}

/// The field's `content` parser, by name; text when none is given.
fn field_content_parser(
    scope: &str,
    field: &Map<String, Value>,
) -> Result<ContentParser, LoadError> {
    match field.get("content") {
        None => Ok(ContentParser::Text),
        Some(Value::String(s)) => ContentParser::from_name(s)
            .ok_or_else(|| invalid(scope, format!("unknown content parser '{s}'"))),
        Some(other) => Err(invalid(scope, format!("unknown content parser {other}"))),
    }
}

fn field_join(
    scope: &str,
    field: &Map<String, Value>,
    repeats: bool,
) -> Result<Option<String>, LoadError> {
    let join = match field.get("join") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(invalid(
                scope,
                format!("'join' must be a string, got {}", py::type_name(other)),
            ))
        }
    };
    if join.is_some() && !repeats {
        return Err(invalid(scope, "'join' requires 'repeats': true"));
    }
    Ok(join)
}

/// Named delimiter captures can reach the output only through a transform.
fn field_transform(
    scope: &str,
    field: &Map<String, Value>,
    delimiters: [&Option<Delimiter>; 2],
) -> Result<(Option<Value>, bool), LoadError> {
    let transform = field.get("transform").filter(|t| !t.is_null()).cloned();
    let transform_each = match field.get("transform_each") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(invalid(
                scope,
                format!(
                    "transform_each must be a bool, got {}",
                    py::type_name(other)
                ),
            ))
        }
    };
    if transform_each && transform.is_none() {
        return Err(invalid(
            scope,
            "transform_each is set but no transform was provided",
        ));
    }
    match &transform {
        Some(transform) => content_parsers::validate_transform_strings(scope, transform)?,
        None => {
            let mut delimiters = delimiters.into_iter().flatten();
            if delimiters.any(|d| d.group_names().next().is_some()) {
                return Err(invalid(
                    scope,
                    "open_pattern/close_pattern declares named group(s), but the field has no 'transform'",
                ));
            }
        }
    }
    Ok((transform, transform_each))
}

/// Like [`read_response_template`], but also rejects templates the parser cannot
/// reproduce exactly, returning [`ResponseTemplate::unsupported`]'s error.
pub fn load_response_template(spec: &Value) -> Result<ResponseTemplate, LoadError> {
    let template = read_response_template(spec)?;
    match template.unsupported() {
        Some(refusal) => Err(refusal.clone()),
        None => Ok(template),
    }
}

/// Validates like transformers' `load_response_template`, reading patterns as Python's
/// `regex` module does. Returns `LoadError::Invalid` for templates transformers rejects
/// and `LoadError::Unsupported` for unreadable regex constructs (see README).
/// A successful read may still leave the parser unable to run the template.
/// See [`ResponseTemplate::unsupported`].
pub fn read_response_template(spec: &Value) -> Result<ResponseTemplate, LoadError> {
    let spec = validate_template_shape(spec)?;
    let mut refusal = None;
    let fields = spec
        .get("fields")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(name, raw)| build_field(name, raw, &mut refusal))
        .collect::<Result<Vec<_>, _>>()?;
    let implicit: Vec<&str> = fields
        .iter()
        .filter(|f| f.open.is_none())
        .map(|f| f.name.as_str())
        .collect();
    if implicit.len() > 1 {
        return Err(invalid(
            "response_template",
            format!(
                "At most one field may omit 'open'/'open_pattern'. Found: {}",
                implicit.join(", ")
            ),
        ));
    }
    let scope = "response_template";
    let start_anchor = compile_anchor(
        scope,
        spec,
        "start_anchor",
        "start_anchor_pattern",
        Role::Finditer,
        &mut refusal,
    )?
    .ok_or_else(|| {
        invalid(
            scope,
            "response_template must define 'start_anchor' or 'start_anchor_pattern'.",
        )
    })?;
    let defaults = spec
        .get("defaults")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    // For repeats without `join`, transformers appends to a list default in place across parses.
    if fields.iter().any(|f| {
        f.repeats && f.join.is_none() && defaults.get(&f.name).is_some_and(Value::is_array)
    }) {
        refuse(&mut refusal, scope, Unsupported::SharedValue);
    }
    let implicit = fields.iter().position(|f| f.open.is_none());
    Ok(ResponseTemplate(Arc::new(Template {
        defaults,
        fields,
        implicit,
        start_anchor,
        unsupported: refusal,
    })))
}
