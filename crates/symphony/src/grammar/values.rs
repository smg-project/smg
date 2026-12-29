//! What a call's parameter value may be, read from the tool's parameters schema: the JSON types it
//! takes, each under the part of the schema that types it, or a constant.

use std::{borrow::Cow, collections::HashSet};

use serde_json::{json, Map, Value};

/// How deep `$ref`s and combinators are followed within one value.
const MAX_DEPTH: usize = 32;

pub(super) static ANY: Value = Value::Bool(true);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

impl Kind {
    /// The types of JSON values; an integer is a number.
    const ALL: [Self; 6] = [
        Self::String,
        Self::Number,
        Self::Boolean,
        Self::Null,
        Self::Object,
        Self::Array,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::String => "string",
            Self::Integer => "integer",
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::Null => "null",
            Self::Object => "object",
            Self::Array => "array",
        }
    }

    pub(super) fn any_schema(self) -> Value {
        match self {
            Self::Object => json!({"type": "object", "additionalProperties": true}),
            Self::Array => json!({"type": "array", "items": true}),
            kind => json!({"type": kind.name()}),
        }
    }

    pub(super) fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        let starts = |prefixes: &[&str]| prefixes.iter().any(|prefix| name.starts_with(prefix));
        Some(match name.as_str() {
            "string" | "str" | "text" | "varchar" | "char" | "enum" => Self::String,
            "integer" | "int" => Self::Integer,
            "number" | "float" | "double" => Self::Number,
            "boolean" | "bool" | "binary" => Self::Boolean,
            "object" | "dict" | "map" => Self::Object,
            "array" | "arr" | "list" | "sequence" => Self::Array,
            "null" => Self::Null,
            _ if starts(&["int", "uint", "long", "short", "unsigned"]) => Self::Integer,
            _ if starts(&["num", "float"]) => Self::Number,
            _ if starts(&["dict"]) => Self::Object,
            _ if starts(&["list"]) => Self::Array,
            _ => return None,
        })
    }

    fn of(value: &Value) -> Self {
        match value {
            Value::String(_) => Self::String,
            Value::Number(number) if number.is_f64() => Self::Number,
            Value::Number(_) => Self::Integer,
            Value::Bool(_) => Self::Boolean,
            Value::Null => Self::Null,
            Value::Object(_) => Self::Object,
            Value::Array(_) => Self::Array,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct ValueOption<'a> {
    pub(super) kind: Kind,
    pub(super) source: Source<'a>,
}

#[derive(Clone, Debug)]
pub(super) enum Source<'a> {
    Schema(&'a Map<String, Value>),
    Literal(&'a Value),
    Any,
}

impl<'a> ValueOption<'a> {
    fn typed(schema: &'a Map<String, Value>, kind: Kind) -> Self {
        Self {
            kind,
            source: Source::Schema(schema),
        }
    }

    fn literal(value: &'a Value) -> Self {
        Self {
            kind: Kind::of(value),
            source: Source::Literal(value),
        }
    }

    fn any() -> Vec<Self> {
        Kind::ALL
            .into_iter()
            .map(|kind| Self {
                kind,
                source: Source::Any,
            })
            .collect()
    }
}

pub(super) fn narrowed(schema: &Map<String, Value>, kind: Kind) -> Cow<'_, Map<String, Value>> {
    if schema.get("type").and_then(Value::as_str) == Some(kind.name()) {
        Cow::Borrowed(schema)
    } else {
        let mut schema = schema.clone();
        schema.insert("type".to_string(), Value::String(kind.name().to_string()));
        Cow::Owned(schema)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Root<'a>(pub(super) &'a Value);

/// The reference targets one value's options expanded, whether one was skipped as expanded, and
/// the first part of the schema the options take more loosely than it does.
#[derive(Default)]
struct Expanded {
    targets: HashSet<*const Value>,
    skipped: bool,
    loose: Option<&'static str>,
}

impl Expanded {
    fn loosely<'a>(&mut self, why: &'static str) -> Vec<ValueOption<'a>> {
        self.loose.get_or_insert(why);
        ValueOption::any()
    }
}

const DESCRIBING: [&str; 13] = [
    "title",
    "description",
    "examples",
    "default",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "$schema",
    "$id",
    "$anchor",
    "$defs",
    "definitions",
];

impl<'a> Root<'a> {
    pub(super) fn resolved(self) -> &'a Value {
        let mut schema = self.0;
        for _ in 0..=MAX_DEPTH {
            if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
                match self.target(reference) {
                    Some(target) => schema = target,
                    None => return &ANY,
                }
                continue;
            }
            match schema
                .get("allOf")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
            {
                Some([only]) => schema = only,
                _ => return schema,
            }
        }
        &ANY
    }

    fn target(self, reference: &str) -> Option<&'a Value> {
        self.0.pointer(reference.strip_prefix('#')?)
    }

    pub(super) fn options(self, schema: &'a Value) -> Vec<ValueOption<'a>> {
        self.options_loosely(schema).0
    }

    pub(super) fn options_loosely(
        self,
        schema: &'a Value,
    ) -> (Vec<ValueOption<'a>>, Option<&'static str>) {
        let mut expanded = Expanded::default();
        let mut options = self.options_at(schema, 0, &mut expanded);
        if options.is_empty() && expanded.skipped {
            options = expanded.loosely("references that lead only back into the value");
        }
        let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
        if nullable && !options.iter().any(|option| option.kind == Kind::Null) {
            options.push(ValueOption {
                kind: Kind::Null,
                source: Source::Any,
            });
        }
        (options, expanded.loose)
    }

    fn options_at(
        self,
        schema: &'a Value,
        depth: usize,
        expanded: &mut Expanded,
    ) -> Vec<ValueOption<'a>> {
        let schema = match schema {
            _ if depth > MAX_DEPTH => return expanded.loosely("references nested too deep"),
            Value::Bool(false) => return Vec::new(),
            Value::Object(schema) => schema,
            Value::Bool(true) => return ValueOption::any(),
            _ => return expanded.loosely("a schema that is not an object"),
        };
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            let Some(target) = self.target(reference) else {
                return expanded.loosely("a $ref that does not resolve");
            };
            if !expanded.targets.insert(std::ptr::from_ref(target)) {
                expanded.skipped = true;
                return Vec::new();
            }
            return self.options_at(target, depth + 1, expanded);
        }
        if let Some(value) = schema.get("const") {
            return vec![ValueOption::literal(value)];
        }
        if let Some(values) = schema.get("enum").and_then(Value::as_array) {
            return values.iter().map(ValueOption::literal).collect();
        }
        if let Some(branches) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)
        {
            return branches
                .iter()
                .flat_map(|branch| self.options_at(branch, depth + 1, expanded))
                .collect();
        }
        if let Some(all) = schema.get("allOf").and_then(Value::as_array) {
            return match all.as_slice() {
                [only] => self.options_at(only, depth + 1, expanded),
                _ => expanded.loosely("an allOf of several schemas"),
            };
        }
        // A type name that names no JSON type takes any value: the call stays writable, a
        // required parameter of it included. `any` says just that.
        let every = |name: &str| name.trim().eq_ignore_ascii_case("any");
        match schema.get("type") {
            Some(Value::String(name)) => match Kind::parse(name) {
                Some(kind) => vec![ValueOption::typed(schema, kind)],
                None if every(name) => ValueOption::any(),
                None => expanded.loosely("a type name that names no JSON type"),
            },
            Some(Value::Array(names)) => {
                let kinds: Option<Vec<Kind>> = names
                    .iter()
                    .map(|name| name.as_str().and_then(Kind::parse))
                    .collect();
                match kinds {
                    Some(kinds) => kinds
                        .into_iter()
                        .map(|kind| ValueOption::typed(schema, kind))
                        .collect(),
                    None if names.iter().filter_map(Value::as_str).any(every) => ValueOption::any(),
                    None => expanded.loosely("a type name that names no JSON type"),
                }
            }
            Some(_) => expanded.loosely("a type that is not a name"),
            None if schema.contains_key("properties")
                || schema.contains_key("additionalProperties") =>
            {
                vec![ValueOption::typed(schema, Kind::Object)]
            }
            None if schema.contains_key("items") => vec![ValueOption::typed(schema, Kind::Array)],
            None if schema
                .keys()
                .all(|key| DESCRIBING.contains(&key.as_str()) || key == "nullable") =>
            {
                ValueOption::any()
            }
            None => expanded.loosely("keywords without a type"),
        }
    }
}

/// Whether xgrammar's regex converter compiles `pattern`, as far as its syntax tells: no
/// lookaround, no group modifier other than `(?:`, no backreference, no Unicode property and no
/// word boundary. xgrammar refuses those (lookahead and `\p` fail the whole structural tag on
/// 0.2.3 and 0.2.8), so a pattern holding one is left out and the value it types is free text.
pub(super) fn compiles(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('p' | 'P' | 'b' | 'B' | 'k' | '1'..='9') | None => return false,
                Some(_) => {}
            },
            '(' if chars.peek() == Some(&'?') => {
                chars.next();
                if chars.next() != Some(':') {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Whether xgrammar compiles `schema`, which stands in `root`, as far as each keyword's value tells.
/// `seen` are the references already followed: xgrammar reads a definition only where one names it.
pub(super) fn schema_compiles<'a>(
    schema: &'a Value,
    root: &'a Value,
    seen: &mut Vec<&'a str>,
) -> bool {
    const TYPES: [&str; 7] = [
        "string", "integer", "number", "boolean", "null", "object", "array",
    ];
    const INT32: f64 = 2_147_483_647.0;
    const INT64: f64 = 9.2e18;
    let Value::Object(map) = schema else {
        return schema == &ANY;
    };
    let known = |name: &Value| name.as_str().is_some_and(|name| TYPES.contains(&name));
    let typed = |wanted: &str| match map.get("type") {
        Some(Value::Array(names)) => names.iter().any(|name| name == wanted),
        name => name.is_some_and(|name| name == wanted),
    };
    let counts = |count: &Value, most: f64| {
        count
            .as_f64()
            .is_some_and(|count| count.fract() == 0.0 && (0.0..=most).contains(&count))
    };
    // Beyond the listed ones it takes an item or property only where another keyword allows more.
    let fits = |least: &Value, listed: &str, more: &[&str]| {
        let listed = match map.get(listed) {
            Some(Value::Array(items)) => items.len(),
            Some(Value::Object(properties)) => properties.len(),
            _ => 0,
        };
        let more = more.iter().any(|key| {
            map.get(*key)
                .is_some_and(|more| more != &Value::Bool(false))
        });
        counts(least, if more { INT32 } else { listed as f64 })
    };
    map.iter().all(|(key, value)| match (key.as_str(), value) {
        ("type", Value::Array(names)) => names.iter().all(known),
        ("type", name) => known(name),
        ("enum", values) => values.as_array().is_some_and(|values| !values.is_empty()),
        ("pattern", pattern) => pattern.as_str().is_some_and(compiles),
        // Before 0.2.9 it follows a reference through objects alone, and undoes no `~1`.
        ("$ref", target) => target.as_str().is_some_and(|target| {
            if seen.contains(&target) {
                return true;
            }
            seen.push(target);
            let mut steps = target.split('/');
            steps.next() == Some("#")
                && steps
                    .try_fold(root, |at, step| at.get(step))
                    .is_some_and(|schema| schema_compiles(schema, root, seen))
        }),
        // Its integers have 64 bits, signed, and so do their bounds.
        ("minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum", bound) => {
            bound.as_i64().is_some()
                || bound.as_f64().is_some_and(|bound| {
                    !typed("integer") || bound.fract() == 0.0 && bound.abs() < INT64
                })
        }
        ("minLength" | "maxProperties", count) => counts(count, INT32),
        ("maxLength" | "maxItems", count) => counts(count, INT64),
        ("minItems", least) => fits(least, "prefixItems", &["items", "unevaluatedItems"]),
        ("minProperties", least) => fits(
            least,
            "properties",
            &[
                "additionalProperties",
                "patternProperties",
                "propertyNames",
                "unevaluatedProperties",
            ],
        ),
        ("required", names) => names.is_array() || map.contains_key("type") && !typed("object"),
        ("propertyNames", schema) => schema.is_object() && schema_compiles(schema, root, seen),
        (
            "items" | "additionalProperties" | "unevaluatedItems" | "unevaluatedProperties",
            schema,
        ) => schema.is_boolean() || schema_compiles(schema, root, seen),
        ("patternProperties", schemas) => schemas.as_object().is_some_and(|schemas| {
            schemas
                .iter()
                .all(|(pattern, schema)| compiles(pattern) && schema_compiles(schema, root, seen))
        }),
        ("anyOf" | "oneOf" | "allOf" | "prefixItems", schemas) => {
            schemas.as_array().is_some_and(|schemas| {
                schemas
                    .iter()
                    .all(|schema| schema_compiles(schema, root, seen))
            })
        }
        ("properties", schemas) => schemas.as_object().is_some_and(|schemas| {
            schemas
                .values()
                .all(|schema| schema_compiles(schema, root, seen))
        }),
        _ => true,
    })
}

/// `schema` without the `pattern`s xgrammar does not compile ([`compiles`]), at every depth;
/// whether it held one.
pub(super) fn drop_uncompiled_patterns(schema: &mut Value) -> bool {
    const VALUES: [&str; 4] = ["const", "enum", "default", "examples"];
    let mut changed = false;
    match schema {
        Value::Object(map) => {
            if map
                .get("pattern")
                .and_then(Value::as_str)
                .is_some_and(|pattern| !compiles(pattern))
            {
                map.remove("pattern");
                changed = true;
            }
            for (key, member) in map.iter_mut() {
                if !VALUES.contains(&key.as_str()) {
                    changed |= drop_uncompiled_patterns(member);
                }
            }
        }
        Value::Array(members) => {
            for member in members {
                changed |= drop_uncompiled_patterns(member);
            }
        }
        _ => {}
    }
    changed
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn kinds(schema: &Value) -> Vec<Kind> {
        Root(schema)
            .options(schema)
            .into_iter()
            .map(|option| option.kind)
            .collect()
    }

    fn compiles_whole(schema: &Value) -> bool {
        schema_compiles(schema, schema, &mut Vec::new())
    }

    #[test]
    fn unknown_types_widen_while_known_types_stay_narrow() {
        let all = Kind::ALL.to_vec();
        assert_eq!(kinds(&json!({"type": "tuple"})), all);
        assert_eq!(kinds(&json!({"type": ["string", "tuple"]})), all);
        assert_eq!(
            kinds(&json!({"type": ["string", "null"]})),
            [Kind::String, Kind::Null]
        );
        assert_eq!(kinds(&json!({"type": "int64"})), [Kind::Integer]);
        assert_eq!(kinds(&json!({"type": "Dict[str, int]"})), [Kind::Object]);
    }

    #[test]
    fn references_expand_once_and_unions_split() {
        let schema = json!({"$defs": {"Unit": {"enum": ["c", "f"]}},
            "properties": {"u": {"anyOf": [
                {"$ref": "#/$defs/Unit"}, {"$ref": "#/$defs/Unit"}]}}});
        let options = Root(&schema).options(&schema["properties"]["u"]);
        assert_eq!(options.len(), 2);
        assert!(matches!(options[0].source, Source::Literal(_)));
        let cyclic = json!({"$defs": {"A": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"});
        assert_eq!(kinds(&cyclic), Kind::ALL.to_vec());
    }

    #[test]
    fn patterns_xgrammar_refuses_are_told_apart() {
        for pattern in [r"^[A-Z]{3}$", r"(?:ab)+\d"] {
            assert!(compiles(pattern), "{pattern}");
        }
        for pattern in [r"^(?!\s*$).+$", r"^\p{L}+$", r"(a)\1", r"\bword\b"] {
            assert!(!compiles(pattern), "{pattern}");
        }
        let mut schema = json!({"type": "object", "properties": {
            "a": {"type": "string", "pattern": r"^(?!x)"},
            "b": {"type": "string", "pattern": "^b$"}
        }});
        assert!(!compiles_whole(&schema));
        assert!(drop_uncompiled_patterns(&mut schema));
        assert!(schema["properties"]["a"].get("pattern").is_none());
        assert_eq!(schema["properties"]["b"]["pattern"], "^b$");
        assert!(compiles_whole(&schema));
    }

    #[test]
    fn schemas_xgrammar_refuses_are_told_apart() {
        let holds = |property: Value| {
            let schema = json!({"type": "object", "properties": {"x": property},
                "$defs": {"unit": {"enum": ["C", "F"]}, "bad": {"enum": []}},
                "additionalProperties": false});
            compiles_whole(&schema)
        };
        for property in [
            json!({}),
            json!({"type": ["string", "null"], "pattern": "^a$"}),
            json!({"type": "integer", "minimum": i64::MIN, "maximum": i64::MAX}),
            json!({"type": "number", "maximum": f32::MAX}),
            json!({"type": "array", "items": {"$ref": "#/$defs/unit"}}),
            json!({"type": "array", "prefixItems": [{"type": "null"}], "items": false}),
            json!({"anyOf": [{"$ref": "#"}, {"const": {"type": "any"}}]}),
            json!({"type": ["number", "null"], "minimum": 0.5}),
            json!({"type": "array", "items": {}, "minItems": 1}),
            json!({"type": "array", "prefixItems": [{}, {}], "minItems": 2, "maxItems": 2}),
            json!({"type": "string", "maxLength": u32::MAX, "required": true}),
            json!({"type": "object", "additionalProperties": true, "minProperties": 1}),
        ] {
            assert!(holds(property.clone()), "{property}");
        }
        for property in [
            json!(false),
            json!({"type": "any"}),
            json!({"enum": []}),
            json!({"type": "integer", "maximum": u64::MAX}),
            json!({"type": "array", "items": [{"type": "string"}]}),
            json!({"type": "object", "patternProperties": {r"^\p{L}+$": {}}}),
            json!({"anyOf": [{"$ref": "#/$defs/none"}]}),
            json!({"$ref": "#/$defs/bad"}),
            json!({"$ref": "#/$defs/unit/enum/0"}),
            json!({"type": "number", "minimum": 0, "exclusiveMinimum": true}),
            json!({"type": ["integer", "null"], "minimum": 0.5}),
            json!({"type": "string", "minLength": null}),
            json!({"type": "string", "minLength": 2_147_483_648_u32}),
            json!({"type": "array", "minItems": 1}),
            json!({"type": "array", "minItems": 1, "items": false}),
            json!({"type": "object", "minProperties": 1}),
            json!({"type": "object", "propertyNames": true}),
            json!({"type": "object", "required": null}),
        ] {
            assert!(!holds(property.clone()), "{property}");
        }
    }
}
