//! What a call's parameter value may be, read from the tool's parameters schema: the JSON types it
//! takes, each under the part of the schema that types it, or a constant.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use serde_json::{json, Map, Value};

/// How deep `$ref`s and combinators are followed within one value.
const MAX_DEPTH: usize = 32;
const TOO_DEEP: &str = "references nested too deep";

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
/// the first part of the schema the options take more loosely than it does. A `$ref` beside a
/// `const` or `enum` reads its target whole instead: the targets being read so, and each one's
/// options once read.
#[derive(Default)]
struct Expanded<'a> {
    targets: HashSet<*const Value>,
    skipped: bool,
    loose: Option<&'static str>,
    reading: HashSet<*const Value>,
    whole: HashMap<*const Value, (Vec<ValueOption<'a>>, Option<&'static str>)>,
}

impl Expanded<'_> {
    fn loosely<'a>(&mut self, why: &'static str) -> Vec<ValueOption<'a>> {
        self.loose.get_or_insert(why);
        ValueOption::any()
    }
}

/// Whether `option` takes `value`: a literal by equal JSON, else by type, where a number takes
/// every integer and an integer every whole number.
fn admits(option: &ValueOption<'_>, value: &Value) -> bool {
    match option.source {
        Source::Literal(literal) => same_json(literal, value),
        Source::Schema(_) | Source::Any => match (option.kind, Kind::of(value)) {
            (taken, kind) if taken == kind => true,
            (Kind::Number, Kind::Integer) => true,
            (Kind::Integer, Kind::Number) => value.as_f64().is_some_and(|f| f.fract() == 0.0),
            _ => false,
        },
    }
}

/// JSON equality with `1` and `1.0` alike.
fn same_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            x.as_f64() == y.as_f64()
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same_json(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| same_json(v, w)))
        }
        _ => a == b,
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

    /// `target`'s options read apart from the rest of the value, once per target, so that every
    /// `$ref` to it beside a `const` or `enum` narrows all of them; a target met again while it is
    /// being read admits nothing there.
    fn whole(
        self,
        target: &'a Value,
        depth: usize,
        expanded: &mut Expanded<'a>,
    ) -> Vec<ValueOption<'a>> {
        let at = std::ptr::from_ref(target);
        if let Some((options, loose)) = expanded.whole.get(&at) {
            if let Some(why) = *loose {
                expanded.loose.get_or_insert(why);
            }
            return options.clone();
        }
        if !expanded.reading.insert(at) {
            expanded.skipped = true;
            return Vec::new();
        }
        let mut apart = Expanded {
            targets: HashSet::from([at]),
            reading: std::mem::take(&mut expanded.reading),
            whole: std::mem::take(&mut expanded.whole),
            ..Expanded::default()
        };
        let options = self.options_at(target, depth, &mut apart);
        apart.reading.remove(&at);
        expanded.reading = apart.reading;
        expanded.whole = apart.whole;
        expanded.skipped |= apart.skipped;
        if let Some(why) = apart.loose {
            expanded.loose.get_or_insert(why);
        }
        if apart.loose != Some(TOO_DEEP) {
            expanded.whole.insert(at, (options.clone(), apart.loose));
        }
        options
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
        expanded: &mut Expanded<'a>,
    ) -> Vec<ValueOption<'a>> {
        let schema = match schema {
            _ if depth > MAX_DEPTH => return expanded.loosely(TOO_DEEP),
            Value::Bool(false) => return Vec::new(),
            Value::Object(schema) => schema,
            Value::Bool(true) => return ValueOption::any(),
            _ => return expanded.loosely("a schema that is not an object"),
        };
        if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            let Some(target) = self.target(reference) else {
                return expanded.loosely("a $ref that does not resolve");
            };
            let members: Vec<&'a Value> = match (schema.get("const"), schema.get("enum")) {
                (Some(value), _) => vec![value],
                (None, Some(Value::Array(values))) => values.iter().collect(),
                _ => {
                    if !expanded.targets.insert(std::ptr::from_ref(target)) {
                        expanded.skipped = true;
                        return Vec::new();
                    }
                    return self.options_at(target, depth + 1, expanded);
                }
            };
            // The keywords beside a `$ref` hold too: keep the members the target takes, or the
            // target's options where it takes none.
            let allowed = self.whole(target, depth + 1, expanded);
            let kept: Vec<ValueOption<'a>> = members
                .into_iter()
                .filter(|value| allowed.iter().any(|option| admits(option, value)))
                .map(ValueOption::literal)
                .collect();
            return if kept.is_empty() { allowed } else { kept };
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
    fn sibling_const_and_enum_beside_ref_intersect_and_reuse_targets_across_anyof() {
        let literals = |schema: &Value, prop: &str| -> Vec<Value> {
            Root(schema)
                .options(&schema["properties"][prop])
                .into_iter()
                .filter_map(|o| match o.source {
                    Source::Literal(v) => Some(v.clone()),
                    _ => None,
                })
                .collect()
        };
        let schema = json!({
            "$defs": {
                "S": {"enum": ["a", "b"]},
                "Alias": {"$ref": "#/$defs/S"},
                "Ok": {"const": "ok"},
                "Str": {"type": "string"},
                "Any": {},
                "Int": {"type": "integer"},
                "AllOf": {"type": "string", "allOf": [{"minLength": 1}, {"maxLength": 32}]},
                "One": {"enum": [1]},
                "T": {"anyOf": [{"$ref": "#/$defs/T", "const": "a"}, {"const": "a"}]},
                "Loop": {"$ref": "#/$defs/Loop"},
            },
            "properties": {
                "both": {"anyOf": [
                    {"$ref": "#/$defs/S", "const": "a"},
                    {"$ref": "#/$defs/S", "const": "b"},
                ]},
                "both_alias": {"anyOf": [
                    {"$ref": "#/$defs/Alias", "const": "a"},
                    {"$ref": "#/$defs/S", "const": "b"},
                ]},
                "narrow_const": {"$ref": "#/$defs/Ok", "enum": ["ok", "bad"]},
                "contradict_const": {"$ref": "#/$defs/Ok", "const": "bad"},
                "wrong_type_enum": {"$ref": "#/$defs/Str", "enum": [1, "ok"]},
                "any_num": {"$ref": "#/$defs/Any", "enum": [1, "one"]},
                "int_num": {"$ref": "#/$defs/Int", "enum": [1, 1.5, 2.0]},
                "allof_const": {"$ref": "#/$defs/AllOf", "const": "<｜DSML｜note>"},
                "num_literal": {"$ref": "#/$defs/One", "const": 1.0},
                "self_filtered": {"$ref": "#/$defs/T", "const": "a"},
                "self_cycle": {"$ref": "#/$defs/Loop", "const": "a"},
            },
        });
        assert_eq!(literals(&schema, "both"), vec![json!("a"), json!("b")]);
        assert_eq!(
            literals(&schema, "both_alias"),
            vec![json!("a"), json!("b")]
        );
        assert_eq!(literals(&schema, "narrow_const"), vec![json!("ok")]);
        assert_eq!(literals(&schema, "contradict_const"), vec![json!("ok")]);
        assert_eq!(literals(&schema, "wrong_type_enum"), vec![json!("ok")]);
        assert_eq!(literals(&schema, "any_num"), vec![json!(1), json!("one")]);
        assert_eq!(literals(&schema, "int_num"), vec![json!(1), json!(2.0)]);
        let (opts, loose) = Root(&schema).options_loosely(&schema["properties"]["allof_const"]);
        assert!(loose.is_some());
        assert_eq!(opts.len(), 1);
        assert!(matches!(opts[0].source, Source::Literal(v) if v == "<｜DSML｜note>"));
        assert_eq!(literals(&schema, "num_literal"), vec![json!(1.0)]);
        let (opts, loose) = Root(&schema).options_loosely(&schema["properties"]["self_filtered"]);
        assert_eq!(loose, None);
        assert!(
            matches!(opts.as_slice(), [only] if matches!(only.source, Source::Literal(v) if v == "a"))
        );
        let cycle: Vec<Kind> = Root(&schema)
            .options(&schema["properties"]["self_cycle"])
            .into_iter()
            .map(|option| option.kind)
            .collect();
        assert_eq!(
            cycle,
            Kind::ALL.to_vec(),
            "a $ref that leads only back into itself"
        );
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
        assert!(drop_uncompiled_patterns(&mut schema));
        assert!(schema["properties"]["a"].get("pattern").is_none());
        assert_eq!(schema["properties"]["b"]["pattern"], "^b$");
    }
}
