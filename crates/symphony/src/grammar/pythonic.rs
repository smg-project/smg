//! Python calls written from the table's markers: Olmo 3's one call per line, LFM2.5's Python list,
//! and Llama 4's list alone in the turn with no marker around it.

use std::{collections::HashSet, sync::Arc};

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    repeated,
    schema::{
        alternatives, joined, joined_nodes, keyword, shape, takes_alternatives, Definitions,
        Required, NODES,
    },
    words, Bound, CallMarkers, Count, Grammar, Tag,
};
use crate::{
    format::Whitespace,
    pythonic::{Dialect, Framing, Values},
};

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    dialect: Dialect,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let (open, between, close) = framing(dialect.framing);
    count.triggered(
        vec![markers.call_open.to_string()],
        vec![Tag::new(
            format!("{}{open}", markers.call_open),
            calls_joined(dialect, tools, count, between),
            format!("{close}{}", markers.call_close),
        )],
    )
}

pub(super) fn list_alone(dialect: Dialect, tools: &[&Tool], count: Count<'_>) -> Grammar {
    let (open, between, close) = framing(dialect.framing);
    let list = Grammar::Sequence(vec![
        Grammar::ConstString(open.to_string()),
        calls_joined(dialect, tools, count, between),
        Grammar::ConstString(count.end(close)),
    ]);
    or_prose(list, count, r"\s*[^\s\[]", None)
}

/// Prose must start with neither bracket, since a dict alone reads as a call, and hold no `marker`,
/// since the reader takes the calls behind one wherever it stands.
pub(super) fn dicts_alone(tools: &[&Tool], count: Count<'_>, marker: Option<&str>) -> Grammar {
    let one_call = Grammar::Or(
        tools
            .iter()
            .map(|tool| {
                let head = format!(
                    "{{'name': '{}', 'arguments': ",
                    escape(&tool.function.name, '\'')
                );
                match pairs(
                    tool.function.parameters_schema(),
                    Values::Python,
                    Keys::Dict,
                ) {
                    Some(pairs) => Grammar::Sequence(vec![
                        Grammar::ConstString(head + "{"),
                        pairs,
                        Grammar::ConstString("}}".to_string()),
                    ]),
                    None => {
                        let schema = tool.function.parameters_schema();
                        let takes_an_object = match schema.get("type") {
                            None => true,
                            Some(Value::Array(types)) => types.iter().any(|one| one == "object"),
                            Some(one) => one == "object",
                        };
                        let mut narrowed = json!({"type": "object"});
                        if let (true, Some(keywords)) = (takes_an_object, schema.as_object()) {
                            narrowed = Value::Object(keywords.clone());
                            narrowed["type"] = json!("object");
                        }
                        Grammar::Sequence(vec![
                            Grammar::ConstString(head),
                            open_json(narrowed),
                            Grammar::ConstString("}".to_string()),
                        ])
                    }
                }
            })
            .collect(),
    );
    let list = Grammar::Sequence(vec![
        Grammar::ConstString("[".to_string()),
        count.calls_between(one_call, ", "),
        Grammar::ConstString(count.end("]")),
    ]);
    or_prose(list, count, r"\s*[^\s\[{]", marker)
}

/// The regex takes the prose's leading whitespace and first character, which may be the marker's
/// own, so the rest excludes the marker after its first character.
fn or_prose(list: Grammar, count: Count<'_>, first: &str, marker: Option<&str>) -> Grammar {
    if count.at_least_one {
        list
    } else {
        let rest = marker
            .map(str::trim_start)
            .and_then(|marker| Some(&marker[marker.char_indices().nth(1)?.0..]));
        Grammar::Or(vec![
            Grammar::Sequence(vec![
                Grammar::Regex(first.to_string()),
                Grammar::AnyText {
                    excludes: rest.map(str::to_string).into_iter().collect(),
                },
            ]),
            list,
        ])
    }
}

#[derive(Clone, Copy)]
enum Keys {
    Keyword,
    Dict,
}

fn framing(framing: Framing) -> (&'static str, &'static str, &'static str) {
    match framing {
        Framing::OnePerLine => ("", "\n", ""),
        Framing::List => ("[", ", ", "]"),
    }
}

fn calls_joined(dialect: Dialect, tools: &[&Tool], count: Count<'_>, between: &str) -> Grammar {
    let one_call = Grammar::Or(
        tools
            .iter()
            .map(|tool| {
                call(
                    &tool.function.name,
                    tool.function.parameters_schema(),
                    dialect.values,
                )
            })
            .collect(),
    );
    count.calls_between(one_call, between)
}

fn call(name: &str, parameters: &Value, values: Values) -> Grammar {
    Grammar::Sequence(vec![
        Grammar::ConstString(format!("{name}(")),
        arguments(parameters, values),
        Grammar::ConstString(")".to_string()),
    ])
}

fn arguments(parameters: &Value, values: Values) -> Grammar {
    pairs(parameters, values, Keys::Keyword).unwrap_or_else(any_arguments)
}

fn pairs(parameters: &Value, values: Values, keys: Keys) -> Option<Grammar> {
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty())?;
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let required = Required::from(required);
    let definitions = Definitions::of(parameters);
    let mut pairs: Vec<(Grammar, bool)> = properties
        .iter()
        .map(|(key, schema)| {
            (
                argument(key, schema, definitions, values, keys),
                required.holds(key),
            )
        })
        .collect();
    let base_weights: Vec<(usize, bool)> = pairs.iter().map(|(p, r)| (p.nodes(), *r)).collect();
    let base_uses_alt = takes_alternatives(&base_weights);
    if matches!(keys, Keys::Dict) {
        let base_joined = joined_nodes(&base_weights);
        let may_start = properties
            .keys()
            .position(|k| required.holds(k))
            .map_or(properties.len(), |at| at + 1);
        let mut walk = PythonWalk::with_budget(if base_uses_alt {
            NODES
        } else {
            NODES.saturating_sub(base_joined)
        });
        for (at, ((key, schema), (pair, _))) in properties.iter().zip(&mut pairs).enumerate() {
            walk.copies = if base_uses_alt {
                2
            } else {
                copies_at(at, may_start)
            };
            let saved = (walk.nodes, walk.bytes);
            if !base_uses_alt {
                walk.nodes = walk
                    .nodes
                    .saturating_add(pair.nodes().saturating_sub(2).saturating_mul(walk.copies));
            }
            if let Some(py_val) = python_value_opt(schema, definitions, &mut walk, true) {
                if !base_uses_alt && base_joined > NODES {
                    walk.nodes = 0;
                }
                *pair = Grammar::Sequence(vec![
                    Grammar::ConstString(format!("'{}': ", escape(key, '\''))),
                    py_val,
                ]);
            } else {
                (walk.nodes, walk.bytes) = saved;
            }
        }
    }
    Some(if base_uses_alt {
        alternatives(&pairs, ", ")
    } else {
        joined(&pairs, ", ")
    })
}

fn copies_at(at: usize, may_start: usize) -> usize {
    at.min(may_start.saturating_sub(1)) + 1
}

/// In a dict, a value whose pointer names nothing is any JSON value, since no grammar compiles
/// such a pointer.
fn argument(
    key: &str,
    schema: &Value,
    definitions: Definitions<'_>,
    values: Values,
    keys: Keys,
) -> Grammar {
    let (key, value) = match keys {
        Keys::Keyword => (format!("{key}="), value(schema, definitions, values)),
        Keys::Dict => (
            format!("'{}': ", escape(key, '\'')),
            pinned(schema, definitions, values).unwrap_or_else(|| {
                open_json(if definitions.pointers_resolve(schema) {
                    definitions.attached_to(schema)
                } else {
                    json!({})
                })
            }),
        ),
    };
    Grammar::Sequence(vec![Grammar::ConstString(key), value])
}

/// How many levels of nested objects and lists a Python value spells before falling back to JSON.
const NESTED: usize = 4;
const BYTES: usize = 64 * 1024;
const HOPS: usize = 256;

const METADATA: [&str; 9] = [
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "$schema",
    "readOnly",
    "writeOnly",
    "deprecated",
];

/// Bounds nested Python-value expansion across depth, `$ref` cycles/hops, nodes, and bytes.
struct PythonWalk<'a> {
    expanding: HashSet<&'a str>,
    depth: usize,
    nodes: usize,
    bytes: usize,
    hops: usize,
    copies: usize,
}

impl PythonWalk<'_> {
    fn with_budget(nodes: usize) -> Self {
        Self {
            expanding: HashSet::new(),
            depth: NESTED,
            nodes,
            bytes: BYTES,
            hops: HOPS,
            copies: 1,
        }
    }

    fn charge(&mut self, own_nodes: usize, own_bytes: usize) -> Option<()> {
        let nodes = self
            .nodes
            .checked_sub(own_nodes.checked_mul(self.copies)?)?;
        let bytes = self
            .bytes
            .checked_sub(own_bytes.checked_mul(self.copies)?)?;
        (self.nodes, self.bytes) = (nodes, bytes);
        Some(())
    }

    fn reconcile(
        &mut self,
        after: (usize, usize),
        base: (usize, usize),
        actual: (usize, usize),
    ) -> Option<()> {
        let extra = |avail: usize, left: usize, b: usize, a: usize| -> Option<usize> {
            let need = a.checked_mul(self.copies)?;
            let paid = b
                .saturating_mul(self.copies)
                .saturating_add(avail.saturating_sub(left));
            left.checked_sub(need.saturating_sub(paid))
        };
        let nodes = extra(after.0, self.nodes, base.0, actual.0)?;
        let bytes = extra(after.1, self.bytes, base.1, actual.1)?;
        (self.nodes, self.bytes) = (nodes, bytes);
        Some(())
    }
}

const SCOPE_KEYS: [&str; 7] = [
    "$defs",
    "definitions",
    "$id",
    "id",
    "$anchor",
    "$dynamicAnchor",
    "$recursiveAnchor",
];

fn declares_scope(node: &Value) -> bool {
    node.as_object()
        .is_some_and(|map| SCOPE_KEYS.iter().any(|k| map.contains_key(*k)))
}

fn has_control(text: &str) -> bool {
    text.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn json_str_bytes(text: &str) -> usize {
    text.len().saturating_add(2).saturating_add(
        text.bytes()
            .map(|b| match b {
                b'"' | b'\\' => 1,
                0..=0x1f => 5,
                _ => 0,
            })
            .sum::<usize>(),
    )
}

fn grammar_bytes(grammar: &Grammar) -> usize {
    match grammar {
        Grammar::ConstString(text) => 34 + json_str_bytes(text),
        Grammar::Regex(pattern) => 30 + json_str_bytes(pattern),
        Grammar::JsonSchema { schema, .. } => 48 + json_bytes(schema),
        Grammar::Sequence(els) | Grammar::Or(els) => {
            32 + els.iter().map(grammar_bytes).sum::<usize>()
        }
        Grammar::Optional(g) | Grammar::Star(g) | Grammar::Plus(g) => 32 + grammar_bytes(g),
        Grammar::Tag(tag) => {
            let end = match &tag.end {
                Bound::Text(text) => json_str_bytes(text),
                Bound::Texts(texts) => {
                    2 + texts.iter().map(|t| json_str_bytes(t) + 1).sum::<usize>()
                }
            };
            42 + json_str_bytes(&tag.begin) + end + grammar_bytes(&tag.content)
        }
        _ => 64,
    }
}

fn json_bytes(value: &Value) -> usize {
    let mut total = 0;
    add_json_bytes(value, usize::MAX, &mut total);
    total
}

fn add_json_bytes(value: &Value, limit: usize, total: &mut usize) -> bool {
    let add = |total: &mut usize, n: usize| -> bool {
        *total = total.saturating_add(n);
        *total <= limit
    };
    match value {
        Value::Null => add(total, 4),
        Value::Bool(b) => add(total, if *b { 4 } else { 5 }),
        Value::Number(n) => add(total, n.to_string().len()),
        Value::String(s) => {
            if !add(total, s.len().saturating_add(2)) {
                return false;
            }
            for b in s.bytes() {
                let extra = match b {
                    b'"' | b'\\' => 1,
                    0..=0x1f => 5,
                    _ => 0,
                };
                if extra != 0 && !add(total, extra) {
                    return false;
                }
            }
            true
        }
        Value::Array(items) => {
            add(total, 2 + items.len().saturating_sub(1))
                && items.iter().all(|v| add_json_bytes(v, limit, total))
        }
        Value::Object(map) => {
            add(total, 2 + map.len().saturating_sub(1))
                && map.iter().all(|(k, v)| {
                    add(total, json_str_bytes(k).saturating_add(1))
                        && add_json_bytes(v, limit, total)
                })
        }
    }
}

fn schema_bytes_capped(schema: &Value, limit: usize) -> usize {
    let mut total = 0;
    if add_schema_bytes(schema, limit, &mut total) {
        total
    } else {
        limit.saturating_add(1)
    }
}

fn add_schema_bytes(schema: &Value, limit: usize, total: &mut usize) -> bool {
    let Value::Object(map) = schema else {
        return add_json_bytes(schema, limit, total);
    };
    let add = |total: &mut usize, n: usize| -> bool {
        *total = total.saturating_add(n);
        *total <= limit
    };
    if !add(total, 2) {
        return false;
    }
    let mut first = true;
    for (key, value) in map {
        if matches!(
            key.as_str(),
            "title" | "description" | "examples" | "$comment"
        ) {
            continue;
        }
        if !first && !add(total, 1) {
            return false;
        }
        first = false;
        if !add(total, json_str_bytes(key).saturating_add(1)) {
            return false;
        }
        let ok = match key.as_str() {
            "items"
            | "additionalItems"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "unevaluatedItems"
            | "contains"
            | "propertyNames"
            | "not"
            | "if"
            | "then"
            | "else" => match value {
                Value::Array(items) => {
                    add(total, 2 + items.len().saturating_sub(1))
                        && items.iter().all(|v| add_schema_bytes(v, limit, total))
                }
                one => add_schema_bytes(one, limit, total),
            },
            "properties" | "patternProperties" | "dependentSchemas" | "dependencies" | "$defs"
            | "definitions" => match value {
                Value::Object(named) => {
                    add(total, 2 + named.len().saturating_sub(1))
                        && named.iter().all(|(k, v)| {
                            add(total, json_str_bytes(k).saturating_add(1))
                                && add_schema_bytes(v, limit, total)
                        })
                }
                other => add_json_bytes(other, limit, total),
            },
            "anyOf" | "oneOf" | "allOf" | "prefixItems" => match value {
                Value::Array(items) => {
                    add(total, 2 + items.len().saturating_sub(1))
                        && items.iter().all(|v| add_schema_bytes(v, limit, total))
                }
                other => add_json_bytes(other, limit, total),
            },
            _ => add_json_bytes(value, limit, total),
        };
        if !ok {
            return false;
        }
    }
    true
}

fn has_only(node: &Value, allowed: &[&str]) -> bool {
    node.as_object().is_some_and(|map| {
        map.keys()
            .all(|k| METADATA.contains(&k.as_str()) || allowed.contains(&k.as_str()))
    })
}

fn python_value_opt<'a>(
    schema: &'a Value,
    definitions: Definitions<'a>,
    walk: &mut PythonWalk<'a>,
    containers_only: bool,
) -> Option<Grammar> {
    if !definitions.pointers_resolve(schema) {
        return None;
    }
    let mut pushed = Vec::new();
    let mut node = schema;
    let built = (|| {
        while let Some(pointer) = node.get("$ref").and_then(Value::as_str) {
            if !has_only(node, &["$ref"]) {
                return None;
            }
            walk.hops = walk.hops.checked_sub(1)?;
            if !walk.expanding.insert(pointer) {
                return None;
            }
            pushed.push(pointer);
            node = definitions.target_of(node)?;
        }
        if containers_only {
            match node.get("type").and_then(Value::as_str)? {
                "object" => python_object(node, definitions, walk),
                "array" => python_array(node, definitions, walk),
                _ => None,
            }
        } else {
            python_typed(node, definitions, walk)
        }
    })();
    for pointer in pushed {
        walk.expanding.remove(pointer);
    }
    built
}

fn python_value<'a>(
    schema: &'a Value,
    definitions: Definitions<'a>,
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    if !definitions.pointers_resolve(schema) {
        let leaf = open_json(json!({}));
        walk.charge(0, grammar_bytes(&leaf))?;
        return Some(leaf);
    }
    let saved = (walk.nodes, walk.bytes);
    if let Some(py) = python_value_opt(schema, definitions, walk, false) {
        return Some(py);
    }
    (walk.nodes, walk.bytes) = saved;
    if declares_scope(schema) {
        return None;
    }
    let byte_limit = walk.bytes / walk.copies.max(1);
    let schema_limit = byte_limit.checked_sub(48)?;
    definitions.reached_within(schema, schema_limit, |v| {
        schema_bytes_capped(v, schema_limit)
    })?;
    let leaf = open_json(definitions.attached_to(schema));
    walk.charge(leaf.nodes().saturating_sub(1), grammar_bytes(&leaf))?;
    Some(leaf)
}

fn python_enum_or_const(node: &Value, walk: &mut PythonWalk<'_>) -> Option<Grammar> {
    if !has_only(node, &["type", "const", "enum"]) {
        return None;
    }
    let ty = match node.get("type") {
        None => None,
        Some(Value::String(t)) => Some(t.as_str()),
        Some(_) => return None,
    };
    let list = match node.get("enum") {
        None => None,
        Some(Value::Array(a)) => Some(a.as_slice()),
        Some(_) => return None,
    };
    let fixed = node.get("const");
    if ty.is_none_or(|t| t == "string") {
        let words_list: Vec<&str> = match (fixed, list) {
            (Some(Value::String(w)), None) => vec![w.as_str()],
            (Some(Value::String(w)), Some(a)) if a.iter().any(|x| x.as_str() == Some(w)) => {
                vec![w.as_str()]
            }
            (None, Some(a)) if !a.is_empty() && a.iter().all(Value::is_string) => {
                a.iter().filter_map(Value::as_str).collect()
            }
            _ => Vec::new(),
        };
        if !words_list.is_empty() {
            if words_list.iter().any(|w| has_control(w)) {
                return None;
            }
            let bytes = 32usize.saturating_add(
                words_list
                    .iter()
                    .map(|w| {
                        json_str_bytes(&escape(w, '"'))
                            .saturating_add(json_str_bytes(&escape(w, '\'')))
                            .saturating_add(72)
                    })
                    .sum::<usize>(),
            );
            walk.charge(2 * words_list.len(), bytes)?;
            return Some(Grammar::Or(
                words_list
                    .into_iter()
                    .flat_map(|w| quoted(w, Values::Python))
                    .collect(),
            ));
        }
    }
    if ty.is_none_or(|t| t == "boolean") {
        let (mut allow_t, mut allow_f) = match list {
            Some(a) if !a.is_empty() && a.iter().all(Value::is_boolean) => (
                a.contains(&Value::Bool(true)),
                a.contains(&Value::Bool(false)),
            ),
            Some(_) => return None,
            None => (true, true),
        };
        if let Some(fixed) = fixed {
            let b = fixed.as_bool()?;
            (allow_t, allow_f) = (allow_t && b, allow_f && !b);
        }
        let g = match (allow_t, allow_f) {
            (true, false) => Grammar::ConstString("True".to_string()),
            (false, true) => Grammar::ConstString("False".to_string()),
            (true, true) => words(&["True", "False"]),
            (false, false) => return None,
        };
        walk.charge(g.nodes().saturating_sub(1), grammar_bytes(&g))?;
        return Some(g);
    }
    None
}

fn python_typed<'a>(
    node: &'a Value,
    definitions: Definitions<'a>,
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    if node.get("const").is_some() || node.get("enum").is_some() {
        return python_enum_or_const(node, walk);
    }
    let g = match node.get("type").and_then(Value::as_str)? {
        "string" if has_only(node, &["type"]) => nested_python_string(),
        "boolean" if has_only(node, &["type"]) => words(&["True", "False"]),
        "null" if has_only(node, &["type"]) => Grammar::ConstString("None".to_string()),
        "object" => return python_object(node, definitions, walk),
        "array" => return python_array(node, definitions, walk),
        _ => return None,
    };
    walk.charge(g.nodes().saturating_sub(1), grammar_bytes(&g))?;
    Some(g)
}

fn python_object<'a>(
    node: &'a Value,
    definitions: Definitions<'a>,
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    let next_depth = walk.depth.checked_sub(1)?;
    if !has_only(
        node,
        &["type", "properties", "required", "additionalProperties"],
    ) || node
        .get("additionalProperties")
        .is_some_and(|e| e != &Value::Bool(false))
    {
        return None;
    }
    let properties = node
        .get("properties")
        .and_then(Value::as_object)
        .filter(|p| !p.is_empty())?;
    if properties.keys().any(|key| has_control(key)) {
        return None;
    }
    let required_names: Vec<&str> = match node.get("required") {
        None => Vec::new(),
        Some(Value::Array(names)) => names
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()?,
        Some(_) => return None,
    };
    if !required_names
        .iter()
        .all(|name| properties.contains_key(*name))
    {
        return None;
    }
    let required = Required::from(required_names);
    let min_weights: Vec<(usize, bool)> =
        properties.keys().map(|k| (3, required.holds(k))).collect();
    let min_nodes = 1 + joined_nodes(&min_weights);
    let base = (min_nodes, min_nodes.saturating_mul(32));
    walk.charge(base.0, base.1)?;
    let may_start = properties
        .keys()
        .position(|k| required.holds(k))
        .map_or(properties.len(), |at| at + 1);
    let (saved_depth, saved_copies, after) = (walk.depth, walk.copies, (walk.nodes, walk.bytes));
    walk.depth = next_depth;
    let built: Option<Vec<(Grammar, bool)>> = properties
        .iter()
        .enumerate()
        .map(|(at, (key, prop))| {
            walk.copies = saved_copies.saturating_mul(copies_at(at, may_start));
            walk.charge(0, json_str_bytes(key))?;
            let pair = Grammar::Sequence(vec![
                Grammar::ConstString(format!("'{}': ", escape(key, '\''))),
                python_value(prop, definitions, walk)?,
            ]);
            Some((pair, required.holds(key)))
        })
        .collect();
    (walk.depth, walk.copies) = (saved_depth, saved_copies);
    let pairs = built?;
    let obj = Grammar::Tag(Tag::new("{", joined(&pairs, ", "), "}"));
    walk.reconcile(after, base, (obj.nodes(), grammar_bytes(&obj)))?;
    Some(obj)
}

fn python_array<'a>(
    node: &'a Value,
    definitions: Definitions<'a>,
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    let next_depth = walk.depth.checked_sub(1)?;
    if !has_only(node, &["type", "items", "minItems"]) {
        return None;
    }
    let items = node.get("items").filter(|items| items.is_object())?;
    let non_empty = match node.get("minItems") {
        None => false,
        Some(min) => match min.as_u64() {
            Some(0) => false,
            Some(1) => true,
            _ => return None,
        },
    };
    let framing = if non_empty { 7 } else { 8 };
    let base = (framing, framing * 32);
    walk.charge(base.0, base.1)?;
    let (saved_depth, saved_copies, after) = (walk.depth, walk.copies, (walk.nodes, walk.bytes));
    (walk.depth, walk.copies) = (next_depth, saved_copies.saturating_mul(2));
    let item = python_value(items, definitions, walk);
    (walk.depth, walk.copies) = (saved_depth, saved_copies);
    let item = item?;
    let body = repeated(item, ", ");
    let list = Grammar::Tag(Tag::new(
        "[",
        if non_empty {
            body
        } else {
            Grammar::Optional(Box::new(body))
        },
        "]",
    ));
    walk.reconcile(after, base, (list.nodes(), grammar_bytes(&list)))?;
    Some(list)
}

fn value(schema: &Value, definitions: Definitions<'_>, values: Values) -> Grammar {
    pinned(schema, definitions, values).unwrap_or_else(any_value)
}

/// The `enum` is read through the property's `$ref`, so a reference to a definition holding one
/// (Pydantic's `Enum` field) is quoted as the template quotes it.
fn pinned(schema: &Value, definitions: Definitions<'_>, values: Values) -> Option<Grammar> {
    let target = definitions.target_of(schema);
    if let Some(options) = keyword(schema, target, "enum").and_then(Value::as_array) {
        if !options.is_empty() && options.iter().all(Value::is_string) {
            return Some(Grammar::Or(
                options
                    .iter()
                    .filter_map(Value::as_str)
                    .flat_map(|option| quoted(option, values))
                    .collect(),
            ));
        }
    }
    let string = move || match values {
        Values::Python => python_string(),
        Values::Quoted => quoted_string('"'),
        Values::QuotedStrings { quote } => quoted_string(quote),
        Values::Json => json_string(),
    };
    Some(match shape(schema, definitions, string)? {
        ("boolean", _) => match values {
            Values::Python | Values::Quoted | Values::QuotedStrings { .. } => {
                words(&["True", "False"])
            }
            Values::Json => words(&["true", "false"]),
        },
        ("null", _) => Grammar::ConstString(
            match values {
                Values::Python | Values::Quoted | Values::QuotedStrings { .. } => "None",
                Values::Json => "null",
            }
            .to_string(),
        ),
        (_, value) => value,
    })
}

fn quoted(option: &str, values: Values) -> Vec<Grammar> {
    match values {
        Values::Python => vec![
            Grammar::ConstString(format!("\"{}\"", escape(option, '"'))),
            Grammar::ConstString(format!("'{}'", escape(option, '\''))),
        ],
        Values::Quoted => as_written_or_python(option, '"'),
        Values::QuotedStrings { quote } => as_written_or_python(option, quote),
        Values::Json => vec![Grammar::ConstString(
            Value::String(option.to_string()).to_string(),
        )],
    }
}

/// The reader keeps the text between `quote` as it stands and decodes no escape, so the as-written
/// form is offered only when the option holds no such quote.
fn as_written_or_python(option: &str, quote: char) -> Vec<Grammar> {
    let other = other_quote(quote);
    let mut forms = Vec::with_capacity(2);
    if !option.contains(quote) {
        forms.push(Grammar::ConstString(format!("{quote}{option}{quote}")));
    }
    forms.push(Grammar::ConstString(format!(
        "{other}{}{other}",
        escape(option, other)
    )));
    forms
}

fn other_quote(quote: char) -> char {
    if quote == '"' {
        '\''
    } else {
        '"'
    }
}

fn python_string() -> Grammar {
    Grammar::Regex(r#""([^"\\]|\\.)*"|'([^'\\]|\\.)*'"#.to_string())
}

/// Flat escape arms with unrolled hex digits keep xgrammar's post-backslash token mask pre-cached.
fn nested_python_string() -> Grammar {
    const ESC: &str = concat!(
        r#"\\["'\\/abfnrtv]"#,
        r"|\\x[0-9a-fA-F][0-9a-fA-F]",
        r"|\\u[0-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|\\u[dD][0-7][0-9a-fA-F][0-9a-fA-F]",
    );
    Grammar::Regex(format!(
        r#""[^"\\\n\r]*(({ESC})[^"\\\n\r]*)*"|'[^'\\\n\r]*(({ESC})[^'\\\n\r]*)*'"#
    ))
}

/// Between the template's `quote` the reader decodes no escape, so none is written and a backslash
/// may stand anywhere, right before the closing quote included.
fn quoted_string(quote: char) -> Grammar {
    let other = other_quote(quote);
    Grammar::Regex(format!(
        r"{quote}[^{quote}]*{quote}|{other}([^{other}\\]|\\.)*{other}"
    ))
}

/// A JSON string as a regex rather than `json_schema`: xgrammar's built-in string rule looks ahead
/// for a JSON delimiter and refuses tokens that join the closing quote to `)` (such as `")`).
/// Written as runs of plain characters between escapes, which keeps xgrammar's token mask fast.
fn json_string() -> Grammar {
    Grammar::Regex(
        r#""[^"\\\x00-\x1f]*(\\(["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*""#.to_string(),
    )
}

fn any_value() -> Grammar {
    Grammar::AnyText {
        excludes: vec![")".to_string()],
    }
}

fn any_arguments() -> Grammar {
    any_value()
}

/// A double-quoted string that is a JSON string is read by the strict JSON read first, so JSON's
/// escapes apply there.
fn open_json(schema: Value) -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }
}

fn escape(value: &str, quote: char) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        if c == '\\' || c == quote {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{
        formats,
        grammar::schema::NODES,
        testing::{tool, weather_tools},
    };

    #[test]
    fn pairs_past_the_node_bound_take_their_own_alternatives() {
        // Up to `past` optional strings the joined pairs fit the bound; from the next count on they
        // take the same pairs as alternatives.
        let schema = |count: usize| {
            let properties: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("p{at}"), value!({"type": "string"})))
                .collect();
            value!({"type": "object", "properties": properties})
        };
        let own = |schema: &Value, keys: Keys| {
            let definitions = Definitions::of(schema);
            schema["properties"]
                .as_object()
                .expect("properties")
                .iter()
                .map(|(key, property)| {
                    let pair = argument(key, property, definitions, Values::Python, keys);
                    (pair, false)
                })
                .collect::<Vec<(Grammar, bool)>>()
        };
        let exact = |schema: &Value| joined(&own(schema, Keys::Keyword), ", ");
        let past = (1..)
            .find(|&count| exact(&schema(count)).nodes() > NODES)
            .expect("a count past the bound");
        assert_eq!(past, 37);
        let under = schema(past - 1);
        assert_eq!(
            arguments(&under, Values::Python).to_json(),
            exact(&under).to_json()
        );
        assert!(pairs(&under, Values::Python, Keys::Dict).is_some());
        let grammar = arguments(&schema(past), Values::Python);
        assert!(grammar.nodes() <= NODES, "{} nodes", grammar.nodes());
        assert_eq!(
            grammar.to_json(),
            alternatives(&own(&schema(past), Keys::Keyword), ", ").to_json()
        );
        assert_ne!(grammar.to_json(), any_arguments().to_json());
        assert_eq!(
            pairs(&schema(past), Values::Python, Keys::Dict).map(|pairs| pairs.to_json()),
            Some(alternatives(&own(&schema(past), Keys::Dict), ", ").to_json())
        );
    }

    #[test]
    fn one_heavy_required_pair_past_the_node_bound_stays_joined() {
        // One required string of 2,100 words: joined, the pair passes the bound alone, and as
        // alternatives it would stand twice, so it stays joined.
        let words: Vec<String> = (0..2_100).map(|at| format!("w{at}")).collect();
        let schema = value!({
            "type": "object",
            "properties": {"code": {"type": "string", "enum": words}},
            "required": ["code"],
        });
        let own = |keys: Keys| {
            let definitions = Definitions::of(&schema);
            let pair = argument(
                "code",
                &schema["properties"]["code"],
                definitions,
                Values::Python,
                keys,
            );
            vec![(pair, true)]
        };
        let keyword = own(Keys::Keyword);
        assert_eq!(joined(&keyword, ", ").nodes(), 4_204, "past the bound");
        assert_eq!(alternatives(&keyword, ", ").nodes(), 8_413);
        assert_eq!(
            arguments(&schema, Values::Python).to_json(),
            joined(&keyword, ", ").to_json()
        );
        assert_eq!(
            pairs(&schema, Values::Python, Keys::Dict).map(|pairs| pairs.to_json()),
            Some(joined(&own(Keys::Dict), ", ").to_json())
        );
        assert!(
            !dicts_payload(&[tool("f", schema)], true).contains("json_schema"),
            "top-level heavy enum stays Python words"
        );
    }

    #[test]
    fn a_pointer_that_names_nothing_past_the_node_bound_is_not_handed_on() {
        let mut properties: serde_json::Map<String, Value> = (0..36)
            .map(|at| (format!("p{at}"), value!({"type": "string"})))
            .collect();
        properties.insert("gone".to_string(), value!({"$ref": "#/$defs/Gone"}));
        let schema = value!({"type": "object", "properties": properties});
        let dict = pairs(&schema, Values::Python, Keys::Dict).expect("pairs");
        let definitions = Definitions::of(&schema);
        let own: Vec<(Grammar, bool)> = schema["properties"]
            .as_object()
            .expect("properties")
            .iter()
            .map(|(key, property)| {
                let pair = argument(key, property, definitions, Values::Python, Keys::Dict);
                (pair, false)
            })
            .collect();
        assert!(joined(&own, ", ").nodes() > NODES, "past the bound");
        assert_eq!(dict.to_json(), alternatives(&own, ", ").to_json());
        let written = dict.to_json().to_string();
        assert!(written.contains("'gone': "), "{written}");
        assert!(!written.contains("#/$defs/Gone"), "{written}");
    }

    fn python_string_json() -> Value {
        value!({"type": "regex", "pattern": r#""([^"\\]|\\.)*"|'([^'\\]|\\.)*'"#})
    }

    fn json_string_json() -> Value {
        value!({"type": "regex", "pattern": r#""[^"\\\x00-\x1f]*(\\(["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*""#})
    }

    #[test]
    fn olmo3_string_regex_matches_rfc8259_json_strings_only() {
        let val = json_string().to_json();
        let pat = val["pattern"].as_str().expect("regex");
        let re = regex::Regex::new(&format!(r"\A(?:{pat})\z")).expect("re");
        for s in [r#""""#, "\"日🚀\x7f\"", r#""\"\\\/\b\f\n\r\t\u00aB\uFf00""#] {
            assert!(re.is_match(s), "{s:?}");
        }
        for s in [
            "\"\n\"",
            "\"\x00\"",
            "\"\x1f\"",
            "\"\\a\"",
            "\"\\u123g\"",
            "'x'",
            "\"a\"b\"",
            "\"abc",
            "\"abc\\\"",
            "\"\\n\"b\"",
            "\"\\n\\a\"",
            "\"\\n\x1f\"",
        ] {
            assert!(!re.is_match(s), "{s:?}");
        }
    }

    #[test]
    fn olmo3_frames_one_call_per_line_and_types_each_argument() {
        let payload = formats::olmo3()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let weather = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "get_weather("},
            {"type": "sequence", "elements": [
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": "city="},
                    json_string_json(),
                ]},
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": ", "},
                    {"type": "sequence", "elements": [
                        {"type": "const_string", "value": "days="},
                        days,
                    ]},
                ]},
                {"type": "optional", "content": {"type": "sequence", "elements": [
                    {"type": "const_string", "value": ", "},
                    {"type": "sequence", "elements": [
                        {"type": "const_string", "value": "units="},
                        {"type": "or", "elements": [
                            {"type": "const_string", "value": "\"c\""},
                            {"type": "const_string", "value": "\"f\""},
                        ]},
                    ]},
                ]}},
            ]},
            {"type": "const_string", "value": ")"},
        ]});
        let ping = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "ping("},
            {"type": "any_text", "excludes": [")"]},
            {"type": "const_string", "value": ")"},
        ]});
        let one_call = value!({"type": "or", "elements": [weather, ping]});
        assert_eq!(
            payload,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<function_calls>"],
                "tags": [{
                    "type": "tag",
                    "begin": "<function_calls>",
                    "content": {"type": "sequence", "elements": [
                        one_call,
                        {"type": "star", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "\n"},
                            one_call,
                        ]}},
                    ]},
                    "end": "</function_calls>",
                }],
                "at_least_one": true,
            }})
        );
    }

    #[test]
    fn lfm2_5_frames_the_calls_as_a_list_between_its_markers() {
        let payload = formats::lfm2_5()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar")
            .payload();
        let tag = &payload["format"]["tags"][0];
        assert_eq!(tag["begin"], "<|tool_call_start|>[");
        assert_eq!(tag["end"], "]<|tool_call_end|>");
        assert_eq!(
            payload["format"]["triggers"],
            value!(["<|tool_call_start|>"])
        );
        assert_eq!(payload["format"]["at_least_one"], false);
        let between = &tag["content"]["elements"][1]["content"]["elements"][0];
        assert_eq!(between, &value!({"type": "const_string", "value": ", "}));
        let weather = &tag["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(weather["elements"][0]["elements"][1], python_string_json());
        assert_eq!(
            weather["elements"][2]["content"]["elements"][1]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "'c'"},
                {"type": "const_string", "value": "\"f\""},
                {"type": "const_string", "value": "'f'"},
            ]})
        );
    }

    #[test]
    fn olmo3_writes_a_boolean_and_a_null_as_json_and_lfm2_5_as_python() {
        let tools = vec![tool(
            "connect",
            value!({"type": "object", "properties": {
                "use_ssl": {"type": "boolean"},
                "proxy": {"type": "null"},
            }, "required": ["use_ssl", "proxy"]}),
        )];
        let olmo3 = formats::olmo3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let olmo3 =
            &olmo3["format"]["tags"][0]["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(
            olmo3["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "true"},
                {"type": "const_string", "value": "false"},
            ]})
        );
        assert_eq!(
            olmo3["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "const_string", "value": "null"})
        );
        let lfm2_5 = formats::lfm2_5()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let lfm2_5 =
            &lfm2_5["format"]["tags"][0]["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(
            lfm2_5["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]})
        );
        assert_eq!(
            lfm2_5["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "const_string", "value": "None"})
        );
    }

    #[test]
    fn a_string_enum_behind_a_reference_is_quoted_as_the_dialect_quotes_it() {
        let root = value!({
            "type": "object",
            "properties": {"units": {"$ref": "#/$defs/Unit"}},
            "$defs": {"Unit": {"type": "string", "enum": ["c", "f"]}},
        });
        let definitions = Definitions::of(&root);
        let units = &root["properties"]["units"];
        assert_eq!(
            value(units, definitions, Values::Json).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "\"f\""},
            ]})
        );
        assert_eq!(
            value(units, definitions, Values::Python).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "'c'"},
                {"type": "const_string", "value": "\"f\""},
                {"type": "const_string", "value": "'f'"},
            ]})
        );
    }

    #[test]
    fn optional_arguments_put_the_comma_between_present_pairs_only() {
        let schema = value!({"type": "object", "properties": {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
        }});
        let grammar = arguments(&schema, Values::Python);
        let a = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "a="},
            {"type": "json_schema", "json_schema": {"type": "integer"}},
        ]});
        let b = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "b="},
            {"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]},
        ]});
        assert_eq!(
            grammar.to_json(),
            value!({"type": "optional", "content": {"type": "or", "elements": [
                {"type": "sequence", "elements": [
                    a,
                    {"type": "optional", "content": {"type": "sequence", "elements": [
                        {"type": "const_string", "value": ", "},
                        b,
                    ]}},
                ]},
                {"type": "sequence", "elements": [b]},
            ]}})
        );
        let schema = value!({"type": "object", "properties": {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
        }, "required": ["b"]});
        let json = arguments(&schema, Values::Python).to_json();
        assert_eq!(json["type"], "or");
        assert_eq!(json["elements"].as_array().expect("two starts").len(), 2);
    }

    fn dicts_payload(tools: &[Tool], required: bool) -> String {
        formats::sarashina()
            .grammar(tools, required, false)
            .expect("a grammar")
            .payload()
            .to_string()
    }

    #[test]
    fn a_dicts_prose_holds_no_call_marker_at_its_start_or_after_it() {
        let payload = dicts_payload(&weather_tools(), false);
        assert!(
            payload.contains(r#""excludes":["|tool_calls|>"]"#),
            "{payload}"
        );
        let tools = weather_tools();
        let tools: Vec<&Tool> = tools.iter().collect();
        let count = Count {
            at_least_one: false,
            one: false,
            between: None,
            last: "",
        };
        assert_eq!(
            dicts_alone(&tools, count, Some("\n<|x|>")),
            dicts_alone(&tools, count, Some("<|x|>"))
        );
    }

    #[test]
    fn a_dict_without_declared_properties_takes_any_json_object_as_its_arguments() {
        let payload = dicts_payload(&[tool("now", value!({"type": "object"}))], true);
        assert!(
            payload.contains(r#""value":"{'name': 'now', 'arguments': "}"#),
            "{payload}"
        );
        assert!(
            payload.contains(r#""json_schema":{"type":"object"}"#),
            "{payload}"
        );
        assert!(!payload.contains("any_text"), "{payload}");
    }

    #[test]
    fn a_dict_without_declared_properties_takes_what_its_own_schema_accepts() {
        let schema = value!({"type": "object", "properties": {}, "additionalProperties": false});
        let payload = dicts_payload(&[tool("now", schema)], true);
        assert!(
            payload.contains(r#""additionalProperties":false"#),
            "{payload}"
        );
    }

    #[test]
    fn a_dict_of_a_tool_sent_with_no_parameters_takes_any_json_object() {
        let mut bare = tool("now", value!({}));
        bare.function.parameters = None;
        let payload = dicts_payload(&[bare], true);
        assert!(
            payload.contains(r#""json_schema":{"type":"object"}"#),
            "{payload}"
        );
    }

    #[test]
    fn a_dict_without_declared_properties_takes_the_objects_its_schema_accepts() {
        for (schema, narrowed) in [
            (
                value!({"type": ["object", "null"], "additionalProperties": false}),
                value!({"type": "object", "additionalProperties": false}),
            ),
            (
                value!({"additionalProperties": {"type": "integer"}}),
                value!({"additionalProperties": {"type": "integer"}, "type": "object"}),
            ),
            (
                value!({"type": ["string", "null"], "maxLength": 3}),
                value!({"type": "object"}),
            ),
        ] {
            let payload = dicts_payload(&[tool("now", schema)], true);
            assert!(
                payload.contains(&format!(r#""json_schema":{narrowed}"#)),
                "{payload}"
            );
        }
    }

    #[test]
    fn a_dicts_value_that_no_type_pins_is_any_json_value() {
        let schema = value!({"type": "object", "properties": {"q": {}}});
        let payload = dicts_payload(&[tool("ask", schema)], true);
        assert!(
            payload.contains(r#""value":"'q': "},{"type":"json_schema","json_schema":{}}"#),
            "{payload}"
        );
        assert!(!payload.contains("any_text"), "{payload}");
    }

    #[test]
    fn a_dicts_value_typed_by_a_list_or_by_any_of_is_the_json_its_schema_accepts() {
        let schema = value!({
            "type": "object",
            "properties": {
                "city": {"type": ["string", "null"]},
                "unit": {"anyOf": [{"$ref": "#/$defs/Unit"}, {"type": "null"}]},
                "lost": {"anyOf": [{"$ref": "#/$defs/Gone"}, {"type": "null"}]},
            },
            "$defs": {"Unit": {"type": "integer"}},
        });
        let payload = dicts_payload(&[tool("ask", schema)], true);
        for (key, accepted) in [
            ("city", r#"{"type":["string","null"]}"#),
            (
                "unit",
                r##"{"anyOf":[{"$ref":"#/$defs/Unit"},{"type":"null"}],"$defs":{"Unit":{"type":"integer"}}}"##,
            ),
            ("lost", "{}"),
        ] {
            let pair = format!(
                r#""value":"'{key}': "}},{{"type":"json_schema","json_schema":{accepted}}}"#
            );
            assert!(payload.contains(&pair), "{key}: {payload}");
        }
    }

    #[test]
    fn a_dicts_nested_object_and_list_are_written_as_python_writes_them() {
        let schema = value!({
            "type": "object",
            "$defs": {
                "RefObj": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                }
            },
            "properties": {
                "env": {"type": "array", "items": {"type": "string"}},
                "config": {
                    "type": "object",
                    "properties": {
                        "user's": {"type": "boolean"},
                        "opt": {"type": "string"},
                        "ref_obj": {"$ref": "#/$defs/RefObj"},
                    },
                    "required": ["user's"],
                },
                "empty_obj": {"type": "object", "properties": {}},
                "any_list": {"type": "array", "items": true},
                "tuple": {"type": "array", "items": [{"type": "string"}, {"type": "integer"}]},
            },
            "required": ["env", "config", "empty_obj", "any_list", "tuple"],
        });
        let grammar = formats::sarashina()
            .grammar(&[tool("deploy", schema)], true, false)
            .expect("grammar");
        assert!(grammar.check().is_ok());
        let json = grammar.to_json();
        let payload = json.to_string();
        let dict_args = &json["elements"][1]["elements"][0]["elements"][0]["elements"][1];
        let env_list = &dict_args["elements"][0]["elements"][1];
        assert_eq!(env_list["type"], "tag");
        assert_eq!(env_list["begin"], "[");
        assert_eq!(env_list["end"], "]");
        assert_eq!(env_list["content"]["type"], "optional");
        assert_eq!(
            env_list["content"]["content"]["elements"][0],
            nested_python_string().to_json()
        );
        assert_eq!(
            env_list["content"]["content"]["elements"][1]["type"],
            "star"
        );
        let cfg = &dict_args["elements"][1]["elements"][1]["elements"][1];
        assert_eq!(cfg["type"], "tag");
        assert_eq!(cfg["begin"], "{");
        assert_eq!(cfg["end"], "}");
        assert_eq!(
            cfg["content"]["elements"][0]["elements"][0]["value"],
            "'user\\'s': "
        );
        assert_eq!(
            cfg["content"]["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]})
        );
        assert_eq!(cfg["content"]["type"], "sequence");
        assert_eq!(cfg["content"]["elements"][1]["type"], "optional");
        assert!(payload.contains(r#""value":"'ok': "#), "{payload}");
        assert!(payload.contains(r#""value":"True""#), "{payload}");
        assert!(payload.contains(r#""properties":{}"#), "{payload}");
        assert!(payload.contains(r#""items":true"#), "{payload}");
        assert!(
            payload.contains(r#""items":[{"type":"string"},{"type":"integer"}]"#),
            "{payload}"
        );
        let mut deep = value!({"type": "object", "properties": {"leaf": {"type": "string"}}, "required": ["leaf"]});
        for level in (1..=4).rev() {
            let key = format!("l{level}");
            deep = value!({"type": "object", "properties": {key.clone(): deep}, "required": [key]});
        }
        let deep_payload = dicts_payload(
            &[tool(
                "deep",
                value!({"type": "object", "properties": {"root": deep}, "required": ["root"]}),
            )],
            true,
        );
        assert!(
            deep_payload.contains(r#""value":"'l4': "#),
            "{deep_payload}"
        );
        assert!(
            !deep_payload.contains(r#""value":"'leaf': "#),
            "{deep_payload}"
        );
        assert!(
            deep_payload.contains(r#""type":"json_schema""#),
            "{deep_payload}"
        );
    }

    #[test]
    fn a_dicts_nested_constraints_are_preserved() {
        let mut req37 = serde_json::Map::new();
        for at in 0..36 {
            req37.insert(format!("o{at:02}"), value!({"type": "string"}));
        }
        req37.insert("req".to_string(), value!({"type": "string"}));
        let schema = value!({
            "type": "object",
            "properties": {
                "at_least_one": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "min_two": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "max_one": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1},
                "unique": {"type": "array", "items": {"type": "string"}, "uniqueItems": true},
                "prefixed": {"type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "boolean"}},
                "const_obj": {"type": "object", "properties": {"k": {"type": "string"}}, "const": {"k": "only"}},
                "addl_obj": {"type": "object", "properties": {"k": {"type": "string"}}, "additionalProperties": {"type": "string"}},
                "const_bool": {"type": "object", "properties": {"ok": {"type": "boolean", "const": true}}, "required": ["ok"]},
                "pat_str": {"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}$"}}, "required": ["code"]},
                "bool_enum": {"type": "object", "properties": {"ok": {"type": "boolean", "enum": [true]}}, "required": ["ok"]},
                "wide_req": {"type": "object", "properties": req37, "required": ["req"]},
                "top_const": {"type": "boolean", "const": true},
                "closed_obj": {"type": "object", "properties": {"k": {"type": "string"}}, "additionalProperties": false},
                "str_const": {"type": "object", "properties": {"kind": {"type": "string", "const": "circle", "enum": ["circle"]}, "tag": {"const": "v1"}}, "required": ["kind", "tag"]},
                "bad_const": {"type": "object", "properties": {"kind": {"type": "string", "const": "circle", "enum": ["square"]}}, "required": ["kind"]},
                "bad_bool": {"type": "object", "properties": {"ok": {"type": "boolean", "const": true, "enum": [false]}}, "required": ["ok"]},
            },
            "required": [
                "at_least_one", "min_two", "max_one", "unique", "prefixed",
                "const_obj", "addl_obj", "const_bool", "pat_str", "bool_enum", "wide_req",
                "top_const", "closed_obj", "str_const", "bad_const", "bad_bool",
            ],
        });
        let grammar = formats::sarashina()
            .grammar(&[tool("check", schema)], true, false)
            .expect("grammar");
        assert!(grammar.check().is_ok());
        let json = grammar.to_json();
        let elems = &json["elements"][1]["elements"][0]["elements"][0]["elements"][1]["elements"];
        let val_at = |at: usize| {
            if at == 0 {
                &elems[0]["elements"][1]
            } else {
                &elems[at]["elements"][1]["elements"][1]
            }
        };
        assert_eq!(val_at(0)["type"], "tag");
        assert_eq!(val_at(0)["content"]["type"], "sequence");
        for at in [1, 2, 3, 4, 5, 6, 10] {
            assert_eq!(val_at(at)["type"], "json_schema", "at {at}");
        }
        assert_eq!(
            val_at(7)["content"]["elements"][0]["elements"][1],
            value!({"type": "const_string", "value": "True"})
        );
        assert_eq!(
            val_at(8)["content"]["elements"][0]["elements"][1]["type"],
            "json_schema"
        );
        assert_eq!(
            val_at(9)["content"]["elements"][0]["elements"][1],
            value!({"type": "const_string", "value": "True"})
        );
        assert_eq!(val_at(11)["type"], "or");
        assert_eq!(val_at(12)["type"], "tag");
        assert_eq!(
            val_at(13)["content"]["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"circle\""},
                {"type": "const_string", "value": "'circle'"},
            ]})
        );
        assert_eq!(
            val_at(13)["content"]["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"v1\""},
                {"type": "const_string", "value": "'v1'"},
            ]})
        );
        assert_eq!(
            val_at(14)["content"]["elements"][0]["elements"][1]["type"],
            "json_schema"
        );
        assert_eq!(
            val_at(15)["content"]["elements"][0]["elements"][1]["type"],
            "json_schema"
        );
        let hop = value!({
            "type": "object",
            "$defs": {
                "Alias": {"$ref": "#/$defs/Target"},
                "Target": {"type": "object", "properties": {"s": {"type": "string"}, "n": {"type": "integer"}, "z": {"type": "null"}}, "required": ["s", "z"]},
            },
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "hop": {"$ref": "#/$defs/Alias"},
                        "ref_sib": {"$ref": "#/$defs/Target", "minProperties": 2},
                        "undecl": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["missing"]},
                        "min_zero": {"type": "array", "items": {"type": "string"}, "minItems": 0},
                        "str_enum": {"type": "string", "enum": ["alpha"]},
                        "empty_enum": {"type": "string", "enum": []},
                        "enum_min": {"type": "string", "enum": ["a"], "minLength": 1},
                        "num_enum": {"enum": [1, 2]},
                        "const_null": {"type": "null", "const": null},
                        "bool_false": {"const": false},
                        "bool_both": {"type": "boolean", "enum": [true, false]},
                    },
                    "required": [
                        "hop", "ref_sib", "undecl", "min_zero", "str_enum", "empty_enum",
                        "enum_min", "num_enum", "const_null", "bool_false", "bool_both",
                    ],
                }
            },
            "required": ["box"],
        });
        let hop_py = dicts_payload(&[tool("hop", hop)], true);
        assert!(hop_py.contains(r#""value":"'s': ""#), "{hop_py}");
        assert!(hop_py.contains(r#""value":"None""#), "{hop_py}");
        assert!(hop_py.contains(r#""value":"'alpha'""#), "{hop_py}");
        assert!(hop_py.contains(r#""value":"False""#), "{hop_py}");
        assert!(hop_py.contains(r#""enum":[]"#), "{hop_py}");
        assert!(
            hop_py.contains(r#"{"type":"json_schema","json_schema":{"type":"integer"}}"#),
            "{hop_py}"
        );
        assert!(hop_py.contains(r#""minProperties":2"#), "{hop_py}");
        assert!(hop_py.contains(r#""required":["missing"]"#), "{hop_py}");
        assert!(
            hop_py.contains(
                r#""value":"'min_zero': "},{"type":"tag","begin":"[","content":{"type":"optional""#
            ),
            "{hop_py}"
        );
        assert!(hop_py.contains(r#""minLength":1"#), "{hop_py}");
        assert!(hop_py.contains(r#""enum":[1,2]"#), "{hop_py}");
        assert!(
            hop_py.contains(r#""json_schema":{"const":null,"type":"null"}"#)
                || hop_py.contains(r#""json_schema":{"type":"null","const":null}"#),
            "{hop_py}"
        );
        // Top-level multi-hop `$ref` to an object expands as Python; top-level flat `$ref` to
        // constrained scalars stays on `pinned` (byte-identical to main).
        let top_ref = value!({
            "type": "object",
            "$defs": {
                "Alias": {"$ref": "#/$defs/Target"},
                "Target": {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"]},
                "MinStr": {"type": "string", "minLength": 5},
                "TrueOnly": {"type": "boolean", "const": true},
                "Color": {"enum": ["red", "blue"]},
            },
            "properties": {
                "hop": {"$ref": "#/$defs/Alias"},
                "min_s": {"$ref": "#/$defs/MinStr"},
                "t": {"$ref": "#/$defs/TrueOnly"},
                "c": {"$ref": "#/$defs/Color", "type": "string"},
            },
            "required": ["hop", "min_s", "t", "c"],
        });
        let top_payload = dicts_payload(&[tool("tr", top_ref)], true);
        assert!(top_payload.contains(r#""value":"'s': ""#), "{top_payload}");
        assert!(top_payload.contains(r#""value":"'red'""#), "{top_payload}");
        assert!(top_payload.contains(r#""value":"True""#), "{top_payload}");
        assert!(!top_payload.contains("minLength"), "{top_payload}");
    }

    #[test]
    fn a_dicts_nested_expansion_is_bounded_for_cycles_and_fan_out() {
        let mut cyc_props = serde_json::Map::new();
        cyc_props.insert("val".to_string(), value!({"type": "string"}));
        for at in 0..4 {
            cyc_props.insert(format!("b{at}"), value!({"$ref": "#/$defs/Node"}));
        }
        let cyclic = value!({
            "type": "object",
            "$defs": {"Node": {"type": "object", "properties": cyc_props}},
            "properties": {"root": {"$ref": "#/$defs/Node"}},
            "required": ["root"],
        });
        let mut wide = value!({"type": "string"});
        for level in (0..4).rev() {
            let mut props = serde_json::Map::new();
            props.insert(format!("v{level}"), value!({"type": "string"}));
            for w in 0..3 {
                props.insert(format!("p{level}_{w}"), wide.clone());
            }
            wide = value!({"type": "object", "properties": props});
        }
        let wide = value!({"type": "object", "properties": {"root": wide}, "required": ["root"]});
        let fan_level = |next: Option<&str>| {
            let props: serde_json::Map<String, Value> = (0..12)
                .map(|at| {
                    let target = match next {
                        Some(name) => value!({"$ref": format!("#/$defs/{name}")}),
                        None => value!({"type": "string"}),
                    };
                    (format!("p{at}"), target)
                })
                .collect();
            value!({"type": "object", "properties": props})
        };
        let fan12 = value!({
            "type": "object",
            "$defs": {
                "L1": fan_level(Some("L2")),
                "L2": fan_level(Some("L3")),
                "L3": fan_level(Some("L4")),
                "L4": fan_level(None),
            },
            "properties": {"a": {"$ref": "#/$defs/L1"}},
            "required": ["a"],
        });
        for (name, schema) in [("cyclic_4", cyclic), ("wide_4x3", wide), ("fan_12", fan12)] {
            let grammar = formats::sarashina()
                .grammar(&[tool("f", schema)], true, false)
                .expect("grammar");
            assert!(grammar.check().is_ok(), "{name}");
            assert!(
                grammar.nodes() <= 3 * NODES,
                "{name}: {} nodes",
                grammar.nodes()
            );
            assert!(
                grammar.payload_len() < 512 * 1024,
                "{name}: {} bytes",
                grammar.payload_len()
            );
        }

        // Top-level required properties stay enforced (`joined`, never `Optional` `alternatives`).
        let mut opts21 = serde_json::Map::new();
        for i in 0..21 {
            opts21.insert(format!("o{i:02}"), value!({"type": "string"}));
        }
        let top4 = value!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "dry_run": {"type": "boolean"},
                "options": {"type": "object", "properties": opts21},
                "project_id": {"type": "string"},
            },
            "required": ["project_id"],
        });
        let mut arr22 = serde_json::Map::new();
        for i in 0..22 {
            arr22.insert(
                format!("a{i:02}"),
                value!({"type": "array", "items": {"type": "string", "minLength": 1}}),
            );
        }
        let top22 = value!({"type": "object", "properties": arr22, "required": ["a21"]});
        let mut p21 = serde_json::Map::new();
        for i in 0..19 {
            p21.insert(format!("p{i:02}"), value!({"type": "string"}));
        }
        let mut sub7 = serde_json::Map::new();
        for i in 0..7 {
            sub7.insert(format!("f{i}"), value!({"type": "string"}));
        }
        p21.insert(
            "nested".to_string(),
            value!({"type": "object", "properties": sub7}),
        );
        p21.insert("z_req".to_string(), value!({"type": "string"}));
        let top21 = value!({"type": "object", "properties": p21, "required": ["z_req"]});
        // Small-byte / high-node top-level case: hits `NODES` headroom well below `BYTES`.
        let mut null34 = serde_json::Map::new();
        for i in 0..34 {
            null34.insert(format!("n{i:02}"), value!({"type": "null"}));
        }
        let mut null3 = serde_json::Map::new();
        for i in 0..3 {
            null3.insert(format!("u{i}"), value!({"type": "null"}));
        }
        null34.insert(
            "sub".to_string(),
            value!({"type": "object", "properties": null3}),
        );
        null34.insert("z_req".to_string(), value!({"type": "null"}));
        let top_null = value!({"type": "object", "properties": null34, "required": ["z_req"]});
        for (name, schema) in [
            ("top4", top4),
            ("top22", top22),
            ("top21", top21),
            ("top_null", top_null),
        ] {
            let dict = pairs(&schema, Values::Python, Keys::Dict).expect("pairs");
            assert_ne!(
                dict.to_json()["type"],
                "optional",
                "{name} dropped required into Optional alternatives"
            );
            assert!(dict.nodes() <= NODES, "{name}: {} nodes", dict.nodes());
        }

        // Byte budget stops `$ref`-shared 64 KiB single-value enums from exploding, and charging
        // an oversized enum leaf directly lets sibling fields in the same object stay Python.
        let big = "a".repeat(64 * 1024);
        let mut e30 = serde_json::Map::new();
        for i in 0..30 {
            e30.insert(format!("e{i:02}"), value!({"$ref": "#/$defs/Big"}));
        }
        let enum_64k = value!({
            "type": "object",
            "$defs": {"Big": {"type": "string", "enum": [big]}},
            "properties": {"box": {"type": "object", "properties": e30}},
            "required": ["box"],
        });
        let enum_g = formats::sarashina()
            .grammar(&[tool("f", enum_64k)], true, false)
            .expect("grammar");
        assert!(
            enum_g.payload_len() < 256 * 1024,
            "{} B",
            enum_g.payload_len()
        );
        let big40 = "b".repeat(40 * 1024);
        let enum_sibling = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "big": {"type": "string", "enum": [big40]},
                        "ok": {"type": "boolean"},
                    },
                    "required": ["big", "ok"],
                }
            },
            "required": ["box"],
        });
        let es_payload = dicts_payload(&[tool("f", enum_sibling)], true);
        assert!(es_payload.contains(r#""value":"'ok': ""#), "{es_payload}");
        let big_list: Vec<Value> = (0..100).map(|i| value!(format!("v{i}"))).collect();
        let mut n18 = serde_json::Map::new();
        for i in 0..18 {
            n18.insert(format!("u{i:02}"), value!({"type": "null"}));
        }
        n18.insert(
            "e".to_string(),
            value!({"type": "string", "enum": big_list}),
        );
        n18.insert("ok".to_string(), value!({"type": "null"}));
        let enum_node_sib = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": n18, "required": ["ok"]}},
            "required": ["box"],
        });
        let en_payload = dicts_payload(&[tool("f", enum_node_sib)], true);
        assert!(en_payload.contains(r#""value":"'ok': ""#), "{en_payload}");

        // `$ref` hop bound stops long chains, and cycle guard stops alias cycles before burning hops.
        let mut defs = serde_json::Map::new();
        for i in 0..300 {
            defs.insert(
                format!("D{i}"),
                value!({"$ref": format!("#/$defs/D{}", i + 1)}),
            );
        }
        defs.insert(
            "D300".to_string(),
            value!({"type": "object", "properties": {"x": {"type": "string"}}}),
        );
        let long_chain = value!({
            "type": "object",
            "$defs": defs,
            "properties": {"c": {"$ref": "#/$defs/D0"}},
            "required": ["c"],
        });
        let lc_payload = dicts_payload(&[tool("f", long_chain)], true);
        assert!(
            lc_payload.contains(r#""type":"json_schema""#),
            "{lc_payload}"
        );
        let alias_cyc = value!({
            "type": "object",
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/A"},
                "Ok": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]},
            },
            "properties": {
                "cyc": {"$ref": "#/$defs/A"},
                "ok": {"$ref": "#/$defs/Ok"},
            },
            "required": ["cyc", "ok"],
        });
        let ac_payload = dicts_payload(&[tool("f", alias_cyc)], true);
        assert!(ac_payload.contains(r#""value":"'k': ""#), "{ac_payload}");

        // Nested `$id` / `$defs` / `definitions` scopes fall back to JSON instead of reading root `$defs`.
        for (root_key, scoped, check_str) in [
            (
                "$defs",
                value!({"$id": "https://example.com/arg", "$defs": {"A": {"type": "string"}}, "$ref": "#/$defs/A"}),
                true,
            ),
            (
                "$defs",
                value!({"$id": "https://example.com/arg", "$ref": "#/$defs/A"}),
                false,
            ),
            (
                "$defs",
                value!({"$defs": {"A": {"type": "string"}}, "$ref": "#/$defs/A"}),
                true,
            ),
            (
                "definitions",
                value!({"definitions": {"A": {"type": "string"}}, "$ref": "#/definitions/A"}),
                true,
            ),
        ] {
            let shadow = value!({
                "type": "object",
                root_key: {"A": {"$ref": format!("#/{root_key}/B")}, "B": {"type": "boolean"}},
                "properties": {"x": {"type": "object", "properties": {"v": scoped}, "required": ["v"]}},
                "required": ["x"],
            });
            let sh_payload = dicts_payload(&[tool("f", shadow)], true);
            assert!(!sh_payload.contains(r#""value":"True""#), "{sh_payload}");
            if check_str {
                assert!(sh_payload.contains(r#""type":"string""#), "{sh_payload}");
            }
        }

        // Copy multipliers inside nested objects and arrays let the enclosing container stay
        // Python while over-budget children fall back to JSON leaves.
        let mut obj10 = serde_json::Map::new();
        for i in 0..10 {
            obj10.insert(format!("k{i}"), value!({"type": "null"}));
        }
        let inner10 = value!({"type": "object", "properties": obj10});
        let mut outer10 = serde_json::Map::new();
        for i in 0..10 {
            outer10.insert(format!("m{i}"), inner10.clone());
        }
        let nested_copies = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": outer10}},
            "required": ["box"],
        });
        let nc_g = formats::sarashina()
            .grammar(&[tool("f", nested_copies)], true, false)
            .expect("grammar");
        assert!(nc_g.nodes() <= 3 * NODES, "{} nodes", nc_g.nodes());
        assert!(nc_g.to_json().to_string().contains(r#""value":"'m0': ""#));
        let mut obj14 = serde_json::Map::new();
        for i in 0..14 {
            obj14.insert(format!("k{i:02}"), value!({"type": "null"}));
        }
        let arr_inner = value!({
            "type": "object",
            "properties": {
                "big": {"type": "object", "properties": obj14},
                "ok": {"type": "boolean"},
            },
            "required": ["big", "ok"],
        });
        let arr2 = value!({
            "type": "array",
            "items": {"type": "array", "items": arr_inner},
        });
        let nested_arr = value!({"type": "object", "properties": {"a": arr2}, "required": ["a"]});
        let na_g = formats::sarashina()
            .grammar(&[tool("f", nested_arr)], true, false)
            .expect("grammar");
        assert!(na_g.nodes() <= 3 * NODES, "{} nodes", na_g.nodes());
        assert!(na_g.to_json().to_string().contains(r#""value":"'ok': ""#));
    }

    #[test]
    fn nested_python_string_accepts_only_reader_valid_escapes() {
        use crate::{
            adapt::chat, declared::Declared, engine::Engine, event::Event, testing::drive,
        };
        let Grammar::Regex(pattern) = nested_python_string() else {
            panic!("regex");
        };
        assert!(!pattern.contains('{'), "unrolled hex keeps masks cached");
        let re = regex::Regex::new(&format!("^(?:{pattern})$")).expect("valid regex");
        for valid in [
            r"'hello'",
            r#""hello""#,
            r"'a\nb\tc\'d\\e\/f\a\b\f\r\v'",
            r"'\x41\u0041\uD7FF'",
            r#""a]b}c""#,
        ] {
            assert!(re.is_match(valid), "should match {valid}");
            let call =
                format!("<|tool_calls|>[{{'name': 'f', 'arguments': {{'env': [{valid}]}}}}]");
            let evs = drive(
                &mut Engine::new(formats::sarashina(), Declared::default()),
                "",
                &[&call],
            );
            assert!(
                !evs.iter().any(|e| matches!(e, Event::Malformed { .. })),
                "{valid}: {evs:?}"
            );
            let calls = chat::message(0, &evs)
                .message
                .tool_calls
                .unwrap_or_default();
            assert_eq!(calls.len(), 1, "{valid}");
        }
        for invalid in [
            r"'\xZZ'",
            r"'\x4'",
            r"'\uZZZZ'",
            r"'\uD800'",
            r"'\uDC00'",
            "'a\nb'",
            "'a\rb'",
        ] {
            assert!(!re.is_match(invalid), "should refuse {invalid}");
        }
        for malformed in [r"'\xZZ'", r"'\x4'", r"'\uZZZZ'", r"'\uD800'", r"'\uDC00'"] {
            let call =
                format!("<|tool_calls|>[{{'name': 'f', 'arguments': {{'env': [{malformed}]}}}}]");
            let evs = drive(
                &mut Engine::new(formats::sarashina(), Declared::default()),
                "",
                &[&call],
            );
            assert!(
                evs.iter().any(|e| matches!(e, Event::Malformed { .. })),
                "reader should refuse {malformed}: {evs:?}"
            );
        }
    }

    #[test]
    fn a_dicts_nested_layout_types_controls_scopes_and_budgets_hold() {
        let enum_vals =
            |n: usize| -> Vec<Value> { (0..n).map(|i| value!(format!("v{i}"))).collect() };

        // N1: `base_joined > NODES && !takes_alternatives` stays `joined`, never dropping `required`.
        let codex1 = value!({
            "type": "object",
            "properties": {
                "e8": {"type": "string", "enum": enum_vals(8)},
                "e1024": {"type": "string", "enum": enum_vals(1024)},
                "req": {"type": "array", "items": {"type": "string", "const": "x"}},
            },
            "required": ["req"],
        });
        let mut exact4097_props = serde_json::Map::new();
        exact4097_props.insert(
            "p00".into(),
            value!({"type": "string", "enum": enum_vals(1260)}),
        );
        for i in 1..=19 {
            exact4097_props.insert(format!("p{i:02}"), value!({"type": "null"}));
        }
        let mut six_nulls = serde_json::Map::new();
        for i in 0..6 {
            six_nulls.insert(format!("u{i}"), value!({"type": "null"}));
        }
        exact4097_props.insert(
            "req_obj".into(),
            value!({"type": "object", "properties": six_nulls}),
        );
        exact4097_props.insert("tail".into(), value!({"type": "null"}));
        let exact4097 = value!({
            "type": "object",
            "properties": exact4097_props,
            "required": ["req_obj", "tail"],
        });
        for (name, schema) in [("codex1", codex1), ("exact4097", exact4097)] {
            let dict = pairs(&schema, Values::Python, Keys::Dict).expect("pairs");
            assert_eq!(dict.to_json()["type"], "or", "{name} flipped out of joined");
            assert!(
                dict.to_json()
                    .to_string()
                    .contains(r#""type":"json_schema""#),
                "{name} expanded past baseline weight"
            );
        }

        // N7: `base_uses_alt` stays `alternatives`, never flipping to `joined` (no 2.3 MB blow-up).
        let mut nulls33 = serde_json::Map::new();
        for i in 0..33 {
            nulls33.insert(format!("n{i:02}"), value!({"type": "null"}));
        }
        nulls33.insert(
            "arr".into(),
            value!({"type": "array", "items": {"type": "string", "const": "a".repeat(7500)}}),
        );
        let codex2 = value!({"type": "object", "properties": nulls33, "required": ["arr"]});
        let c2_dict = pairs(&codex2, Values::Python, Keys::Dict).expect("pairs");
        assert_eq!(
            c2_dict.to_json()["type"],
            "optional",
            "codex2 flipped to joined"
        );
        let c2_g = formats::sarashina()
            .grammar(&[tool("f", codex2)], true, false)
            .expect("grammar");
        assert!(
            c2_g.payload_len() < 160 * 1024,
            "codex2: {} B",
            c2_g.payload_len()
        );

        // M10 & M11: under `base_uses_alt`, `copies = 2` caps 9 KB const while small arrays expand.
        let mut alt_small = serde_json::Map::new();
        let mut alt_big = serde_json::Map::new();
        for i in 0..38 {
            alt_small.insert(format!("n{i:02}"), value!({"type": "null"}));
            alt_big.insert(format!("n{i:02}"), value!({"type": "null"}));
        }
        alt_small.insert(
            "tags".into(),
            value!({"type": "array", "items": {"type": "string"}}),
        );
        alt_big.insert(
            "arr".into(),
            value!({"type": "array", "items": {"type": "string", "const": "z".repeat(9000)}}),
        );
        let alt_small_d = pairs(
            &value!({"type": "object", "properties": alt_small, "required": ["tags"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(alt_small_d.to_json()["type"], "optional");
        assert!(
            alt_small_d
                .to_json()
                .to_string()
                .contains(r#""type":"tag","begin":"[""#),
            "alternatives tool should still expand small arrays"
        );
        let alt_big_d = pairs(
            &value!({"type": "object", "properties": alt_big, "required": ["arr"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(alt_big_d.to_json()["type"], "optional");
        assert!(
            alt_big_d
                .to_json()
                .to_string()
                .contains(r#""type":"json_schema""#),
            "alternatives 2-copy byte cap should reject 9 KB const"
        );

        // M08 & M09: credit lets shrinking container expand near `NODES`; > `NODES` resets credit.
        let big_default: Vec<Value> = (0..80).map(|i| value!(i)).collect();
        let mut m08_props = serde_json::Map::new();
        m08_props.insert(
            "e".into(),
            value!({"type": "string", "enum": enum_vals(2019)}),
        );
        m08_props.insert(
            "shrink".into(),
            value!({"type": "array", "items": {"type": "string"}, "default": big_default}),
        );
        let m08_d = pairs(
            &value!({"type": "object", "properties": m08_props, "required": ["shrink"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(m08_d.to_json()["type"], "or");
        assert!(
            m08_d
                .to_json()
                .to_string()
                .contains(r#""type":"tag","begin":"[""#),
            "baseline weight credit lets shrinking array expand"
        );
        let mut m09_props = serde_json::Map::new();
        m09_props.insert(
            "e".into(),
            value!({"type": "string", "enum": enum_vals(2030)}),
        );
        m09_props.insert(
            "shrink".into(),
            value!({"type": "array", "items": {"type": "string"}, "default": big_default}),
        );
        m09_props.insert(
            "grow".into(),
            value!({"type": "array", "items": {"type": "string"}}),
        );
        let m09_d = pairs(
            &value!({"type": "object", "properties": m09_props, "required": ["shrink", "grow"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(m09_d.to_json()["type"], "or");
        let m09_s = m09_d.to_json().to_string();
        assert!(
            m09_s.contains(r#""value":"'shrink': "},{"type":"tag""#),
            "{m09_s}"
        );
        assert!(
            m09_s.contains(r#""value":"'grow': "},{"type":"json_schema""#),
            "{m09_s}"
        );

        // N2: non-string `type` (e.g. union array) and non-array `enum` fall back to JSON.
        let bad_types = value!({
            "type": "object",
            "properties": {
                "u_bool_enum": {"type": "array", "items": {"type": ["boolean", "null"], "enum": ["x"]}},
                "u_int_const": {"type": "array", "items": {"type": ["integer", "null"], "const": "hello"}},
                "num_type": {"type": "array", "items": {"type": 123, "const": "hello"}},
                "bad_enum": {"type": "array", "items": {"enum": "x", "const": "only"}},
            },
            "required": ["u_bool_enum", "u_int_const", "num_type", "bad_enum"],
        });
        let bt = dicts_payload(&[tool("f", bad_types)], true);
        for tok in ["'x'", "'hello'", "'only'"] {
            assert!(!bt.contains(tok), "unexpected Python literal {tok} in {bt}");
        }

        // N3 & N4: control chars in nested const/enum/keys fall back to JSON and count 6x escaping.
        let controls = value!({
            "type": "object",
            "properties": {
                "c_nl": {"type": "array", "items": {"type": "string", "const": "a\nb"}},
                "c_nul": {"type": "array", "items": {"type": "string", "const": "a\x00b"}},
                "c_del": {"type": "array", "items": {"type": "string", "const": "a\x7fb"}},
                "e_nl": {"type": "array", "items": {"type": "string", "enum": ["line1\nline2", "ok"]}},
                "k_nl": {"type": "object", "properties": {"a\nb": {"type": "boolean"}}, "required": ["a\nb"]},
            },
            "required": ["c_nl", "c_nul", "c_del", "e_nl", "k_nl"],
        });
        let ctrl_s = dicts_payload(&[tool("f", controls)], true);
        assert!(!ctrl_s.contains(r#""value":"'ok'""#), "{ctrl_s}");
        assert!(!ctrl_s.contains(r#""value":"True""#), "{ctrl_s}");
        assert!(!ctrl_s.contains(r#""value":"'a\nb'""#), "{ctrl_s}");
        assert!(!ctrl_s.contains("'a\x7fb'"), "{ctrl_s}");
        assert!(!ctrl_s.contains("'a\\u0000b'"), "{ctrl_s}");
        let ctrl10k = "\x01".repeat(10 * 1024);
        let ctrl_3x = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string", "const": ctrl10k},
                        "b": {"type": "string", "const": ctrl10k},
                        "c": {"type": "string", "const": ctrl10k},
                    },
                    "required": ["a", "b", "c"],
                }
            },
            "required": ["box"],
        });
        let c3x = dicts_payload(&[tool("f", ctrl_3x)], true);
        assert!(
            !c3x.contains(r#""value":"'a': ""#),
            "6x escaped control leaf should abort box"
        );

        // N8: leaf `$defs` shadowing root `$defs` aborts expansion so `attached_to` cannot rebind.
        let codex3 = value!({
            "type": "object",
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"type": "boolean"},
            },
            "properties": {
                "arr": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/A", "$defs": {"B": {"type": "string"}}},
                }
            },
            "required": ["arr"],
        });
        let c3_dict = pairs(&codex3, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        let c3_val = &c3_dict["elements"][0]["elements"][1];
        assert_eq!(c3_val["type"], "json_schema");
        assert_eq!(
            c3_val["json_schema"]["$defs"]["B"],
            value!({"type": "boolean"})
        );
        assert_eq!(
            c3_val["json_schema"]["items"]["$defs"]["B"],
            value!({"type": "string"})
        );

        // N9: 256 required refs to 512 KiB default fall back cleanly via `reached_within`.
        let mut req256 = serde_json::Map::new();
        let mut req256_names = Vec::new();
        for i in 0..256 {
            let k = format!("f{i:03}");
            req256.insert(k.clone(), value!({"$ref": "#/$defs/S"}));
            req256_names.push(value!(k));
        }
        let codex4 = value!({
            "type": "object",
            "$defs": {"S": {"type": "string", "default": "x".repeat(512 * 1024)}},
            "properties": {
                "box": {"type": "object", "properties": req256, "required": req256_names},
            },
            "required": ["box"],
        });
        let c4_dict = pairs(&codex4, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(c4_dict["elements"][0]["elements"][1]["type"], "json_schema");
        assert!(
            schema_bytes_capped(
                &value!({"type": "integer", "description": "d".repeat(100_000)}),
                100,
            ) <= 100
        );
        assert_eq!(
            schema_bytes_capped(
                &value!({"type": "string", "default": "x".repeat(512 * 1024)}),
                1024,
            ),
            1025
        );
        assert!(
            schema_bytes_capped(
                &value!({"type": "object", "properties": {"description": {"type": "string", "description": "d".repeat(1000)}}}),
                200,
            ) < 100
        );
        assert!(
            schema_bytes_capped(&value!({"const": "\x01".repeat(100)}), 500) > 500,
            "control-char JSON escaping must be counted"
        );

        // M15: diamond `$ref` DAG reuses the shared definition across sibling properties.
        let diamond = value!({
            "type": "object",
            "$defs": {
                "Shared": {"type": "object", "properties": {"v": {"type": "boolean"}}, "required": ["v"]},
            },
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"$ref": "#/$defs/Shared"},
                        "b": {"$ref": "#/$defs/Shared"},
                    },
                    "required": ["a", "b"],
                }
            },
            "required": ["box"],
        });
        let dia_s = dicts_payload(&[tool("f", diamond)], true);
        assert!(
            !dia_s.contains("json_schema"),
            "diamond DAG fell back: {dia_s}"
        );

        // M23: boolean `enum` charges node/byte budget so a later sibling falls back while `box` stays Python.
        let mut bool_sib = serde_json::Map::new();
        for i in 0..19 {
            bool_sib.insert(
                format!("b{i:02}"),
                value!({"type": "boolean", "enum": [true, false]}),
            );
        }
        bool_sib.insert(
            "tail".into(),
            value!({"type": "object", "properties": {"u0": {"type": "null"}, "u1": {"type": "null"}}}),
        );
        let bool_schema = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": bool_sib, "required": ["tail"]}},
            "required": ["box"],
        });
        let bs_dict = pairs(&bool_schema, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(bs_dict["elements"][0]["elements"][1]["type"], "tag");
        assert!(
            bs_dict
                .to_string()
                .contains(r#""value":"'tail': "},{"type":"json_schema""#),
            "tail should fall back once bool enums consume byte budget"
        );

        // C11: JSON fallback leaf charges its bytes so a later sibling stays within `BYTES` and `box` stays Python.
        let leaf_sib = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "pat": {"type": "string", "pattern": "^a+$", "default": "x".repeat(30_000)},
                        "lit": {"type": "string", "const": "y".repeat(20_000)},
                    },
                    "required": ["pat", "lit"],
                }
            },
            "required": ["box"],
        });
        let ls_dict = pairs(&leaf_sib, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(ls_dict["elements"][0]["elements"][1]["type"], "tag");
        assert!(
            ls_dict
                .to_string()
                .contains(r#""value":"'lit': "},{"type":"json_schema""#),
            "lit should fall back once pat leaf consumes 30 KB"
        );

        // M29: `reconcile` byte check catches escaped-key surplus when loop charges stayed below `BYTES`.
        let mut rec_props = serde_json::Map::new();
        for i in 0..22 {
            rec_props.insert(
                format!("{}{i:02}", "'".repeat(20)),
                value!({"type": "null"}),
            );
        }
        let rec_schema = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": rec_props}},
            "required": ["box"],
        });
        let rec_dict = pairs(&rec_schema, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            rec_dict["elements"][0]["elements"][1]["type"],
            "json_schema"
        );
    }

    #[test]
    fn the_quoted_strings_spelling_writes_a_value_as_the_quoted_one_does() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        for schema in [
            value!({"type": "string"}),
            value!({"enum": ["C:\\tmp", "say \"hi\""]}),
            value!({"type": "boolean"}),
            value!({"type": "null"}),
        ] {
            assert_eq!(
                value(&schema, definitions, Values::QuotedStrings { quote: '"' }).to_json(),
                value(&schema, definitions, Values::Quoted).to_json(),
                "{schema}"
            );
        }
        assert_eq!(
            value(
                &value!({"type": "null"}),
                definitions,
                Values::QuotedStrings { quote: '"' }
            )
            .to_json(),
            value!({"type": "const_string", "value": "None"})
        );
    }

    #[test]
    fn the_single_quoted_spelling_writes_strings_as_its_reader_reads_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        let single = Values::QuotedStrings { quote: '\'' };
        assert_eq!(
            value(&value!({"enum": ["C:\\tmp"]}), definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'C:\\tmp'"},
                {"type": "const_string", "value": "\"C:\\\\tmp\""},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), definitions, single).to_json(),
            value!({"type": "regex", "pattern": r#"'[^']*'|"([^"\\]|\\.)*""#})
        );
    }

    #[test]
    fn a_null_and_a_quoted_enum_value_are_spelled_as_the_dialect_writes_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"type": "null"}), definitions, Values::Python).to_json(),
            value!({"type": "const_string", "value": "None"})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, Values::Python).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["say \"hi\""]}), definitions, Values::Json).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"say \\\"hi\\\"\""},
            ]})
        );
        for values in [Values::Python, Values::Json] {
            assert_eq!(
                value(&value!({}), definitions, values).to_json(),
                value!({"type": "any_text", "excludes": [")"]})
            );
        }
    }

    #[test]
    fn the_quoted_dialect_writes_strings_as_its_reader_reads_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"enum": ["C:\\tmp"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\tmp\""},
                {"type": "const_string", "value": "'C:\\\\tmp'"},
            ]})
        );
        assert_eq!(
            value(
                &value!({"enum": ["say \"hi\""]}),
                definitions,
                Values::Quoted
            )
            .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'say \"hi\"'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), definitions, Values::Quoted).to_json(),
            value!({"type": "regex", "pattern": r#""[^"]*"|'([^'\\]|\\.)*'"#})
        );
        assert_eq!(
            value(&value!({"enum": ["C:\\"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\\""},
                {"type": "const_string", "value": "'C:\\\\'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["C:\\\\"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\\\\""},
                {"type": "const_string", "value": "'C:\\\\\\\\'"},
            ]})
        );
    }

    #[test]
    fn a_repeated_required_name_is_compared_once_a_property() {
        let tools = |required: Vec<&str>| {
            [tool(
                "f",
                value!({"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"}, "c": {"type": "integer"},
                }, "required": required}),
            )]
        };
        let grammar = |tools: &[Tool]| {
            formats::olmo3()
                .grammar(tools, true, false)
                .expect("a grammar")
                .payload()
        };
        let comparisons =
            || super::super::schema::REQUIRED_COMPARED.with(|compared| compared.replace(0));

        comparisons();
        let repeated = grammar(&tools(vec!["a"; 64]));
        let compared = comparisons();
        let once = grammar(&tools(vec!["a"]));
        assert!(compared >= 3, "every property is looked up");
        assert_eq!(compared, comparisons(), "one comparison a property");
        assert_eq!(repeated, once);
    }
}
