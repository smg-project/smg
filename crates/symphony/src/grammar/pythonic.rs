//! Python calls written from the table's markers: Olmo 3's one call per line, LFM2.5's Python list,
//! and Llama 4's list alone in the turn with no marker around it.

use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    json_len, repeated,
    schema::{
        alternatives, alternatives_nodes, has_local_reference, joined, joined_nodes, keyword,
        sent_bytes_within, shape, takes_alternatives, Definitions, Required, NODES,
    },
    words, CallMarkers, Count, Grammar, Tag,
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
                            open_json(narrowed, &[]),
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
                argument(key, schema, &definitions, values, keys),
                required.holds(key),
            )
        })
        .collect();
    // Keep `main`'s baseline layout (`joined` or `alternatives`), capping expanded nodes at
    // `max(NODES, base_nodes)` by crediting replaced value weights across their layout copies.
    let base_weights: Vec<(usize, bool)> = pairs.iter().map(|(p, r)| (p.nodes(), *r)).collect();
    let base_uses_alt = takes_alternatives(&base_weights);
    if matches!(keys, Keys::Dict) {
        let base_nodes = if base_uses_alt {
            alternatives_nodes(&base_weights)
        } else {
            joined_nodes(&base_weights)
        };
        let may_start = properties
            .keys()
            .position(|k| required.holds(k))
            .map_or(properties.len(), |at| at + 1);
        let mut walk = PythonWalk::with_budget(NODES.saturating_sub(base_nodes));
        for (at, ((key, schema), (pair, _))) in properties.iter().zip(&mut pairs).enumerate() {
            if definitions.reaches_resource_or_uri_ref(schema) {
                continue;
            }
            walk.copies = if base_uses_alt {
                2
            } else {
                copies_at(at, may_start)
            };
            let saved = (walk.nodes, walk.bytes);
            walk.nodes = walk
                .nodes
                .saturating_add(pair.nodes().saturating_sub(2).saturating_mul(walk.copies));
            if let Some(py_val) = python_value_opt(schema, &definitions, &[], &mut walk, true) {
                if base_nodes > NODES {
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
    definitions: &Definitions<'_>,
    values: Values,
    keys: Keys,
) -> Grammar {
    let (key, value) = match keys {
        Keys::Keyword => (format!("{key}="), value(schema, definitions, values)),
        Keys::Dict => (
            format!("'{}': ", escape(key, '\'')),
            pinned(schema, definitions, values).unwrap_or_else(|| {
                open_json(
                    if definitions.pointers_resolve(schema) {
                        definitions.attached_to(schema)
                    } else {
                        json!({})
                    },
                    &[],
                )
            }),
        ),
    };
    Grammar::Sequence(vec![Grammar::ConstString(key), value])
}

/// How many levels of nested objects and lists a Python value spells before falling back to JSON.
const NESTED: usize = 4;
const BYTES: usize = 64 * 1024;
const HOPS: usize = 256;
/// Leaves room for Seed-OSS's outer structural-tag framing under `serde_json`'s 128 nesting cap.
const MAX_SEED_VALUE_DEPTH: usize = 113;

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
pub(super) struct PythonWalk<'a> {
    expanding: HashSet<&'a str>,
    depth: usize,
    nodes: usize,
    bytes: usize,
    hops: usize,
    copies: usize,
}

impl PythonWalk<'_> {
    pub(super) fn with_budget(nodes: usize) -> Self {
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

const LOCAL_DEFS_KEYS: [&str; 2] = ["$defs", "definitions"];

fn declares_local_defs(node: &Value) -> bool {
    node.as_object()
        .is_some_and(|map| LOCAL_DEFS_KEYS.iter().any(|k| map.contains_key(*k)))
}

fn has_control(text: &str) -> bool {
    text.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn holds_excluded(text: &str, excludes: &[String]) -> bool {
    excludes.iter().any(|word| text.contains(word.as_str()))
}

fn open_container_kind(schema: &Value, definitions: &Definitions<'_>) -> Option<&'static str> {
    let mut seen = Vec::new();
    let mut node = schema;
    while let Some(pointer) = node.get("$ref").and_then(Value::as_str) {
        if !has_only(node, &["$ref"]) || seen.len() >= HOPS || seen.contains(&pointer) {
            return None;
        }
        let target = definitions.target_of(node)?;
        seen.push(pointer);
        node = target;
    }
    match node.get("type").and_then(Value::as_str) {
        Some("object")
            if has_only(
                node,
                &[
                    "type",
                    "properties",
                    "additionalProperties",
                    "minProperties",
                ],
            ) && node
                .get("properties")
                .is_none_or(|p| p.as_object().is_some_and(serde_json::Map::is_empty))
                && node
                    .get("additionalProperties")
                    .is_none_or(|a| a == &Value::Bool(true) || has_only(a, &[]))
                && node
                    .get("minProperties")
                    .is_none_or(|m| m.as_u64() == Some(0)) =>
        {
            Some("object")
        }
        Some("array")
            if has_only(node, &["type", "items", "minItems"])
                && node
                    .get("items")
                    .is_none_or(|i| i == &Value::Bool(true) || has_only(i, &[]))
                && node.get("minItems").is_none_or(|m| m.as_u64() == Some(0)) =>
        {
            Some("array")
        }
        _ => None,
    }
}

fn is_open_container(schema: &Value, definitions: &Definitions<'_>) -> bool {
    open_container_kind(schema, definitions).is_some()
}

pub(super) fn is_python_container_ref(schema: &Value, definitions: &Definitions<'_>) -> bool {
    if !definitions.pointers_resolve(schema) {
        return false;
    }
    let mut seen = Vec::new();
    let mut node = schema;
    while node.get("type").is_none() {
        let Some(pointer) = node.get("$ref").and_then(Value::as_str) else {
            return false;
        };
        if seen.len() >= HOPS || seen.contains(&pointer) {
            return false;
        }
        let Some(target) = definitions.target_of(node) else {
            return false;
        };
        seen.push(pointer);
        node = target;
    }
    matches!(
        node.get("type").and_then(Value::as_str),
        Some("object" | "array")
    )
}

/// Bounded Python object or array for a tagged Python-spelling parameter; returns `None` for open
/// containers, resource/URI `$ref`s, local `$defs` refs, marker/control literals, or spent budgets.
pub(super) fn python_container<'a>(
    schema: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    if is_open_container(schema, definitions) || definitions.reaches_resource_or_uri_ref(schema) {
        return None;
    }
    python_value(schema, definitions, excludes, walk)
}

struct Pieces {
    json_schema: usize,
    sequence: usize,
    or: usize,
    optional: usize,
    pair_key: usize,
    after_req: usize,
    after_opt: usize,
    object_tag: usize,
    enum_word: usize,
    array_non_empty: (usize, usize),
    array_optional: (usize, usize),
}

fn pieces() -> &'static Pieces {
    static PIECES: OnceLock<Pieces> = OnceLock::new();
    PIECES.get_or_init(|| {
        let empty = Grammar::ConstString(String::new());
        let empty_len = json_len(&empty);
        let str_empty = json_len("");
        let sequence = json_len(&Grammar::Sequence(Vec::new()));
        let or = json_len(&Grammar::Or(Vec::new()));
        let optional = json_len(&Grammar::Optional(Box::new(empty.clone()))) - empty_len;
        let pair_key = json_len(&Grammar::Sequence(vec![empty.clone(), empty.clone()]))
            - empty_len
            - str_empty;
        let after_req = json_len(&Grammar::Sequence(vec![
            Grammar::ConstString(", ".to_string()),
            empty.clone(),
        ])) - empty_len
            + 1;
        let after_opt = optional + after_req;
        let object_tag = json_len(&Grammar::Tag(Tag::new("{", empty.clone(), "}"))) - empty_len;
        let enum_word = json_len(&Grammar::Or(quoted("", Values::Python))) - or - 2 * str_empty + 1;
        let arr_body = repeated(empty.clone(), ", ");
        let arr_ne = Grammar::Tag(Tag::new("[", arr_body.clone(), "]"));
        let arr_opt = Grammar::Tag(Tag::new("[", Grammar::Optional(Box::new(arr_body)), "]"));
        Pieces {
            json_schema: json_len(&open_json(Value::Null, &[])) - json_len(&Value::Null),
            sequence,
            or,
            optional,
            pair_key,
            after_req,
            after_opt,
            object_tag,
            enum_word,
            array_non_empty: (
                arr_ne.nodes() - 2 * empty.nodes(),
                json_len(&arr_ne) - 2 * empty_len,
            ),
            array_optional: (
                arr_opt.nodes() - 2 * empty.nodes(),
                json_len(&arr_opt) - 2 * empty_len,
            ),
        }
    })
}

fn has_only(node: &Value, allowed: &[&str]) -> bool {
    node.as_object().is_some_and(|map| {
        map.keys()
            .all(|k| METADATA.contains(&k.as_str()) || allowed.contains(&k.as_str()))
    })
}

fn python_value_opt<'a>(
    schema: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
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
                "object" => python_object(node, definitions, excludes, walk),
                "array" => python_array(node, definitions, excludes, walk),
                _ => None,
            }
        } else {
            python_typed(node, definitions, excludes, walk)
        }
    })();
    for pointer in pushed {
        walk.expanding.remove(pointer);
    }
    built
}

fn python_value<'a>(
    schema: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    if !definitions.pointers_resolve(schema) {
        let leaf = open_json(json!({}), excludes);
        walk.charge(leaf.nodes(), json_len(&leaf))?;
        return Some(leaf);
    }
    let saved = (walk.nodes, walk.bytes);
    if !excludes.is_empty() {
        if let Some(kind) = open_container_kind(schema, definitions) {
            if let Some(open) = open_python_container(kind, excludes, walk) {
                if serialized_json_depth(&open) <= MAX_SEED_VALUE_DEPTH {
                    return Some(open);
                }
            }
            (walk.nodes, walk.bytes) = saved;
        }
    }
    if let Some(py) = python_value_opt(schema, definitions, excludes, walk, false) {
        if excludes.is_empty() || serialized_json_depth(&py) <= MAX_SEED_VALUE_DEPTH {
            return Some(py);
        }
    }
    (walk.nodes, walk.bytes) = saved;
    if declares_local_defs(schema) && has_local_reference(schema) {
        return None;
    }
    let byte_limit = walk.bytes / walk.copies.max(1);
    let overhead = if excludes.is_empty() {
        pieces().json_schema
    } else {
        json_len(&open_json(Value::Null, excludes)) - json_len(&Value::Null)
    };
    let schema_limit = byte_limit.checked_sub(overhead)?;
    let attached = if excludes.is_empty() {
        definitions.reached_within(schema, schema_limit, |v| sent_bytes_within(v, schema_limit))?;
        definitions.attached_to(schema)
    } else {
        let merged = merge_ref_siblings(schema, definitions)?;
        definitions.reached_within(&merged, schema_limit, |v| {
            sent_bytes_within(v, schema_limit)
        })?;
        let mut attached = definitions.attached_to(&merged);
        if !normalize_seed_json(&mut attached, definitions, &mut Vec::new())
            || has_unsafe_json_literal(&attached, excludes)
        {
            return None;
        }
        attached
    };
    let leaf = open_json(attached, excludes);
    if !excludes.is_empty() && serialized_json_depth(&leaf) > MAX_SEED_VALUE_DEPTH {
        return None;
    }
    walk.charge(leaf.nodes(), json_len(&leaf))?;
    Some(leaf)
}

fn python_enum_or_const(
    node: &Value,
    excludes: &[String],
    walk: &mut PythonWalk<'_>,
) -> Option<Grammar> {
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
            if words_list
                .iter()
                .any(|w| has_control(w) || holds_excluded(w, excludes))
            {
                return None;
            }
            let p = pieces();
            let bytes = (p.or - 1).saturating_add(
                words_list
                    .iter()
                    .map(|w| {
                        json_len(escape(w, '"').as_str())
                            .saturating_add(json_len(escape(w, '\'').as_str()))
                            .saturating_add(p.enum_word)
                    })
                    .sum::<usize>(),
            );
            walk.charge(1 + 2 * words_list.len(), bytes)?;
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
        walk.charge(g.nodes(), json_len(&g))?;
        return Some(g);
    }
    None
}

fn python_typed<'a>(
    node: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
    walk: &mut PythonWalk<'a>,
) -> Option<Grammar> {
    if node.get("const").is_some() || node.get("enum").is_some() {
        return python_enum_or_const(node, excludes, walk);
    }
    let g = match node.get("type").and_then(Value::as_str)? {
        "string" if has_only(node, &["type"]) => {
            if excludes.is_empty() {
                nested_python_string()
            } else {
                excluded_python_string(excludes)
            }
        }
        "boolean" if has_only(node, &["type"]) => words(&["True", "False"]),
        "null" if has_only(node, &["type"]) => Grammar::ConstString("None".to_string()),
        "object" => return python_object(node, definitions, excludes, walk),
        "array" => return python_array(node, definitions, excludes, walk),
        _ => return None,
    };
    walk.charge(g.nodes(), json_len(&g))?;
    Some(g)
}

fn python_object<'a>(
    node: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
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
    if properties
        .keys()
        .any(|key| has_control(key) || holds_excluded(key, excludes))
    {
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
    let may_start = properties
        .keys()
        .position(|k| required.holds(k))
        .map_or(properties.len(), |at| at + 1);
    let key_strs: Vec<String> = properties
        .keys()
        .map(|k| format!("'{}': ", escape(k, '\'')))
        .collect();
    let p = pieces();
    let min_weights: Vec<(usize, bool)> =
        properties.keys().map(|k| (2, required.holds(k))).collect();
    let key_bytes: Vec<(usize, bool)> = properties
        .keys()
        .zip(&key_strs)
        .map(|(k, s)| (p.pair_key + json_len(s.as_str()), required.holds(k)))
        .collect();
    let base = (
        1 + joined_nodes(&min_weights),
        object_framing_bytes(&key_bytes),
    );
    walk.charge(base.0, base.1)?;
    let (saved_depth, saved_copies, after) = (walk.depth, walk.copies, (walk.nodes, walk.bytes));
    walk.depth = next_depth;
    let built: Option<Vec<(Grammar, bool)>> = properties
        .iter()
        .zip(key_strs)
        .enumerate()
        .map(|(at, ((key, prop), key_str))| {
            walk.copies = saved_copies.saturating_mul(copies_at(at, may_start));
            let pair = Grammar::Sequence(vec![
                Grammar::ConstString(key_str),
                python_value(prop, definitions, excludes, walk)?,
            ]);
            Some((pair, required.holds(key)))
        })
        .collect();
    (walk.depth, walk.copies) = (saved_depth, saved_copies);
    let pairs = built?;
    let obj = Grammar::Tag(Tag::new("{", joined(&pairs, ", "), "}"));
    walk.reconcile(after, base, (obj.nodes(), json_len(&obj)))?;
    Some(obj)
}

fn object_framing_bytes(pairs: &[(usize, bool)]) -> usize {
    let p = pieces();
    let first_required = pairs.iter().position(|(_, required)| *required);
    let may_start = first_required.map_or(pairs.len(), |at| at + 1);
    let mut after = 0usize;
    let mut starts = 0usize;
    for (at, &(pair_bytes, required)) in pairs.iter().enumerate().rev() {
        if at < may_start {
            starts = starts
                .saturating_add(p.sequence)
                .saturating_add(pair_bytes)
                .saturating_add(after);
        }
        let step = if required { p.after_req } else { p.after_opt }.saturating_add(pair_bytes);
        after = after.saturating_add(step);
    }
    let or = if may_start > 1 {
        p.or - 1 + may_start
    } else {
        0
    };
    let optional = if first_required.is_none() {
        p.optional
    } else {
        0
    };
    p.object_tag
        .saturating_add(starts)
        .saturating_add(or)
        .saturating_add(optional)
}

fn python_array<'a>(
    node: &'a Value,
    definitions: &Definitions<'a>,
    excludes: &[String],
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
    let p = pieces();
    let base = if non_empty {
        p.array_non_empty
    } else {
        p.array_optional
    };
    walk.charge(base.0, base.1)?;
    let (saved_depth, saved_copies, after) = (walk.depth, walk.copies, (walk.nodes, walk.bytes));
    (walk.depth, walk.copies) = (next_depth, saved_copies.saturating_mul(2));
    let item = python_value(items, definitions, excludes, walk);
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
    walk.reconcile(after, base, (list.nodes(), json_len(&list)))?;
    Some(list)
}

fn value(schema: &Value, definitions: &Definitions<'_>, values: Values) -> Grammar {
    pinned(schema, definitions, values).unwrap_or_else(any_value)
}

/// The `enum` is read through the property's `$ref`, so a reference to a definition holding one
/// (Pydantic's `Enum` field) is quoted as the template quotes it.
fn pinned(schema: &Value, definitions: &Definitions<'_>, values: Values) -> Option<Grammar> {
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
        r"|\\u[dD][89aAbB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]",
        r"|\\U0000[0-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|\\U0000[dD][0-7][0-9a-fA-F][0-9a-fA-F]",
        r"|\\U000[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|\\U0010[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
    );
    Grammar::Regex(format!(
        r#""[^"\\\n\r]*(({ESC})[^"\\\n\r]*)*"|'[^'\\\n\r]*(({ESC})[^'\\\n\r]*)*'"#
    ))
}

fn excluded_python_string(excludes: &[String]) -> Grammar {
    const ESC_BODY: &str = concat!(
        r#"["'\\/abfnrtv]"#,
        r"|x[0-9a-fA-F][0-9a-fA-F]",
        r"|u[0-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|u[dD][0-7][0-9a-fA-F][0-9a-fA-F]",
        r"|u[dD][89aAbB][0-9a-fA-F][0-9a-fA-F]\\u[dD][c-fC-F][0-9a-fA-F][0-9a-fA-F]",
        r"|U0000[0-9a-ce-fA-CE-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|U0000[dD][0-7][0-9a-fA-F][0-9a-fA-F]",
        r"|U000[1-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
        r"|U0010[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]",
    );
    let mut stopped = vec!["\n".to_string(), "\r".to_string()];
    stopped.extend(excludes.iter().cloned());
    let escape = Grammar::Regex(ESC_BODY.to_string());
    let quoted = |quote: &str| {
        Grammar::Tag(Tag::new(
            quote,
            Grammar::TriggeredTags {
                triggers: vec!["\\".to_string()],
                excludes: stopped.clone(),
                tags: vec![Tag::new("\\", escape.clone(), String::new())],
                at_least_one: false,
                stop_after_first: false,
            },
            quote,
        ))
    };
    Grammar::Or(vec![quoted("\""), quoted("'")])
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
/// escapes apply there. For marker-excluding callers, xgrammar's strict mode closes unannotated
/// objects and arrays, so [`normalize_seed_json`] marks them open before emitting the leaf.
fn open_json(schema: Value, excludes: &[String]) -> Grammar {
    let scalar = matches!(
        schema.get("type").and_then(Value::as_str),
        Some("integer" | "number" | "boolean" | "null")
    );
    Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: if scalar {
            Vec::new()
        } else {
            excludes.to_vec()
        },
        whitespace: Whitespace::Free,
    }
}

fn open_python_scalar(excludes: &[String]) -> Grammar {
    Grammar::Or(vec![
        excluded_python_string(excludes),
        Grammar::Regex(
            r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?|True|False|None|true|false|null"
                .to_string(),
        ),
    ])
}

fn open_python_pairs(val: Grammar, excludes: &[String]) -> Grammar {
    let pair = Grammar::Sequence(vec![
        Grammar::Regex(r"\s*".to_string()),
        excluded_python_string(excludes),
        Grammar::Regex(r"\s*:\s*".to_string()),
        val,
    ]);
    Grammar::Tag(Tag::new(
        "{",
        Grammar::Optional(Box::new(repeated(pair, ","))),
        "}",
    ))
}

fn open_python_list(val: Grammar) -> Grammar {
    let item = Grammar::Sequence(vec![Grammar::Regex(r"\s*".to_string()), val]);
    Grammar::Tag(Tag::new(
        "[",
        Grammar::Optional(Box::new(repeated(item, ","))),
        "]",
    ))
}

fn open_python_container(
    kind: &str,
    excludes: &[String],
    walk: &mut PythonWalk<'_>,
) -> Option<Grammar> {
    let scalar = open_python_scalar(excludes);
    let hybrid = Grammar::Or(vec![
        scalar.clone(),
        open_json(
            json!({"type": "object", "additionalProperties": true}),
            excludes,
        ),
        open_json(json!({"type": "array", "items": true}), excludes),
    ]);
    for val in [hybrid, scalar] {
        let g = if kind == "object" {
            open_python_pairs(val, excludes)
        } else {
            open_python_list(val)
        };
        if walk.charge(g.nodes(), json_len(&g)).is_some() {
            return Some(g);
        }
    }
    None
}

fn merge_ref_siblings(schema: &Value, definitions: &Definitions<'_>) -> Option<Value> {
    let map = schema.as_object()?;
    if !map.contains_key("$ref") || has_only(schema, &["$ref", "$defs", "definitions"]) {
        return Some(schema.clone());
    }
    let mut chain: Vec<&serde_json::Map<String, Value>> = vec![map];
    let mut seen: Vec<&str> = Vec::new();
    let mut cur = schema;
    while let Some(pointer) = cur.get("$ref").and_then(Value::as_str) {
        if seen.len() >= HOPS || seen.contains(&pointer) {
            return None;
        }
        let target = definitions.target_of(cur)?;
        let target_map = target.as_object()?;
        seen.push(pointer);
        chain.push(target_map);
        cur = target;
    }
    let mut merged = chain.pop()?.clone();
    merged.remove("$ref");
    while let Some(outer) = chain.pop() {
        for (k, v) in outer {
            if k == "$ref" || k == "$defs" || k == "definitions" || METADATA.contains(&k.as_str()) {
                continue;
            }
            match merged.get_mut(k) {
                None => {
                    merged.insert(k.clone(), v.clone());
                }
                Some(existing) if existing == v => {}
                Some(Value::Array(base)) if k == "required" => {
                    let extra = v.as_array()?;
                    for item in extra {
                        if !base.contains(item) {
                            base.push(item.clone());
                        }
                    }
                }
                Some(existing)
                    if matches!(
                        k.as_str(),
                        "minItems" | "minProperties" | "minLength" | "minimum" | "exclusiveMinimum"
                    ) =>
                {
                    if v.as_f64()? > existing.as_f64()? {
                        *existing = v.clone();
                    }
                }
                Some(existing)
                    if matches!(
                        k.as_str(),
                        "maxItems" | "maxProperties" | "maxLength" | "maximum" | "exclusiveMaximum"
                    ) =>
                {
                    if v.as_f64()? < existing.as_f64()? {
                        *existing = v.clone();
                    }
                }
                Some(existing)
                    if matches!(
                        k.as_str(),
                        "additionalProperties"
                            | "items"
                            | "unevaluatedProperties"
                            | "unevaluatedItems"
                    ) =>
                {
                    if *v == Value::Bool(false) || *existing == Value::Bool(true) {
                        *existing = v.clone();
                    } else if *existing != Value::Bool(false) && *v != Value::Bool(true) {
                        return None;
                    }
                }
                Some(Value::Object(base)) if k == "properties" => {
                    let extra = v.as_object()?;
                    for (pk, pv) in extra {
                        match base.get(pk) {
                            None => {
                                base.insert(pk.clone(), pv.clone());
                            }
                            Some(old) if old == pv => {}
                            Some(_) => return None,
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some(Value::Object(merged))
}

fn normalize_seed_json(
    node: &mut Value,
    definitions: &Definitions<'_>,
    inlined: &mut Vec<String>,
) -> bool {
    let mut pushed = false;
    if let Some(pointer) = node
        .as_object()
        .and_then(|m| m.get("$ref"))
        .and_then(Value::as_str)
        .filter(|_| !has_only(node, &["$ref", "$defs", "definitions"]))
    {
        if inlined.len() >= HOPS || inlined.iter().any(|seen| seen == pointer) {
            return false;
        }
        let pointer = pointer.to_string();
        let Some(mut merged) = merge_ref_siblings(node, definitions) else {
            return false;
        };
        if let (Some(old), Some(new)) = (node.as_object(), merged.as_object_mut()) {
            for key in LOCAL_DEFS_KEYS {
                if let Some(defs) = old.get(key) {
                    new.entry(key.to_string()).or_insert_with(|| defs.clone());
                }
            }
        }
        *node = merged;
        inlined.push(pointer);
        pushed = true;
    }
    let ok = (|| {
        let Some(map) = node.as_object_mut() else {
            return true;
        };
        match map.get("type").and_then(Value::as_str) {
            Some("array")
                if !map.contains_key("items") && !map.contains_key("unevaluatedItems") =>
            {
                let prefix_len = map
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .map(|a| a.len() as u64);
                let min = map.get("minItems").and_then(Value::as_u64).unwrap_or(0);
                if prefix_len.is_none_or(|len| min > len) {
                    map.insert("items".to_string(), Value::Bool(true));
                }
            }
            Some("object")
                if !map.contains_key("additionalProperties")
                    && !map.contains_key("patternProperties")
                    && !map.contains_key("unevaluatedProperties") =>
            {
                let declared = map
                    .get("properties")
                    .and_then(Value::as_object)
                    .map_or(0, |p| p.len() as u64);
                let min = map
                    .get("minProperties")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if declared == 0 || min > declared {
                    map.insert("additionalProperties".to_string(), Value::Bool(true));
                }
            }
            _ => {}
        }
        for sub in [
            "items",
            "additionalProperties",
            "unevaluatedItems",
            "unevaluatedProperties",
            "contains",
            "not",
            "if",
            "then",
            "else",
        ] {
            if let Some(v) = map.get_mut(sub) {
                if !normalize_seed_json(v, definitions, inlined) {
                    return false;
                }
            }
        }
        for arr in ["prefixItems", "anyOf", "oneOf", "allOf"] {
            if let Some(list) = map.get_mut(arr).and_then(Value::as_array_mut) {
                for v in list {
                    if !normalize_seed_json(v, definitions, inlined) {
                        return false;
                    }
                }
            }
        }
        for obj_key in [
            "properties",
            "patternProperties",
            "$defs",
            "definitions",
            "dependentSchemas",
        ] {
            if let Some(obj) = map.get_mut(obj_key).and_then(Value::as_object_mut) {
                for v in obj.values_mut() {
                    if !normalize_seed_json(v, definitions, inlined) {
                        return false;
                    }
                }
            }
        }
        true
    })();
    if pushed {
        inlined.pop();
    }
    ok
}

fn value_holds_unsafe(v: &Value, excludes: &[String]) -> bool {
    match v {
        Value::String(s) => has_control(s) || holds_excluded(s, excludes),
        Value::Array(items) => items.iter().any(|x| value_holds_unsafe(x, excludes)),
        Value::Object(map) => map.iter().any(|(k, val)| {
            has_control(k) || holds_excluded(k, excludes) || value_holds_unsafe(val, excludes)
        }),
        _ => false,
    }
}

fn has_unsafe_json_literal(node: &Value, excludes: &[String]) -> bool {
    let bad = |s: &str| has_control(s) || holds_excluded(s, excludes);
    let Some(map) = node.as_object() else {
        return false;
    };
    if map
        .get("const")
        .is_some_and(|v| value_holds_unsafe(v, excludes))
    {
        return true;
    }
    if map
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| value_holds_unsafe(v, excludes)))
    {
        return true;
    }
    if map.get("pattern").and_then(Value::as_str).is_some_and(bad) {
        return true;
    }
    for key_map in ["properties", "patternProperties"] {
        if let Some(obj) = map.get(key_map).and_then(Value::as_object) {
            if obj.keys().any(|k| bad(k))
                || obj.values().any(|v| has_unsafe_json_literal(v, excludes))
            {
                return true;
            }
        }
    }
    for sub in [
        "items",
        "additionalProperties",
        "unevaluatedItems",
        "unevaluatedProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
    ] {
        if let Some(v) = map.get(sub) {
            if has_unsafe_json_literal(v, excludes) {
                return true;
            }
        }
    }
    for arr in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(list) = map.get(arr).and_then(Value::as_array) {
            if list.iter().any(|v| has_unsafe_json_literal(v, excludes)) {
                return true;
            }
        }
    }
    for defs_key in ["$defs", "definitions", "dependentSchemas"] {
        if let Some(obj) = map.get(defs_key).and_then(Value::as_object) {
            if obj.values().any(|v| has_unsafe_json_literal(v, excludes)) {
                return true;
            }
        }
    }
    false
}

fn serialized_json_depth<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    struct Counter {
        in_str: bool,
        escaped: bool,
        depth: usize,
        max_depth: usize,
    }
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            for &b in bytes {
                if self.in_str {
                    if self.escaped {
                        self.escaped = false;
                    } else if b == b'\\' {
                        self.escaped = true;
                    } else if b == b'"' {
                        self.in_str = false;
                    }
                } else {
                    match b {
                        b'"' => self.in_str = true,
                        b'{' | b'[' => {
                            self.depth += 1;
                            self.max_depth = self.max_depth.max(self.depth);
                        }
                        b'}' | b']' => self.depth = self.depth.saturating_sub(1),
                        _ => {}
                    }
                }
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter {
        in_str: false,
        escaped: false,
        depth: 0,
        max_depth: 0,
    };
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => counter.max_depth,
        Err(_) => usize::MAX,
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
                    let pair = argument(key, property, &definitions, Values::Python, keys);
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
                &definitions,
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
                let pair = argument(key, property, &definitions, Values::Python, Keys::Dict);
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
            value(units, &definitions, Values::Json).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "\"f\""},
            ]})
        );
        assert_eq!(
            value(units, &definitions, Values::Python).to_json(),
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
            r"'\x41\u0041\uD7FF\uD83D\uDE00\U00000041\U0000D7FF\U000f0000\U0010ffff'",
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
            r"'\U00110000'",
            r"'\U0000D800'",
            r"'\UZZZZZZZZ'",
            "'a\nb'",
            "'a\rb'",
        ] {
            assert!(!re.is_match(invalid), "should refuse {invalid}");
        }
        for malformed in [
            r"'\xZZ'",
            r"'\x4'",
            r"'\uZZZZ'",
            r"'\uD800'",
            r"'\uDC00'",
            r"'\U00110000'",
            r"'\U0000D800'",
            r"'\UZZZZZZZZ'",
        ] {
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
    fn a_dicts_top_level_layout_and_node_budget_are_preserved() {
        let enum_vals =
            |n: usize| -> Vec<Value> { (0..n).map(|i| value!(format!("v{i}"))).collect() };

        // Baseline `joined` above `NODES` stays `joined` and never grows past baseline weight.
        let enum_then_required_list = value!({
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
        for (name, schema) in [
            ("enum_then_required_list", enum_then_required_list),
            ("exact4097", exact4097),
        ] {
            let dict = pairs(&schema, Values::Python, Keys::Dict).expect("pairs");
            assert_eq!(dict.to_json()["type"], "or", "{name} flipped out of joined");
            assert!(
                dict.to_json()
                    .to_string()
                    .contains(r#""type":"json_schema""#),
                "{name} expanded past baseline weight"
            );
        }

        // Baseline `alternatives` stays `alternatives` and stays within `NODES`.
        let mut nulls33 = serde_json::Map::new();
        for i in 0..33 {
            nulls33.insert(format!("n{i:02}"), value!({"type": "null"}));
        }
        nulls33.insert(
            "arr".into(),
            value!({"type": "array", "items": {"type": "string", "const": "a".repeat(7500)}}),
        );
        let nulls_then_long_const =
            value!({"type": "object", "properties": nulls33, "required": ["arr"]});
        let alt_long_dict =
            pairs(&nulls_then_long_const, Values::Python, Keys::Dict).expect("pairs");
        assert_eq!(alt_long_dict.to_json()["type"], "optional");
        let alt_long_g = formats::sarashina()
            .grammar(&[tool("f", nulls_then_long_const)], true, false)
            .expect("grammar");
        assert!(
            alt_long_g.payload_len() < 160 * 1024,
            "nulls_then_long_const: {} B",
            alt_long_g.payload_len()
        );

        let three_opt_alt = value!({
            "type": "object",
            "properties": {
                "arr_enum": {"type": "array", "items": {"type": "string", "enum": enum_vals(100)}},
                "big_enum": {"type": "string", "enum": enum_vals(900)},
                "str_arr": {"type": "array", "items": {"type": "string"}, "default": enum_vals(600)},
            },
        });
        let three_alt_dict = pairs(&three_opt_alt, Values::Python, Keys::Dict).expect("pairs");
        assert_eq!(three_alt_dict.to_json()["type"], "optional");
        assert!(
            three_alt_dict.nodes() <= NODES,
            "alternatives overshot NODES: {} > {NODES}",
            three_alt_dict.nodes()
        );

        // Under `alternatives`, 2-copy byte budgeting caps a 9 KB const while small arrays expand.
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
        assert!(alt_small_d
            .to_json()
            .to_string()
            .contains(r#""type":"tag","begin":"[""#));
        let alt_big_d = pairs(
            &value!({"type": "object", "properties": alt_big, "required": ["arr"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(alt_big_d.to_json()["type"], "optional");
        assert!(alt_big_d
            .to_json()
            .to_string()
            .contains(r#""type":"json_schema""#));

        // Baseline value weight credit lets a shrinking array expand near `NODES`, while above
        // `NODES` the budget resets so a later sibling cannot grow.
        let big_default: Vec<Value> = (0..80).map(|i| value!(i)).collect();
        let mut near_cap = serde_json::Map::new();
        near_cap.insert(
            "e".into(),
            value!({"type": "string", "enum": enum_vals(2019)}),
        );
        near_cap.insert(
            "shrink".into(),
            value!({"type": "array", "items": {"type": "string"}, "default": big_default}),
        );
        let near_cap_d = pairs(
            &value!({"type": "object", "properties": near_cap, "required": ["shrink"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(near_cap_d.to_json()["type"], "or");
        assert!(near_cap_d
            .to_json()
            .to_string()
            .contains(r#""type":"tag","begin":"[""#));

        let mut over_cap = serde_json::Map::new();
        over_cap.insert(
            "e".into(),
            value!({"type": "string", "enum": enum_vals(2030)}),
        );
        over_cap.insert(
            "shrink".into(),
            value!({"type": "array", "items": {"type": "string"}, "default": big_default}),
        );
        over_cap.insert(
            "grow".into(),
            value!({"type": "array", "items": {"type": "string"}}),
        );
        let over_cap_d = pairs(
            &value!({"type": "object", "properties": over_cap, "required": ["shrink", "grow"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs");
        assert_eq!(over_cap_d.to_json()["type"], "or");
        let over_cap_s = over_cap_d.to_json().to_string();
        assert!(over_cap_s.contains(r#""value":"'shrink': "},{"type":"tag""#));
        assert!(over_cap_s.contains(r#""value":"'grow': "},{"type":"json_schema""#));
    }

    #[test]
    fn a_dicts_nested_types_and_control_characters_fall_back_to_json() {
        let bad_types = value!({
            "type": "object",
            "properties": {
                "union_bool_enum": {"type": "array", "items": {"type": ["boolean", "null"], "enum": ["x"]}},
                "union_int_const": {"type": "array", "items": {"type": ["integer", "null"], "const": "hello"}},
                "num_type": {"type": "array", "items": {"type": 123, "const": "hello"}},
                "bad_enum": {"type": "array", "items": {"enum": "x", "const": "only"}},
            },
            "required": ["union_bool_enum", "union_int_const", "num_type", "bad_enum"],
        });
        let bt = dicts_payload(&[tool("f", bad_types)], true);
        for tok in ["'x'", "'hello'", "'only'"] {
            assert!(!bt.contains(tok), "unexpected Python literal {tok} in {bt}");
        }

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
        let ctrl_val_box = value!({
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
        assert!(
            !dicts_payload(&[tool("f", ctrl_val_box)], true).contains(r#""value":"'a': ""#),
            "6x escaped control string value should abort box"
        );

        let mut ctrl_key_map = serde_json::Map::new();
        ctrl_key_map.insert(ctrl10k, value!(1));
        let ctrl_key_default = Value::Object(ctrl_key_map);
        let ctrl_key_box = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer", "default": ctrl_key_default},
                        "b": {"type": "integer", "default": ctrl_key_default},
                        "c": {"type": "integer", "default": ctrl_key_default},
                    },
                    "required": ["a", "b", "c"],
                }
            },
            "required": ["box"],
        });
        assert!(
            !dicts_payload(&[tool("f", ctrl_key_box)], true).contains(r#""value":"'a': ""#),
            "6x escaped control object key should abort box"
        );
    }

    #[test]
    fn a_dicts_nested_scopes_and_shared_refs_behave_safely() {
        let shadowing_item_defs = value!({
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
        let shadow_dict = pairs(&shadowing_item_defs, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        let shadow_val = &shadow_dict["elements"][0]["elements"][1];
        assert_eq!(shadow_val["type"], "json_schema");
        assert_eq!(
            shadow_val["json_schema"]["$defs"]["B"],
            value!({"type": "boolean"})
        );
        assert_eq!(
            shadow_val["json_schema"]["items"]["$defs"]["B"],
            value!({"type": "string"})
        );

        let ref_free_local_defs = value!({
            "type": "object",
            "properties": {
                "cfg": {
                    "type": "object",
                    "properties": {
                        "n": {"type": "integer", "$defs": {}},
                        "ok": {"type": "boolean"},
                    },
                    "required": ["n", "ok"],
                }
            },
            "required": ["cfg"],
        });
        let rf_dict = pairs(&ref_free_local_defs, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(rf_dict["elements"][0]["elements"][1]["type"], "tag");
        let rf_s = rf_dict.to_string();
        assert!(rf_s.contains(r#""value":"'ok': ""#), "{rf_s}");
        assert!(rf_s.contains(r#""value":"True""#), "{rf_s}");

        let sibling_id = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"$id": "urn:example:n", "type": "integer"},
                        "b": {"$ref": "urn:example:n"},
                    },
                    "required": ["a", "b"],
                }
            },
            "required": ["box"],
        });
        let sid_dict = pairs(&sibling_id, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            sid_dict["elements"][0]["elements"][1]["type"], "json_schema",
            "sibling $id resource must keep enclosing object as one JSON schema"
        );

        let defs_id = value!({
            "type": "object",
            "$defs": {"N": {"$id": "urn:example:n", "type": "integer"}},
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"$ref": "#/$defs/N"},
                        "b": {"$ref": "urn:example:n"},
                    },
                    "required": ["a", "b"],
                }
            },
            "required": ["box"],
        });
        let defs_id_dict = pairs(&defs_id, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            defs_id_dict["elements"][0]["elements"][1]["type"], "json_schema",
            "$id reached through $defs must keep top-level property as one JSON schema"
        );

        let cross_sub_id = value!({
            "type": "object",
            "properties": {
                "top": {
                    "type": "object",
                    "properties": {
                        "x": {
                            "type": "object",
                            "properties": {"a": {"$id": "urn:example:n", "type": "integer"}},
                            "required": ["a"],
                        },
                        "y": {
                            "type": "object",
                            "properties": {"b": {"$ref": "urn:example:n"}},
                            "required": ["b"],
                        },
                    },
                    "required": ["x", "y"],
                }
            },
            "required": ["top"],
        });
        let cross_dict = pairs(&cross_sub_id, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            cross_dict["elements"][0]["elements"][1]["type"], "json_schema",
            "$id and URI $ref in separate sub-objects must keep top-level property as one JSON schema"
        );

        for (label, schema) in [
            (
                "$id reached only through $defs",
                value!({
                    "type": "object",
                    "$defs": {"N": {"$id": "urn:example:n", "type": "integer"}},
                    "properties": {
                        "box": {
                            "type": "object",
                            "properties": {
                                "a": {"$ref": "#/$defs/N"},
                                "b": {"type": "boolean"},
                            },
                            "required": ["a", "b"],
                        }
                    },
                    "required": ["box"],
                }),
            ),
            (
                "non-# URI $ref without inline $id",
                value!({
                    "type": "object",
                    "properties": {
                        "box": {
                            "type": "object",
                            "properties": {
                                "a": {"$ref": "urn:example:n"},
                                "b": {"type": "boolean"},
                            },
                            "required": ["a", "b"],
                        }
                    },
                    "required": ["box"],
                }),
            ),
            (
                "$id inside anyOf",
                value!({
                    "type": "object",
                    "properties": {
                        "box": {
                            "type": "object",
                            "properties": {
                                "a": {"anyOf": [{"$id": "urn:example:n", "type": "integer"}]},
                                "b": {"type": "boolean"},
                            },
                            "required": ["a", "b"],
                        }
                    },
                    "required": ["box"],
                }),
            ),
            (
                "$id inside items/not",
                value!({
                    "type": "object",
                    "properties": {
                        "arr": {
                            "type": "array",
                            "items": {"not": {"$id": "urn:example:n", "type": "integer"}},
                        }
                    },
                    "required": ["arr"],
                }),
            ),
        ] {
            let d = pairs(&schema, Values::Python, Keys::Dict)
                .expect("pairs")
                .to_json();
            assert_eq!(
                d["elements"][0]["elements"][1]["type"], "json_schema",
                "{label}"
            );
        }

        let prop_named_id = value!({
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "ok": {"type": "boolean"}},
                    "required": ["id", "ok"],
                }
            },
            "required": ["user"],
        });
        let pid_dict = pairs(&prop_named_id, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            pid_dict["elements"][0]["elements"][1]["type"], "tag",
            "property literally named `id` is not a schema resource keyword"
        );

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
    }

    #[test]
    fn a_dicts_nested_byte_budgets_and_large_root_defs_scale() {
        let mut req256 = serde_json::Map::new();
        let mut req256_names = Vec::new();
        for i in 0..256 {
            let k = format!("f{i:03}");
            req256.insert(k.clone(), value!({"$ref": "#/$defs/S"}));
            req256_names.push(value!(k));
        }
        let refs_to_long_default = value!({
            "type": "object",
            "$defs": {"S": {"type": "string", "default": "x".repeat(512 * 1024)}},
            "properties": {
                "box": {"type": "object", "properties": req256, "required": req256_names},
            },
            "required": ["box"],
        });
        let rld_dict = pairs(&refs_to_long_default, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            rld_dict["elements"][0]["elements"][1]["type"],
            "json_schema"
        );
        assert!(
            sent_bytes_within(
                &value!({"type": "integer", "description": "d".repeat(100_000)}),
                100,
            ) <= 100
        );
        assert_eq!(
            sent_bytes_within(
                &value!({"type": "string", "default": "x".repeat(512 * 1024)}),
                1024,
            ),
            1025
        );
        assert!(
            sent_bytes_within(
                &value!({"type": "object", "properties": {"description": {"type": "string", "description": "d".repeat(1000)}}}),
                200,
            ) < 100
        );
        assert!(
            sent_bytes_within(&value!({"const": "\x01".repeat(100)}), 500) > 500,
            "control-char JSON escaping must be counted"
        );

        let mut defs20k = serde_json::Map::with_capacity(20_001);
        defs20k.insert("A".into(), value!({"type": ["string"], "enum": ["x"]}));
        for i in 0..20_000 {
            defs20k.insert(format!("U{i}"), value!({"type": "string"}));
        }
        let mut req200 = serde_json::Map::with_capacity(200);
        let mut req200_names = Vec::with_capacity(200);
        for i in 0..200 {
            let k = format!("f{i:03}");
            req200.insert(k.clone(), value!({"$ref": "#/$defs/A"}));
            req200_names.push(value!(k));
        }
        let many_defs = value!({
            "type": "object",
            "$defs": defs20k,
            "properties": {
                "box": {"type": "object", "properties": req200, "required": req200_names},
            },
            "required": ["box"],
        });
        let md_dict = pairs(&many_defs, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(md_dict["elements"][0]["elements"][1]["type"], "tag");

        let mut flags20 = serde_json::Map::new();
        for i in 0..20 {
            flags20.insert(format!("feature_flag_{i:03}"), value!({"type": "boolean"}));
        }
        let twenty_flags = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": flags20}},
            "required": ["box"],
        });
        let tf_dict = pairs(&twenty_flags, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(
            tf_dict["elements"][0]["elements"][1]["type"], "tag",
            "20 optional booleans fit within BYTES"
        );

        // 19 optional booleans + optional boolean[] tail fits exact serialized BYTES (64,033 B).
        let mut bools19_tail = serde_json::Map::new();
        for i in 0..19 {
            bools19_tail.insert(format!("b{i:02}"), value!({"type": "boolean"}));
        }
        bools19_tail.insert(
            "tail".into(),
            value!({"type": "array", "items": {"type": "boolean"}}),
        );
        let b19_schema = value!({
            "type": "object",
            "properties": {"box": {"type": "object", "properties": bools19_tail}},
            "required": ["box"],
        });
        let b19_g = pairs(&b19_schema, Values::Python, Keys::Dict).expect("pairs");
        assert_eq!(
            json_len(&b19_g),
            serde_json::to_string(&b19_g).expect("json").len()
        );
        let mixed_leaves = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {"s": {"type": "string"}, "n": {"type": "integer"}},
                    "required": ["s", "n"],
                }
            },
            "required": ["box"],
        });
        let mixed_g = pairs(&mixed_leaves, Values::Python, Keys::Dict).expect("pairs");
        let mixed_s = serde_json::to_string(&mixed_g).expect("json");
        assert!(
            mixed_s.contains(r#""type":"regex""#) && mixed_s.contains(r#""type":"json_schema""#)
        );
        assert_eq!(json_len(&mixed_g), mixed_s.len());
        let b19_j = b19_g.to_json();
        let b19_s = b19_j.to_string();
        assert_eq!(b19_j["elements"][0]["elements"][1]["type"], "tag");
        assert!(
            b19_s.contains(r#""value":"'tail': "},{"type":"tag","begin":"[""#)
                && !b19_s.contains("json_schema")
        );

        // 29 optional strings and a required non-empty string array stay within BYTES, and an
        // optional boolean[][] beside a string and a 1,003-value enum stays within NODES.
        let mut strs29 = serde_json::Map::new();
        for i in 0..29 {
            strs29.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        strs29.insert(
            "arr".into(),
            value!({"type": "array", "items": {"type": "string"}, "minItems": 1}),
        );
        let s29_dict = pairs(
            &value!({"type": "object", "properties": strs29, "required": ["arr"]}),
            Values::Python,
            Keys::Dict,
        )
        .expect("pairs")
        .to_json();
        let s29_s = s29_dict.to_string();
        assert!(
            s29_s.contains(r#""value":"'arr': "},{"type":"tag","begin":"[""#)
                && !s29_s.contains("json_schema"),
            "nonempty string array and its string items after 29 optional strings should stay Python"
        );
        let enum1003: Vec<Value> = (0..1003).map(|i| value!(format!("v{i}"))).collect();
        let nested_bool_arr = value!({
            "type": "object",
            "properties": {
                "grid": {"type": "array", "items": {"type": "array", "items": {"type": "boolean"}}},
                "s": {"type": "string"},
                "e": {"type": "string", "enum": enum1003},
            },
        });
        let nba_dict = pairs(&nested_bool_arr, Values::Python, Keys::Dict).expect("pairs");
        assert!(nba_dict.nodes() <= NODES, "{} > {NODES}", nba_dict.nodes());
        assert!(
            nba_dict.to_json().to_string().contains(r#""value":"True""#),
            "boolean[][] should expand inner booleans within NODES"
        );

        let mut six_nulls = serde_json::Map::new();
        for i in 0..6 {
            six_nulls.insert(format!("n{i}"), value!({"type": "null"}));
        }
        let enum1922: Vec<Value> = (0..1922).map(|i| value!(format!("v{i}"))).collect();
        let tight_obj_budget = value!({
            "type": "object",
            "properties": {
                "e": {"type": "string", "enum": enum1922},
                "box": {"type": "object", "properties": six_nulls},
            },
            "required": ["box"],
        });
        let tight_obj_s = pairs(&tight_obj_budget, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json()
            .to_string();
        assert!(
            tight_obj_s.contains(r#""value":"'box': "},{"type":"tag","begin":"{""#),
            "six optional nulls fit within remaining NODES"
        );

        let enum2028: Vec<Value> = (0..2028).map(|i| value!(format!("v{i}"))).collect();
        let tight_bool_const = value!({
            "type": "object",
            "properties": {
                "e": {"type": "string", "enum": enum2028},
                "box": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "boolean", "const": true},
                        "b": {"type": "object", "properties": {"x": {"type": "null"}}},
                    },
                    "required": ["a", "b"],
                },
            },
            "required": ["box"],
        });
        let tight_bc_s = pairs(&tight_bool_const, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json()
            .to_string();
        assert!(
            tight_bc_s.contains(r#""value":"'box': "},{"type":"tag","begin":"{""#)
                && tight_bc_s.contains(r#""value":"'b': "},{"type":"json_schema""#),
            "boolean const must charge its full node so later sibling falls back without aborting box"
        );

        let enum700: Vec<Value> = (0..700).map(|i| value!(format!("v{i:03}"))).collect();
        let tight_enum = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": {"k": {"type": "string", "enum": enum700}},
                    "required": ["k"],
                }
            },
            "required": ["box"],
        });
        let tight_enum_s = pairs(&tight_enum, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json()
            .to_string();
        assert!(
            tight_enum_s.contains(r#""value":"'box': "},{"type":"tag","begin":"{""#)
                && !tight_enum_s.contains("json_schema"),
            "700-word nested string enum fits within BYTES"
        );

        // Boolean `enum` charges node/byte budget so a later sibling falls back while `box` stays Python.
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
        assert!(bs_dict
            .to_string()
            .contains(r#""value":"'tail': "},{"type":"json_schema""#));

        // JSON fallback leaf charges its bytes so a later sibling stays within `BYTES` and `box` stays Python.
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
        assert!(ls_dict
            .to_string()
            .contains(r#""value":"'lit': "},{"type":"json_schema""#));

        let mut key_sib_props = serde_json::Map::new();
        let long_key = "k".repeat(35_000);
        key_sib_props.insert(long_key.clone(), value!({"type": "null"}));
        key_sib_props.insert(
            "lit".into(),
            value!({"type": "string", "const": "y".repeat(20_000)}),
        );
        let key_sib = value!({
            "type": "object",
            "properties": {
                "box": {
                    "type": "object",
                    "properties": key_sib_props,
                    "required": [long_key, "lit"],
                }
            },
            "required": ["box"],
        });
        let ks_dict = pairs(&key_sib, Values::Python, Keys::Dict)
            .expect("pairs")
            .to_json();
        assert_eq!(ks_dict["elements"][0]["elements"][1]["type"], "tag");
        assert!(ks_dict
            .to_string()
            .contains(r#""value":"'lit': "},{"type":"json_schema""#));

        // Final `reconcile` byte check catches escaped-key surplus when loop charges stayed below `BYTES`.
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
                value(&schema, &definitions, Values::QuotedStrings { quote: '"' }).to_json(),
                value(&schema, &definitions, Values::Quoted).to_json(),
                "{schema}"
            );
        }
        assert_eq!(
            value(
                &value!({"type": "null"}),
                &definitions,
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
            value(&value!({"enum": ["C:\\tmp"]}), &definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'C:\\tmp'"},
                {"type": "const_string", "value": "\"C:\\\\tmp\""},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), &definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), &definitions, single).to_json(),
            value!({"type": "regex", "pattern": r#"'[^']*'|"([^"\\]|\\.)*""#})
        );
    }

    #[test]
    fn a_null_and_a_quoted_enum_value_are_spelled_as_the_dialect_writes_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"type": "null"}), &definitions, Values::Python).to_json(),
            value!({"type": "const_string", "value": "None"})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), &definitions, Values::Python).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        assert_eq!(
            value(
                &value!({"enum": ["say \"hi\""]}),
                &definitions,
                Values::Json
            )
            .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"say \\\"hi\\\"\""},
            ]})
        );
        for values in [Values::Python, Values::Json] {
            assert_eq!(
                value(&value!({}), &definitions, values).to_json(),
                value!({"type": "any_text", "excludes": [")"]})
            );
        }
    }

    #[test]
    fn the_quoted_dialect_writes_strings_as_its_reader_reads_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"enum": ["C:\\tmp"]}), &definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\tmp\""},
                {"type": "const_string", "value": "'C:\\\\tmp'"},
            ]})
        );
        assert_eq!(
            value(
                &value!({"enum": ["say \"hi\""]}),
                &definitions,
                Values::Quoted
            )
            .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'say \"hi\"'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), &definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), &definitions, Values::Quoted).to_json(),
            value!({"type": "regex", "pattern": r#""[^"]*"|'([^'\\]|\\.)*'"#})
        );
        assert_eq!(
            value(&value!({"enum": ["C:\\"]}), &definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\\""},
                {"type": "const_string", "value": "'C:\\\\'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["C:\\\\"]}), &definitions, Values::Quoted).to_json(),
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
