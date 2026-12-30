//! What a tool's JSON schema says about each argument, for the syntaxes that write arguments one by
//! one with a type of their own.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde_json::{json, Value};

use super::Grammar;
use crate::format::Whitespace;

pub(super) fn arguments(
    parameters: &Value,
    mut each: impl FnMut(&str, &Value, Definitions<'_>) -> Grammar,
    none: impl FnOnce() -> Grammar,
) -> Grammar {
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty());
    let Some(properties) = properties else {
        return none();
    };
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let required = Required::from(required);
    let definitions = Definitions::of(parameters);
    Grammar::Sequence(
        properties
            .iter()
            .map(|(key, schema)| {
                let argument = each(key, schema, definitions);
                if required.holds(key) {
                    argument
                } else {
                    Grammar::Optional(Box::new(argument))
                }
            })
            .collect(),
    )
}

/// The separator stands between two present pairs only, so there is one start per pair that may
/// stand first (up to the first required one).
pub(super) fn joined(pairs: &[(Grammar, bool)], separator: &str) -> Grammar {
    let (first_required, may_start) = starts_of(pairs.iter().map(|(_, required)| *required));
    let mut starts: Vec<Grammar> = (0..may_start)
        .map(|first| {
            let mut elements = vec![pairs[first].0.clone()];
            for (pair, required) in &pairs[first + 1..] {
                let with_separator = Grammar::Sequence(vec![
                    Grammar::ConstString(separator.to_string()),
                    pair.clone(),
                ]);
                elements.push(if *required {
                    with_separator
                } else {
                    Grammar::Optional(Box::new(with_separator))
                });
            }
            Grammar::Sequence(elements)
        })
        .collect();
    let some = match starts.len() {
        0 => return Grammar::Sequence(Vec::new()),
        1 => starts.swap_remove(0),
        _ => Grammar::Or(starts),
    };
    if first_required.is_some() {
        some
    } else {
        Grammar::Optional(Box::new(some))
    }
}

fn starts_of(required: impl Iterator<Item = bool>) -> (Option<usize>, usize) {
    let mut count = 0;
    let mut first_required = None;
    for (at, required) in required.enumerate() {
        count += 1;
        if required && first_required.is_none() {
            first_required = Some(at);
        }
    }
    (first_required, first_required.map_or(count, |at| at + 1))
}

/// Unlike [`joined`], this holds neither a required pair nor the rule that a pair stands once.
pub(super) fn alternatives(pairs: &[(Grammar, bool)], separator: &str) -> Grammar {
    let one = Grammar::Or(pairs.iter().map(|(pair, _)| pair.clone()).collect());
    let more = Grammar::Star(Box::new(Grammar::Sequence(vec![
        Grammar::ConstString(separator.to_string()),
        one.clone(),
    ])));
    Grammar::Optional(Box::new(Grammar::Sequence(vec![one, more])))
}

/// The nodes [`joined`] makes of pairs of the given weights, as [`Grammar::nodes`] counts them.
pub(super) fn joined_nodes(pairs: &[(usize, bool)]) -> usize {
    let (first_required, may_start) = starts_of(pairs.iter().map(|(_, required)| *required));
    let mut after = 0;
    let mut starts = 0;
    for (at, (weight, required)) in pairs.iter().enumerate().rev() {
        if at < may_start {
            starts += 1 + weight + after;
        }
        after += weight + if *required { 2 } else { 3 };
    }
    let or = usize::from(may_start > 1);
    let optional = usize::from(first_required.is_none());
    starts + or + optional
}

/// Most nodes the pairs of one object may take once [`joined`] has copied each into the starts
/// before it, objects below them included.
pub(super) const NODES: usize = 4_096;

pub(super) fn takes_alternatives(pairs: &[(usize, bool)]) -> bool {
    let joined = joined_nodes(pairs);
    let alternatives = 2 * pairs.iter().map(|(weight, _)| weight).sum::<usize>() + 7;
    joined > NODES && alternatives < joined
}

/// A `$ref` lends its target's keywords and the property's own win, as in JSON Schema 2020-12.
pub(super) fn keyword<'a>(
    schema: &'a Value,
    target: Option<&'a Value>,
    name: &str,
) -> Option<&'a Value> {
    schema
        .get(name)
        .or_else(|| target.and_then(|target| target.get(name)))
}

#[cfg(test)]
thread_local! {
    pub(super) static REQUIRED_COMPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) struct Required<'a>(Vec<&'a str>);

impl<'a> From<Vec<&'a str>> for Required<'a> {
    fn from(mut names: Vec<&'a str>) -> Self {
        names.sort_unstable();
        names.dedup();
        Self(names)
    }
}

impl Required<'_> {
    pub(super) fn holds(&self, key: &str) -> bool {
        self.0
            .binary_search_by(|name| {
                #[cfg(test)]
                REQUIRED_COMPARED.with(|compared| compared.set(compared.get() + 1));
                name.cmp(&key)
            })
            .is_ok()
    }
}

/// `None` when the schema pins no type the syntaxes have, or a `$ref` in it points at nothing,
/// since a grammar with such a pointer would not compile.
pub(super) fn kind(schema: &Value, definitions: Definitions<'_>) -> Option<&'static str> {
    if !definitions.pointers_resolve(schema) {
        return None;
    }
    let target = definitions.target_of(schema);
    if string_enum(schema, target).is_some() {
        return Some("string");
    }
    match keyword(schema, target, "type").and_then(Value::as_str)? {
        "string" => Some("string"),
        "integer" | "number" => Some("number"),
        "boolean" => Some("boolean"),
        "object" => Some("object"),
        "array" => Some("array"),
        "null" => Some("null"),
        _ => None,
    }
}

pub(super) fn string_enum<'a>(schema: &'a Value, target: Option<&'a Value>) -> Option<&'a [Value]> {
    keyword(schema, target, "enum")
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty() && values.iter().all(Value::is_string))
        .map(Vec::as_slice)
}

pub(super) fn shape(
    schema: &Value,
    definitions: Definitions<'_>,
    text: impl FnOnce() -> Grammar,
) -> Option<(&'static str, Grammar)> {
    let kind = kind(schema, definitions)?;
    let target = definitions.target_of(schema);
    let json = |schema: Value| Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    };
    let grammar = match kind {
        "string" => match string_enum(schema, target) {
            Some(values) => Grammar::Or(
                values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|value| Grammar::ConstString(value.to_string()))
                    .collect(),
            ),
            None => text(),
        },
        "number" | "object" | "array" => json(definitions.attached_to(schema)),
        "boolean" => json(json!({"type": "boolean"})),
        _ => Grammar::ConstString("null".to_string()),
    };
    Some((kind, grammar))
}

/// A property's schema goes to the engine as a document of its own, so the root's definitions
/// travel with it; `#` names the property there, so it resolves to nothing here.
#[derive(Clone, Copy)]
pub(super) struct Definitions<'a> {
    defs: Option<&'a Value>,
    definitions: Option<&'a Value>,
    whole: bool,
}

impl<'a> Definitions<'a> {
    pub(super) fn of(root: &'a Value) -> Self {
        let definitions = Self {
            defs: root.get("$defs"),
            definitions: root.get("definitions"),
            whole: false,
        };
        let whole = local_pointers(root)
            .into_iter()
            .all(|pointer| definitions.resolve(pointer).is_some());
        Self {
            whole,
            ..definitions
        }
    }

    fn resolve(self, pointer: &str) -> Option<&'a Value> {
        let mut segments = pointer.strip_prefix("#/")?.split('/');
        let mut node = match segments.next()? {
            "$defs" => self.defs?,
            "definitions" => self.definitions?,
            _ => return None,
        };
        for segment in segments {
            node = node.get(segment.replace("~1", "/").replace("~0", "~"))?;
        }
        Some(node)
    }

    /// One hop; a cycle of definitions is the engine's to expand.
    pub(super) fn target_of(self, schema: &'a Value) -> Option<&'a Value> {
        self.resolve(schema.get("$ref")?.as_str()?)
    }

    /// A pending list, not recursion, keeps a long chain of definitions to one definition's stack;
    /// a definition that names itself is followed once.
    pub(super) fn pointers_resolve(self, schema: &Value) -> bool {
        if self.whole {
            return true;
        }
        let mut followed: HashSet<&str> = HashSet::new();
        let mut pending: Vec<&Value> = vec![schema];
        while let Some(node) = pending.pop() {
            for pointer in local_pointers(node) {
                let Some(target) = self.resolve(pointer) else {
                    return false;
                };
                if followed.insert(pointer) {
                    pending.push(target);
                }
            }
        }
        true
    }

    /// A definition the schema declares itself stays; the root's fill in only the names it lacks
    /// and its pointers reach.
    pub(super) fn attached_to(self, schema: &Value) -> Value {
        let mut attached = without_annotations(schema);
        if self.defs.is_none() && self.definitions.is_none() || !has_local_reference(schema) {
            return attached;
        }
        let reached = self.reached_from(schema);
        let Some(object) = attached.as_object_mut() else {
            return attached;
        };
        for (name, block) in [("$defs", self.defs), ("definitions", self.definitions)] {
            let Some(Value::Object(entries)) = block else {
                continue;
            };
            let entries: Vec<(&String, Value)> = entries
                .iter()
                .filter(|(key, _)| reached.contains(&(name, key.as_str())))
                .map(|(key, value)| (key, without_annotations(value)))
                .collect();
            if entries.is_empty() {
                continue;
            }
            match object.get_mut(name) {
                Some(Value::Object(own)) => {
                    for (key, value) in entries {
                        own.entry(key.clone()).or_insert(value);
                    }
                }
                Some(_) => {}
                None => {
                    object.insert(
                        name.to_string(),
                        Value::Object(entries.into_iter().map(|(k, v)| (k.clone(), v)).collect()),
                    );
                }
            }
        }
        attached
    }

    /// A pointer deeper into an entry needs the whole entry.
    fn reached_from(self, schema: &Value) -> HashSet<(&'static str, &'a str)> {
        let mut reached: HashSet<(&'static str, &'a str)> = HashSet::new();
        let mut pending: Vec<&Value> = vec![schema];
        while let Some(node) = pending.pop() {
            for pointer in local_pointers(node) {
                let Some((block, name, entry)) = self.entry_of(pointer) else {
                    continue;
                };
                if reached.insert((block, name)) {
                    pending.push(entry);
                }
            }
        }
        reached
    }

    /// `None` as soon as the running count passes `limit`.
    pub(super) fn reached_within(
        self,
        schema: &Value,
        limit: usize,
        mut size: impl FnMut(&Value) -> usize,
    ) -> Option<usize> {
        let mut cost = size(schema);
        if cost > limit {
            return None;
        }
        let mut seen: HashSet<(&'static str, &'a str)> = HashSet::new();
        let mut pending: Vec<&Value> = vec![schema];
        while let Some(node) = pending.pop() {
            for pointer in local_pointers(node) {
                let Some((block, name, entry)) = self.entry_of(pointer) else {
                    continue;
                };
                if !seen.insert((block, name)) {
                    continue;
                }
                cost += size(entry);
                if cost > limit {
                    return None;
                }
                pending.push(entry);
            }
        }
        Some(cost)
    }

    fn entry_of(self, pointer: &str) -> Option<(&'static str, &'a str, &'a Value)> {
        let mut segments = pointer.strip_prefix("#/")?.split('/');
        let (block, entries) = match segments.next()? {
            "$defs" => ("$defs", self.defs?),
            "definitions" => ("definitions", self.definitions?),
            _ => return None,
        };
        let name = segments.next()?.replace("~1", "/").replace("~0", "~");
        let (key, entry) = entries.as_object()?.get_key_value(name.as_str())?;
        Some((block, key.as_str(), entry))
    }
}

const ANNOTATIONS: [&str; 4] = ["title", "description", "examples", "$comment"];
const ONE_SCHEMA: [&str; 11] = [
    "items",
    "additionalItems",
    "additionalProperties",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contains",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
];
/// `dependencies` may map to a list of names, which passes as it is.
const NAMED_SCHEMAS: [&str; 6] = [
    "properties",
    "patternProperties",
    "dependentSchemas",
    "dependencies",
    "$defs",
    "definitions",
];
const LISTED_SCHEMAS: [&str; 4] = ["anyOf", "oneOf", "allOf", "prefixItems"];

/// A property named `description` is a name, not an annotation, and stays.
pub(super) fn without_annotations(schema: &Value) -> Value {
    let Value::Object(map) = schema else {
        return schema.clone();
    };
    let mut stripped = serde_json::Map::with_capacity(map.len());
    for (key, value) in map {
        if ANNOTATIONS.contains(&key.as_str()) {
            continue;
        }
        let value = if ONE_SCHEMA.contains(&key.as_str()) {
            match value {
                Value::Array(items) => {
                    Value::Array(items.iter().map(without_annotations).collect())
                }
                one => without_annotations(one),
            }
        } else if NAMED_SCHEMAS.contains(&key.as_str()) {
            match value {
                Value::Object(named) => Value::Object(
                    named
                        .iter()
                        .map(|(name, schema)| (name.clone(), without_annotations(schema)))
                        .collect(),
                ),
                other => other.clone(),
            }
        } else if LISTED_SCHEMAS.contains(&key.as_str()) {
            match value {
                Value::Array(items) => {
                    Value::Array(items.iter().map(without_annotations).collect())
                }
                other => other.clone(),
            }
        } else {
            value.clone()
        };
        stripped.insert(key.clone(), value);
    }
    Value::Object(stripped)
}

fn local_pointers(schema: &Value) -> Vec<&str> {
    let mut pointers = Vec::new();
    collect_local_pointers(schema, &mut pointers);
    pointers
}

fn collect_local_pointers<'v>(schema: &'v Value, pointers: &mut Vec<&'v str>) {
    match schema {
        Value::Object(map) => {
            for (key, value) in map {
                if is_reference(key) {
                    if let Some(pointer) = value.as_str().filter(|pointer| pointer.starts_with('#'))
                    {
                        pointers.push(pointer);
                    }
                }
                collect_local_pointers(value, pointers);
            }
        }
        Value::Array(items) => items
            .iter()
            .for_each(|item| collect_local_pointers(item, pointers)),
        _ => {}
    }
}

pub(super) fn sent_bytes(schema: &Value) -> usize {
    json_bytes(&without_annotations(schema))
}

fn json_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(flag) => {
            if *flag {
                4
            } else {
                5
            }
        }
        Value::Number(number) => number.to_string().len(),
        Value::String(text) => {
            text.len()
                + 2
                + text
                    .bytes()
                    .filter(|byte| matches!(byte, b'"' | b'\\') || *byte < 0x20)
                    .count()
        }
        Value::Array(items) => {
            2 + items.iter().map(json_bytes).sum::<usize>() + items.len().saturating_sub(1)
        }
        Value::Object(object) => {
            2 + object
                .iter()
                .map(|(key, value)| key.len() + 3 + json_bytes(value))
                .sum::<usize>()
                + object.len().saturating_sub(1)
        }
    }
}

fn is_reference(key: &str) -> bool {
    matches!(key, "$ref" | "$dynamicRef" | "$recursiveRef")
}

/// Most schema nodes or enum members [`mentions_word`] inspects before failing safe to `true`.
const MAX_WORD_VISITS: usize = 4_096;

/// Whether `schema` (or a subschema reachable through `$ref`, combinators, properties or items)
/// explicitly names a `const` or `enum` string containing `word`. Results are memoized per tool in
/// `seen` so each `$defs` entry is scanned at most once; cycles never loop and work past
/// [`MAX_WORD_VISITS`] fails safe to `true`.
pub(super) fn mentions_word<'a>(
    schema: &'a Value,
    definitions: Definitions<'a>,
    word: &str,
    seen: &mut HashMap<*const Value, bool>,
) -> bool {
    let start = std::ptr::from_ref(schema);
    if let Some(&hit) = seen.get(&start) {
        return hit;
    }
    let mut visited: HashSet<*const Value> = HashSet::from([start]);
    let mut parent: HashMap<*const Value, *const Value> = HashMap::new();
    let mut pending: Vec<&'a Value> = vec![schema];
    let mut steps = 0usize;

    let mark_witness = |mut cur: *const Value,
                        parent: &HashMap<*const Value, *const Value>,
                        seen: &mut HashMap<*const Value, bool>| {
        seen.insert(cur, true);
        while let Some(&prev) = parent.get(&cur) {
            seen.insert(prev, true);
            cur = prev;
        }
    };

    while let Some(node) = pending.pop() {
        let ptr = std::ptr::from_ref(node);
        steps += 1;
        if steps > MAX_WORD_VISITS {
            return true;
        }
        if node
            .get("const")
            .and_then(Value::as_str)
            .is_some_and(|value| value.contains(word))
        {
            mark_witness(ptr, &parent, seen);
            return true;
        }
        if let Some(items) = node.get("enum").and_then(Value::as_array) {
            for item in items {
                steps += 1;
                if steps > MAX_WORD_VISITS {
                    return true;
                }
                if item.as_str().is_some_and(|value| value.contains(word)) {
                    mark_witness(ptr, &parent, seen);
                    return true;
                }
            }
        }
        let mut children: Vec<&'a Value> = Vec::new();
        if let Some(target) = definitions.target_of(node) {
            children.push(target);
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(items) = node.get(key).and_then(Value::as_array) {
                children.extend(items);
            }
        }
        if let Some(props) = node.get("properties").and_then(Value::as_object) {
            children.extend(props.values());
        }
        if let Some(items) = node.get("items") {
            match items {
                Value::Array(list) => children.extend(list),
                one => children.push(one),
            }
        }
        for child in children {
            let child_ptr = std::ptr::from_ref(child);
            if let Some(&hit) = seen.get(&child_ptr) {
                if hit {
                    mark_witness(ptr, &parent, seen);
                    return true;
                }
                continue;
            }
            if visited.insert(child_ptr) {
                parent.insert(child_ptr, ptr);
                pending.push(child);
            }
        }
    }
    for ptr in visited {
        seen.insert(ptr, false);
    }
    false
}

pub(super) fn has_local_reference(schema: &Value) -> bool {
    match schema {
        Value::Object(map) => map.iter().any(|(key, value)| {
            is_reference(key)
                && value
                    .as_str()
                    .is_some_and(|pointer| pointer.starts_with('#'))
                || has_local_reference(value)
        }),
        Value::Array(items) => items.iter().any(has_local_reference),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;

    #[test]
    fn a_leaf_carries_the_definitions_its_pointers_reach_and_no_other() {
        let root = value!({
            "type": "object",
            "properties": {
                "count": {"$ref": "#/$defs/Count"},
                "chain": {"$ref": "#/$defs/Chain"},
                "old": {"$ref": "#/definitions/Old"},
            },
            "$defs": {
                "Count": {"type": "integer"},
                "Chain": {"type": "object", "properties": {"deep": {"$ref": "#/$defs/Deep"}}},
                "Deep": {"type": "number"},
                "Unused": {"type": "string"},
            },
            "definitions": {"Old": {"type": "integer"}, "Older": {"type": "integer"}},
        });
        let definitions = Definitions::of(&root);
        assert_eq!(
            definitions.attached_to(&root["properties"]["count"]),
            value!({"$ref": "#/$defs/Count", "$defs": {"Count": {"type": "integer"}}})
        );
        assert_eq!(
            definitions.attached_to(&root["properties"]["chain"]),
            value!({"$ref": "#/$defs/Chain", "$defs": {
                "Chain": {"type": "object", "properties": {"deep": {"$ref": "#/$defs/Deep"}}},
                "Deep": {"type": "number"},
            }})
        );
        assert_eq!(
            definitions.attached_to(&root["properties"]["old"]),
            value!({"$ref": "#/definitions/Old", "definitions": {"Old": {"type": "integer"}}})
        );
    }

    #[test]
    fn annotations_are_dropped_at_schema_positions_and_kept_as_property_names() {
        let root = value!({"$defs": {"Count": {
            "type": "integer", "title": "Count", "description": "how many", "examples": [1, 2],
        }}});
        let definitions = Definitions::of(&root);
        let schema = value!({
            "type": "object",
            "description": "a long one",
            "$comment": "noted",
            "properties": {
                "description": {"type": "string", "description": "the field named so"},
                "n": {"$ref": "#/$defs/Count"},
            },
            "anyOf": [{"title": "a", "required": ["n"]}],
            "items": {"description": "x", "type": "string"},
        });
        assert_eq!(
            definitions.attached_to(&schema),
            value!({
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "n": {"$ref": "#/$defs/Count"},
                },
                "anyOf": [{"required": ["n"]}],
                "items": {"type": "string"},
                "$defs": {"Count": {"type": "integer"}},
            })
        );
    }

    #[test]
    fn an_entry_whose_name_holds_a_slash_is_followed_to_what_it_points_at() {
        // A pointer spells `a/b` as `a~1b`.
        let root = value!({"$defs": {
            "a/b": {"type": "object", "properties": {"x": {"$ref": "#/$defs/Inner"}}},
            "Inner": {"type": "integer"},
            "Unused": {"type": "string"},
        }});
        let definitions = Definitions::of(&root);
        assert_eq!(
            definitions.attached_to(&value!({"$ref": "#/$defs/a~1b"})),
            value!({"$ref": "#/$defs/a~1b", "$defs": {
                "a/b": {"type": "object", "properties": {"x": {"$ref": "#/$defs/Inner"}}},
                "Inner": {"type": "integer"},
            }})
        );
    }

    #[test]
    fn annotations_drop_from_tuple_items_additional_items_and_dependencies() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        let schema = value!({
            "type": "array",
            "items": [
                {"type": "string", "title": "first"},
                {"type": "integer", "description": "d"},
            ],
            "additionalItems": {"type": "null", "examples": [null]},
            "dependencies": {
                "a": {"required": ["b"], "description": "needs b"},
                "b": ["c"],
            },
        });
        assert_eq!(
            definitions.attached_to(&schema),
            value!({
                "type": "array",
                "items": [{"type": "string"}, {"type": "integer"}],
                "additionalItems": {"type": "null"},
                "dependencies": {"a": {"required": ["b"]}, "b": ["c"]},
            })
        );
    }

    #[test]
    fn a_schema_without_pointers_still_loses_its_annotations_and_gains_no_definitions() {
        let root = value!({"$defs": {"Unused": {"type": "string"}}});
        let definitions = Definitions::of(&root);
        assert_eq!(
            definitions.attached_to(&value!({"type": "integer", "description": "d"})),
            value!({"type": "integer"})
        );
    }

    #[test]
    fn a_repeated_required_name_is_compared_once_a_property() {
        let schema = |required: Vec<&str>| {
            value!({
                "type": "object", "properties": {"a": {}, "b": {}, "c": {}}, "required": required,
            })
        };
        let built = |parameters: &Value| {
            arguments(
                parameters,
                |key, _, _| Grammar::ConstString(key.to_owned()),
                || Grammar::Sequence(Vec::new()),
            )
        };
        let comparisons = || REQUIRED_COMPARED.with(|compared| compared.replace(0));

        comparisons();
        let repeated = built(&schema(vec!["a"; 64]));
        assert_eq!(comparisons(), 3, "one comparison a property");
        let optional =
            |key: &str| Grammar::Optional(Box::new(Grammar::ConstString(key.to_owned())));
        assert_eq!(
            repeated,
            Grammar::Sequence(vec![
                Grammar::ConstString("a".to_owned()),
                optional("b"),
                optional("c"),
            ])
        );
        assert_eq!(repeated, built(&schema(vec!["a"])));
    }

    #[test]
    fn mentions_word_walks_refs_combinators_cycles_and_memoizes() {
        let root = value!({
            "$defs": {
                "Word": {"type": "string", "const": "i<parameter_count"},
                "Plain": {"type": "string", "const": "plain", "description": "<parameter in doc"},
                "Hub": {"anyOf": [{"$ref": "#/$defs/Plain"}, {"$ref": "#/$defs/Word"}]},
                "Dead": {"oneOf": [{"type": "string", "enum": ["a", "b"]}]},
                "CycA": {"anyOf": [{"$ref": "#/$defs/CycB"}, {"$ref": "#/$defs/Word"}]},
                "CycB": {"anyOf": [{"$ref": "#/$defs/CycA"}, {"const": "ok"}]},
                "PureA": {"$ref": "#/$defs/PureB"},
                "PureB": {"$ref": "#/$defs/PureA"},
            },
            "properties": {
                "direct_const": {"type": "string", "const": "i<parameter_count"},
                "direct_enum": {"enum": [42, "x<parameter"]},
                "via_ref": {"$ref": "#/$defs/Hub"},
                "via_one_of": {"oneOf": [{"$ref": "#/$defs/Dead"}, {"$ref": "#/$defs/Word"}]},
                "via_all_of": {"allOf": [{"type": "string"}, {"const": "<parameter"}]},
                "via_props": {"properties": {"nested": {"const": "<parameter"}}},
                "via_items_obj": {"items": {"const": "<parameter"}},
                "via_items_arr": {"items": [{"type": "string"}, {"enum": ["<parameter"]}]},
                "via_cycle_a": {"$ref": "#/$defs/CycA"},
                "via_cycle_b": {"$ref": "#/$defs/CycB"},
                "pure_cycle": {"$ref": "#/$defs/PureA"},
                "plain_only": {"$ref": "#/$defs/Plain"},
                "dead_only": {"$ref": "#/$defs/Dead"},
                "doc_only": {"type": "string", "description": "<parameter", "default": "<parameter"},
                "not_only": {"not": {"const": "<parameter"}},
            }
        });
        let defs = Definitions::of(&root);
        let mut seen = HashMap::new();
        for name in [
            "direct_const",
            "direct_enum",
            "via_ref",
            "via_one_of",
            "via_all_of",
            "via_props",
            "via_items_obj",
            "via_items_arr",
            "via_cycle_a",
            "via_cycle_b",
        ] {
            assert!(
                mentions_word(&root["properties"][name], defs, "<parameter", &mut seen),
                "{name} must report true"
            );
        }
        assert_eq!(
            seen.get(&std::ptr::from_ref(&root["$defs"]["Hub"])),
            Some(&true)
        );
        for name in [
            "pure_cycle",
            "plain_only",
            "dead_only",
            "doc_only",
            "not_only",
        ] {
            assert!(
                !mentions_word(&root["properties"][name], defs, "<parameter", &mut seen),
                "{name} must report false"
            );
        }
        assert_eq!(
            seen.get(&std::ptr::from_ref(&root["$defs"]["Dead"])),
            Some(&false)
        );
        assert_eq!(
            seen.get(&std::ptr::from_ref(&root["$defs"]["PureA"])),
            Some(&false)
        );
        assert!(!mentions_word(
            &root["properties"]["dead_only"],
            defs,
            "<parameter",
            &mut seen
        ));
        assert!(mentions_word(
            &root["properties"]["via_ref"],
            defs,
            "<parameter",
            &mut seen
        ));
        let mut seeded_false = HashMap::from([(std::ptr::from_ref(&root["$defs"]["Word"]), false)]);
        assert!(!mentions_word(
            &root["properties"]["via_ref"],
            defs,
            "<parameter",
            &mut seeded_false
        ));
        let mut seeded_true = HashMap::from([(std::ptr::from_ref(&root["$defs"]["Dead"]), true)]);
        assert!(mentions_word(
            &root["properties"]["dead_only"],
            defs,
            "<parameter",
            &mut seeded_true
        ));
        assert_eq!(
            seeded_true.get(&std::ptr::from_ref(&root["properties"]["dead_only"])),
            Some(&true)
        );
        let mut seeded_start =
            HashMap::from([(std::ptr::from_ref(&root["properties"]["plain_only"]), true)]);
        assert!(mentions_word(
            &root["properties"]["plain_only"],
            defs,
            "<parameter",
            &mut seeded_start
        ));
    }

    #[test]
    fn mentions_word_fails_safe_past_the_visit_cap() {
        let mut enum_items = Vec::with_capacity(MAX_WORD_VISITS + 1);
        for _ in 0..=MAX_WORD_VISITS {
            enum_items.push(Value::String("ok".to_string()));
        }
        let big_enum = value!({"enum": enum_items});
        let defs = Definitions::of(&big_enum);
        let mut seen = HashMap::new();
        assert!(mentions_word(&big_enum, defs, "<parameter", &mut seen));
        assert!(seen.is_empty(), "cap fail-safe does not poison seen");

        let mut chain_defs = serde_json::Map::new();
        for i in 0..=MAX_WORD_VISITS {
            let next = if i == MAX_WORD_VISITS {
                value!({"type": "string"})
            } else {
                value!({"$ref": format!("#/$defs/N{}", i + 1)})
            };
            chain_defs.insert(format!("N{i}"), next);
        }
        let chain_root = value!({"$defs": chain_defs, "properties": {"p": {"$ref": "#/$defs/N0"}}});
        let chain_defs = Definitions::of(&chain_root);
        let mut chain_seen = HashMap::new();
        assert!(mentions_word(
            &chain_root["properties"]["p"],
            chain_defs,
            "<parameter",
            &mut chain_seen
        ));
    }
}
