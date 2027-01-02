//! What a tool's JSON schema says about each argument, for the syntaxes that write arguments one by
//! one with a type of their own.

use std::{
    collections::{HashMap, HashSet},
    marker::PhantomData,
    sync::Arc,
};

use serde_json::{json, Value};

use super::Grammar;
use crate::format::Whitespace;

fn closed_empty_node(node: &Value) -> bool {
    let empty = |name: &str| {
        node.get(name)
            .and_then(Value::as_object)
            .is_none_or(serde_json::Map::is_empty)
    };
    empty("properties")
        && empty("patternProperties")
        && node.get("additionalProperties") == Some(&Value::Bool(false))
}

/// Whether an object schema admits no properties (by name or pattern), ignoring `nullable`: used
/// for a tool's root (arguments cannot be `null`) and for object writers that never write `null`.
pub(super) fn is_closed_empty_root(schema: &Value, definitions: Definitions<'_>) -> bool {
    let target = definitions.target_of(schema);
    closed_empty_node(schema) || target.is_some_and(closed_empty_node)
}

/// Whether a nested object schema admits no properties (by name or pattern) and no `null`.
pub(super) fn is_closed_empty(schema: &Value, definitions: Definitions<'_>) -> bool {
    let target = definitions.target_of(schema);
    let nullable = |node: &Value| node.get("nullable") == Some(&Value::Bool(true));
    if nullable(schema) || target.is_some_and(nullable) {
        return false;
    }
    closed_empty_node(schema) || target.is_some_and(closed_empty_node)
}

pub(super) fn arguments(
    parameters: &Value,
    each: impl Fn(&str, &Value, Definitions<'_>) -> Grammar,
    none: impl FnOnce() -> Grammar,
) -> Grammar {
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty());
    let Some(properties) = properties else {
        return if is_closed_empty_root(parameters, Definitions::of(parameters)) {
            Grammar::ConstString(String::new())
        } else {
            none()
        };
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

#[cfg(test)]
thread_local! {
    pub(super) static WORD_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Properties whose reachable subschemas positively name a `const` or `enum` string holding the
/// opening word (literals only under odd `not` keep the exclusion), built in O(|parameters JSON|).
#[derive(Default)]
pub(super) struct WordHolders<'a> {
    marked: HashSet<(*const Value, bool)>,
    _owner: PhantomData<&'a Value>,
}

impl<'a> WordHolders<'a> {
    pub(super) fn of(parameters: &'a Value, word: &str) -> Self {
        let Some(properties) = parameters
            .get("properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty())
        else {
            return Self::default();
        };

        let mut seeds = Vec::new();
        let mut scan = vec![parameters];
        let container = |v: &&Value| v.is_object() || v.is_array();
        while let Some(node) = scan.pop() {
            #[cfg(test)]
            WORD_VISITS.with(|visits| visits.set(visits.get() + 1));
            match node {
                Value::Object(map) => {
                    let has_word = |v: &Value| v.as_str().is_some_and(|s| s.contains(word));
                    if map.get("const").is_some_and(has_word)
                        || map
                            .get("enum")
                            .and_then(Value::as_array)
                            .is_some_and(|items| items.iter().any(has_word))
                    {
                        seeds.push(std::ptr::from_ref(node));
                    }
                    scan.extend(map.values().filter(container));
                }
                Value::Array(items) => scan.extend(items.iter().filter(container)),
                _ => {}
            }
        }
        if seeds.is_empty() {
            return Self::default();
        }

        let mut seen: HashSet<*const Value> = HashSet::new();
        let mut pending: Vec<(*const Value, &serde_json::Map<String, Value>)> = Vec::new();
        for property in properties.values() {
            if let Value::Object(map) = property {
                let ptr = std::ptr::from_ref(property);
                seen.insert(ptr);
                pending.push((ptr, map));
            }
        }
        const NAMED_SUBSCHEMAS: [&str; 4] = [
            "properties",
            "patternProperties",
            "dependentSchemas",
            "dependencies",
        ];
        #[derive(Clone, Copy)]
        enum Bearing {
            Same,
            Flipped,
            Both,
        }
        let mut rev_edges: HashMap<*const Value, Vec<(*const Value, Bearing)>> = HashMap::new();
        while let Some((parent, map)) = pending.pop() {
            #[cfg(test)]
            WORD_VISITS.with(|visits| visits.set(visits.get() + 1));
            let mut link = |child: &'a Value, bearing: Bearing| {
                let Value::Object(child_map) = child else {
                    return;
                };
                let child_ptr = std::ptr::from_ref(child);
                rev_edges
                    .entry(child_ptr)
                    .or_default()
                    .push((parent, bearing));
                if seen.insert(child_ptr) {
                    pending.push((child_ptr, child_map));
                }
            };
            for (key, value) in map {
                let key = key.as_str();
                if key == "$ref" {
                    if let Some(target) = value
                        .as_str()
                        .and_then(|r| r.strip_prefix('#'))
                        .filter(|p| p.starts_with('/'))
                        .and_then(|p| parameters.pointer(p))
                    {
                        link(target, Bearing::Same);
                    }
                } else if ONE_SCHEMA.contains(&key) {
                    match value {
                        Value::Array(items) => {
                            items.iter().for_each(|item| link(item, Bearing::Same));
                        }
                        one => {
                            let bearing = match key {
                                "not" => Bearing::Flipped,
                                "if" => Bearing::Both,
                                _ => Bearing::Same,
                            };
                            link(one, bearing);
                        }
                    }
                } else if LISTED_SCHEMAS.contains(&key) {
                    let bearing = if key == "oneOf" {
                        Bearing::Both
                    } else {
                        Bearing::Same
                    };
                    if let Value::Array(items) = value {
                        items.iter().for_each(|item| link(item, bearing));
                    }
                } else if NAMED_SUBSCHEMAS.contains(&key) {
                    if let Value::Object(named) = value {
                        named.values().for_each(|child| link(child, Bearing::Same));
                    }
                }
            }
        }

        let mut queue: Vec<(*const Value, bool)> =
            seeds.into_iter().map(|ptr| (ptr, false)).collect();
        let mut marked: HashSet<(*const Value, bool)> = queue.iter().copied().collect();
        while let Some((cur, negated)) = queue.pop() {
            #[cfg(test)]
            WORD_VISITS.with(|visits| visits.set(visits.get() + 1));
            if let Some(parents) = rev_edges.get(&cur) {
                for &(parent, bearing) in parents {
                    let (first, second) = match bearing {
                        Bearing::Same => (negated, None),
                        Bearing::Flipped => (!negated, None),
                        Bearing::Both => (false, Some(true)),
                    };
                    for polarity in std::iter::once(first).chain(second) {
                        let next = (parent, polarity);
                        if marked.insert(next) {
                            queue.push(next);
                        }
                    }
                }
            }
        }
        Self {
            marked,
            _owner: PhantomData,
        }
    }

    /// `property` is matched by address: pass the node in `parameters["properties"]`, as
    /// [`arguments`] hands it out. A resolved or cloned copy reads as holding no word.
    pub(super) fn contains(&self, property: &Value) -> bool {
        self.marked.contains(&(std::ptr::from_ref(property), false))
    }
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
    fn word_holders_walks_refs_subschemas_cycles_and_isolates_siblings() {
        let root = value!({
            "$defs": {
                "Word": {"type": "string", "const": "i<parameter_count"},
                "Plain": {"type": "string", "const": "plain", "description": "<parameter in doc"},
                "Hub": {"anyOf": [{"$ref": "#/$defs/Plain"}, {"$ref": "#/$defs/Word"}]},
                "Dead": {"oneOf": [{"type": "string", "enum": ["a", "b"]}]},
                "a/b": {"const": "<parameter"},
                "Unused": {"const": "<parameter"},
                "CycA": {"anyOf": [{"$ref": "#/$defs/CycB"}, {"$ref": "#/$defs/Word"}]},
                "CycB": {"anyOf": [{"$ref": "#/$defs/CycA"}, {"const": "ok"}]},
                "PureA": {"$ref": "#/$defs/PureB"},
                "PureB": {"$ref": "#/$defs/PureA"},
            },
            "definitions": {
                "OldWord": {"enum": ["<parameter"]},
            },
            "properties": {
                "direct_const": {"type": "string", "const": "i<parameter_count"},
                "direct_enum": {"enum": [42, "x<parameter"]},
                "via_ref": {"$ref": "#/$defs/Hub"},
                "via_definitions": {"$ref": "#/definitions/OldWord"},
                "via_escaped_ref": {"$ref": "#/$defs/a~1b"},
                "via_prop_ref": {"$ref": "#/properties/direct_const"},
                "via_one_of": {"oneOf": [{"$ref": "#/$defs/Dead"}, {"$ref": "#/$defs/Word"}]},
                "via_all_of": {"allOf": [{"type": "string"}, {"const": "<parameter"}]},
                "via_if_then": {"type": "string", "if": {"minLength": 5}, "then": {"const": "i<parameter_count"}},
                "via_if_else": {"type": "string", "if": {"minLength": 5}, "else": {"const": "i<parameter_count"}},
                "via_not": {"not": {"not": {"const": "<parameter"}}},
                "via_props": {"properties": {"nested": {"const": "<parameter"}}},
                "via_pattern_props": {"patternProperties": {"^x": {"const": "<parameter"}}},
                "via_dep_schemas": {"dependentSchemas": {"a": {"const": "<parameter"}}},
                "via_dependencies": {"dependencies": {"a": {"const": "<parameter"}, "b": ["c"]}},
                "via_addl_props": {"additionalProperties": {"const": "<parameter"}},
                "via_items_obj": {"items": {"const": "<parameter"}},
                "via_items_arr": {"items": [{"type": "string"}, {"enum": ["<parameter"]}]},
                "via_prefix_items": {"prefixItems": [{"type": "string"}, {"const": "<parameter"}]},
                "const": {"type": "string", "const": "i<parameter_count"},
                "local_used": {
                    "$ref": "#/properties/local_used/$defs/LocalW",
                    "$defs": {"LocalW": {"const": "<parameter"}},
                },
                "via_cycle_a": {"$ref": "#/$defs/CycA"},
                "via_cycle_b": {"$ref": "#/$defs/CycB"},
                "pure_cycle": {"$ref": "#/$defs/PureA"},
                "plain_only": {"$ref": "#/$defs/Plain"},
                "dead_only": {"$ref": "#/$defs/Dead"},
                "sibling_plain": {"type": "string"},
                "doc_only": {"type": "string", "description": "<parameter", "default": "<parameter", "examples": ["<parameter"]},
                "default_obj": {"type": "string", "default": {"const": "<parameter"}},
                "local_unused": {"type": "string", "$defs": {"LocalU": {"const": "<parameter"}}},
                "bool_schema": false,
                "root_ref": {"$ref": "#"},
                "ext_ref": {"$ref": "https://example.com/Word"},
                "anchor_ref": {"$ref": "#Word"},
                "dangling_ref": {"$ref": "#/$defs/Missing"},
            }
        });
        let holders = WordHolders::of(&root, "<parameter");
        for name in [
            "direct_const",
            "direct_enum",
            "via_ref",
            "via_definitions",
            "via_escaped_ref",
            "via_prop_ref",
            "via_one_of",
            "via_all_of",
            "via_if_then",
            "via_if_else",
            "via_not",
            "via_props",
            "via_pattern_props",
            "via_dep_schemas",
            "via_dependencies",
            "via_addl_props",
            "via_items_obj",
            "via_items_arr",
            "via_prefix_items",
            "const",
            "local_used",
            "via_cycle_a",
            "via_cycle_b",
        ] {
            assert!(
                holders.contains(&root["properties"][name]),
                "{name} must report true"
            );
        }
        for name in [
            "pure_cycle",
            "plain_only",
            "dead_only",
            "sibling_plain",
            "doc_only",
            "default_obj",
            "local_unused",
            "bool_schema",
            "root_ref",
            "ext_ref",
            "anchor_ref",
            "dangling_ref",
        ] {
            assert!(
                !holders.contains(&root["properties"][name]),
                "{name} must report false"
            );
        }

        let reversed_cycle = value!({
            "$defs": {
                "Word": {"const": "<parameter"},
                "CycA": {"anyOf": [{"$ref": "#/$defs/CycB"}, {"$ref": "#/$defs/Word"}]},
                "CycB": {"anyOf": [{"$ref": "#/$defs/CycA"}, {"const": "ok"}]},
            },
            "properties": {
                "via_b": {"$ref": "#/$defs/CycB"},
                "via_a": {"$ref": "#/$defs/CycA"},
                "plain": {"type": "string"},
            }
        });
        let rev_holders = WordHolders::of(&reversed_cycle, "<parameter");
        assert!(rev_holders.contains(&reversed_cycle["properties"]["via_b"]));
        assert!(rev_holders.contains(&reversed_cycle["properties"]["via_a"]));
        assert!(!rev_holders.contains(&reversed_cycle["properties"]["plain"]));

        let not_root = value!({
            "$defs": {
                "Word": {"const": "i<parameter_count"},
                "NotWord": {"not": {"const": "i<parameter_count"}},
                "CycNot": {"anyOf": [{"not": {"$ref": "#/$defs/CycNot"}}, {"const": "<parameter"}]},
            },
            "properties": {
                "not_only": {"type": "string", "not": {"const": "London<parameter name=\"days\">3"}},
                "triple_not": {"not": {"not": {"not": {"const": "<parameter"}}}},
                "via_not_ref": {"not": {"$ref": "#/$defs/Word"}},
                "double_not": {"type": "string", "not": {"not": {"const": "i<parameter_count"}}},
                "via_double_not_ref": {"not": {"$ref": "#/$defs/NotWord"}},
                "not_and_pos": {"anyOf": [{"not": {"const": "<parameter"}}, {"const": "<parameter"}]},
                "via_cyc_not": {"$ref": "#/$defs/CycNot"},
            }
        });
        let not_holders = WordHolders::of(&not_root, "<parameter");
        for name in ["not_only", "triple_not", "via_not_ref"] {
            assert!(
                !not_holders.contains(&not_root["properties"][name]),
                "{name} must report false under odd negation"
            );
        }
        for name in [
            "double_not",
            "via_double_not_ref",
            "not_and_pos",
            "via_cyc_not",
        ] {
            assert!(
                not_holders.contains(&not_root["properties"][name]),
                "{name} must report true under even negation"
            );
        }
        let cloned = not_root["properties"]["double_not"].clone();
        assert!(
            !not_holders.contains(&cloned),
            "contains matches by address, not value"
        );

        let bearing_root = value!({
            "properties": {
                "if_not_then_false": {"type": "string", "if": {"not": {"const": "i<parameter_count"}}, "then": false},
                "if_pos": {"type": "string", "if": {"const": "i<parameter_count"}, "then": {"minLength": 1}},
                "not_if": {"not": {"if": {"const": "i<parameter_count"}, "then": {"minLength": 1}}},
                "one_of_true_not": {"type": "string", "oneOf": [true, {"not": {"const": "i<parameter_count"}}]},
                "one_of_not_str": {"type": "string", "oneOf": [{"not": {"const": "i<parameter_count"}}, {"type": "string"}]},
                "not_one_of": {"type": "string", "not": {"oneOf": [{"const": "i<parameter_count"}, {"type": "string"}]}},
                "any_of_not": {"anyOf": [{"not": {"const": "i<parameter_count"}}]},
                "then_not": {"type": "string", "if": {"minLength": 1}, "then": {"not": {"const": "i<parameter_count"}}},
                "props_not": {"properties": {"x": {"not": {"const": "i<parameter_count"}}}},
                "items_arr_not": {"items": [{"not": {"const": "i<parameter_count"}}]},
            }
        });
        let bearing_holders = WordHolders::of(&bearing_root, "<parameter");
        for name in [
            "if_not_then_false",
            "if_pos",
            "not_if",
            "one_of_true_not",
            "one_of_not_str",
            "not_one_of",
        ] {
            assert!(
                bearing_holders.contains(&bearing_root["properties"][name]),
                "{name} must report true across if/oneOf bearing"
            );
        }
        for name in ["any_of_not", "then_not", "props_not", "items_arr_not"] {
            assert!(
                !bearing_holders.contains(&bearing_root["properties"][name]),
                "{name} must keep polarity without flipping or widening"
            );
        }

        WORD_VISITS.with(|v| v.set(0));
        let empty = value!({"type": "object", "properties": {}});
        assert!(!WordHolders::of(&empty, "<parameter").contains(&empty));
        assert_eq!(
            WORD_VISITS.with(|v| v.get()),
            0,
            "empty properties skip scan"
        );

        let cross_prop = value!({
            "properties": {
                "copy": {"$ref": "#/properties/orig"},
                "orig": {"const": "<parameter"},
            }
        });
        WORD_VISITS.with(|v| v.set(0));
        let cp = WordHolders::of(&cross_prop, "<parameter");
        let cp_visits = WORD_VISITS.with(|v| v.get());
        assert!(cp.contains(&cross_prop["properties"]["copy"]));
        assert!(cp.contains(&cross_prop["properties"]["orig"]));
        assert_eq!(
            cp_visits, 8,
            "4 scan + 2 graph (orig visited once) + 2 bfs = 8"
        );
    }

    #[test]
    fn word_holders_stays_linear_on_deep_chains_dead_branches_and_wide_unions() {
        let mut chain_defs = serde_json::Map::new();
        for i in 0..=4_097 {
            let next = if i == 4_097 {
                value!({"type": "string"})
            } else {
                value!({"$ref": format!("#/$defs/N{}", i + 1)})
            };
            chain_defs.insert(format!("N{i}"), next);
        }
        let mut d1_props = serde_json::Map::new();
        for i in 0..2_000 {
            d1_props.insert(format!("p{i}"), value!({"$ref": "#/$defs/N0"}));
        }
        let d1 = value!({"$defs": chain_defs, "properties": d1_props});
        WORD_VISITS.with(|v| v.set(0));
        let d1_holders = WordHolders::of(&d1, "<parameter");
        let d1_visits = WORD_VISITS.with(|v| v.get());
        assert!(
            d1_visits <= 7_000,
            "D1 must stay on single-pass fast path, got {d1_visits} visits"
        );
        assert!(!d1_holders.contains(&d1["properties"]["p0"]));
        assert!(!d1_holders.contains(&d1["properties"]["p1999"]));

        let mut dead_defs = serde_json::Map::new();
        dead_defs.insert("Word".to_string(), value!({"const": "i<parameter_count"}));
        for i in 0..=3_000 {
            let next = if i == 3_000 {
                value!({"type": "string"})
            } else {
                value!({"$ref": format!("#/$defs/D{}", i + 1)})
            };
            dead_defs.insert(format!("D{i}"), next);
        }
        let mut d2_props = serde_json::Map::new();
        d2_props.insert("sibling".to_string(), value!({"type": "string"}));
        for i in 0..2_000 {
            d2_props.insert(
                format!("p{i}"),
                value!({"anyOf": [{"$ref": "#/$defs/Word"}, {"$ref": "#/$defs/D0"}]}),
            );
        }
        let d2 = value!({"$defs": dead_defs, "properties": d2_props});
        WORD_VISITS.with(|v| v.set(0));
        let d2_holders = WordHolders::of(&d2, "<parameter");
        let d2_visits = WORD_VISITS.with(|v| v.get());
        assert!(
            d2_visits <= 28_000,
            "D2 must visit each node once, got {d2_visits} visits"
        );
        assert!(!d2_holders.contains(&d2["properties"]["sibling"]));
        assert!(d2_holders.contains(&d2["properties"]["p0"]));
        assert!(d2_holders.contains(&d2["properties"]["p1999"]));

        let wide_branches: Vec<Value> = (0..4_096).map(|_| value!({"type": "string"})).collect();
        let wide = value!({"properties": {"p": {"anyOf": wide_branches}}});
        WORD_VISITS.with(|v| v.set(0));
        let wide_holders = WordHolders::of(&wide, "<parameter");
        let wide_visits = WORD_VISITS.with(|v| v.get());
        assert!(
            !wide_holders.contains(&wide["properties"]["p"]),
            "4,096 plain string branches must not fail open"
        );
        assert!(wide_visits <= 4_200, "wide union fast path: {wide_visits}");
    }
}
