//! What a tool's JSON schema says about each argument, for the syntaxes that write arguments one by
//! one with a type of their own.

use std::{
    cell::OnceCell,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde_json::{json, Value};

use super::Grammar;
use crate::format::Whitespace;

pub(super) fn arguments<'a>(
    parameters: &'a Value,
    mut each: impl FnMut(&str, &'a Value, &Definitions<'a>) -> Grammar,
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
                let argument = each(key, schema, &definitions);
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

pub(super) fn alternatives_nodes(pairs: &[(usize, bool)]) -> usize {
    2 * pairs.iter().map(|(weight, _)| weight).sum::<usize>() + 7
}

pub(super) fn takes_alternatives(pairs: &[(usize, bool)]) -> bool {
    let joined = joined_nodes(pairs);
    let alternatives = alternatives_nodes(pairs);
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
pub(super) fn kind(schema: &Value, definitions: &Definitions<'_>) -> Option<&'static str> {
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
    definitions: &Definitions<'_>,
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
pub(super) struct Definitions<'a> {
    defs: Option<&'a Value>,
    definitions: Option<&'a Value>,
    whole: bool,
    order: OnceCell<[HashMap<&'a str, usize>; 2]>,
}

impl<'a> Definitions<'a> {
    pub(super) fn of(root: &'a Value) -> Self {
        let definitions = Self {
            defs: root.get("$defs"),
            definitions: root.get("definitions"),
            whole: false,
            order: OnceCell::new(),
        };
        let whole = local_pointers(root)
            .into_iter()
            .all(|pointer| definitions.resolve(pointer).is_some());
        Self {
            whole,
            ..definitions
        }
    }

    fn resolve(&self, pointer: &str) -> Option<&'a Value> {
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
    pub(super) fn target_of(&self, schema: &Value) -> Option<&'a Value> {
        self.resolve(schema.get("$ref")?.as_str()?)
    }

    /// A pending list, not recursion, keeps a long chain of definitions to one definition's stack;
    /// a definition that names itself is followed once.
    pub(super) fn pointers_resolve(&self, schema: &Value) -> bool {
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

    fn positions(&self) -> &[HashMap<&'a str, usize>; 2] {
        self.order.get_or_init(|| {
            let index = |block: Option<&'a Value>| -> HashMap<&'a str, usize> {
                block
                    .and_then(Value::as_object)
                    .map(|map| {
                        map.keys()
                            .enumerate()
                            .map(|(i, key)| (key.as_str(), i))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            [index(self.defs), index(self.definitions)]
        })
    }

    /// A definition the schema declares itself stays; the root's fill in only the names it lacks
    /// and its pointers reach.
    pub(super) fn attached_to(&self, schema: &Value) -> Value {
        let mut attached = without_annotations(schema);
        if self.defs.is_none() && self.definitions.is_none() || !has_local_reference(schema) {
            return attached;
        }
        let reached = self.reached_from(schema);
        let Some(object) = attached.as_object_mut() else {
            return attached;
        };
        for (slot, name) in ["$defs", "definitions"].into_iter().enumerate() {
            let mut entries: Vec<(&str, Value)> = reached
                .iter()
                .filter(|(block, _, _)| *block == name)
                .map(|(_, key, value)| (*key, without_annotations(value)))
                .collect();
            if entries.is_empty() {
                continue;
            }
            if entries.len() > 1 {
                let positions = &self.positions()[slot];
                entries.sort_unstable_by_key(|(key, _)| {
                    positions.get(*key).copied().unwrap_or(usize::MAX)
                });
            }
            match object.get_mut(name) {
                Some(Value::Object(own)) => {
                    for (key, value) in entries {
                        own.entry(key.to_string()).or_insert(value);
                    }
                }
                Some(_) => {}
                None => {
                    object.insert(
                        name.to_string(),
                        Value::Object(
                            entries
                                .into_iter()
                                .map(|(key, value)| (key.to_string(), value))
                                .collect(),
                        ),
                    );
                }
            }
        }
        attached
    }

    /// A pointer deeper into an entry needs the whole entry.
    fn reached_from(&self, schema: &Value) -> Vec<(&'static str, &'a str, &'a Value)> {
        let mut seen: HashSet<(&'static str, &'a str)> = HashSet::new();
        let mut reached = Vec::new();
        let mut pending: Vec<&Value> = vec![schema];
        while let Some(node) = pending.pop() {
            for pointer in local_pointers(node) {
                let Some((block, name, entry)) = self.entry_of(pointer) else {
                    continue;
                };
                if seen.insert((block, name)) {
                    reached.push((block, name, entry));
                    pending.push(entry);
                }
            }
        }
        reached
    }

    /// `None` as soon as the running count passes `limit`.
    pub(super) fn reached_within(
        &self,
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

    pub(super) fn reaches_resource_or_uri_ref(&self, schema: &Value) -> bool {
        let mut seen: HashSet<(&'static str, &'a str)> = HashSet::new();
        let mut pending: Vec<&Value> = vec![schema];
        while let Some(node) = pending.pop() {
            let Value::Object(map) = node else {
                continue;
            };
            for (key, value) in map {
                if RESOURCE_KEYS.contains(&key.as_str()) {
                    return true;
                }
                if is_reference(key) {
                    let Some(pointer) = value.as_str() else {
                        continue;
                    };
                    if !pointer.starts_with('#') {
                        return true;
                    }
                    if let Some((block, name, entry)) = self.entry_of(pointer) {
                        if seen.insert((block, name)) {
                            pending.push(entry);
                        }
                    }
                } else if ONE_SCHEMA.contains(&key.as_str()) {
                    match value {
                        Value::Array(items) => pending.extend(items),
                        one => pending.push(one),
                    }
                } else if NAMED_SCHEMAS.contains(&key.as_str()) {
                    if let Value::Object(named) = value {
                        pending.extend(named.values());
                    }
                } else if LISTED_SCHEMAS.contains(&key.as_str()) {
                    if let Value::Array(items) = value {
                        pending.extend(items);
                    }
                }
            }
        }
        false
    }

    fn entry_of(&self, pointer: &str) -> Option<(&'static str, &'a str, &'a Value)> {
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

const RESOURCE_KEYS: [&str; 5] = ["$id", "id", "$anchor", "$dynamicAnchor", "$recursiveAnchor"];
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
    sent_bytes_within(schema, usize::MAX)
}

/// Serialized bytes of `without_annotations(schema)`, stopping once the running total passes `limit`.
pub(super) fn sent_bytes_within(schema: &Value, limit: usize) -> usize {
    let mut total = 0;
    if add_schema_bytes(schema, limit, &mut total) {
        total
    } else {
        limit.saturating_add(1)
    }
}

fn json_byte_extra(byte: u8) -> usize {
    match byte {
        b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 1,
        0..=0x1f => 5,
        _ => 0,
    }
}

fn json_str_bytes(text: &str) -> usize {
    text.len()
        .saturating_add(2)
        .saturating_add(text.bytes().map(json_byte_extra).sum::<usize>())
}

fn add_json_bytes(value: &Value, limit: usize, total: &mut usize) -> bool {
    let add = |total: &mut usize, n: usize| -> bool {
        *total = total.saturating_add(n);
        *total <= limit
    };
    match value {
        Value::Null => add(total, 4),
        Value::Bool(flag) => add(total, if *flag { 4 } else { 5 }),
        Value::Number(number) => add(total, number.to_string().len()),
        Value::String(text) => {
            if !add(total, text.len().saturating_add(2)) {
                return false;
            }
            for b in text.bytes() {
                let extra = json_byte_extra(b);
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
        Value::Object(object) => {
            add(total, 2 + object.len().saturating_sub(1))
                && object.iter().all(|(key, value)| {
                    add(total, json_str_bytes(key).saturating_add(1))
                        && add_json_bytes(value, limit, total)
                })
        }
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
        if ANNOTATIONS.contains(&key.as_str()) {
            continue;
        }
        if !first && !add(total, 1) {
            return false;
        }
        first = false;
        if !add(total, json_str_bytes(key).saturating_add(1)) {
            return false;
        }
        let ok = if ONE_SCHEMA.contains(&key.as_str()) {
            match value {
                Value::Array(items) => {
                    add(total, 2 + items.len().saturating_sub(1))
                        && items.iter().all(|v| add_schema_bytes(v, limit, total))
                }
                one => add_schema_bytes(one, limit, total),
            }
        } else if NAMED_SCHEMAS.contains(&key.as_str()) {
            match value {
                Value::Object(named) => {
                    add(total, 2 + named.len().saturating_sub(1))
                        && named.iter().all(|(k, v)| {
                            add(total, json_str_bytes(k).saturating_add(1))
                                && add_schema_bytes(v, limit, total)
                        })
                }
                other => add_json_bytes(other, limit, total),
            }
        } else if LISTED_SCHEMAS.contains(&key.as_str()) {
            match value {
                Value::Array(items) => {
                    add(total, 2 + items.len().saturating_sub(1))
                        && items.iter().all(|v| add_schema_bytes(v, limit, total))
                }
                other => add_json_bytes(other, limit, total),
            }
        } else {
            add_json_bytes(value, limit, total)
        };
        if !ok {
            return false;
        }
    }
    true
}

fn is_reference(key: &str) -> bool {
    matches!(key, "$ref" | "$dynamicRef" | "$recursiveRef")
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
    fn attached_to_copies_only_reached_defs_without_scanning_unrelated_entries() {
        let mut defs = serde_json::Map::with_capacity(20_001);
        defs.insert(
            "Keep".into(),
            value!({"type": "string", "description": "drop"}),
        );
        for i in 0..20_000 {
            defs.insert(format!("Unused{i}"), value!({"type": "integer"}));
        }
        let root = value!({"$defs": defs});
        let definitions = Definitions::of(&root);
        let leaf = value!({"$ref": "#/$defs/Keep"});
        let attached = definitions.attached_to(&leaf);
        assert_eq!(
            attached,
            value!({"$ref": "#/$defs/Keep", "$defs": {"Keep": {"type": "string"}}})
        );

        let mut unsorted = serde_json::Map::new();
        unsorted.insert("Zed".into(), value!({"type": "integer"}));
        unsorted.insert("Unused".into(), value!({"type": "boolean"}));
        unsorted.insert("Alpha".into(), value!({"type": "string"}));
        let uroot = value!({"$defs": unsorted});
        let udefs = Definitions::of(&uroot);
        let both = udefs.attached_to(&value!({
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/Alpha"}, "z": {"$ref": "#/$defs/Zed"}},
        }));
        let keys: Vec<&str> = both["$defs"]
            .as_object()
            .expect("$defs")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["Zed", "Alpha"]);

        let nl44k = value!({"type": "integer", "not": {"const": "\n".repeat(44_000)}});
        assert_eq!(
            sent_bytes(&nl44k),
            serde_json::to_string(&nl44k).expect("json").len()
        );
    }
}
