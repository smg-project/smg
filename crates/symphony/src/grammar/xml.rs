//! MiniMax M3's structural tag: the block of calls as the template writes it, with the separator
//! token before every tag.

use std::collections::HashMap;

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    schema::{
        has_local_reference, is_closed_empty, is_closed_empty_root, keyword, kind, sent_bytes,
        shape, string_enum, Definitions, Required,
    },
    words, CallMarkers, Count, Grammar, Tag,
};
use crate::tagged::value::Kind;

/// The words the assembler reads as a boolean.
const BOOLEAN_WORDS: [&str; 4] = ["true", "false", "True", "False"];
const ITEM: &str = "item";
const DEPTH: usize = 16;
/// Positive complement of Unicode `White_Space` and `<`, `>`, `/`: xgrammar <= 0.2.7 rejects
/// non-ASCII codepoints inside `[^...]`, drops U+1000-U+167F and U+D000-U+D7FF across lead bytes,
/// and `\s` omits U+3000 (<= 0.2.8) and U+0085 (<= 0.2.9).
const TAG_NAME: &str = r"[\x00-\x08\x0E-\x1F!-.0-;=?-\x7F\x80-\x84\x86-\x9F\u00A1-\u0FFF\u1000-\u167F\u1681-\u1FFF\u200B-\u2027\u202A-\u202E\u2030-\u205E\u2060-\u2FFF\u3001-\uCFFF\uD000-\uD7FF\uE000-\uFFFF\U00010000-\U0010FFFF]+";
/// An acyclic schema unfolds as k^d elements, which the depth cap alone does not bound; past this
/// per-invoke budget, the values still to write are any text.
const NODES: usize = 1024;
/// Bytes the leaves of one invoke may spell; past that, a string enum is text as it is and a number
/// any text.
const LEAF_BYTES: usize = 256 * 1024;
/// A refused walk spends none of the leaves' budget, so walks get their own allowance; past it a
/// number leaf with pointers is any text without a walk.
const WALK_BYTES: usize = 4 * LEAF_BYTES;
/// What an enum's word costs beyond its length: the alternative that spells it.
const WORD_FRAMING: usize = 36;

struct Budget {
    nodes: usize,
    reserved: usize,
    leaf_bytes: usize,
    walk_bytes: usize,
    entry_bytes: HashMap<usize, usize>,
    /// What each number leaf's fragment costs, by the leaf schema's address: `None` for a leaf
    /// the budget or the walks' allowance refused, which they refuse again, both only shrinking.
    fragment_bytes: HashMap<usize, Option<usize>>,
    enum_bytes: HashMap<usize, usize>,
}

impl Budget {
    fn new() -> Self {
        Self {
            nodes: NODES,
            reserved: 0,
            leaf_bytes: LEAF_BYTES,
            walk_bytes: WALK_BYTES,
            entry_bytes: HashMap::new(),
            fragment_bytes: HashMap::new(),
            enum_bytes: HashMap::new(),
        }
    }

    fn enum_cost(&mut self, words: &[Value]) -> usize {
        let key = words.as_ptr() as usize;
        *self.enum_bytes.entry(key).or_insert_with(|| {
            words
                .iter()
                .filter_map(Value::as_str)
                .map(|word| word.len() + WORD_FRAMING)
                .sum()
        })
    }

    fn fragment_cost(&mut self, schema: &Value, definitions: Definitions<'_>) -> Option<usize> {
        let key = std::ptr::from_ref(schema) as usize;
        if let Some(known) = self.fragment_bytes.get(&key) {
            return known.filter(|cost| *cost <= self.leaf_bytes);
        }
        let walks = has_local_reference(schema);
        let limit = if walks {
            self.leaf_bytes.min(self.walk_bytes)
        } else {
            self.leaf_bytes
        };
        let mut entry_bytes = std::mem::take(&mut self.entry_bytes);
        let found = definitions.reached_within(schema, limit, |sized| {
            let key = std::ptr::from_ref(sized) as usize;
            *entry_bytes.entry(key).or_insert_with(|| sent_bytes(sized))
        });
        self.entry_bytes = entry_bytes;
        if walks {
            self.walk_bytes = self.walk_bytes.saturating_sub(found.unwrap_or(limit));
        }
        self.fragment_bytes.insert(key, found);
        found
    }

    /// `cost` bytes off the leaves' budget; `false` when they do not fit, when the caller writes
    /// the value's fallback and the budget stays for a smaller leaf.
    fn takes_bytes(&mut self, cost: usize) -> bool {
        if cost > self.leaf_bytes {
            return false;
        }
        self.leaf_bytes -= cost;
        true
    }

    fn has_an_element(&self) -> bool {
        self.nodes > self.reserved
    }

    /// One element off the budget, which [`Self::has_an_element`] said was there.
    fn take_an_element(&mut self) {
        self.nodes = self.nodes.saturating_sub(1);
    }

    /// `write` run with `later` more elements held, for the properties after the one it writes.
    fn reserving<T>(&mut self, later: usize, write: impl FnOnce(&mut Self) -> T) -> T {
        self.reserved += later;
        let written = write(self);
        self.reserved -= later;
        written
    }
}

/// How a value's schema is written: as any text, at the depth cap or where the schema pins no type
/// the syntax has; or by the type it pins, [`kind`]'s word for it, at the depth below. A schema
/// typed `null` is written as nothing, and is neither ([`Writer::how`]).
enum Writes {
    AnyText,
    Typed { kind: &'static str, depth: usize },
}

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    separator: &str,
    tools: &[&Tool],
    count: Count<'_>,
) -> Option<Grammar> {
    let block = markers.block.as_ref()?;
    let invokes = tools
        .iter()
        .map(|tool| {
            let parameters = tool.function.parameters_schema();
            Writer {
                separator,
                exits: &markers.call_exits,
                root: parameters,
            }
            .invoke(markers, &tool.function.name, parameters)
        })
        .collect();
    let invokes = count.separated(invokes);
    let block = count.one_block().triggered(
        vec![block.open.to_string()],
        vec![Tag::new(
            format!("{}\n", block.open),
            invokes,
            format!("{separator}{}", block.close),
        )],
    );
    if separator.is_empty() {
        return Some(block);
    }
    // A required call's tag is written at once, so the separator the model writes first must be
    // admitted before it.
    Some(Grammar::Sequence(vec![
        Grammar::Optional(Box::new(Grammar::ConstString(separator.to_string()))),
        block,
    ]))
}

struct Writer<'a> {
    separator: &'a str,
    exits: &'a [&'a str],
    root: &'a Value,
}

impl Writer<'_> {
    fn invoke(&self, markers: &CallMarkers<'_>, name: &str, parameters: &Value) -> Tag {
        let definitions = Definitions::of(parameters);
        let mut budget = Budget::new();
        Tag::new(
            format!("{}{}{name}\">", self.separator, markers.call_open),
            self.members(
                parameters,
                definitions,
                markers.call_close,
                DEPTH,
                &mut budget,
            ),
            format!("{}{}\n", self.separator, markers.call_close),
        )
    }

    /// While a property's value is written, one element is held for each later property that writes
    /// one, so each still gets its own tag.
    fn members(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        close: &str,
        depth: usize,
        budget: &mut Budget,
    ) -> Grammar {
        let target = definitions.target_of(schema);
        let properties = keyword(schema, target, "properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty());
        let Some(properties) = properties else {
            return if depth == DEPTH && is_closed_empty_root(schema, definitions) {
                Grammar::ConstString(String::new())
            } else if depth == DEPTH {
                // The reader refuses text between a call's elements; inside one it is the value.
                self.any_members()
            } else if is_closed_empty(schema, definitions) {
                Grammar::ConstString(if Kind::of(self.root, schema) == Some(Kind::Object) {
                    String::new()
                } else {
                    "{}".to_string()
                })
            } else {
                self.any_text(close)
            };
        };
        if !budget.has_an_element() {
            // What the loop below would write for the whole object, before any property of it
            // is classified: an object reached once the budget is spent costs nothing to skip.
            return self.any_text(close);
        }
        let required: Vec<&str> = keyword(schema, target, "required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let required = Required::from(required);
        let classified: Vec<(&String, &Value, String, Option<Writes>)> = properties
            .iter()
            .map(|(key, schema)| {
                let writes = Self::how(schema, definitions, depth);
                (key, schema, format!("</{key}>"), writes)
            })
            .collect();
        let mut later = classified
            .iter()
            .filter(|(_, _, _, writes)| writes.is_some())
            .count();
        let mut elements: Vec<Grammar> = Vec::new();
        for (key, schema, own, writes) in classified {
            let Some(writes) = writes else {
                continue;
            };
            if !budget.has_an_element() {
                elements.push(self.any_text(close));
                break;
            }
            budget.take_an_element();
            later = later.saturating_sub(1);
            let value = budget.reserving(later, |budget| {
                self.value(schema, definitions, &own, writes, budget)
            });
            let element = Grammar::Sequence(vec![
                Grammar::ConstString(format!("{}<{key}>", self.separator)),
                value,
                Grammar::ConstString(format!("{}{own}", self.separator)),
            ]);
            elements.push(if required.holds(key) {
                element
            } else {
                Grammar::Optional(Box::new(element))
            });
        }
        Grammar::Sequence(elements)
    }

    /// `None` for a schema typed `null`, written as nothing; the one place that decides, for
    /// counting an object's writing properties and for the writing itself.
    fn how(schema: &Value, definitions: Definitions<'_>, depth: usize) -> Option<Writes> {
        let Some(depth) = depth.checked_sub(1) else {
            return Some(Writes::AnyText);
        };
        match kind(schema, definitions) {
            Some("null") => None,
            Some(kind) => Some(Writes::Typed { kind, depth }),
            None => Some(Writes::AnyText),
        }
    }

    fn value(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        close: &str,
        writes: Writes,
        budget: &mut Budget,
    ) -> Grammar {
        let Writes::Typed { kind, depth } = writes else {
            return self.any_text(close);
        };
        match kind {
            "boolean" => words(&BOOLEAN_WORDS),
            "object" => self.members(schema, definitions, close, depth, budget),
            "array" => match keyword(schema, definitions.target_of(schema), "items") {
                Some(items) if budget.has_an_element() => {
                    budget.take_an_element();
                    self.items(items, definitions, depth, budget)
                }
                _ => self.any_text(close),
            },
            "string" => {
                if let Some(words) = string_enum(schema, definitions.target_of(schema)) {
                    let cost = budget.enum_cost(words);
                    if !budget.takes_bytes(cost) {
                        return self.text(close);
                    }
                }
                shape(schema, definitions, || self.text(close))
                    .map_or_else(|| self.text(close), |(_, shaped)| shaped)
            }
            "number" => {
                let Some(cost) = budget.fragment_cost(schema, definitions) else {
                    return self.any_text(close);
                };
                if !budget.takes_bytes(cost) {
                    return self.any_text(close);
                }
                shape(schema, definitions, || self.text(close))
                    .map_or_else(|| self.any_text(close), |(_, shaped)| shaped)
            }
            _ => shape(schema, definitions, || self.text(close))
                .map_or_else(|| self.any_text(close), |(_, shaped)| shaped),
        }
    }

    fn items(
        &self,
        items: &Value,
        definitions: Definitions<'_>,
        depth: usize,
        budget: &mut Budget,
    ) -> Grammar {
        let open = format!("{}<{ITEM}>", self.separator);
        let close = format!("{}</{ITEM}>", self.separator);
        let own = format!("</{ITEM}>");
        let item = match Self::how(items, definitions, depth) {
            Some(writes) => Grammar::Sequence(vec![
                Grammar::ConstString(open),
                self.value(items, definitions, &own, writes, budget),
                Grammar::ConstString(close),
            ]),
            None => Grammar::ConstString(format!("{open}{close}")),
        };
        Grammar::Star(Box::new(item))
    }

    /// The members of a call whose tool declares none: elements of a name and text, as the reader
    /// takes them. Nothing pairs a closing tag's name with its opening one.
    fn any_members(&self) -> Grammar {
        let name = Grammar::Regex(TAG_NAME.to_string());
        Grammar::Star(Box::new(Grammar::Sequence(vec![
            Grammar::ConstString(format!("{}<", self.separator)),
            name.clone(),
            Grammar::ConstString(">".to_string()),
            Grammar::AnyText {
                excludes: vec!["<".to_string()],
            },
            Grammar::ConstString(format!("{}</", self.separator)),
            name,
            Grammar::ConstString(">".to_string()),
        ])))
    }

    fn text(&self, close: &str) -> Grammar {
        self.excluding(&[self.separator, close])
    }

    fn any_text(&self, close: &str) -> Grammar {
        self.excluding(&[close])
    }

    fn excluding(&self, first: &[&str]) -> Grammar {
        let mut excludes: Vec<String> = Vec::new();
        for text in first.iter().chain(self.exits.iter()) {
            if !excludes.iter().any(|known| known == text) {
                excludes.push(text.to_string());
            }
        }
        Grammar::AnyText { excludes }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{
        formats,
        testing::{tool, weather_tools},
    };

    const SEP: &str = formats::minimax_m3::SEPARATOR;

    fn exits() -> Vec<&'static str> {
        vec!["</invoke>", "<invoke name=\"", "</tool_call>"]
    }

    fn terminals() -> Vec<&'static str> {
        vec![
            "<mm:think>",
            "</mm:think>",
            "<tool_call>",
            "</tool_call>",
            "<invoke name=\"",
            "</invoke>",
            SEP,
        ]
    }

    fn block_of(triggered: Value) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "optional", "content": {"type": "const_string", "value": SEP}},
            triggered,
        ]})
    }

    fn thought_first() -> Value {
        value!({"type": "optional", "content": {"type": "or", "elements": [
            {
                "type": "tag",
                "begin": "<mm:think>",
                "content": {"type": "any_text", "excludes": terminals()},
                "end": "</mm:think>",
            },
            {"type": "const_string", "value": "</mm:think>"},
        ]}})
    }

    fn element(key: &str, value: Value) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": format!("{SEP}<{key}>")},
            value,
            {"type": "const_string", "value": format!("{SEP}</{key}>")},
        ]})
    }

    fn text(key: &str) -> Value {
        let mut excludes = vec![SEP, ""];
        let close = format!("</{key}>");
        excludes[1] = &close;
        excludes.extend(exits());
        value!({"type": "any_text", "excludes": excludes})
    }

    fn first_invoke(tools: &[Tool]) -> Value {
        let payload = formats::minimax_m3()
            .grammar(tools, true, false)
            .expect("a grammar")
            .payload();
        payload["format"]["elements"][1]["elements"][1]["tags"][0]["content"]["tags"][0].clone()
    }

    #[test]
    fn minimax_m3_writes_the_block_with_its_separator_before_every_tag() {
        let payload = formats::minimax_m3()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let weather = value!({
            "type": "tag",
            "begin": format!("{SEP}<invoke name=\"get_weather\">"),
            "content": {"type": "sequence", "elements": [
                element("city", text("city")),
                element(
                    "days",
                    value!({
                        "type": "json_schema",
                        "json_schema": {"type": "integer", "minimum": 1},
                    }),
                ),
                {"type": "optional", "content": element(
                    "units",
                    value!({"type": "or", "elements": [
                        {"type": "const_string", "value": "c"},
                        {"type": "const_string", "value": "f"},
                    ]}),
                )},
            ]},
            "end": format!("{SEP}</invoke>\n"),
        });
        let ping = value!({
            "type": "tag",
            "begin": format!("{SEP}<invoke name=\"ping\">"),
            "content": {"type": "star", "content": {"type": "sequence", "elements": [
                {"type": "const_string", "value": format!("{SEP}<")},
                {"type": "regex", "pattern": r"[\x00-\x08\x0E-\x1F!-.0-;=?-\x7F\x80-\x84\x86-\x9F\u00A1-\u0FFF\u1000-\u167F\u1681-\u1FFF\u200B-\u2027\u202A-\u202E\u2030-\u205E\u2060-\u2FFF\u3001-\uCFFF\uD000-\uD7FF\uE000-\uFFFF\U00010000-\U0010FFFF]+"},
                {"type": "const_string", "value": ">"},
                {"type": "any_text", "excludes": ["<"]},
                {"type": "const_string", "value": format!("{SEP}</")},
                {"type": "regex", "pattern": r"[\x00-\x08\x0E-\x1F!-.0-;=?-\x7F\x80-\x84\x86-\x9F\u00A1-\u0FFF\u1000-\u167F\u1681-\u1FFF\u200B-\u2027\u202A-\u202E\u2030-\u205E\u2060-\u2FFF\u3001-\uCFFF\uD000-\uD7FF\uE000-\uFFFF\U00010000-\U0010FFFF]+"},
                {"type": "const_string", "value": ">"},
            ]}},
            "end": format!("{SEP}</invoke>\n"),
        });
        assert_eq!(
            payload,
            value!({"format": {"type": "sequence", "elements": [thought_first(), block_of(value!({
                "type": "triggered_tags",
                "triggers": ["<tool_call>"],
                "tags": [{
                    "type": "tag",
                    "begin": "<tool_call>\n",
                    "content": {
                        "type": "tags_with_separator",
                        "tags": [weather, ping],
                        "separator": "",
                        "at_least_one": true,
                    },
                    "end": format!("{SEP}</tool_call>"),
                }],
                "at_least_one": true,
                "stop_after_first": true,
            }))]}})
        );
        use crate::tagged::xml::is_tag_byte;
        let re = regex::Regex::new(&format!(r"\A(?:{TAG_NAME})\z")).expect("tag name regex");
        let mut buf = [0u8; 4];
        for c in '\0'..=char::MAX {
            let want = is_tag_byte(c) && c != '/';
            assert_eq!(
                re.is_match(c.encode_utf8(&mut buf)),
                want,
                "U+{:04X}",
                c as u32
            );
        }
    }

    #[test]
    fn nested_objects_are_elements_lists_are_items_and_a_null_is_left_out() {
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "properties": {
                    "where": {
                        "type": "object",
                        "properties": {"x": {"type": "number"}, "label": {"type": "string"}},
                        "required": ["x"],
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "flag": {"type": "boolean"},
                    "nothing": {"type": "null"},
                    "free": {"type": "object"},
                    "any": {},
                },
                "required": ["where", "tags", "flag", "nothing", "free", "any"],
            }),
        )]);
        let elements = invoke["content"]["elements"]
            .as_array()
            .expect("five elements");
        assert_eq!(elements.len(), 5, "the null is left out");
        assert_eq!(
            elements[0],
            element(
                "where",
                value!({"type": "sequence", "elements": [
                    element(
                        "x",
                        value!({"type": "json_schema", "json_schema": {"type": "number"}}),
                    ),
                    {"type": "optional", "content": element("label", text("label"))},
                ]}),
            )
        );
        assert_eq!(
            elements[1],
            element(
                "tags",
                value!({"type": "star", "content": element("item", text("item"))}),
            )
        );
        assert_eq!(
            elements[2],
            element(
                "flag",
                value!({"type": "or", "elements": [
                    {"type": "const_string", "value": "true"},
                    {"type": "const_string", "value": "false"},
                    {"type": "const_string", "value": "True"},
                    {"type": "const_string", "value": "False"},
                ]}),
            )
        );
        for (slot, key) in [(&elements[3], "free"), (&elements[4], "any")] {
            let mut excludes = vec![format!("</{key}>")];
            excludes.extend(exits().into_iter().map(str::to_string));
            assert_eq!(
                *slot,
                element(key, value!({"type": "any_text", "excludes": excludes})),
                "{key} takes any text"
            );
        }
    }

    #[test]
    fn a_reference_lends_its_targets_properties_and_a_list_of_nulls_holds_empty_items() {
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "$defs": {
                    "Point": {"type": "object", "properties": {"x": {"type": "integer"}}},
                    "Count": {"type": "integer"},
                },
                "properties": {
                    "at": {"$ref": "#/$defs/Point"},
                    "count": {"$ref": "#/$defs/Count"},
                    "holes": {"type": "array", "items": {"type": "null"}},
                },
                "required": ["at", "count", "holes"],
            }),
        )]);
        let elements = &invoke["content"]["elements"];
        assert_eq!(
            elements[0],
            element(
                "at",
                value!({"type": "sequence", "elements": [
                    {"type": "optional", "content": element(
                        "x",
                        value!({"type": "json_schema", "json_schema": {"type": "integer"}}),
                    )},
                ]}),
            )
        );
        assert_eq!(
            elements[1]["elements"][1],
            value!({"type": "json_schema", "json_schema": {
                "$ref": "#/$defs/Count",
                "$defs": {"Count": {"type": "integer"}},
            }})
        );
        assert_eq!(
            elements[2],
            element(
                "holes",
                value!({"type": "star", "content": {
                    "type": "const_string",
                    "value": format!("{SEP}<item>{SEP}</item>"),
                }}),
            )
        );
    }

    #[test]
    fn the_thought_open_takes_the_prefix_and_closed_admits_the_models_thought_first() {
        let tools = weather_tools();
        let closed = formats::minimax_m3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let block = closed["format"]["elements"][1].clone();
        assert_eq!(
            closed["format"],
            value!({"type": "sequence", "elements": [thought_first(), block]})
        );
        assert_eq!(block, block_of(block["elements"][1].clone()));
        let triggered = &block["elements"][1];
        assert_eq!(triggered["type"], "triggered_tags");
        assert_eq!(triggered["triggers"], value!(["<tool_call>"]));
        assert_eq!(triggered["at_least_one"], true);
        assert_eq!(triggered["stop_after_first"], true);
        let open = formats::minimax_m3()
            .grammar(&tools, true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(
            open["format"],
            value!({"type": "sequence", "elements": [
                {"type": "any_text", "excludes": [
                    "<tool_call>", "</tool_call>", "<invoke name=\"", "</invoke>", SEP,
                    "</mm:think>",
                ]},
                {"type": "optional", "content": {"type": "const_string", "value": "</mm:think>"}},
                block,
            ]})
        );
        let either = formats::minimax_m3()
            .grammar(&tools, false, false)
            .expect("a grammar")
            .payload();
        assert_eq!(either["format"]["elements"][0], thought_first());
        let either_block = &either["format"]["elements"][1]["elements"][1];
        assert_eq!(either_block["at_least_one"], false);
        assert!(either_block.get("stop_after_first").is_none());
        assert_eq!(
            either_block["tags"][0]["content"]["at_least_one"], true,
            "a block holds at least one invoke"
        );
        let mut same = block;
        same["elements"][1]["at_least_one"] = Value::Bool(false);
        same["elements"][1]
            .as_object_mut()
            .expect("triggered_tags")
            .remove("stop_after_first");
        assert_eq!(either["format"]["elements"][1], same);
    }

    fn fan_out(k: usize, d: usize) -> Value {
        if d == 0 {
            return value!({"type": "string"});
        }
        let properties: serde_json::Map<String, Value> = (0..k)
            .map(|i| (format!("p{i}"), fan_out(k, d - 1)))
            .collect();
        let required: Vec<String> = (0..k).map(|i| format!("p{i}")).collect();
        value!({"type": "object", "properties": properties, "required": required})
    }

    fn elements_written(node: &Value) -> usize {
        match node {
            Value::Object(object) => {
                let opener = object.get("type").and_then(Value::as_str) == Some("const_string")
                    && object
                        .get("value")
                        .and_then(Value::as_str)
                        .is_some_and(|text| {
                            text.starts_with(&format!("{SEP}<"))
                                && !text.starts_with(&format!("{SEP}</"))
                        });
                usize::from(opener) + object.values().map(elements_written).sum::<usize>()
            }
            Value::Array(items) => items.iter().map(elements_written).sum(),
            _ => 0,
        }
    }

    fn any_text_runs(node: &Value) -> usize {
        match node {
            Value::Object(object) => {
                let free = object.get("type").and_then(Value::as_str) == Some("any_text")
                    && object
                        .get("excludes")
                        .and_then(Value::as_array)
                        .is_some_and(|excludes| !excludes.iter().any(|e| e == SEP));
                usize::from(free) + object.values().map(any_text_runs).sum::<usize>()
            }
            Value::Array(items) => items.iter().map(any_text_runs).sum(),
            _ => 0,
        }
    }

    fn element_keys(invoke: &Value) -> Vec<String> {
        invoke["content"]["elements"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|element| {
                let element = if element["type"] == "optional" {
                    &element["content"]
                } else {
                    element
                };
                let opener = element["elements"][0]["value"].as_str()?;
                Some(
                    opener
                        .trim_start_matches(SEP)
                        .trim_start_matches('<')
                        .trim_end_matches('>')
                        .to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn a_wide_fan_out_stays_within_the_element_budget() {
        // 8 + 64 + 512 + 4096 = 4680 elements unbounded.
        let wide = first_invoke(&[tool("t", fan_out(8, 4))]);
        assert_eq!(elements_written(&wide), 1024, "the budget, not 4680");
        assert!(any_text_runs(&wide) >= 1);
        assert!(
            wide.to_string().len() < 320_000,
            "{} bytes",
            wide.to_string().len()
        );
        let deep = first_invoke(&[tool("t", fan_out(4, 5))]); // 1364 unbounded
        assert_eq!(elements_written(&deep), 1024);
        let under = first_invoke(&[tool("t", fan_out(31, 2))]); // 31 + 961 = 992
        assert_eq!(elements_written(&under), 992, "written in full");
        assert_eq!(any_text_runs(&under), 0, "nothing fell back");
    }

    #[test]
    fn a_wide_property_leaves_each_later_sibling_its_element_and_a_null_costs_none() {
        let mut properties = serde_json::Map::new();
        properties.insert("config".to_string(), fan_out(8, 4));
        properties.insert("none".to_string(), value!({"type": "null"}));
        properties.insert("path".to_string(), value!({"type": "string"}));
        properties.insert("count".to_string(), value!({"type": "integer"}));
        properties.insert("zz".to_string(), value!({"type": "null"}));
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "properties": properties,
                "required": ["config", "none", "path", "count", "zz"],
            }),
        )]);
        assert_eq!(elements_written(&invoke), 1024, "the budget, not 4682");
        assert_eq!(element_keys(&invoke), ["config", "path", "count"]);
        let elements = &invoke["content"]["elements"];
        assert_eq!(elements[1], element("path", text("path")));
        assert_eq!(
            elements[2],
            element(
                "count",
                value!({"type": "json_schema", "json_schema": {"type": "integer"}})
            )
        );
        assert!(
            any_text_runs(&elements[0]) >= 1,
            "the wide object ran short"
        );
        assert_eq!(
            any_text_runs(&elements[1]) + any_text_runs(&elements[2]),
            0,
            "no tail after the typed arguments"
        );

        let mut properties = serde_json::Map::new();
        for i in 0..1023 {
            properties.insert(format!("s{i:04}"), value!({"type": "string"}));
        }
        properties.insert("unull".to_string(), value!({"type": "null"}));
        properties.insert("zflag".to_string(), value!({"type": "boolean"}));
        let required: Vec<String> = properties.keys().cloned().collect();
        let invoke = first_invoke(&[tool(
            "t",
            value!({"type": "object", "properties": properties, "required": required}),
        )]);
        assert_eq!(elements_written(&invoke), 1024);
        assert_eq!(any_text_runs(&invoke), 0);
        assert_eq!(
            invoke["content"]["elements"][1023],
            element(
                "zflag",
                value!({"type": "or", "elements": [
                    {"type": "const_string", "value": "true"},
                    {"type": "const_string", "value": "false"},
                    {"type": "const_string", "value": "True"},
                    {"type": "const_string", "value": "False"},
                ]})
            )
        );
        let mut properties = serde_json::Map::new();
        for i in 0..1024 {
            properties.insert(format!("s{i:04}"), value!({"type": "string"}));
        }
        properties.insert("zz".to_string(), value!({"type": "null"}));
        let required: Vec<String> = properties.keys().cloned().collect();
        let invoke = first_invoke(&[tool(
            "t",
            value!({"type": "object", "properties": properties, "required": required}),
        )]);
        assert_eq!(elements_written(&invoke), 1024);
        assert_eq!(any_text_runs(&invoke), 0, "no tail after the last string");
    }

    #[test]
    fn lists_count_against_the_budget_and_every_property_but_a_null_one_has_its_element() {
        let lists = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "properties": {"a": {"type": "array", "items": {
                    "type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"],
                }}},
                "required": ["a"],
            }),
        )]);
        assert_eq!(
            elements_written(&lists),
            3,
            "the property, its item, the item's property"
        );
        let mut properties = serde_json::Map::new();
        for i in 0..1023 {
            properties.insert(format!("s{i:04}"), value!({"type": "string"}));
        }
        properties.insert(
            "zlist".to_string(),
            value!({"type": "array", "items": {"type": "string"}}),
        );
        let required: Vec<String> = properties.keys().cloned().collect();
        let edge = first_invoke(&[tool(
            "t",
            value!({"type": "object", "properties": properties, "required": required}),
        )]);
        assert_eq!(elements_written(&edge), 1024);
        assert_eq!(any_text_runs(&edge), 1, "the list's content is any text");

        let shapes = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "$defs": {
                    "S": {"type": "string"},
                    "N": {"type": "null"},
                    "Chain1": {"$ref": "#/$defs/Chain2"},
                    "Chain2": {"$ref": "#/$defs/S"},
                    "Loop": {"$ref": "#/$defs/Loop"},
                },
                "properties": {
                    "a_string": {"type": "string"},
                    "b_chain": {"$ref": "#/$defs/Chain1"},
                    "c_missing": {"$ref": "#/$defs/Missing"},
                    "d_loop": {"$ref": "#/$defs/Loop"},
                    "e_null": {"type": "null"},
                    "f_null_ref": {"$ref": "#/$defs/N"},
                    "g_last": {"type": "boolean"},
                },
                "required": [
                    "a_string", "b_chain", "c_missing", "d_loop", "e_null", "f_null_ref", "g_last",
                ],
            }),
        )]);
        assert_eq!(
            element_keys(&shapes),
            ["a_string", "b_chain", "c_missing", "d_loop", "g_last"]
        );
        assert_eq!(elements_written(&shapes), 5);
        let nest = first_invoke(&[tool("t", fan_out(1, 17))]);
        assert_eq!(elements_written(&nest), 17);
        assert_eq!(any_text_runs(&nest), 1, "the innermost, past the depth cap");
    }

    fn fragments(node: &Value) -> Vec<Value> {
        match node {
            Value::Object(object) => {
                if object.get("type").and_then(Value::as_str) == Some("json_schema") {
                    return vec![object["json_schema"].clone()];
                }
                object.values().flat_map(fragments).collect()
            }
            Value::Array(items) => items.iter().flat_map(fragments).collect(),
            _ => Vec::new(),
        }
    }

    fn enums_spelled(node: &Value, width: usize) -> usize {
        match node {
            Value::Object(object) => {
                let spelled = object.get("type").and_then(Value::as_str) == Some("or")
                    && object
                        .get("elements")
                        .and_then(Value::as_array)
                        .is_some_and(|elements| elements.len() == width);
                usize::from(spelled)
                    + object
                        .values()
                        .map(|value| enums_spelled(value, width))
                        .sum::<usize>()
            }
            Value::Array(items) => items.iter().map(|item| enums_spelled(item, width)).sum(),
            _ => 0,
        }
    }

    #[test]
    fn number_fragments_past_the_byte_budget_are_any_text() {
        let words: Vec<String> = (0..5000).map(|i| format!("option_number_{i:05}")).collect();
        let row: serde_json::Map<String, Value> = (0..32)
            .map(|i| {
                (
                    format!("n{i:02}"),
                    value!({"type": "number", "not": {"$ref": "#/$defs/Big"}}),
                )
            })
            .collect();
        let row_required: Vec<String> = row.keys().cloned().collect();
        let root: serde_json::Map<String, Value> = (0..32)
            .map(|i| (format!("r{i:02}"), value!({"$ref": "#/$defs/Row"})))
            .collect();
        let required: Vec<String> = root.keys().cloned().collect();
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "$defs": {
                    "Big": {"type": "string", "enum": words},
                    "Row": {"type": "object", "properties": row, "required": row_required},
                },
                "properties": root,
                "required": required,
            }),
        )]);
        let payload = invoke.to_string();
        assert!(payload.len() < 700_000, "{} bytes", payload.len());
        let leaves = fragments(&invoke);
        assert!(
            (1..=3).contains(&leaves.len()),
            "the definition travels while the budget lasts: {} fragments",
            leaves.len()
        );
        assert!(leaves.iter().all(|leaf| leaf["$defs"]["Big"]["enum"]
            .as_array()
            .is_some_and(|w| w.len() == 5000)));
        assert_eq!(elements_written(&invoke), 1024, "the element budget stands");
        assert!(
            any_text_runs(&invoke) >= 900,
            "the number leaves past the budget are any text: {}",
            any_text_runs(&invoke)
        );
    }

    #[test]
    fn a_hub_of_thousands_of_definitions_is_walked_within_the_budget() {
        let mut defs = serde_json::Map::new();
        let branches: Vec<Value> = (0..4000)
            .map(|i| {
                defs.insert(format!("d{i:05}"), value!({}));
                value!({"$ref": format!("#/$defs/d{i:05}")})
            })
            .collect();
        defs.insert("Hub".to_string(), value!({"anyOf": branches}));
        let row: serde_json::Map<String, Value> = (0..32)
            .map(|i| {
                (
                    format!("n{i:02}"),
                    value!({"type": "number", "not": {"$ref": "#/$defs/Hub"}}),
                )
            })
            .collect();
        let row_required: Vec<String> = row.keys().cloned().collect();
        defs.insert(
            "Row".to_string(),
            value!({"type": "object", "properties": row, "required": row_required}),
        );
        let root: serde_json::Map<String, Value> = (0..32)
            .map(|i| (format!("r{i:02}"), value!({"$ref": "#/$defs/Row"})))
            .collect();
        let required: Vec<String> = root.keys().cloned().collect();
        let started = std::time::Instant::now();
        let invoke = first_invoke(&[tool(
            "t",
            value!({"type": "object", "$defs": defs, "properties": root, "required": required}),
        )]);
        let took = started.elapsed();
        let payload = invoke.to_string();
        assert!(payload.len() < 700_000, "{} bytes", payload.len());
        assert_eq!(elements_written(&invoke), 1024);
        let leaves = fragments(&invoke);
        assert!(
            (1..=3).contains(&leaves.len()),
            "{} fragments",
            leaves.len()
        );
        assert!(leaves.iter().all(|leaf| leaf["$defs"]["Hub"].is_object()));
        assert!(
            took.as_secs() < 5,
            "bounded and remembered per leaf: {took:?}"
        );
    }

    #[test]
    fn distinct_leaves_at_a_hub_past_the_budget_stop_walking() {
        let mut defs = serde_json::Map::new();
        let branches: Vec<Value> = (0..6300)
            .map(|i| {
                defs.insert(format!("d{i:05}"), value!({"type": "string"}));
                value!({"$ref": format!("#/$defs/d{i:05}")})
            })
            .collect();
        defs.insert("Hub".to_string(), value!({"anyOf": branches}));
        let mut root: serde_json::Map<String, Value> = (0..1023)
            .map(|i| {
                (
                    format!("n{i:04}"),
                    value!({"type": "number", "not": {"$ref": "#/$defs/Hub"}}),
                )
            })
            .collect();
        root.insert(
            "plain".to_string(),
            value!({"type": "integer", "minimum": 0}),
        );
        let required: Vec<String> = root.keys().cloned().collect();
        let started = std::time::Instant::now();
        let invoke = first_invoke(&[tool(
            "t",
            value!({"type": "object", "$defs": defs, "properties": root, "required": required}),
        )]);
        let took = started.elapsed();
        let payload = invoke.to_string();
        assert!(payload.len() < 400_000, "{} bytes", payload.len());
        assert_eq!(elements_written(&invoke), 1024);
        let leaves = fragments(&invoke);
        assert_eq!(leaves.len(), 1, "the plain integer's fragment alone");
        assert_eq!(leaves[0]["type"], "integer");
        assert!(
            took.as_secs() < 5,
            "an allowance bounds the refused walks: {took:?}"
        );
    }

    #[test]
    fn an_enum_reused_through_references_stops_at_the_byte_budget() {
        let words: Vec<String> = (0..2000).map(|i| format!("choice_{i:04}")).collect();
        let properties: serde_json::Map<String, Value> = (0..30)
            .map(|i| (format!("e{i:02}"), value!({"$ref": "#/$defs/E"})))
            .collect();
        let required: Vec<String> = properties.keys().cloned().collect();
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "$defs": {"E": {"type": "string", "enum": words}},
                "properties": properties,
                "required": required,
            }),
        )]);
        let payload = invoke.to_string();
        assert_eq!(enums_spelled(&invoke, 2000), 2, "{} bytes", payload.len());
        assert!(payload.len() < 400_000, "{} bytes", payload.len());
        let elements = &invoke["content"]["elements"];
        assert_eq!(
            elements[2],
            element("e02", text("e02")),
            "typed text, no enum"
        );
        assert_eq!(elements[29], element("e29", text("e29")));
        assert_eq!(any_text_runs(&invoke), 0, "nothing untyped");
    }

    #[test]
    fn a_recursive_definition_of_many_properties_keeps_every_top_level_element() {
        let k = 300;
        let mut properties = serde_json::Map::new();
        for i in 0..k {
            properties.insert(format!("p{i:03}"), value!({"$ref": "#/$defs/D"}));
        }
        let required: Vec<String> = properties.keys().cloned().collect();
        let definition = value!({"type": "object", "properties": properties, "required": required});
        let invoke = first_invoke(&[tool(
            "t",
            value!({
                "type": "object",
                "$defs": {"D": definition},
                "properties": properties,
                "required": required,
            }),
        )]);
        assert_eq!(elements_written(&invoke), 1024);
        assert_eq!(
            element_keys(&invoke).len(),
            k,
            "every top-level property has its element"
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
        let comparisons =
            || super::super::schema::REQUIRED_COMPARED.with(|compared| compared.replace(0));

        comparisons();
        let repeated = first_invoke(&tools(vec!["a"; 64]));
        let compared = comparisons();
        let once = first_invoke(&tools(vec!["a"]));
        assert!(compared >= 3, "every property is looked up");
        assert_eq!(compared, comparisons(), "one comparison a property");
        assert_eq!(repeated, once);
    }
}
