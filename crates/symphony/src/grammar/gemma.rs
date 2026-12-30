//! Gemma's calls, written from the table's markers as Gemma 4's `format_argument` macro writes
//! them; open objects, open lists and untyped values admit nested containers to [`OPEN_DEPTH`]
//! levels, fewer where the object around them would pass `NODES`, before falling back to a string
//! or a bare literal, since structural tags cannot recurse.

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    repeated,
    schema::{joined, joined_nodes, keyword, shape, Definitions, Required, NODES},
    CallMarkers, Count, Grammar, Tag,
};
use crate::gemma::Spelling;

const LITERALS: &str = r"-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?|true|false";
const KEY: &str = r"[^:,{}\[\]<]+";
/// The walk recurses once per level on the request's thread: [`VALUES`] levels of distinct
/// definitions can overflow a two-megabyte debug stack.
const DEPTH: usize = 8;
const TYPES: [&str; 7] = [
    "string", "integer", "number", "boolean", "null", "object", "array",
];
/// Nested container levels admitted inside an open object, open list or untyped parameter.
const OPEN_DEPTH: usize = 2;
/// How many values a tag spells before the rest give way to a string or a bare literal: the walk
/// down a schema is depth first and eager, so this bounds its work whatever the schema's shape.
const VALUES: usize = 256;

struct Walk {
    expanding: Vec<String>,
    depth: usize,
    values: usize,
    open: usize,
    /// Deepest open level written in the current value or member try; a retry skips slots at or
    /// below the next depth and stops when none wrote above depth 0.
    used_open: usize,
    #[cfg(test)]
    calls: usize,
}

impl Walk {
    fn new() -> Self {
        Self {
            expanding: Vec::new(),
            depth: DEPTH,
            values: VALUES,
            open: OPEN_DEPTH,
            used_open: 0,
            #[cfg(test)]
            calls: 0,
        }
    }
}

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    spelling: Spelling,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let ends = Ends {
        call_exits: &markers.call_exits,
        spelling,
    };
    let tags = tools
        .iter()
        .map(|tool| {
            let parameters = tool.function.parameters_schema();
            Tag::new(
                format!("{}call:{}{{", markers.call_open, tool.function.name),
                ends.members(parameters, Definitions::of(parameters), &mut Walk::new()),
                format!("}}{}", markers.call_close),
            )
        })
        .collect();
    count.triggered(vec![markers.call_open.to_string()], tags)
}

/// What ends a string's text besides its own token: the call-exit terminals, which the engine takes
/// wherever they stand inside a call.
struct Ends<'a> {
    call_exits: &'a [&'a str],
    spelling: Spelling,
}

impl Ends<'_> {
    /// Sorted ignoring case, as the template's `dictsort` does. Past [`NODES`] (estimated before
    /// [`joined`] copies the pairs) any member that wrote an open value above the next level is
    /// written again a level shallower, still within the tag's [`VALUES`] budget; the object takes
    /// any pairs only when no level fits. Without named members, a closed object is empty and a
    /// map follows its value schemas within [`NODES`].
    fn members(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        let target = definitions.target_of(schema);
        let properties = keyword(schema, target, "properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty());
        let Some(properties) = properties else {
            return self.unlisted_members(schema, target, definitions, walk);
        };
        let required: Vec<&str> = keyword(schema, target, "required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let required = Required::from(required);
        let mut sorted: Vec<(&String, &Value)> = properties.iter().collect();
        sorted.sort_by_cached_key(|(key, _)| key.to_lowercase());
        let flags: Vec<bool> = sorted.iter().map(|(key, _)| required.holds(key)).collect();
        let pairs = fit_slots(
            &sorted,
            walk,
            |(key, property), walk| {
                Grammar::Sequence(vec![
                    Grammar::ConstString(format!("{key}:")),
                    self.value(property, definitions, walk),
                ])
            },
            |pairs| {
                let weights: Vec<(usize, bool)> = pairs
                    .iter()
                    .zip(&flags)
                    .map(|(pair, &required)| (pair.nodes(), required))
                    .collect();
                (joined_nodes(&weights) <= NODES).then(|| {
                    let tagged: Vec<(Grammar, bool)> = pairs
                        .iter()
                        .zip(&flags)
                        .map(|(pair, &required)| (pair.clone(), required))
                        .collect();
                    joined(&tagged, ",")
                })
            },
        );
        pairs.unwrap_or_else(|| any_pairs(self.open_value(walk)))
    }

    /// Without `properties`: a closed object with no patterned keys is empty; otherwise the pair
    /// value unions any `patternProperties` schemas with `additionalProperties` (xgrammar regexes
    /// cannot complement arbitrary patterns), falling back locally past [`NODES`].
    fn unlisted_members(
        &self,
        schema: &Value,
        target: Option<&Value>,
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Grammar {
        let mut schemas = Vec::new();
        if let Some(patterns) =
            keyword(schema, target, "patternProperties").and_then(Value::as_object)
        {
            for value in patterns.values() {
                if value.is_object() {
                    schemas.push(value);
                } else if value == &Value::Bool(true) {
                    return any_pairs(self.open_value(walk));
                }
            }
        }
        match keyword(schema, target, "additionalProperties") {
            Some(Value::Bool(false)) => {
                if schemas.is_empty() {
                    Grammar::ConstString(String::new())
                } else {
                    self.map_members(&schemas, definitions, walk)
                }
            }
            Some(values) if values.is_object() => {
                schemas.push(values);
                self.map_members(&schemas, definitions, walk)
            }
            _ => any_pairs(self.open_value(walk)),
        }
    }

    fn map_members(
        &self,
        schemas: &[&Value],
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Grammar {
        let map = fit_slots(
            schemas,
            walk,
            |schema, walk| self.value(schema, definitions, walk),
            |values| {
                let nodes = match values.len() {
                    1 => values[0].nodes(),
                    _ => 1 + values.iter().map(Grammar::nodes).sum::<usize>(),
                };
                // `any_pairs` duplicates its value via `repeated`: 2 * (value + 3) + 5.
                (2 * nodes + 11 <= NODES).then(|| {
                    let value = match values.len() {
                        1 => values[0].clone(),
                        _ => Grammar::Or(values.to_vec()),
                    };
                    any_pairs(value)
                })
            },
        );
        map.unwrap_or_else(|| any_pairs(self.open_value(walk)))
    }

    fn value(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        #[cfg(test)]
        {
            walk.calls += 1;
        }
        let (Some(depth), Some(values)) = (walk.depth.checked_sub(1), walk.values.checked_sub(1))
        else {
            return self.any_value(0);
        };
        walk.values = values;
        let pointer = schema.get("$ref").and_then(Value::as_str);
        if let Some(pointer) = pointer {
            if walk.expanding.iter().any(|seen| seen == pointer) {
                return self.any_value(0);
            }
            walk.expanding.push(pointer.to_string());
        }
        walk.depth = depth;
        let grammar = self.typed(schema, definitions, walk);
        walk.depth += 1;
        if pointer.is_some() {
            walk.expanding.pop();
        }
        grammar
    }

    fn typed(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        let target = definitions.target_of(schema);
        if let Some(types) = keyword(schema, target, "type").and_then(Value::as_array) {
            // A type no `enum` member has admits nothing, since `enum` constrains every value, and
            // has no branch; OpenAI's strict mode writes a nullable enum as a `type` list.
            let options = keyword(schema, target, "enum").and_then(Value::as_array);
            let mut names: Vec<&str> = Vec::new();
            for one in types.iter().filter_map(Value::as_str) {
                if TYPES.contains(&one) && !names.contains(&one) {
                    names.push(one);
                }
            }
            let branches: Vec<Grammar> = names
                .into_iter()
                .filter_map(|one| {
                    let mut single = schema.clone();
                    if let Value::Object(map) = &mut single {
                        map.insert("type".to_string(), Value::String(one.to_string()));
                        if let Some(options) = options {
                            let narrowed: Vec<Value> = options
                                .iter()
                                .filter(|option| is_of_type(option, one))
                                .cloned()
                                .collect();
                            if narrowed.is_empty() {
                                return None;
                            }
                            map.insert("enum".to_string(), Value::Array(narrowed));
                        }
                    }
                    Some(self.typed(&single, definitions, walk))
                })
                .collect();
            return one_of(branches, || self.open_value(walk));
        }
        for union in ["anyOf", "oneOf"] {
            if let Some(members) = keyword(schema, target, union).and_then(Value::as_array) {
                let branches: Vec<Grammar> = members
                    .iter()
                    .map(|member| self.value(member, definitions, walk))
                    .collect();
                return one_of(branches, || self.open_value(walk));
            }
        }
        if let Some(options) = keyword(schema, target, "enum").and_then(Value::as_array) {
            if !options.is_empty() && options.iter().all(Value::is_string) {
                return Grammar::Or(
                    options
                        .iter()
                        .filter_map(Value::as_str)
                        .map(|option| {
                            let token = self.spelling.string;
                            Grammar::ConstString(format!("{token}{option}{token}"))
                        })
                        .collect(),
                );
            }
        }
        match shape(schema, definitions, || self.string()) {
            Some(("boolean", _)) => Grammar::Or(vec![
                Grammar::ConstString("true".to_string()),
                Grammar::ConstString("false".to_string()),
            ]),
            Some(("object", _)) => Grammar::Sequence(vec![
                Grammar::ConstString("{".to_string()),
                self.members(schema, definitions, walk),
                Grammar::ConstString("}".to_string()),
            ]),
            Some(("array", _)) => self.list(schema, definitions, walk),
            Some(("null", _)) => Grammar::ConstString(self.spelling.null.to_string()),
            Some((_, value)) => value,
            None => self.open_value(walk),
        }
    }

    fn list(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        let target = definitions.target_of(schema);
        let item = match keyword(schema, target, "items") {
            Some(items) if items.is_object() => self.value(items, definitions, walk),
            _ => self.open_value(walk),
        };
        Grammar::Sequence(vec![
            Grammar::ConstString("[".to_string()),
            Grammar::Optional(Box::new(repeated(item, ","))),
            Grammar::ConstString("]".to_string()),
        ])
    }

    fn string(&self) -> Grammar {
        let token = self.spelling.string;
        Grammar::Sequence(vec![
            Grammar::ConstString(token.to_string()),
            Grammar::AnyText {
                excludes: self.excluding(&[token]),
            },
            Grammar::ConstString(token.to_string()),
        ])
    }

    fn literal(&self) -> String {
        format!("{LITERALS}|{}", self.spelling.null)
    }

    fn open_value(&self, walk: &mut Walk) -> Grammar {
        walk.used_open = walk.used_open.max(walk.open);
        self.any_value(walk.open)
    }

    fn any_value(&self, depth: usize) -> Grammar {
        let mut choices = vec![self.string(), Grammar::Regex(self.literal())];
        if let Some(below) = depth.checked_sub(1) {
            choices.push(Grammar::Sequence(vec![
                Grammar::ConstString("{".to_string()),
                any_pairs(self.any_value(below)),
                Grammar::ConstString("}".to_string()),
            ]));
            choices.push(Grammar::Sequence(vec![
                Grammar::ConstString("[".to_string()),
                Grammar::Optional(Box::new(repeated(self.any_value(below), ","))),
                Grammar::ConstString("]".to_string()),
            ]));
        }
        Grammar::Or(choices)
    }

    fn excluding(&self, texts: &[&str]) -> Vec<String> {
        texts
            .iter()
            .chain(self.call_exits.iter())
            .map(|text| text.to_string())
            .collect()
    }
}

/// Builds `items` at `walk.open`, then retries only the slots whose open depth exceeded the next
/// shallower level until `fits` passes or no slot wrote above depth 0.
fn fit_slots<T>(
    items: &[T],
    walk: &mut Walk,
    mut build: impl FnMut(&T, &mut Walk) -> Grammar,
    fits: impl Fn(&[Grammar]) -> Option<Grammar>,
) -> Option<Grammar> {
    let (open, outer_used) = (walk.open, walk.used_open);
    let mut grammars = Vec::with_capacity(items.len());
    let mut used = Vec::with_capacity(items.len());
    for item in items {
        walk.used_open = 0;
        grammars.push(build(item, walk));
        used.push(walk.used_open);
    }
    let mut depth = open;
    loop {
        if let Some(grammar) = fits(&grammars) {
            walk.open = open;
            walk.used_open = outer_used.max(used.into_iter().max().unwrap_or(0));
            return Some(grammar);
        }
        let next = used.iter().copied().max().unwrap_or(0).min(depth);
        let Some(shallower) = next.checked_sub(1) else {
            break;
        };
        depth = shallower;
        walk.open = depth;
        for (index, item) in items.iter().enumerate() {
            if used[index] > depth {
                walk.used_open = 0;
                grammars[index] = build(item, walk);
                used[index] = walk.used_open;
            }
        }
    }
    walk.open = open;
    walk.used_open = outer_used;
    None
}

fn any_pairs(value: Grammar) -> Grammar {
    let pair = Grammar::Sequence(vec![
        Grammar::Regex(KEY.to_string()),
        Grammar::ConstString(":".to_string()),
        value,
    ]);
    Grammar::Optional(Box::new(repeated(pair, ",")))
}

fn is_of_type(option: &Value, one: &str) -> bool {
    match one {
        "string" => option.is_string(),
        "integer" => option.is_i64() || option.is_u64(),
        "number" => option.is_number(),
        "boolean" => option.is_boolean(),
        "null" => option.is_null(),
        "object" => option.is_object(),
        "array" => option.is_array(),
        _ => false,
    }
}

fn one_of(mut branches: Vec<Grammar>, none: impl FnOnce() -> Grammar) -> Grammar {
    match branches.len() {
        0 => none(),
        1 => branches.swap_remove(0),
        _ => Grammar::Or(branches),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{formats, testing::tool};

    fn text() -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<|\"|>"},
            {"type": "any_text", "excludes": ["<|\"|>", "<tool_call|>"]},
            {"type": "const_string", "value": "<|\"|>"},
        ]})
    }

    fn untyped_with(string: &Value, null: &str, depth: usize) -> Value {
        let mut choices = vec![
            string.clone(),
            value!({"type": "regex", "pattern": format!("{LITERALS}|{null}")}),
        ];
        if let Some(below) = depth.checked_sub(1) {
            let item = untyped_with(string, null, below);
            let pair = value!({"type": "sequence", "elements": [
                {"type": "regex", "pattern": KEY},
                {"type": "const_string", "value": ":"},
                item,
            ]});
            let list = |one: Value| {
                value!({"type": "optional", "content": {"type": "sequence", "elements": [
                    one,
                    {"type": "star", "content": then(one)},
                ]}})
            };
            choices.push(value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "{"},
                list(pair),
                {"type": "const_string", "value": "}"},
            ]}));
            choices.push(value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "["},
                list(item),
                {"type": "const_string", "value": "]"},
            ]}));
        }
        value!({"type": "or", "elements": choices})
    }

    fn untyped() -> Value {
        untyped_with(&text(), "null", 2)
    }

    fn scalar() -> Value {
        untyped_with(&text(), "null", 0)
    }

    fn pair(key: &str, value: Value) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": format!("{key}:")},
            value,
        ]})
    }

    fn any_pairs() -> Value {
        let pair = value!({"type": "sequence", "elements": [
            {"type": "regex", "pattern": KEY},
            {"type": "const_string", "value": ":"},
            untyped(),
        ]});
        value!({"type": "optional", "content": {"type": "sequence", "elements": [
            pair,
            {"type": "star", "content": then(pair)},
        ]}})
    }

    fn then(pair: Value) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": ","},
            pair,
        ]})
    }

    #[test]
    fn gemma4_writes_each_call_in_the_templates_spelling_with_the_keys_sorted() {
        let tools = [
            tool(
                "play",
                value!({"type": "object", "properties": {
                    "n": {"type": "integer", "minimum": 1},
                    "artist": {"type": "string"},
                    "Shuffle": {"type": "boolean"},
                }, "required": ["artist"]}),
            ),
            tool("ping", value!({"type": "object"})),
        ];
        let payload = formats::gemma4()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let n = value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let shuffle = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "true"},
            {"type": "const_string", "value": "false"},
        ]});
        let any_pair = value!({"type": "sequence", "elements": [
            {"type": "regex", "pattern": KEY},
            {"type": "const_string", "value": ":"},
            untyped(),
        ]});
        assert_eq!(
            payload,
            value!({"format": {
                "type": "tags_with_separator",
                "tags": [
                    {
                        "type": "tag",
                        "begin": "<|tool_call>call:play{",
                        "content": {"type": "sequence", "elements": [
                            pair("artist", text()),
                            {"type": "optional", "content": then(pair("n", n))},
                            {"type": "optional", "content": then(pair("Shuffle", shuffle))},
                        ]},
                        "end": "}<tool_call|>",
                    },
                    {
                        "type": "tag",
                        "begin": "<|tool_call>call:ping{",
                        "content": {"type": "optional", "content": {
                            "type": "sequence",
                            "elements": [
                                any_pair,
                                {"type": "star", "content": then(any_pair)},
                            ],
                        }},
                        "end": "}<tool_call|>",
                    },
                ],
                "separator": "",
                "at_least_one": true,
            }})
        );
        let optional = formats::gemma4()
            .grammar(&tools, false, false)
            .expect("a grammar");
        assert_eq!(optional.payload()["format"]["at_least_one"], false);
    }

    #[test]
    fn function_gemma_spells_its_string_token_and_null_word() {
        let tools = [tool(
            "note",
            value!({"type": "object", "properties": {
                "title": {"type": "string"},
                "due": {"type": ["string", "null"]},
                "done": {"type": "boolean"},
                "extra": {},
            }, "required": ["title", "due", "done", "extra"]}),
        )];
        let payload = formats::function_gemma()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let string = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<escape>"},
            {"type": "any_text", "excludes": ["<escape>", "<end_function_call>"]},
            {"type": "const_string", "value": "<escape>"},
        ]});
        let none = value!({"type": "const_string", "value": "None"});
        let done = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "true"},
            {"type": "const_string", "value": "false"},
        ]});
        let extra = untyped_with(&string, "None", 2);
        assert_eq!(
            payload,
            value!({"format": {
                "type": "tags_with_separator",
                "tags": [{
                    "type": "tag",
                    "begin": "<start_function_call>call:note{",
                    "content": {"type": "sequence", "elements": [
                        pair("done", done),
                        then(pair("due", value!({"type": "or", "elements": [string, none]}))),
                        then(pair("extra", extra)),
                        then(pair("title", string)),
                    ]},
                    "end": "}<end_function_call>",
                }],
                "separator": "",
                "at_least_one": true,
            }})
        );
    }

    #[test]
    fn an_object_and_a_list_take_the_same_spelling_and_an_enum_stands_between_the_tokens() {
        let tools = [tool(
            "order",
            value!({"type": "object", "properties": {
                "prefs": {"type": "object", "properties": {
                    "temperature": {"type": "string", "enum": ["hot", "cold"]},
                    "size": {"type": "string"},
                }, "required": ["size", "temperature"]},
                "recipients": {"type": "array", "items": {"type": "string"}},
                "note": {},
                "when": {"type": "null"},
            }, "required": ["prefs", "recipients", "note", "when"]}),
        )];
        let payload = formats::gemma4()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let members = payload["format"]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("four pairs, sorted");
        assert_eq!(members[0], pair("note", untyped()));
        let temperature = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "<|\"|>hot<|\"|>"},
            {"type": "const_string", "value": "<|\"|>cold<|\"|>"},
        ]});
        assert_eq!(
            members[1],
            then(pair(
                "prefs",
                value!({"type": "sequence", "elements": [
                    {"type": "const_string", "value": "{"},
                    {"type": "sequence", "elements": [
                        pair("size", text()),
                        then(pair("temperature", temperature)),
                    ]},
                    {"type": "const_string", "value": "}"},
                ]})
            ))
        );
        assert_eq!(
            members[2],
            then(pair(
                "recipients",
                value!({"type": "sequence", "elements": [
                    {"type": "const_string", "value": "["},
                    {"type": "optional", "content": {"type": "sequence", "elements": [
                        text(),
                        {"type": "star", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": ","},
                            text(),
                        ]}},
                    ]}},
                    {"type": "const_string", "value": "]"},
                ]})
            ))
        );
        assert_eq!(
            members[3],
            then(pair(
                "when",
                value!({"type": "const_string", "value": "null"})
            ))
        );
    }

    #[test]
    fn a_string_enum_behind_a_reference_takes_the_tokens_and_a_number_keeps_its_definitions() {
        let root = value!({
            "type": "object",
            "properties": {
                "unit": {"$ref": "#/$defs/Unit"},
                "count": {"$ref": "#/$defs/Count"},
            },
            "$defs": {
                "Unit": {"type": "string", "enum": ["c", "f"]},
                "Count": {"type": "integer"},
            },
        });
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let definitions = Definitions::of(&root);
        assert_eq!(
            ends.value(&root["properties"]["unit"], definitions, &mut Walk::new())
                .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "<|\"|>c<|\"|>"},
                {"type": "const_string", "value": "<|\"|>f<|\"|>"},
            ]})
        );
        assert_eq!(
            ends.value(&root["properties"]["count"], definitions, &mut Walk::new())
                .to_json(),
            value!({"type": "json_schema", "json_schema": {
                "$ref": "#/$defs/Count",
                "$defs": {"Count": {"type": "integer"}},
            }})
        );
        assert_eq!(
            ends.value(&value!({"type": "array"}), definitions, &mut Walk::new())
                .to_json()["elements"][1]["content"]["elements"][0],
            untyped()
        );
    }

    #[test]
    fn a_schema_that_names_itself_is_written_once_and_a_union_as_its_branches() {
        let root = value!({
            "type": "object",
            "properties": {
                "root": {"$ref": "#/$defs/Node"},
                "tree": {"$ref": "#/$defs/Tree"},
                "tags": {"type": ["array", "null"], "items": {"type": "string"}},
                "inner": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
            },
            "required": ["root", "tree", "tags", "inner"],
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"child": {"$ref": "#/$defs/Node"}},
                    "required": ["child"],
                },
                "Tree": {"type": "array", "items": {"$ref": "#/$defs/Tree"}},
            },
        });
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let definitions = Definitions::of(&root);
        let members = ends.members(&root, definitions, &mut Walk::new()).to_json();
        let members = members["elements"].as_array().expect("four pairs");
        let node = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "{"},
            {"type": "sequence", "elements": [pair("child", scalar())]},
            {"type": "const_string", "value": "}"},
        ]});
        let list_of = |item: Value| {
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "["},
                {"type": "optional", "content": {"type": "sequence", "elements": [
                    item,
                    {"type": "star", "content": then(item)},
                ]}},
                {"type": "const_string", "value": "]"},
            ]})
        };
        assert_eq!(
            members[0],
            pair(
                "inner",
                value!({"type": "or", "elements": [
                    node.clone(),
                    {"type": "const_string", "value": "null"},
                ]})
            )
        );
        assert_eq!(members[1], then(pair("root", node)));
        assert_eq!(
            members[2],
            then(pair(
                "tags",
                value!({"type": "or", "elements": [
                    list_of(text()),
                    {"type": "const_string", "value": "null"},
                ]})
            ))
        );
        assert_eq!(members[3], then(pair("tree", list_of(scalar()))));
    }

    #[test]
    fn a_chain_of_distinct_unions_and_a_wide_dag_stay_within_the_budget() {
        // The path check alone lets every level double (D1 is popped after the first branch and
        // expanded again by the second).
        let mut defs = serde_json::Map::new();
        for i in 0..40 {
            let next = format!("#/$defs/D{}", i + 1);
            defs.insert(
                format!("D{i}"),
                value!({"anyOf": [{"$ref": next}, {"$ref": next}]}),
            );
        }
        defs.insert("D40".to_string(), value!({"type": "string"}));
        let chain = value!({
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/D0"}},
            "required": ["x"],
            "$defs": defs,
        });
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let written = serde_json::to_string(
            &ends
                .members(&chain, Definitions::of(&chain), &mut Walk::new())
                .to_json(),
        )
        .expect("JSON");
        assert!(written.len() < 200_000, "{} bytes", written.len());

        let mut defs = serde_json::Map::new();
        for i in 0..8 {
            let mut properties = serde_json::Map::new();
            for j in 0..10 {
                let next = if i < 7 {
                    value!({"$ref": format!("#/$defs/W{}", i + 1)})
                } else {
                    value!({"type": "string"})
                };
                properties.insert(format!("p{j}"), next);
            }
            defs.insert(
                format!("W{i}"),
                value!({"type": "object", "properties": properties}),
            );
        }
        let wide = value!({
            "type": "object",
            "properties": {"w": {"$ref": "#/$defs/W0"}},
            "required": ["w"],
            "$defs": defs,
        });
        let mut walk = Walk::new();
        let grammar = ends.members(&wide, Definitions::of(&wide), &mut walk);
        assert_eq!(walk.values, 0, "the budget is spent");
        assert!(grammar.nodes() <= NODES, "{} nodes", grammar.nodes());

        let mut inner = serde_json::Map::new();
        for j in 0..10 {
            inner.insert(format!("s{j}"), value!({"type": "string"}));
        }
        let mut outer = serde_json::Map::new();
        for i in 0..10 {
            outer.insert(
                format!("o{i}"),
                value!({"type": "object", "properties": inner}),
            );
        }
        let two_levels = value!({"type": "object", "properties": outer});
        let mut walk = Walk::new();
        let grammar = ends.members(&two_levels, Definitions::of(&two_levels), &mut walk);
        assert_eq!(
            walk.values,
            VALUES - 110,
            "the values are walked before the cap is read"
        );
        assert_eq!(walk.calls, 110, "no retry when no open value was written");
        assert_eq!(grammar.to_json(), any_pairs());
    }

    #[test]
    fn a_nullable_enum_keeps_its_members_in_the_string_branch() {
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let root = value!({});
        let definitions = Definitions::of(&root);
        let strings = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "<|\"|>F<|\"|>"},
            {"type": "const_string", "value": "<|\"|>C<|\"|>"},
        ]});
        let nullable = value!({"type": ["string", "null"], "enum": ["F", "C", null]});
        assert_eq!(
            ends.value(&nullable, definitions, &mut Walk::new())
                .to_json(),
            value!({"type": "or", "elements": [
                strings,
                {"type": "const_string", "value": "null"},
            ]})
        );
        let not_null = value!({"type": ["string", "null"], "enum": ["F", "C"]});
        assert_eq!(
            ends.value(&not_null, definitions, &mut Walk::new())
                .to_json(),
            strings
        );
        let repeated = value!({"type": ["null", "null", "null", "string", "unknown"]});
        assert_eq!(
            ends.value(&repeated, definitions, &mut Walk::new())
                .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "null"},
                text(),
            ]})
        );
        for open in [value!({"type": []}), value!({"anyOf": []})] {
            assert_eq!(
                ends.value(&open, definitions, &mut Walk::new()).to_json(),
                untyped()
            );
        }
    }

    #[test]
    fn past_the_node_cap_an_object_takes_any_pairs() {
        // Twenty-nine pairs take 3,859 nodes, within the cap; thirty take 4,127, past it.
        let strings = |count: usize| {
            let mut properties = serde_json::Map::new();
            for i in 0..count {
                properties.insert(format!("k{i:02}"), value!({"type": "string"}));
            }
            value!({"type": "object", "properties": properties})
        };
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let fits = strings(29);
        let grammar = ends.members(&fits, Definitions::of(&fits), &mut Walk::new());
        assert_eq!(grammar.nodes(), 3_859);
        let written = serde_json::to_string(&grammar.to_json()).expect("JSON");
        assert_eq!(written.matches("\"k07:\"").count(), 8, "{written}");
        let past = strings(30);
        let grammar = ends.members(&past, Definitions::of(&past), &mut Walk::new());
        assert_eq!(grammar.to_json(), any_pairs());

        let mut properties = serde_json::Map::new();
        for i in 0..10 {
            properties.insert(format!("n{i}"), value!({"$ref": "#/$defs/Big"}));
        }
        let heavy = value!({
            "type": "object",
            "properties": properties,
            "$defs": {"Big": {"type": "integer", "enum": (0..2000).collect::<Vec<i32>>()}},
        });
        let grammar = ends.members(&heavy, Definitions::of(&heavy), &mut Walk::new());
        assert_eq!(grammar.to_json(), any_pairs());
    }

    #[test]
    fn open_values_lose_depth_before_an_object_loses_its_names_and_a_map_keeps_its_values() {
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let members = |schema: &Value, open| {
            let mut walk = Walk {
                open,
                ..Walk::new()
            };
            ends.members(schema, Definitions::of(schema), &mut walk)
        };
        let object = |count, value: &Value| {
            let properties: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("k{at:02}"), value.clone()))
                .collect();
            value!({"type": "object", "properties": properties})
        };
        let open = value!({"type": "object"});
        let http = value!({"type": "object", "required": ["url"], "properties": {
            "url": {"type": "string"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
            "headers": open, "params": open, "body": open, "cookies": open,
        }});
        let items = value!({"type": "object", "properties": {"a": open, "b": open, "c": open}});
        let rows = value!({"type": "object", "required": ["rows"], "properties": {
            "rows": {"type": "array", "items": items},
        }});
        // Each keeps its names at the deepest open level that fits.
        for (schema, name, fits) in [
            (&http, "url:", 1),
            (&rows, "a:", 1),
            (&object(8, &open), "k07:", 0),
        ] {
            let grammar = members(schema, OPEN_DEPTH);
            let written = serde_json::to_string(&grammar.to_json()).expect("JSON");
            assert!(
                grammar.nodes() <= NODES && written.contains(name),
                "{written}"
            );
            assert_eq!(grammar, members(schema, fits), "{name}");
        }
        // An open member after one that went shallower, or took any pairs, keeps its own depth.
        let alone = members(
            &value!({"type": "object", "properties": {"z": open}}),
            OPEN_DEPTH,
        );
        let z = alone.to_json()["content"]["elements"][0].to_string();
        for child in [
            object(5, &open),
            object(30, &open),
            object(30, &value!({"type": "string"})),
        ] {
            let parent = value!({"type": "object", "properties": {"big": child, "z": open}});
            assert!(members(&parent, OPEN_DEPTH)
                .to_json()
                .to_string()
                .contains(&z));
        }
        let map = value!({"type": "object", "additionalProperties": {
            "type": ["string", "number", "boolean", "null"],
        }});
        let written = members(&map, OPEN_DEPTH).to_json().to_string();
        assert!(!written.contains(r#""value":"[""#) && !written.contains(r#""value":"{""#));

        // Nested maps (and maps alternating with lists) around a 29-string object stay bounded,
        // and a required map keeps its name.
        let strings29 = object(29, &value!({"type": "string"}));
        let mut nested = strings29.clone();
        for _ in 0..7 {
            nested = value!({"type": "object", "additionalProperties": nested});
        }
        assert!(members(&nested, OPEN_DEPTH).nodes() <= NODES);
        let mut alt = strings29.clone();
        for _ in 0..3 {
            alt = value!({"type": "array", "items": alt});
            alt = value!({"type": "object", "additionalProperties": alt});
        }
        assert!(members(&alt, OPEN_DEPTH).nodes() <= NODES);
        let req_map = value!({
            "type": "object",
            "required": ["m"],
            "properties": {"m": {"type": "object", "additionalProperties": strings29}},
        });
        let req_grammar = members(&req_map, OPEN_DEPTH);
        assert!(req_grammar.nodes() <= NODES);
        let req_json = req_grammar.to_json();
        assert_eq!(req_json["type"], "sequence");
        assert_eq!(req_json["elements"][0]["elements"][0]["value"], "m:");
        assert_eq!(
            req_json["elements"][0]["elements"][1]["elements"][1],
            any_pairs()
        );

        // Patterned keys keep their own value schema alongside `additionalProperties`.
        let patterned = value!({
            "type": "object",
            "patternProperties": {"^n$": {"type": "integer"}},
            "additionalProperties": {"type": "boolean"},
        });
        let pat_written = members(&patterned, OPEN_DEPTH).to_json().to_string();
        assert!(pat_written.contains(r#""type":"integer""#), "{pat_written}");
        assert!(pat_written.contains(r#""value":"true""#), "{pat_written}");
        assert!(!pat_written.contains(r#""value":"[""#), "{pat_written}");
        let pat_closed = value!({
            "type": "object",
            "patternProperties": {"^n$": {"type": "integer"}},
            "additionalProperties": false,
        });
        assert!(members(&pat_closed, OPEN_DEPTH)
            .to_json()
            .to_string()
            .contains(r#""type":"integer""#));
        let pat_open = value!({
            "type": "object",
            "patternProperties": {"^a": true},
            "additionalProperties": {"type": "boolean"},
        });
        assert_eq!(members(&pat_open, OPEN_DEPTH).to_json(), any_pairs());

        // An explicitly closed empty object inside a map admits no members.
        let closed_items = value!({
            "type": "object",
            "additionalProperties": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": false},
            },
        });
        let closed_written = members(&closed_items, OPEN_DEPTH).to_json().to_string();
        let empty_object = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "{"},
            {"type": "const_string", "value": ""},
            {"type": "const_string", "value": "}"},
        ]})
        .to_string();
        assert!(closed_written.contains(&empty_object), "{closed_written}");

        // Objects without open values are walked once, retries rebuild only open slots, and nested
        // open objects stay within the value budget instead of multiplying.
        let past = object(30, &value!({"type": "string"}));
        let mut walk = Walk::new();
        ends.members(&past, Definitions::of(&past), &mut walk);
        assert_eq!(walk.calls, 30);
        let mut walk = Walk::new();
        ends.members(&http, Definitions::of(&http), &mut walk);
        assert_eq!(walk.calls, 10);
        let mut chain = object(11, &open);
        for _ in 0..8 {
            let mut props: serde_json::Map<String, Value> = (0..10)
                .map(|at| (format!("k{at:02}"), open.clone()))
                .collect();
            props.insert("next".to_string(), chain);
            chain = value!({"type": "object", "properties": props});
        }
        let mut walk = Walk::new();
        let chain_grammar = ends.members(&chain, Definitions::of(&chain), &mut walk);
        assert!(chain_grammar.nodes() <= NODES);
        assert!(walk.calls <= 400, "walked {} values", walk.calls);
    }

    #[test]
    fn a_value_nested_past_the_depth_is_untyped_so_the_walk_stays_shallow() {
        let mut schema = value!({"type": "string"});
        for _ in 0..12 {
            schema = value!({"type": "object", "properties": {"n": schema}, "required": ["n"]});
        }
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let grammar = ends.members(&schema, Definitions::of(&schema), &mut Walk::new());
        let written = serde_json::to_string(&grammar.to_json()).expect("JSON");
        assert_eq!(written.matches("\"n:\"").count(), DEPTH + 1, "{written}");
        let untyped = serde_json::to_string(&pair("n", scalar())).expect("JSON");
        assert!(written.contains(&untyped), "{written}");
        let string = serde_json::to_string(&pair("n", text())).expect("JSON");
        assert!(!written.contains(&string), "{written}");
    }

    #[test]
    fn with_the_thought_open_the_prefix_excludes_the_call_markers_and_the_string_token() {
        let payload = formats::gemma4()
            .grammar(&[tool("ping", value!({"type": "object"}))], true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(payload["format"]["type"], "sequence");
        assert_eq!(
            payload["format"]["elements"][0],
            value!({
                "type": "any_text",
                "excludes": ["<|tool_call>", "<tool_call|>", "<|\"|>", "<channel|>"],
            })
        );
        assert_eq!(
            payload["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "<channel|>"}})
        );
        assert_eq!(
            payload["format"]["elements"][2]["type"],
            "tags_with_separator"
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
            formats::function_gemma()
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
