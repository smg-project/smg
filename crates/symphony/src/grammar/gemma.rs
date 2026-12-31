//! Gemma's calls, written from the table's markers as Gemma 4's `format_argument` macro writes
//! them; open objects, open lists and untyped values admit nested containers to [`OPEN_DEPTH`]
//! levels, fewer where an object or list around them would pass `NODES`, while bounds and cycles
//! still fall back to a string or a bare literal, since structural tags cannot recurse.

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
const LEVELS: usize = OPEN_DEPTH + 1;
/// How many values a tag spells before the rest give way to a string or a bare literal: the walk
/// down a schema is depth first and eager, so this bounds its work whatever the schema's shape.
const VALUES: usize = 256;

const VALUE_IN: [usize; LEVELS] = [6, 38, 174];
const VALUE_OUT: [usize; LEVELS] = [6, 40, 176];
const OPEN_OBJECT: [usize; LEVELS] = [26, 88, 360];

struct Walk {
    expanding: Vec<String>,
    depth: usize,
    values: usize,
    in_tag: bool,
}

impl Walk {
    fn new() -> Self {
        Self {
            expanding: Vec::new(),
            depth: DEPTH,
            values: VALUES,
            in_tag: false,
        }
    }
}

/// Intermediate grammar built in one single schema walk; each node carries its exact node counts
/// and fit flags for open depths `0..=OPEN_DEPTH` so the root picks the deepest uniform level
/// that fits within [`NODES`] in O(|Tree|) without re-walking schemas.
struct Tree {
    kind: Kind,
    costs: [usize; LEVELS],
    fits: [bool; LEVELS],
}

enum Kind {
    Fixed(Grammar),
    String(bool),
    FixedScalar(bool),
    OpenValue(bool),
    OpenObject,
    Or(Vec<Tree>),
    List(Box<Tree>),
    Object(Box<Tree>),
    Members(Vec<(String, Tree, bool)>),
}

impl Tree {
    fn fixed(grammar: Grammar) -> Self {
        let nodes = grammar.nodes();
        Self {
            kind: Kind::Fixed(grammar),
            costs: [nodes; LEVELS],
            fits: [true; LEVELS],
        }
    }

    fn string(in_tag: bool) -> Self {
        let deep = if in_tag { 2 } else { 4 };
        Self {
            kind: Kind::String(in_tag),
            costs: [4, deep, deep],
            fits: [true; LEVELS],
        }
    }

    fn fixed_scalar(in_tag: bool) -> Self {
        let deep = if in_tag { 4 } else { 6 };
        Self {
            kind: Kind::FixedScalar(in_tag),
            costs: [6, deep, deep],
            fits: [true; LEVELS],
        }
    }

    fn open_value(in_tag: bool) -> Self {
        Self {
            kind: Kind::OpenValue(in_tag),
            costs: if in_tag { VALUE_IN } else { VALUE_OUT },
            fits: [true; LEVELS],
        }
    }

    fn open_object() -> Self {
        Self {
            kind: Kind::OpenObject,
            costs: OPEN_OBJECT,
            fits: [true; LEVELS],
        }
    }

    fn one_of(mut branches: Vec<Self>, none: impl FnOnce() -> Self) -> Self {
        match branches.len() {
            0 => none(),
            1 => branches.swap_remove(0),
            _ => {
                let (mut costs, mut fits) = ([NODES + 1; LEVELS], [false; LEVELS]);
                for d in 0..LEVELS {
                    if branches.iter().all(|b| b.fits[d]) {
                        fits[d] = true;
                        costs[d] = branches
                            .iter()
                            .fold(1usize, |s, b| s.saturating_add(b.costs[d]));
                    }
                }
                Self {
                    kind: Kind::Or(branches),
                    costs,
                    fits,
                }
            }
        }
    }

    fn list(item: Self) -> Self {
        let (mut costs, mut fits) = ([NODES + 1; LEVELS], [false; LEVELS]);
        for d in 0..LEVELS {
            let overhead = if d == 0 { 8 } else { 6 };
            let nodes = item.costs[d].saturating_mul(2).saturating_add(overhead);
            if item.fits[d] && nodes <= NODES {
                (costs[d], fits[d]) = (nodes, true);
            }
        }
        Self {
            kind: Kind::List(Box::new(item)),
            costs,
            fits,
        }
    }

    fn members(pairs: Vec<(String, Self, bool)>) -> Option<Self> {
        let (mut costs, mut fits) = ([NODES + 1; LEVELS], [false; LEVELS]);
        for d in 0..LEVELS {
            let weights: Vec<(usize, bool)> = pairs
                .iter()
                .map(|(_, v, req)| (v.costs[d].saturating_add(2), *req))
                .collect();
            let nodes = joined_nodes(&weights);
            if nodes <= NODES {
                (costs[d], fits[d]) = (nodes, true);
            }
        }
        fits[0].then_some(Self {
            kind: Kind::Members(pairs),
            costs,
            fits,
        })
    }

    fn object(members: Option<Self>) -> Self {
        let Some(members) = members else {
            return Self::open_object();
        };
        let fits = members.fits;
        let mut costs = [NODES + 1; LEVELS];
        for d in 0..LEVELS {
            if fits[d] {
                costs[d] = members.costs[d].saturating_add(3);
            }
        }
        Self {
            kind: Kind::Object(Box::new(members)),
            costs,
            fits,
        }
    }

    fn best_depth(&self) -> usize {
        (0..LEVELS).rev().find(|&d| self.fits[d]).unwrap_or(0)
    }

    fn build(self, ends: &Ends<'_>, depth: usize) -> Grammar {
        match self.kind {
            Kind::Fixed(grammar) => grammar,
            Kind::String(in_tag) => {
                if depth > 0 && in_tag {
                    ends.string_tag()
                } else {
                    ends.string()
                }
            }
            Kind::FixedScalar(in_tag) => ends.any_value(0, depth > 0 && in_tag),
            Kind::OpenValue(in_tag) => ends.any_value(depth, depth > 0 && in_tag),
            Kind::OpenObject if depth == 0 => Grammar::Sequence(vec![
                Grammar::ConstString("{".to_string()),
                any_pairs(ends.any_value(0, false)),
                Grammar::ConstString("}".to_string()),
            ]),
            Kind::OpenObject => Grammar::Tag(Tag::new(
                "{".to_string(),
                any_pairs(ends.any_value(depth, true)),
                "}".to_string(),
            )),
            Kind::Or(branches) => {
                Grammar::Or(branches.into_iter().map(|b| b.build(ends, depth)).collect())
            }
            Kind::List(item) if depth == 0 => Grammar::Sequence(vec![
                Grammar::ConstString("[".to_string()),
                Grammar::Optional(Box::new(repeated(item.build(ends, 0), ","))),
                Grammar::ConstString("]".to_string()),
            ]),
            Kind::List(item) => Grammar::Tag(Tag::new(
                "[".to_string(),
                Grammar::Optional(Box::new(repeated(item.build(ends, depth), ","))),
                "]".to_string(),
            )),
            Kind::Object(members) => Grammar::Sequence(vec![
                Grammar::ConstString("{".to_string()),
                members.build(ends, depth),
                Grammar::ConstString("}".to_string()),
            ]),
            Kind::Members(pairs) => {
                let built: Vec<(Grammar, bool)> = pairs
                    .into_iter()
                    .map(|(key, value, req)| {
                        let pair = Grammar::Sequence(vec![
                            Grammar::ConstString(format!("{key}:")),
                            value.build(ends, depth),
                        ]);
                        (pair, req)
                    })
                    .collect();
                joined(&built, ",")
            }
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
    /// Sorted ignoring case, as the template's `dictsort` does; past [`NODES`] at depth 0 the
    /// object takes any pairs, otherwise the tool picks the deepest uniform open depth that fits.
    fn members(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        match self.members_tree(schema, definitions, walk) {
            Some(tree) => {
                let depth = tree.best_depth();
                tree.build(self, depth)
            }
            None => any_pairs(self.any_value(OPEN_DEPTH, false)),
        }
    }

    fn members_tree(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Option<Tree> {
        let target = definitions.target_of(schema);
        let properties = keyword(schema, target, "properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty())?;
        let required: Vec<&str> = keyword(schema, target, "required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let required = Required::from(required);
        let mut sorted: Vec<(&String, &Value)> = properties.iter().collect();
        sorted.sort_by_cached_key(|(key, _)| key.to_lowercase());
        let pairs: Vec<(String, Tree, bool)> = sorted
            .into_iter()
            .map(|(key, property)| {
                let value = self.value_tree(property, definitions, walk);
                (key.clone(), value, required.holds(key))
            })
            .collect();
        Tree::members(pairs)
    }

    fn value_tree(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Tree {
        let (Some(depth), Some(values)) = (walk.depth.checked_sub(1), walk.values.checked_sub(1))
        else {
            return Tree::fixed_scalar(walk.in_tag);
        };
        walk.values = values;
        let pointer = schema.get("$ref").and_then(Value::as_str);
        if let Some(pointer) = pointer {
            if walk.expanding.iter().any(|seen| seen == pointer) {
                return Tree::fixed_scalar(walk.in_tag);
            }
            walk.expanding.push(pointer.to_string());
        }
        walk.depth = depth;
        let tree = self.typed_tree(schema, definitions, walk);
        walk.depth += 1;
        if pointer.is_some() {
            walk.expanding.pop();
        }
        tree
    }

    fn typed_tree(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Tree {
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
            let branches: Vec<Tree> = names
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
                    Some(self.typed_tree(&single, definitions, walk))
                })
                .collect();
            return Tree::one_of(branches, || Tree::open_value(walk.in_tag));
        }
        for union in ["anyOf", "oneOf"] {
            if let Some(members) = keyword(schema, target, union).and_then(Value::as_array) {
                let branches: Vec<Tree> = members
                    .iter()
                    .map(|member| self.value_tree(member, definitions, walk))
                    .collect();
                return Tree::one_of(branches, || Tree::open_value(walk.in_tag));
            }
        }
        if let Some(options) = keyword(schema, target, "enum").and_then(Value::as_array) {
            if !options.is_empty() && options.iter().all(Value::is_string) {
                return Tree::fixed(Grammar::Or(
                    options
                        .iter()
                        .filter_map(Value::as_str)
                        .map(|option| {
                            let token = self.spelling.string;
                            Grammar::ConstString(format!("{token}{option}{token}"))
                        })
                        .collect(),
                ));
            }
        }
        let in_tag = walk.in_tag;
        match shape(schema, definitions, || self.string()) {
            Some(("boolean", _)) => Tree::fixed(Grammar::Or(vec![
                Grammar::ConstString("true".to_string()),
                Grammar::ConstString("false".to_string()),
            ])),
            Some(("object", _)) => Tree::object(self.members_tree(schema, definitions, walk)),
            Some(("array", _)) => self.list_tree(schema, definitions, walk),
            Some(("null", _)) => Tree::fixed(Grammar::ConstString(self.spelling.null.to_string())),
            Some(("string", _)) => Tree::string(in_tag),
            Some((_, value)) => Tree::fixed(value),
            None => Tree::open_value(in_tag),
        }
    }

    fn list_tree(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Tree {
        let target = definitions.target_of(schema);
        let was = walk.in_tag;
        walk.in_tag = true;
        let item = match keyword(schema, target, "items") {
            Some(items) if items.is_object() => self.value_tree(items, definitions, walk),
            _ => Tree::open_value(true),
        };
        walk.in_tag = was;
        Tree::list(item)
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

    fn string_tag(&self) -> Grammar {
        let token = self.spelling.string;
        Grammar::Tag(Tag::new(
            token.to_string(),
            Grammar::AnyText {
                excludes: self.excluding(&[token]),
            },
            token.to_string(),
        ))
    }

    fn literal(&self) -> String {
        format!("{LITERALS}|{}", self.spelling.null)
    }

    /// Containers are written as `Tag` so xgrammar 0.1.33 accepts repeated items before `}` / `]`;
    /// strings inside them are `Tag` too so `}` and `]` stay allowed inside string text.
    fn any_value(&self, depth: usize, in_tag: bool) -> Grammar {
        let string = if in_tag {
            self.string_tag()
        } else {
            self.string()
        };
        let mut choices = vec![string, Grammar::Regex(self.literal())];
        if let Some(below) = depth.checked_sub(1) {
            choices.push(Grammar::Tag(Tag::new(
                "{".to_string(),
                any_pairs(self.any_value(below, true)),
                "}".to_string(),
            )));
            choices.push(Grammar::Tag(Tag::new(
                "[".to_string(),
                Grammar::Optional(Box::new(repeated(self.any_value(below, true), ","))),
                "]".to_string(),
            )));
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

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{formats, testing::tool};

    impl Ends<'_> {
        fn value(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
            let tree = self.value_tree(schema, definitions, walk);
            let depth = tree.best_depth();
            tree.build(self, depth)
        }
    }

    fn text() -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<|\"|>"},
            {"type": "any_text", "excludes": ["<|\"|>", "<tool_call|>"]},
            {"type": "const_string", "value": "<|\"|>"},
        ]})
    }

    fn untyped_with(string: &Value, null: &str, depth: usize) -> Value {
        untyped_in(string, null, depth, false)
    }

    fn untyped_in(string: &Value, null: &str, depth: usize, in_tag: bool) -> Value {
        let leaf = if in_tag {
            value!({
                "type": "tag",
                "begin": string["elements"][0]["value"],
                "content": string["elements"][1],
                "end": string["elements"][2]["value"],
            })
        } else {
            string.clone()
        };
        let mut choices = vec![
            leaf,
            value!({"type": "regex", "pattern": format!("{LITERALS}|{null}")}),
        ];
        if let Some(below) = depth.checked_sub(1) {
            let item = untyped_in(string, null, below, true);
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
            choices.push(value!({"type": "tag", "begin": "{", "content": list(pair), "end": "}"}));
            choices.push(value!({"type": "tag", "begin": "[", "content": list(item), "end": "]"}));
        }
        value!({"type": "or", "elements": choices})
    }

    fn untyped() -> Value {
        untyped_with(&text(), "null", OPEN_DEPTH)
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
            value!({"format": {"type": "sequence", "elements": [{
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
            }, {"type": "optional", "content": {"type": "any_text", "excludes": ["<|tool_call>"]}}]}})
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
        let extra = untyped_with(&string, "None", OPEN_DEPTH);
        assert_eq!(
            payload,
            value!({"format": {"type": "sequence", "elements": [{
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
            }, {"type": "optional", "content": {
                "type": "any_text",
                "excludes": ["<start_function_call>"],
            }}]}})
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
        let members = payload["format"]["elements"][0]["tags"][0]["content"]["elements"]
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
        let text_tag = value!({
            "type": "tag",
            "begin": "<|\"|>",
            "content": {"type": "any_text", "excludes": ["<|\"|>", "<tool_call|>"]},
            "end": "<|\"|>",
        });
        assert_eq!(
            members[2],
            then(pair(
                "recipients",
                value!({
                    "type": "tag",
                    "begin": "[",
                    "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                        text_tag,
                        {"type": "star", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": ","},
                            text_tag,
                        ]}},
                    ]}},
                    "end": "]",
                })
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
                .to_json()["content"]["content"]["elements"][0],
            untyped_in(&text(), "null", OPEN_DEPTH, true)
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
            value!({
                "type": "tag",
                "begin": "[",
                "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                    item,
                    {"type": "star", "content": then(item)},
                ]}},
                "end": "]",
            })
        };
        let text_tag = value!({
            "type": "tag",
            "begin": "<|\"|>",
            "content": {"type": "any_text", "excludes": ["<|\"|>", "<tool_call|>"]},
            "end": "<|\"|>",
        });
        let scalar_tag = untyped_in(&text(), "null", 0, true);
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
                    list_of(text_tag),
                    {"type": "const_string", "value": "null"},
                ]})
            ))
        );
        assert_eq!(members[3], then(pair("tree", list_of(scalar_tag))));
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
            payload["format"]["elements"][2]["elements"][0]["type"],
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

    #[test]
    fn nested_open_values_stay_monotonic_with_main_and_pick_the_deepest_fitting_level() {
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        for d in 0..LEVELS {
            assert_eq!(
                Tree::open_value(true).build(&ends, d).nodes(),
                VALUE_IN[d],
                "in d={d}"
            );
            assert_eq!(
                Tree::open_value(false).build(&ends, d).nodes(),
                VALUE_OUT[d],
                "out d={d}"
            );
            assert_eq!(
                Tree::open_object().build(&ends, d).nodes(),
                OPEN_OBJECT[d],
                "open_obj d={d}"
            );
            for in_tag in [false, true] {
                let st = Tree::string(in_tag);
                let expected = st.costs[d];
                assert_eq!(st.build(&ends, d).nodes(), expected, "str({in_tag}) d={d}");
                let sc = Tree::fixed_scalar(in_tag);
                let expected = sc.costs[d];
                assert_eq!(sc.build(&ends, d).nodes(), expected, "sc({in_tag}) d={d}");
            }
            let lst = Tree::list(Tree::string(true));
            let expected = lst.costs[d];
            assert_eq!(lst.build(&ends, d).nodes(), expected, "list d={d}");
        }
        let edge_item = Tree {
            kind: Kind::Fixed(Grammar::ConstString("x".to_string())),
            costs: [2_045; LEVELS],
            fits: [true; LEVELS],
        };
        assert!(!Tree::list(edge_item).fits[0]);

        let build =
            |schema: &Value| ends.members(schema, Definitions::of(schema), &mut Walk::new());
        let depth_of = |schema: &Value| {
            ends.members_tree(schema, Definitions::of(schema), &mut Walk::new())
                .map(|t| t.best_depth())
        };
        let object = |count: usize, value: &Value| {
            let props: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("k{at:02}"), value.clone()))
                .collect();
            value!({"type": "object", "properties": props})
        };

        let fetch_untyped = value!({
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                "headers": {}, "params": {}, "body": {}, "cookies": {},
            },
        });
        let fetch_objects = value!({
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                "headers": {"type": "object"}, "params": {"type": "object"},
                "body": {"type": "object"}, "cookies": {"type": "object"},
            },
        });
        let rows3 = value!({
            "type": "object",
            "required": ["rows"],
            "properties": {
                "rows": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"a": {"type": "object"}, "b": {"type": "object"}, "c": {"type": "object"}},
                }},
            },
        });
        let rows3_or_null = value!({
            "type": "object",
            "properties": {"u": {"anyOf": [rows3["properties"]["rows"], {"type": "null"}]}},
        });
        let rows3_wrapped = value!({
            "type": "object",
            "properties": {"w": rows3},
        });
        let inner_obj = value!({
            "type": "object",
            "properties": {"inner": {"type": "object", "properties": {"k": {"type": "string"}}}},
        });
        let open_list_prop = value!({
            "type": "object",
            "properties": {"a": {"type": "array"}},
        });
        assert_eq!(depth_of(&fetch_untyped), Some(2));
        assert_eq!(depth_of(&fetch_objects), Some(1));
        assert_eq!(depth_of(&object(9, &value!({}))), Some(1));
        assert_eq!(depth_of(&object(9, &value!({"type": "object"}))), Some(0));
        assert_eq!(depth_of(&rows3), Some(1));
        assert_eq!(depth_of(&rows3_or_null), Some(1));
        assert_eq!(depth_of(&rows3_wrapped), Some(1));
        assert_eq!(
            ends.value_tree(
                &rows3["properties"]["rows"],
                Definitions::of(&rows3),
                &mut Walk::new()
            )
            .best_depth(),
            1
        );
        assert_eq!(
            ends.value_tree(
                &rows3_or_null["properties"]["u"],
                Definitions::of(&rows3_or_null),
                &mut Walk::new()
            )
            .best_depth(),
            1
        );
        for schema in [
            &fetch_untyped,
            &fetch_objects,
            &rows3,
            &rows3_or_null,
            &inner_obj,
            &open_list_prop,
        ] {
            let tree = ends
                .members_tree(schema, Definitions::of(schema), &mut Walk::new())
                .expect("fits");
            let d = tree.best_depth();
            let expected_nodes = tree.costs[d];
            let built = tree.build(&ends, d);
            assert_eq!(built.nodes(), expected_nodes);
            assert!(built.nodes() <= NODES);
        }

        for open in [value!({"type": []}), value!({"anyOf": []})] {
            assert_eq!(
                ends.value(&open, Definitions::of(&open), &mut Walk::new())
                    .to_json(),
                untyped()
            );
        }

        let str_arr_props: serde_json::Map<String, Value> = (0..20)
            .map(|i| {
                (
                    format!("k{i:02}"),
                    value!({"type": "array", "items": {"type": "string"}}),
                )
            })
            .collect();
        let rows20 = value!({
            "type": "object",
            "required": ["rows"],
            "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": str_arr_props}}},
        });
        let rows20_g = build(&rows20);
        assert!(rows20_g.nodes() <= NODES);
        let rows20_json = rows20_g.to_json();
        assert_eq!(rows20_json["elements"][0]["elements"][0]["value"], "rows:");
        assert_eq!(
            rows20_json["elements"][0]["elements"][1]["content"]["content"]["elements"][0]["begin"],
            "{"
        );

        let str_arr15: serde_json::Map<String, Value> = (0..15)
            .map(|i| {
                (
                    format!("k{i:02}"),
                    value!({"type": "array", "items": {"type": "string"}}),
                )
            })
            .collect();
        let mut row_item_props = serde_json::Map::new();
        row_item_props.insert(
            "a".to_string(),
            value!({"type": "object", "required": ["k14"], "properties": str_arr15}),
        );
        for i in 0..21 {
            row_item_props.insert(format!("o{i:02}"), value!({"type": "object"}));
        }
        let rows_a_k14 = value!({
            "type": "object",
            "required": ["rows"],
            "properties": {
                "rows": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "object", "required": ["a"], "properties": row_item_props},
                },
            },
        });
        let rows_a_g = build(&rows_a_k14);
        assert_eq!(rows_a_g.nodes(), 363);
        assert_eq!(rows_a_g.to_json(), any_pairs());

        let mut rows17_and_23 = serde_json::Map::new();
        for i in 0..23 {
            rows17_and_23.insert(format!("a{i:02}"), value!({"type": "string"}));
        }
        rows17_and_23.insert(
            "rows".to_string(),
            value!({"type": "array", "minItems": 1, "items": object(17, &value!({"type": "object"}))}),
        );
        let rows17_schema = value!({
            "type": "object",
            "required": ["rows"],
            "properties": rows17_and_23,
        });
        let rows17_g = build(&rows17_schema);
        assert_eq!(rows17_g.nodes(), 3_974);
        assert_eq!(depth_of(&rows17_schema), Some(0));
        let rows17_written = rows17_g.to_json().to_string();
        assert!(rows17_written.contains("\"rows:\""));
        assert!(rows17_written.contains("\"value\":\"{\""));

        let arr_of_3str =
            value!({"type": "array", "items": object(3, &value!({"type": "string"}))});
        let two_eight = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": object(8, &arr_of_3str),
                "b": object(8, &arr_of_3str),
            },
        });
        assert_eq!(depth_of(&two_eight), Some(2));
        let two_eight_g = build(&two_eight);
        assert!(two_eight_g.nodes() <= NODES);
        let two_eight_json = two_eight_g.to_json();
        assert_eq!(two_eight_json["elements"][0]["elements"][0]["value"], "a:");
        assert_eq!(
            two_eight_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "b:"
        );

        let str_arr23: serde_json::Map<String, Value> = (0..23)
            .map(|i| {
                (
                    format!("k{i:02}"),
                    value!({"type": "array", "items": {"type": "string"}}),
                )
            })
            .collect();
        let filters_payload = value!({
            "type": "object",
            "required": ["payload"],
            "properties": {
                "filters": {"$ref": "#/$defs/Filters", "required": ["k22"]},
                "payload": {
                    "type": "object",
                    "required": ["x"],
                    "properties": {
                        "x": {
                            "type": "object",
                            "required": ["y"],
                            "properties": {"y": {"type": "array", "items": {"type": "string"}}},
                        },
                    },
                },
            },
            "$defs": {
                "Filters": {"type": "object", "required": ["k00"], "properties": str_arr23},
            },
        });
        assert_eq!(depth_of(&filters_payload), Some(2));
        let fp_g = build(&filters_payload);
        assert!(fp_g.nodes() <= NODES);
        let fp_written = fp_g.to_json().to_string();
        assert!(fp_written.contains("\"payload:\""));
        assert!(fp_written.contains("\"y:\""));

        let mid_props: serde_json::Map<String, Value> = (0..17)
            .map(|i| (format!("o{i:02}"), value!({"type": "object"})))
            .collect();
        let mid_ref = value!({
            "$ref": "#/$defs/Mid",
            "$defs": {
                "Mid": {"type": "object", "$ref": "#/$defs/Leaf", "properties": mid_props},
                "Leaf": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
            },
        });
        assert_eq!(build(&mid_ref).to_json(), any_pairs());

        let mid_rows29 = value!({
            "$ref": "#/$defs/Mid",
            "$defs": {
                "Mid": {
                    "type": "object",
                    "$ref": "#/$defs/Leaf",
                    "properties": {
                        "rows": {"type": "array", "items": object(29, &value!({"type": "string"}))},
                    },
                },
                "Leaf": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
            },
        });
        assert_eq!(build(&mid_rows29).to_json(), any_pairs());

        let mut child_16_rows22 = serde_json::Map::new();
        for i in 0..16 {
            child_16_rows22.insert(format!("f{i:02}"), value!({"type": "string"}));
        }
        let c22: serde_json::Map<String, Value> = (0..22)
            .map(|i| (format!("c{i:02}"), value!({"type": "string"})))
            .collect();
        child_16_rows22.insert(
            "rows".to_string(),
            value!({"type": "array", "items": {"type": "object", "properties": c22}}),
        );
        let two_children_rows22 = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "object", "properties": child_16_rows22.clone()},
                "b": {"type": "object", "properties": child_16_rows22},
            },
        });
        assert_eq!(depth_of(&two_children_rows22), Some(2));
        let tc_json = build(&two_children_rows22).to_json();
        assert_eq!(tc_json["elements"][0]["elements"][0]["value"], "a:");
        assert_eq!(
            tc_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "b:"
        );

        let mut s25_z_rows24 = serde_json::Map::new();
        for i in 0..25 {
            s25_z_rows24.insert(format!("a{i:02}"), value!({"type": "string"}));
        }
        s25_z_rows24.insert(
            "z".to_string(),
            value!({
                "type": "object",
                "properties": {
                    "rows": {"type": "array", "items": object(24, &value!({"type": "string"}))},
                },
            }),
        );
        let z_rows24_schema = value!({
            "type": "object",
            "required": ["z"],
            "properties": s25_z_rows24,
        });
        let zr_g = build(&z_rows24_schema);
        assert_eq!(zr_g.nodes(), 3_655);
        assert_eq!(depth_of(&z_rows24_schema), Some(0));
        assert!(zr_g.to_json().to_string().contains("\"z:\""));

        let str_arr19: serde_json::Map<String, Value> = (0..19)
            .map(|i| {
                (
                    format!("k{i:02}"),
                    value!({"type": "array", "items": {"type": "string"}}),
                )
            })
            .collect();
        let abc_schema = value!({
            "type": "object",
            "required": ["a", "b", "c"],
            "properties": {
                "a": {
                    "type": "object",
                    "properties": {
                        "rows": {"type": "array", "items": object(15, &value!({"type": "object"}))},
                    },
                },
                "b": {"type": "object", "properties": str_arr19},
                "c": {"type": "array", "items": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}}},
            },
        });
        let abc_g = build(&abc_schema);
        assert!(abc_g.nodes() <= NODES);
        let abc_json = abc_g.to_json();
        assert_eq!(abc_json["elements"][0]["elements"][0]["value"], "a:");
        assert_eq!(
            abc_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "b:"
        );
        assert_eq!(
            abc_json["elements"][2]["elements"][1]["elements"][0]["value"],
            "c:"
        );

        for z_schema in [
            value!({"type": "boolean"}),
            value!({"type": "string"}),
            value!({"type": "string", "enum": ["x", "y"]}),
            value!({"type": "integer"}),
        ] {
            let mut props = serde_json::Map::new();
            let mut req = Vec::new();
            for i in 0..VALUES {
                let k = format!("b{i:03}");
                props.insert(k.clone(), value!({"type": "boolean"}));
                req.push(k);
            }
            props.insert("z".to_string(), z_schema);
            req.push("z".to_string());
            let starved = value!({"type": "object", "required": req, "properties": props});
            let g = build(&starved);
            assert_eq!(g.nodes(), 1_801);
            assert_eq!(
                g.to_json()["elements"][VALUES]["elements"][1]["elements"][1],
                scalar()
            );
        }

        let mut props230 = serde_json::Map::new();
        props230.insert("a".to_string(), value!({"type": "string"}));
        for i in 0..230 {
            props230.insert(
                format!("o{i:03}"),
                value!({"type": "object", "properties": {"x": {"type": "string"}}}),
            );
        }
        let opt230 = value!({"type": "object", "required": ["a"], "properties": props230});
        let g230 = build(&opt230);
        assert_eq!(g230.nodes(), 3_179);
        assert_eq!(g230.to_json()["elements"][0]["elements"][0]["value"], "a:");

        let ten: Vec<String> = (0..10).map(|i| format!("v{i}")).collect();
        let mut props267 = serde_json::Map::new();
        let mut req256 = Vec::new();
        for i in 0..VALUES {
            let k = format!("a{i:03}");
            props267.insert(k.clone(), value!({"$ref": "#/$defs/E"}));
            req256.push(k);
        }
        for i in 0..11 {
            props267.insert(format!("z{i:02}"), value!({"type": "object"}));
        }
        let enums256 = value!({
            "type": "object",
            "required": req256,
            "properties": props267,
            "$defs": {"E": {"type": "string", "enum": ten}},
        });
        let g267 = build(&enums256);
        assert_eq!(g267.nodes(), 3_960);
        assert_eq!(
            g267.to_json()["elements"][0]["elements"][0]["value"],
            "a000:"
        );

        let branches254: Vec<Value> = (0..254).map(|i| value!({"const": i})).collect();
        let container_union = value!({
            "type": "object",
            "required": ["z"],
            "properties": {
                "a": {"anyOf": [{"type": "array"}, {"type": "object"}]},
                "z": {"anyOf": branches254},
            },
        });
        let cu_json = build(&container_union).to_json();
        let a_branch = cu_json["elements"][0]["elements"][0]["elements"][1].to_string();
        assert!(a_branch.contains("\"value\":\"[\""), "{a_branch}");
        assert!(a_branch.contains("\"value\":\"{\""), "{a_branch}");

        let bools255: serde_json::Map<String, Value> = (0..255)
            .map(|i| (format!("k{i:03}"), value!({"type": "boolean"})))
            .collect();
        let starved_sib = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "object", "properties": bools255},
                "b": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}},
            },
        });
        let ss_json = build(&starved_sib).to_json();
        assert_eq!(
            ss_json["elements"][1]["elements"][1]["elements"][1],
            scalar()
        );

        for propertyless in [
            value!({"type": "object", "allOf": [{"properties": {"x": {"type": "string"}}}]}),
            value!({"type": "object", "patternProperties": {"^a": {"type": "string"}}}),
            value!({"$ref": "#/$defs/Empty", "$defs": {"Empty": {"type": "object"}}}),
        ] {
            assert_eq!(build(&propertyless).to_json(), any_pairs());
        }

        let open256 = object(VALUES, &value!({"type": "object"}));
        assert!(build(&open256).nodes() <= NODES);
        let enum40: Vec<String> = (0..40).map(|i| format!("e{i:02}")).collect();
        let enum256 = object(VALUES, &value!({"type": "string", "enum": enum40}));
        assert!(build(&enum256).nodes() <= NODES);
        let big_union = value!({
            "type": "object",
            "properties": {
                "u": {"anyOf": vec![value!({"anyOf": vec![value!({"type": "object"}); 64]}); 64]},
            },
        });
        assert!(build(&big_union).nodes() <= NODES);
    }
}
