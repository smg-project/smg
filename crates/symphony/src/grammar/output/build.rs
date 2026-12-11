//! What an output grammar is built into: the grammar itself ([`Tree`]), or the length of the text
//! [`Grammar::payload_text`] writes for it ([`Length`]), counted without building it. One builder
//! makes both, so a turn over a size bound is refused before anything of it is built: the
//! lengths of the pieces a grammar repeats (a value in each list that holds it, a call in each
//! place one is written) are added up, not copied.

use std::{
    cell::{Cell, RefCell},
    collections::{hash_map::Entry, HashMap},
    rc::Rc,
    sync::Arc,
};

use serde_json::{json, Map, Value};

use super::values::{self, Kind, Root};
use crate::{
    format::Whitespace,
    grammar::{json_len, schema::without_annotations, Bound, Grammar, Tag},
};

/// The two groups of definitions a tool's schema may carry, which each JSON value of it takes
/// along so its `$ref`s resolve.
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];

/// One JSON value of a parameter, before it is written: the values of a type under a part of the
/// tool's schema, a constant, or every value of a type.
#[derive(Clone, Copy, Debug)]
pub(super) enum Json<'a> {
    Schema(&'a Map<String, Value>, Kind),
    Literal(&'a Value),
    Any(Kind),
}

impl Json<'_> {
    /// The schema of the value, without the tool's definitions.
    fn own(self) -> Value {
        match self {
            Self::Schema(schema, kind) => {
                Value::Object(values::narrowed(schema, kind).into_owned())
            }
            Self::Literal(value) => json!({"const": value}),
            Self::Any(kind) => kind.any_schema(),
        }
    }

    /// What tells the value apart from the others of its tool: the schema it is typed under and
    /// its type, the constant, or the type of any value.
    fn source(self) -> (*const (), Option<Kind>) {
        match self {
            Self::Schema(schema, kind) => (std::ptr::from_ref(schema).cast(), Some(kind)),
            Self::Literal(value) => (std::ptr::from_ref(value).cast(), None),
            Self::Any(kind) => (std::ptr::null(), Some(kind)),
        }
    }
}

/// A value of a call: its tool's schema, and [`Json::source`].
type ValueKey = (*const Value, (*const (), Option<Kind>));

/// What an output grammar is built into, node by node.
pub(super) trait Build {
    type Node: Clone;

    /// A leaf, as it is.
    fn leaf(&self, grammar: Grammar) -> Self::Node;
    fn sequence(&self, elements: Vec<Self::Node>) -> Self::Node;
    fn or(&self, elements: Vec<Self::Node>) -> Self::Node;
    fn optional(&self, content: Self::Node) -> Self::Node;
    fn star(&self, content: Self::Node) -> Self::Node;
    fn tag(&self, begin: String, content: Self::Node, end: Bound) -> Self::Node;
    /// JSON of `schema`, the request's answer format, its `whitespace` between tokens as the
    /// table has it.
    fn schema(&self, schema: &Value, whitespace: Whitespace) -> Self::Node;
    /// JSON of one value of a call, which carries the definitions of `root`, the tool's schema,
    /// so its `$ref`s resolve, without the patterns xgrammar does not compile, its strings
    /// holding none of `excludes`.
    fn value(&self, json: Json<'_>, root: Root<'_>, excludes: &[String]) -> Self::Node;
}

/// Tracks which definitions of a tool's schema have already been proven free of dropped patterns
/// while checking the tool's non-string JSON parameters under `strict: true`, so each definition
/// is walked at most once across all parameters.
pub(super) struct PatternCheck<'a> {
    root: Root<'a>,
    parts: Parts,
    checked: RefCell<Vec<Vec<bool>>>,
}

impl<'a> PatternCheck<'a> {
    pub(super) fn new(root: Root<'a>) -> Self {
        Self {
            root,
            parts: Parts::default(),
            checked: RefCell::new(Vec::new()),
        }
    }

    /// Whether the JSON schema emitted for `json` under `self.root` drops an uncompilable
    /// `pattern` from its own schema or from any definition it reaches.
    pub(super) fn drops_pattern(&self, json: Json<'_>) -> bool {
        let own = self.parts.own(json);
        if own.dropped_pattern {
            return true;
        }
        if own.refs.to.is_empty() && !own.refs.any {
            return false;
        }
        let definitions = self.parts.definitions(self.root);
        if !definitions.any_dropped_pattern {
            return false;
        }
        let held = |key: &str| {
            own.schema
                .as_object()
                .is_some_and(|map| map.contains_key(key))
        };
        if DEFINITIONS.iter().any(|key| held(key)) {
            return Document::of(&own, &definitions).dropped_pattern();
        }
        let mut checked = self.checked.borrow_mut();
        if checked.is_empty() {
            *checked = definitions.empty_seen();
        }
        definitions.reaches_dropped(&own, &mut checked)
    }
}

/// The parts of a turn's JSON values, each read once: a value's own schema, and each definition
/// of a tool's schema.
#[derive(Default)]
struct Parts {
    own: RefCell<HashMap<OwnKey, Rc<Part>>>,
    definitions: RefCell<HashMap<*const Value, Rc<Definitions>>>,
}

/// A value's own schema: the schema it is typed under, and its type.
type OwnKey = (*const Map<String, Value>, Kind);

impl Parts {
    /// The value's own schema, without the tool's definitions.
    fn own(&self, json: Json<'_>) -> Rc<Part> {
        let key = match json {
            Json::Schema(schema, kind) => Some((std::ptr::from_ref(schema), kind)),
            Json::Literal(_) | Json::Any(_) => None,
        };
        if let Some(part) = key.and_then(|key| self.own.borrow().get(&key).cloned()) {
            return part;
        }
        let part = Rc::new(Part::of(json.own()));
        if let Some(key) = key {
            self.own.borrow_mut().insert(key, part.clone());
        }
        part
    }

    /// The definitions of `root`, a tool's schema.
    fn definitions(&self, root: Root<'_>) -> Rc<Definitions> {
        let key = std::ptr::from_ref(root.0);
        if let Some(definitions) = self.definitions.borrow().get(&key) {
            return definitions.clone();
        }
        let definitions = Rc::new(Definitions::of(root.0));
        self.definitions
            .borrow_mut()
            .insert(key, definitions.clone());
        definitions
    }
}

/// A part of a value's schema as it is written: without its annotations and the patterns
/// xgrammar does not compile; its length; the definitions it refers to; and whether any dropped
/// pattern could apply to a string value.
struct Part {
    schema: Value,
    len: usize,
    refs: Refs,
    dropped_pattern: bool,
}

impl Part {
    fn of(schema: Value) -> Self {
        let mut schema = without_annotations(&schema);
        let dropped_pattern = values::drop_uncompiled_patterns(&mut schema);
        let refs = Refs::of(&schema);
        Self {
            len: json_len(&schema),
            schema,
            refs,
            dropped_pattern,
        }
    }
}

/// The definitions a part refers to: each `$ref` to `#/$defs/NAME` or `#/definitions/NAME`, or
/// below one, names one; any other reference may reach any of them.
#[derive(Default)]
struct Refs {
    to: Vec<(usize, String)>,
    any: bool,
}

impl Refs {
    fn of(schema: &Value) -> Self {
        let mut refs = Self::default();
        refs.add(schema);
        refs
    }

    fn add(&mut self, value: &Value) {
        match value {
            Value::Object(map) => {
                for (key, member) in map {
                    match (key.as_str(), member) {
                        ("$ref", Value::String(pointer)) => match definition(pointer) {
                            Some(named) => self.to.push(named),
                            None => self.any = true,
                        },
                        ("$dynamicRef" | "$recursiveRef", _) => self.any = true,
                        _ => self.add(member),
                    }
                }
            }
            Value::Array(items) => items.iter().for_each(|item| self.add(item)),
            _ => {}
        }
    }
}

/// The group and name of the definition `pointer` points at or below, or `None` for any other
/// pointer and for a name with an escape.
fn definition(pointer: &str) -> Option<(usize, String)> {
    let mut segments = pointer.strip_prefix("#/")?.split('/');
    let group = segments.next()?;
    let at = DEFINITIONS.iter().position(|known| *known == group)?;
    let name = segments
        .next()
        .filter(|name| !name.is_empty() && !name.contains(['~', '%']))?;
    Some((at, name.to_string()))
}

/// A tool's groups of definitions, in [`DEFINITIONS`]' order: each definition of a group that
/// maps names to schemas is a part; any other group is written whole.
struct Definitions {
    groups: Vec<(usize, Group)>,
    any_dropped_pattern: bool,
}

enum Group {
    /// The definitions in the group's order, and their places in the order of their names, so a
    /// reference finds its definition by a binary search rather than by reading the others.
    Named(Vec<(String, Part)>, Box<[usize]>),
    Whole(Part),
}

#[cfg(test)]
thread_local! {
    /// The names this thread read to find the definitions references name: the count a unit
    /// test reads, with the harness running each test on a thread of its own.
    static NAMES_READ: Cell<usize> = const { Cell::new(0) };
    /// The values whose schema a [`Length`] measured on this thread.
    static VALUES_MEASURED: Cell<usize> = const { Cell::new(0) };
}

/// The names this thread read so far to find a definition.
#[cfg(test)]
pub(super) fn names_read() -> usize {
    NAMES_READ.with(Cell::get)
}

/// The values whose schema this thread measured so far.
#[cfg(test)]
pub(super) fn values_measured() -> usize {
    VALUES_MEASURED.with(Cell::get)
}

impl Definitions {
    fn of(root: &Value) -> Self {
        let groups: Vec<_> = DEFINITIONS
            .iter()
            .enumerate()
            .filter_map(|(at, key)| {
                let group = match root.as_object()?.get(*key)? {
                    Value::Object(named) => {
                        let named: Vec<(String, Part)> = named
                            .iter()
                            .map(|(name, schema)| (name.clone(), Part::of(schema.clone())))
                            .collect();
                        let mut by_name: Box<[usize]> = (0..named.len()).collect();
                        by_name.sort_unstable_by(|&a, &b| named[a].0.cmp(&named[b].0));
                        Group::Named(named, by_name)
                    }
                    whole => Group::Whole(Part::of(whole.clone())),
                };
                Some((at, group))
            })
            .collect();
        let any_dropped_pattern = groups.iter().any(|(_, group)| match group {
            Group::Named(named, _) => named.iter().any(|(_, part)| part.dropped_pattern),
            Group::Whole(part) => part.dropped_pattern,
        });
        Self {
            groups,
            any_dropped_pattern,
        }
    }

    fn empty_seen(&self) -> Vec<Vec<bool>> {
        self.groups
            .iter()
            .map(|(_, group)| match group {
                Group::Named(named, _) => vec![false; named.len()],
                Group::Whole(_) => Vec::new(),
            })
            .collect()
    }

    /// Whether `own` reaches any definition that dropped a pattern, reusing `seen` across
    /// parameters of the same tool when no definition group is shadowed by `own`.
    fn reaches_dropped(&self, own: &Part, seen: &mut [Vec<bool>]) -> bool {
        if own.refs.any {
            return self.any_dropped_pattern;
        }
        let mut todo: Vec<&(usize, String)> = own.refs.to.iter().collect();
        while let Some((at, name)) = todo.pop() {
            for ((group_at, group), seen) in self.groups.iter().zip(seen.iter_mut()) {
                let Group::Named(named, by_name) = group else {
                    continue;
                };
                if group_at != at {
                    continue;
                }
                let found = by_name.binary_search_by(|&index| {
                    #[cfg(test)]
                    NAMES_READ.with(|read| read.set(read.get() + 1));
                    named[index].0.cmp(name)
                });
                if let Ok(found) = found {
                    let index = by_name[found];
                    if !seen[index] {
                        seen[index] = true;
                        let part = &named[index].1;
                        if part.dropped_pattern || (part.refs.any && self.any_dropped_pattern) {
                            return true;
                        }
                        todo.extend(part.refs.to.iter());
                    }
                }
            }
        }
        false
    }

    /// The definitions `own` reaches, directly or through others, per group: the indices of
    /// the named ones in the group's order (all of them where a reference may reach any).
    fn reached(&self, own: &Part) -> Vec<Vec<usize>> {
        let mut seen = self.empty_seen();
        let mut any = own.refs.any;
        let mut todo: Vec<&(usize, String)> = own.refs.to.iter().collect();
        while let Some((at, name)) = todo.pop() {
            if any {
                break;
            }
            for ((group_at, group), seen) in self.groups.iter().zip(&mut seen) {
                let Group::Named(named, by_name) = group else {
                    continue;
                };
                if group_at != at {
                    continue;
                }
                let found = by_name.binary_search_by(|&index| {
                    #[cfg(test)]
                    NAMES_READ.with(|read| read.set(read.get() + 1));
                    named[index].0.cmp(name)
                });
                if let Ok(found) = found {
                    let index = by_name[found];
                    if !seen[index] {
                        seen[index] = true;
                        any |= named[index].1.refs.any;
                        todo.extend(named[index].1.refs.to.iter());
                    }
                }
            }
        }
        seen.into_iter()
            .map(|seen| {
                (0..seen.len())
                    .filter(|&index| any || seen[index])
                    .collect()
            })
            .collect()
    }
}

/// One JSON value's schema: its own part, and each group of definitions it carries (one its own
/// schema holds itself is not carried), whole or with the named definitions it reaches.
struct Document<'a> {
    own: &'a Part,
    carried: Vec<(&'static str, Carried<'a>)>,
}

enum Carried<'a> {
    Named(Vec<&'a (String, Part)>),
    Whole(&'a Part),
}

impl<'a> Document<'a> {
    fn of(own: &'a Part, definitions: &'a Definitions) -> Self {
        let held = |key: &str| {
            own.schema
                .as_object()
                .is_some_and(|map| map.contains_key(key))
        };
        let carried = definitions
            .groups
            .iter()
            .zip(definitions.reached(own))
            .filter(|((at, _), _)| !held(DEFINITIONS[*at]))
            .filter_map(|((at, group), reached)| {
                let carried = match group {
                    Group::Whole(part) => Carried::Whole(part),
                    Group::Named(..) if reached.is_empty() => return None,
                    Group::Named(named, _) => {
                        Carried::Named(reached.iter().map(|&index| &named[index]).collect())
                    }
                };
                Some((DEFINITIONS[*at], carried))
            })
            .collect();
        Self { own, carried }
    }

    fn dropped_pattern(&self) -> bool {
        self.own.dropped_pattern
            || self.carried.iter().any(|(_, carried)| match carried {
                Carried::Whole(part) => part.dropped_pattern,
                Carried::Named(named) => named.iter().any(|(_, part)| part.dropped_pattern),
            })
    }

    fn schema(&self) -> Value {
        let mut schema = self.own.schema.clone();
        if let Some(map) = schema.as_object_mut() {
            for (key, carried) in &self.carried {
                let group = match carried {
                    Carried::Whole(part) => part.schema.clone(),
                    Carried::Named(named) => Value::Object(
                        named
                            .iter()
                            .map(|(name, part)| (name.clone(), part.schema.clone()))
                            .collect(),
                    ),
                };
                map.insert((*key).to_string(), group);
            }
        }
        schema
    }

    fn len(&self) -> usize {
        let members = self.own.schema.as_object().map_or(0, Map::len);
        let mut len = self.own.len;
        for (added, (key, carried)) in self.carried.iter().enumerate() {
            let group = match carried {
                Carried::Whole(part) => part.len,
                Carried::Named(named) => {
                    let total = named.iter().fold(0, |sum: usize, (name, part)| {
                        sum.saturating_add(json_len(name) + 1)
                            .saturating_add(part.len)
                    });
                    Length::listed(json_len(&Map::new()), named.len(), total)
                }
            };
            // A comma before every member but the object's first.
            len = len
                .saturating_add(usize::from(members + added > 0))
                .saturating_add(json_len(*key) + 1)
                .saturating_add(group);
        }
        len
    }
}

/// The grammar itself.
#[derive(Default)]
pub(super) struct Tree {
    parts: Parts,
}

impl Build for Tree {
    type Node = Grammar;

    fn leaf(&self, grammar: Grammar) -> Grammar {
        grammar
    }

    fn sequence(&self, elements: Vec<Grammar>) -> Grammar {
        Grammar::Sequence(elements)
    }

    fn or(&self, elements: Vec<Grammar>) -> Grammar {
        Grammar::Or(elements)
    }

    fn optional(&self, content: Grammar) -> Grammar {
        Grammar::Optional(Box::new(content))
    }

    fn star(&self, content: Grammar) -> Grammar {
        Grammar::Star(Box::new(content))
    }

    fn tag(&self, begin: String, content: Grammar, end: Bound) -> Grammar {
        Grammar::Tag(Tag::bounded(begin, content, end))
    }

    fn schema(&self, schema: &Value, whitespace: Whitespace) -> Grammar {
        Grammar::JsonSchema {
            schema: Arc::new(schema.clone()),
            style: None,
            excludes: Vec::new(),
            whitespace,
        }
    }

    fn value(&self, json: Json<'_>, root: Root<'_>, excludes: &[String]) -> Grammar {
        let own = self.parts.own(json);
        let definitions = self.parts.definitions(root);
        Grammar::JsonSchema {
            schema: Arc::new(Document::of(&own, &definitions).schema()),
            style: None,
            excludes: excludes.to_vec(),
            whitespace: Whitespace::Free,
        }
    }
}

/// The length of the text each node is written as. The fixed pieces are worked out once, each
/// the length of a node around placeholders less the placeholders'; a value's schema and each
/// tool's definitions are measured once, and every copy of them is a sum. So is a value with the
/// definitions it carries.
pub(super) struct Length {
    pieces: Pieces,
    parts: Parts,
    /// The length of each value's schema with the definitions it carries.
    documents: RefCell<HashMap<ValueKey, usize>>,
    /// The sum of `documents`.
    measured: Cell<usize>,
    /// The sum of `documents` past which no value is measured ([`Length::up_to`]).
    stop: usize,
}

#[derive(Clone, Copy, Debug)]
struct Pieces {
    sequence: usize,
    or: usize,
    optional: usize,
    star: usize,
    tag: usize,
    json_schema: usize,
    excludes: usize,
    /// The whitespace bound's key around its number.
    whitespace: usize,
}

impl Length {
    /// A measure of the whole length.
    pub(super) fn new() -> Self {
        Self::up_to(usize::MAX)
    }

    /// A measure that reads the whole length where it is at most `stop`, and a length past
    /// `stop`, not always the whole, where the whole is past it: once the values measured pass
    /// `stop`, the values left are not measured and each is taken as `usize::MAX` long. Each value
    /// measured stands in the grammar at least once, so the grammar is then past `stop` whatever
    /// the rest would measure.
    pub(super) fn up_to(stop: usize) -> Self {
        let empty = Grammar::ConstString(String::new());
        let empty_len = json_len(&empty);
        let wrapped = |grammar: Grammar| json_len(&grammar) - empty_len;
        let json_schema = |excludes: Vec<String>| Grammar::JsonSchema {
            schema: Arc::new(Value::Null),
            style: None,
            excludes,
            whitespace: Whitespace::Free,
        };
        let bounded = Grammar::JsonSchema {
            schema: Arc::new(Value::Null),
            style: None,
            excludes: Vec::new(),
            whitespace: Whitespace::Bounded(0),
        };
        let word = vec![String::new()];
        let pieces = Pieces {
            sequence: json_len(&Grammar::Sequence(Vec::new())),
            or: json_len(&Grammar::Or(Vec::new())),
            optional: wrapped(Grammar::Optional(Box::new(empty.clone()))),
            star: wrapped(Grammar::Star(Box::new(empty.clone()))),
            tag: wrapped(Grammar::Tag(Tag::new("", empty, ""))) - 2 * json_len(""),
            json_schema: json_len(&json_schema(Vec::new())) - json_len(&Value::Null),
            excludes: json_len(&json_schema(word.clone()))
                - json_len(&json_schema(Vec::new()))
                - json_len(&word),
            whitespace: json_len(&bounded) - json_len(&json_schema(Vec::new())) - json_len(&0_u32),
        };
        Self {
            pieces,
            parts: Parts::default(),
            documents: RefCell::default(),
            measured: Cell::default(),
            stop,
        }
    }

    /// `count` elements of `total` length in a list `empty` long without them.
    fn listed(empty: usize, count: usize, total: usize) -> usize {
        empty
            .saturating_add(total)
            .saturating_add(count.saturating_sub(1))
    }

    fn json_schema(&self, document: usize, excludes: &[String]) -> usize {
        let excludes = if excludes.is_empty() {
            0
        } else {
            self.pieces.excludes.saturating_add(json_len(excludes))
        };
        self.pieces
            .json_schema
            .saturating_add(document)
            .saturating_add(excludes)
    }
}

impl Build for Length {
    type Node = usize;

    fn leaf(&self, grammar: Grammar) -> usize {
        json_len(&grammar)
    }

    fn sequence(&self, elements: Vec<usize>) -> usize {
        let total = elements
            .iter()
            .fold(0, |sum: usize, &len| sum.saturating_add(len));
        Self::listed(self.pieces.sequence, elements.len(), total)
    }

    fn or(&self, elements: Vec<usize>) -> usize {
        let total = elements
            .iter()
            .fold(0, |sum: usize, &len| sum.saturating_add(len));
        Self::listed(self.pieces.or, elements.len(), total)
    }

    fn optional(&self, content: usize) -> usize {
        self.pieces.optional.saturating_add(content)
    }

    fn star(&self, content: usize) -> usize {
        self.pieces.star.saturating_add(content)
    }

    fn tag(&self, begin: String, content: usize, end: Bound) -> usize {
        self.pieces
            .tag
            .saturating_add(json_len(&begin))
            .saturating_add(content)
            .saturating_add(json_len(&end))
    }

    fn schema(&self, schema: &Value, whitespace: Whitespace) -> usize {
        let bound = match whitespace {
            Whitespace::Free => 0,
            Whitespace::Bounded(run) => self.pieces.whitespace.saturating_add(json_len(&run)),
        };
        self.json_schema(json_len(schema), &[])
            .saturating_add(bound)
    }

    fn value(&self, json: Json<'_>, root: Root<'_>, excludes: &[String]) -> usize {
        let key = (std::ptr::from_ref(root.0), json.source());
        let document = match self.documents.borrow_mut().entry(key) {
            Entry::Occupied(known) => *known.get(),
            Entry::Vacant(_) if self.measured.get() > self.stop => usize::MAX,
            Entry::Vacant(place) => {
                #[cfg(test)]
                VALUES_MEASURED.with(|measured| measured.set(measured.get() + 1));
                let own = self.parts.own(json);
                let definitions = self.parts.definitions(root);
                let len = Document::of(&own, &definitions).len();
                self.measured.set(self.measured.get().saturating_add(len));
                *place.insert(len)
            }
        };
        self.json_schema(document, excludes)
    }
}
