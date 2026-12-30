//! Gemma's calls, written from the table's markers as Gemma 4's `format_argument` macro writes
//! them; every bound falls back to a string or a bare literal (an object's members to any pairs
//! of a key and one), since the tag format has no rule that names itself.

use std::collections::{BinaryHeap, HashSet};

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
/// How many values a kept tag spells before the rest give way to a string or a bare literal.
/// Past [`WORK`] visits a retry drops straight to depth 0, so each [`fit_slots`] walks its open
/// slots at most once more.
const VALUES: usize = 256;
const WORK: usize = VALUES * 2;
const VISITS: usize = VALUES * 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShrinkKind {
    Object,
    Array,
    ContainerUnion { has_obj: bool, has_arr: bool },
    Any,
}

struct OpenSizes {
    object: [usize; OPEN_DEPTH + 1],
    array: [usize; OPEN_DEPTH + 1],
    any: [usize; OPEN_DEPTH + 1],
    any_tag: [usize; OPEN_DEPTH + 1],
}

impl OpenSizes {
    fn nodes(&self, kind: ShrinkKind, depth: usize, in_tag: bool) -> usize {
        match kind {
            ShrinkKind::Object => self.object[depth],
            ShrinkKind::Array => self.array[depth],
            ShrinkKind::ContainerUnion {
                has_obj: true,
                has_arr: true,
            } => 1 + self.object[depth] + self.array[depth],
            ShrinkKind::ContainerUnion {
                has_obj: true,
                has_arr: false,
            } => self.object[depth],
            ShrinkKind::ContainerUnion {
                has_obj: false,
                has_arr: true,
            } => self.array[depth],
            ShrinkKind::ContainerUnion {
                has_obj: false,
                has_arr: false,
            }
            | ShrinkKind::Any => {
                if in_tag {
                    self.any_tag[depth]
                } else {
                    self.any[depth]
                }
            }
        }
    }
}

struct Walk {
    expanding: Vec<String>,
    depth: usize,
    values: usize,
    work: usize,
    visits: usize,
    open: usize,
    used_open: usize,
    in_tag: bool,
    has_required: bool,
    starved: bool,
    fallback_open: bool,
    #[cfg(test)]
    calls: usize,
}

impl Walk {
    fn new() -> Self {
        Self {
            expanding: Vec::new(),
            depth: DEPTH,
            values: VALUES,
            work: WORK,
            visits: VISITS,
            open: OPEN_DEPTH,
            used_open: 0,
            in_tag: false,
            has_required: false,
            starved: false,
            fallback_open: false,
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
    /// rewritten shallower (or at depth 0 past [`WORK`]), restoring its [`VALUES`] spend; the
    /// object takes any pairs only when no level fits.
    fn members(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        self.members_named(schema, definitions, walk)
            .unwrap_or_else(|| any_pairs(self.open_value(walk)))
    }

    fn object(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        if let Some(body) = self.members_named(schema, definitions, walk) {
            walk.fallback_open = false;
            return Grammar::Sequence(vec![
                Grammar::ConstString("{".to_string()),
                body,
                Grammar::ConstString("}".to_string()),
            ]);
        }
        walk.used_open = walk.used_open.max(walk.open);
        walk.fallback_open = true;
        self.open_object(walk.open)
    }

    fn open_object(&self, depth: usize) -> Grammar {
        Grammar::Tag(Tag::new(
            "{".to_string(),
            any_pairs(self.any_value(depth, true)),
            "}".to_string(),
        ))
    }

    fn open_array(&self, depth: usize) -> Grammar {
        Grammar::Tag(Tag::new(
            "[".to_string(),
            Grammar::Optional(Box::new(repeated(self.any_value(depth, true), ","))),
            "]".to_string(),
        ))
    }

    fn open_sizes(&self) -> OpenSizes {
        OpenSizes {
            object: std::array::from_fn(|d| self.open_object(d).nodes()),
            array: std::array::from_fn(|d| self.open_array(d).nodes()),
            any: std::array::from_fn(|d| self.any_value(d, false).nodes()),
            any_tag: std::array::from_fn(|d| self.any_value(d, true).nodes()),
        }
    }

    fn materialize_shrink(&self, kind: ShrinkKind, depth: usize, in_tag: bool) -> Grammar {
        match kind {
            ShrinkKind::Object => self.open_object(depth),
            ShrinkKind::Array => self.open_array(depth),
            ShrinkKind::ContainerUnion {
                has_obj: true,
                has_arr: true,
            } => Grammar::Or(vec![self.open_object(depth), self.open_array(depth)]),
            ShrinkKind::ContainerUnion {
                has_obj: true,
                has_arr: false,
            } => self.open_object(depth),
            ShrinkKind::ContainerUnion {
                has_obj: false,
                has_arr: true,
            } => self.open_array(depth),
            ShrinkKind::ContainerUnion {
                has_obj: false,
                has_arr: false,
            }
            | ShrinkKind::Any => self.any_value(depth, in_tag),
        }
    }

    fn schema_fallback(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        depth: usize,
        in_tag: bool,
    ) -> Grammar {
        let mut seen: Vec<&str> = Vec::new();
        let mut node = schema;
        for _ in 0..=DEPTH {
            let target = definitions.target_of(node);
            if let Some(ty) = keyword(node, target, "type").and_then(Value::as_str) {
                return match ty {
                    "object" => self.open_object(depth),
                    "array" => self.open_array(depth),
                    _ => self.any_value(depth, in_tag),
                };
            }
            if let Some(types) = keyword(node, target, "type").and_then(Value::as_array) {
                let mut has_obj = false;
                let mut has_arr = false;
                let all_containers = !types.is_empty()
                    && types.iter().all(|one| match one.as_str() {
                        Some("object") => {
                            has_obj = true;
                            true
                        }
                        Some("array") => {
                            has_arr = true;
                            true
                        }
                        _ => false,
                    });
                if all_containers {
                    return self.materialize_shrink(
                        ShrinkKind::ContainerUnion { has_obj, has_arr },
                        depth,
                        in_tag,
                    );
                }
                return self.any_value(depth, in_tag);
            }
            for union in ["anyOf", "oneOf"] {
                if let Some(members) = keyword(node, target, union).and_then(Value::as_array) {
                    let mut has_obj = false;
                    let mut has_arr = false;
                    let all_containers = !members.is_empty()
                        && members.iter().all(|member| {
                            let mt = definitions.target_of(member);
                            match keyword(member, mt, "type").and_then(Value::as_str) {
                                Some("object") => {
                                    has_obj = true;
                                    true
                                }
                                Some("array") => {
                                    has_arr = true;
                                    true
                                }
                                _ => false,
                            }
                        });
                    if all_containers {
                        return self.materialize_shrink(
                            ShrinkKind::ContainerUnion { has_obj, has_arr },
                            depth,
                            in_tag,
                        );
                    }
                    return self.any_value(depth, in_tag);
                }
            }
            let Some(pointer) = node.get("$ref").and_then(Value::as_str) else {
                break;
            };
            if seen.contains(&pointer) {
                break;
            }
            seen.push(pointer);
            let Some(next) = target else {
                break;
            };
            node = next;
        }
        self.any_value(depth, in_tag)
    }

    fn members_named(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Option<Grammar> {
        let mut required: Vec<&str> = Vec::new();
        let mut sorted: Vec<(&String, &Value)> = Vec::new();
        let mut seen_keys: HashSet<&str> = HashSet::new();
        let mut seen_refs: Vec<&str> = Vec::new();
        let mut source = Some(schema);
        for _ in 0..=DEPTH {
            let Some(node) = source else {
                break;
            };
            if let Some(names) = node.get("required").and_then(Value::as_array) {
                required.extend(names.iter().filter_map(Value::as_str));
            }
            if let Some(map) = node.get("properties").and_then(Value::as_object) {
                if std::ptr::eq(node, schema) && map.is_empty() {
                    return None;
                }
                for (key, prop) in map {
                    if seen_keys.insert(key.as_str()) {
                        sorted.push((key, prop));
                    }
                }
            }
            let Some(pointer) = node.get("$ref").and_then(Value::as_str) else {
                break;
            };
            if seen_refs.contains(&pointer) {
                break;
            }
            seen_refs.push(pointer);
            source = definitions.target_of(node);
        }
        if sorted.is_empty() {
            return None;
        }
        let required = Required::from(required);
        sorted.sort_by_cached_key(|(key, _)| key.to_lowercase());
        let flags: Vec<bool> = sorted.iter().map(|(key, _)| required.holds(key)).collect();
        let any_required = flags.iter().any(|&r| r);
        let join_if_fits = |pairs: &[Grammar]| {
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
        };
        let saved_values = walk.values;
        match fit_slots(
            &sorted,
            walk,
            |(key, property), walk| {
                Grammar::Sequence(vec![
                    Grammar::ConstString(format!("{key}:")),
                    self.value(property, definitions, walk),
                ])
            },
            |pair, depth| {
                if let Grammar::Sequence(elements) = pair {
                    elements[1] = self.open_object(depth);
                }
            },
            join_if_fits,
        ) {
            Ok(grammar) => {
                walk.has_required |= any_required;
                Some(grammar)
            }
            Err(mut state) => {
                if any_required {
                    let n = state.grammars.len();
                    let sizes = self.open_sizes();
                    let may_start = flags.iter().position(|&r| r).map_or(n, |at| at + 1);
                    let mult: Vec<usize> = (0..n).map(|i| (i + 1).min(may_start)).collect();
                    let mut val_nodes: Vec<usize> = state
                        .grammars
                        .iter()
                        .map(|pair| match pair {
                            Grammar::Sequence(el) => el[1].nodes(),
                            _ => 0,
                        })
                        .collect();
                    let kinds: Vec<ShrinkKind> = state
                        .grammars
                        .iter()
                        .map(|pair| match pair {
                            Grammar::Sequence(el) => classify(&el[1]),
                            _ => ShrinkKind::Any,
                        })
                        .collect();
                    let weights: Vec<(usize, bool)> = val_nodes
                        .iter()
                        .zip(&flags)
                        .map(|(&vn, &r)| (vn + 2, r))
                        .collect();
                    let mut total_nodes = joined_nodes(&weights);
                    let mut shrunk_depth: Vec<Option<usize>> = vec![None; n];
                    let next_cand = |kind: ShrinkKind, cur: usize| {
                        (0..=walk.open)
                            .rev()
                            .map(|d| (sizes.nodes(kind, d, walk.in_tag), d))
                            .find(|&(c, _)| c < cur)
                    };
                    let mut heap: BinaryHeap<((bool, usize, usize), usize, usize)> = (0..n)
                        .filter_map(|i| {
                            let (cand, depth) = next_cand(kinds[i], val_nodes[i])?;
                            Some(((!state.has_req[i], val_nodes[i] + 2, i), cand, depth))
                        })
                        .collect();
                    while total_nodes > NODES {
                        let Some(((_, _, index), new_vn, depth)) = heap.pop() else {
                            break;
                        };
                        total_nodes -= mult[index] * (val_nodes[index] - new_vn);
                        val_nodes[index] = new_vn;
                        shrunk_depth[index] = Some(depth);
                        state.has_req[index] = false;
                        state.starved[index] = false;
                        walk.values += state.spent[index];
                        state.spent[index] = 0;
                        if let Some((cand, next_depth)) = next_cand(kinds[index], val_nodes[index])
                        {
                            heap.push(((true, val_nodes[index] + 2, index), cand, next_depth));
                        }
                    }
                    if total_nodes <= NODES {
                        let mut max_open = 0usize;
                        for (index, maybe_depth) in shrunk_depth.iter().enumerate() {
                            if let Some(depth) = *maybe_depth {
                                if let Grammar::Sequence(elements) = &mut state.grammars[index] {
                                    elements[1] =
                                        self.materialize_shrink(kinds[index], depth, walk.in_tag);
                                }
                                max_open = max_open.max(depth);
                            }
                        }
                        // Rebuild slots that hit `VALUES` before refunds, required ones first.
                        let mut starved_order: Vec<usize> = (0..n)
                            .filter(|&i| state.starved[i] && shrunk_depth[i].is_none())
                            .collect();
                        starved_order.sort_by_key(|&i| !flags[i]);
                        for index in starved_order {
                            if walk.values == 0 {
                                break;
                            }
                            let (key, property) = sorted[index];
                            let saved_j = (
                                walk.values,
                                walk.used_open,
                                walk.has_required,
                                walk.starved,
                                walk.fallback_open,
                            );
                            walk.used_open = 0;
                            walk.has_required = false;
                            walk.starved = false;
                            walk.fallback_open = false;
                            let rebuilt = Grammar::Sequence(vec![
                                Grammar::ConstString(format!("{key}:")),
                                self.value(property, definitions, walk),
                            ]);
                            let new_vn = match &rebuilt {
                                Grammar::Sequence(el) => el[1].nodes(),
                                _ => 0,
                            };
                            let new_total =
                                total_nodes + mult[index] * new_vn - mult[index] * val_nodes[index];
                            if new_total <= NODES {
                                total_nodes = new_total;
                                val_nodes[index] = new_vn;
                                max_open = max_open.max(walk.used_open);
                                state.has_req[index] = walk.has_required;
                                state.starved[index] = walk.starved;
                                state.grammars[index] = rebuilt;
                            } else {
                                (
                                    walk.values,
                                    walk.used_open,
                                    walk.has_required,
                                    walk.starved,
                                    walk.fallback_open,
                                ) = saved_j;
                            }
                        }
                        walk.used_open = walk.used_open.max(max_open);
                        walk.has_required = true;
                        walk.starved |= state.starved.iter().any(|&s| s);
                        let tagged: Vec<(Grammar, bool)> = state
                            .grammars
                            .into_iter()
                            .zip(&flags)
                            .map(|(pair, &r)| (pair, r))
                            .collect();
                        return Some(joined(&tagged, ","));
                    }
                }
                walk.values = saved_values;
                None
            }
        }
    }

    fn value(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        #[cfg(test)]
        {
            walk.calls += 1;
        }
        walk.fallback_open = false;
        walk.work = walk.work.saturating_sub(1);
        let Some(depth) = walk.depth.checked_sub(1) else {
            return self.any_value(0, walk.in_tag);
        };
        let Some(values) = walk.values.checked_sub(1) else {
            walk.starved = true;
            return self.any_value(0, walk.in_tag);
        };
        let Some(visits) = walk.visits.checked_sub(1) else {
            return self.schema_fallback(schema, definitions, 0, walk.in_tag);
        };
        walk.values = values;
        walk.visits = visits;
        let pointer = schema.get("$ref").and_then(Value::as_str);
        if let Some(pointer) = pointer {
            if walk.expanding.iter().any(|seen| seen == pointer) {
                return self.any_value(0, walk.in_tag);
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
            walk.fallback_open = false;
            return one_of(branches, || self.open_value(walk));
        }
        for union in ["anyOf", "oneOf"] {
            if let Some(members) = keyword(schema, target, union).and_then(Value::as_array) {
                let branches: Vec<Grammar> = members
                    .iter()
                    .map(|member| self.value(member, definitions, walk))
                    .collect();
                walk.fallback_open = false;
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
        let in_tag = walk.in_tag;
        match shape(schema, definitions, || {
            if in_tag {
                self.string_tag()
            } else {
                self.string()
            }
        }) {
            Some(("boolean", _)) => Grammar::Or(vec![
                Grammar::ConstString("true".to_string()),
                Grammar::ConstString("false".to_string()),
            ]),
            Some(("object", _)) => self.object(schema, definitions, walk),
            Some(("array", _)) => self.list(schema, definitions, walk),
            Some(("null", _)) => Grammar::ConstString(self.spelling.null.to_string()),
            Some((_, value)) => value,
            None => self.open_value(walk),
        }
    }

    fn list(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        let target = definitions.target_of(schema);
        let was = walk.in_tag;
        walk.in_tag = true;
        let item = if let Some(items) =
            keyword(schema, target, "items").filter(|items| items.is_object())
        {
            let saved_values = walk.values;
            fit_slots(
                &[items],
                walk,
                |items, walk| self.value(items, definitions, walk),
                |slot, depth| *slot = self.open_object(depth),
                |built| (2 * built[0].nodes() + 6 <= NODES).then(|| built[0].clone()),
            )
            .unwrap_or_else(|_| {
                walk.values = saved_values;
                walk.used_open = walk.used_open.max(walk.open);
                self.schema_fallback(items, definitions, walk.open, true)
            })
        } else {
            self.open_value(walk)
        };
        walk.in_tag = was;
        walk.fallback_open = false;
        Grammar::Tag(Tag::new(
            "[".to_string(),
            Grammar::Optional(Box::new(repeated(item, ","))),
            "]".to_string(),
        ))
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

    fn open_value(&self, walk: &mut Walk) -> Grammar {
        walk.used_open = walk.used_open.max(walk.open);
        self.any_value(walk.open, walk.in_tag)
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

struct FitFailure {
    grammars: Vec<Grammar>,
    spent: Vec<usize>,
    has_req: Vec<bool>,
    starved: Vec<bool>,
}

fn fit_slots<T>(
    items: &[T],
    walk: &mut Walk,
    mut build: impl FnMut(&T, &mut Walk) -> Grammar,
    mut shrink_fallback: impl FnMut(&mut Grammar, usize),
    fits: impl Fn(&[Grammar]) -> Option<Grammar>,
) -> Result<Grammar, FitFailure> {
    let (open, outer_used, outer_req, outer_starved) =
        (walk.open, walk.used_open, walk.has_required, walk.starved);
    let mut grammars = Vec::with_capacity(items.len());
    let mut used = Vec::with_capacity(items.len());
    let mut spent = Vec::with_capacity(items.len());
    let mut has_req = Vec::with_capacity(items.len());
    let mut starved = Vec::with_capacity(items.len());
    let mut fallback = Vec::with_capacity(items.len());
    for item in items {
        let before = walk.values;
        walk.used_open = 0;
        walk.has_required = false;
        walk.starved = false;
        walk.fallback_open = false;
        grammars.push(build(item, walk));
        used.push(walk.used_open);
        spent.push(before.saturating_sub(walk.values));
        has_req.push(walk.has_required);
        starved.push(walk.starved);
        fallback.push(walk.fallback_open);
    }
    let mut depth = open;
    loop {
        if let Some(grammar) = fits(&grammars) {
            walk.open = open;
            walk.used_open = outer_used.max(used.into_iter().max().unwrap_or(0));
            walk.has_required = outer_req || has_req.into_iter().any(|r| r);
            walk.starved = outer_starved || starved.into_iter().any(|s| s);
            walk.fallback_open = false;
            return Ok(grammar);
        }
        let next = used.iter().copied().max().unwrap_or(0).min(depth);
        let Some(shallower) = next.checked_sub(1) else {
            break;
        };
        depth = if walk.work == 0 { 0 } else { shallower };
        walk.open = depth;
        let mut order: Vec<usize> = (0..items.len()).filter(|&i| used[i] > depth).collect();
        order.sort_by_key(|&i| std::cmp::Reverse((grammars[i].nodes(), i)));
        for index in order {
            if fallback[index] {
                shrink_fallback(&mut grammars[index], depth);
                used[index] = depth;
            } else {
                walk.values += spent[index];
                let before = walk.values;
                walk.used_open = 0;
                walk.has_required = false;
                walk.starved = false;
                walk.fallback_open = false;
                grammars[index] = build(&items[index], walk);
                used[index] = walk.used_open;
                spent[index] = before.saturating_sub(walk.values);
                has_req[index] = walk.has_required;
                starved[index] = walk.starved;
                fallback[index] = walk.fallback_open;
            }
            if let Some(grammar) = fits(&grammars) {
                walk.open = open;
                walk.used_open = outer_used.max(used.into_iter().max().unwrap_or(0));
                walk.has_required = outer_req || has_req.into_iter().any(|r| r);
                walk.starved = outer_starved || starved.into_iter().any(|s| s);
                walk.fallback_open = false;
                return Ok(grammar);
            }
        }
    }
    walk.open = open;
    walk.used_open = outer_used;
    walk.has_required = outer_req;
    walk.starved = outer_starved;
    walk.fallback_open = false;
    Err(FitFailure {
        grammars,
        spent,
        has_req,
        starved,
    })
}

fn classify(value: &Grammar) -> ShrinkKind {
    let is_obj = |g: &Grammar| match g {
        Grammar::Sequence(el) => {
            matches!(el.first(), Some(Grammar::ConstString(s)) if s == "{")
                && matches!(el.last(), Some(Grammar::ConstString(s)) if s == "}")
        }
        Grammar::Tag(tag) => tag.begin == "{",
        _ => false,
    };
    let is_arr = |g: &Grammar| matches!(g, Grammar::Tag(tag) if tag.begin == "[");
    if is_obj(value) {
        return ShrinkKind::Object;
    }
    if is_arr(value) {
        return ShrinkKind::Array;
    }
    if let Grammar::Or(branches) = value {
        let mut has_obj = false;
        let mut has_arr = false;
        let all_containers = !branches.is_empty()
            && branches.iter().all(|b| {
                if is_obj(b) {
                    has_obj = true;
                    true
                } else if is_arr(b) {
                    has_arr = true;
                    true
                } else {
                    false
                }
            });
        if all_containers {
            return ShrinkKind::ContainerUnion { has_obj, has_arr };
        }
    }
    ShrinkKind::Any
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

    fn text_tag() -> Value {
        value!({
            "type": "tag",
            "begin": "<|\"|>",
            "content": {"type": "any_text", "excludes": ["<|\"|>", "<tool_call|>"]},
            "end": "<|\"|>",
        })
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
        let extra = untyped_with(&string, "None", OPEN_DEPTH);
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
                value!({
                    "type": "tag",
                    "begin": "[",
                    "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                        text_tag(),
                        {"type": "star", "content": then(text_tag())},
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
                    list_of(text_tag()),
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
        assert!(walk.values == 0 || walk.visits == 0, "the budget is spent");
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
            walk.visits,
            VISITS - 110,
            "the values are walked before the cap is read"
        );
        assert_eq!(walk.values, VALUES);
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
        assert_eq!(
            ends.value(&value!({"type": []}), definitions, &mut Walk::new())
                .to_json(),
            untyped()
        );
        assert_eq!(
            ends.value(&value!({"anyOf": []}), definitions, &mut Walk::new())
                .to_json(),
            untyped()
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
    fn open_values_shrink_before_an_object_loses_its_names_and_lists_stay_within_the_cap() {
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        let members = |schema: &Value, open: usize| {
            let mut walk = Walk::new();
            walk.open = open;
            ends.members(schema, Definitions::of(schema), &mut walk)
        };
        let object = |count: usize, property: &Value| {
            let properties: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("k{at:02}"), property.clone()))
                .collect();
            value!({"type": "object", "properties": properties})
        };
        let open = value!({"type": "object"});

        // An HTTP tool with four open objects shrinks open depth rather than dropping `url`.
        let http = value!({
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST"]},
                "headers": open,
                "params": open,
                "cookies": open,
                "auth": open,
            },
        });
        let http_grammar = members(&http, OPEN_DEPTH);
        assert!(
            http_grammar.nodes() <= NODES,
            "{} nodes",
            http_grammar.nodes()
        );
        assert_eq!(http_grammar.to_json()["type"], "or");
        assert!(http_grammar.to_json().to_string().contains("\"url:\""));
        let five_open = object(5, &open);
        assert!(members(&five_open, OPEN_DEPTH).nodes() <= NODES);
        let after_shrunk = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {"a": five_open, "b": {}},
        });
        assert_eq!(
            members(&after_shrunk, OPEN_DEPTH).to_json()["elements"][1]["elements"][1]["elements"]
                [1],
            untyped()
        );

        let list_then_string = value!({
            "type": "object",
            "required": ["a", "b", "c"],
            "properties": {
                "a": {"type": "array", "items": {"type": "string"}},
                "b": {"type": "object"},
                "c": {"type": "string"},
            },
        });
        assert_eq!(
            members(&list_then_string, OPEN_DEPTH).to_json()["elements"][2]["elements"][1]
                ["elements"][1],
            text()
        );

        // Nine open objects fit without falling back to `any_pairs`.
        let nine = object(9, &open);
        let nine_grammar = members(&nine, OPEN_DEPTH);
        assert!(nine_grammar.nodes() <= NODES);
        assert!(nine_grammar.to_json().to_string().contains("\"k08:\""));

        // A required list of objects with three open members keeps `rows` required.
        let rows = value!({
            "type": "object",
            "required": ["rows"],
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"a": open, "b": open, "c": open},
                    },
                },
            },
        });
        let rows_grammar = members(&rows, OPEN_DEPTH);
        assert!(rows_grammar.nodes() <= NODES);
        assert!(rows_grammar.to_json().to_string().contains("\"rows:\""));

        // A required list whose repeated item exceeds `NODES` falls back locally so `rows` stays
        // required instead of falling back the enclosing object to `any_pairs`.
        let list_item = object(20, &value!({"type": "array", "items": {"type": "string"}}));
        let repeated_rows = value!({
            "type": "object",
            "required": ["rows"],
            "properties": {"rows": {"type": "array", "items": list_item}},
        });
        let mut row_walk = Walk::new();
        assert!(
            ends.value(
                &repeated_rows["properties"]["rows"],
                Definitions::of(&repeated_rows),
                &mut row_walk
            )
            .nodes()
                <= NODES
        );
        assert_eq!(row_walk.values, VALUES - 1);
        let repeated_grammar = members(&repeated_rows, OPEN_DEPTH);
        assert!(repeated_grammar.nodes() <= NODES);
        assert!(repeated_grammar.to_json().to_string().contains("\"rows:\""));

        // Overflowing list-heavy children fall back locally to `any_pairs` so required siblings
        // stay required, already-open lists do not drain sibling `WORK`, and required `rows` stays
        // open to object items rather than collapsing to scalars.
        let three_strings = value!({
            "type": "object",
            "properties": {"x": {"type": "string"}, "y": {"type": "string"}, "z": {"type": "string"}},
        });
        let fifteen_lists: serde_json::Map<String, Value> = (0..15)
            .map(|at| {
                (
                    format!("l{at:02}"),
                    value!({"type": "array", "items": three_strings}),
                )
            })
            .collect();
        let list_child = value!({"type": "object", "properties": fifteen_lists});
        let two_children = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {"a": list_child, "b": list_child},
        });
        let open_pair = value!({"type": "sequence", "elements": [
            {"type": "regex", "pattern": KEY},
            {"type": "const_string", "value": ":"},
            untyped_in(&text(), "null", OPEN_DEPTH, true),
        ]});
        let open_obj = value!({
            "type": "tag",
            "begin": "{",
            "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                open_pair,
                {"type": "star", "content": then(open_pair)},
            ]}},
            "end": "}",
        });
        assert_eq!(
            members(&two_children, OPEN_DEPTH).to_json(),
            value!({"type": "sequence", "elements": [
                pair("a", open_obj.clone()),
                then(pair("b", open_obj.clone())),
            ]})
        );

        let sixty_open_lists = object(60, &value!({"type": "array", "items": {}}));
        let seven_untyped: serde_json::Map<String, Value> =
            (0..7).map(|at| (format!("x{at}"), value!({}))).collect();
        let sibling_b = value!({"type": "object", "properties": seven_untyped});
        let beside_open_lists = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {"a": sixty_open_lists, "b": sibling_b},
        });
        let mut beside_walk = Walk::new();
        let beside_grammar = ends.members(
            &beside_open_lists,
            Definitions::of(&beside_open_lists),
            &mut beside_walk,
        );
        assert!(beside_walk.work > 0);
        let beside_b =
            &beside_grammar.to_json()["elements"][1]["elements"][1]["elements"][1]["elements"][1];
        assert_eq!(
            beside_b["content"]["elements"][0]["elements"][0]["elements"][1]["elements"]
                .as_array()
                .expect("x0 choices")
                .len(),
            4
        );

        let mut nine_and_rows: serde_json::Map<String, Value> = (0..9)
            .map(|at| {
                (
                    format!("a{at}"),
                    value!({"type": "array", "items": three_strings}),
                )
            })
            .collect();
        nine_and_rows.insert(
            "rows".to_string(),
            value!({
                "type": "array",
                "minItems": 1,
                "items": {"type": "object", "additionalProperties": false},
            }),
        );
        let required_rows = value!({
            "type": "object",
            "required": ["rows"],
            "properties": nine_and_rows,
        });
        let required_rows_grammar = members(&required_rows, OPEN_DEPTH);
        assert!(required_rows_grammar.nodes() <= NODES);
        let required_rows_json = required_rows_grammar.to_json();
        assert_eq!(required_rows_json["type"], "or");
        assert_eq!(
            required_rows_json["elements"][9]["elements"][0]["elements"][0]["value"],
            "rows:"
        );
        assert_eq!(
            required_rows_json["elements"][9]["elements"][0]["elements"][1]["content"]["content"]
                ["elements"][0]["begin"],
            "{"
        );
        assert_eq!(
            required_rows_json["elements"][8]["elements"][0]["elements"][1]["begin"],
            "["
        );

        let eight_lists: serde_json::Map<String, Value> = (0..8)
            .map(|at| {
                (
                    format!("l{at:02}"),
                    value!({"type": "array", "items": three_strings}),
                )
            })
            .collect();
        let eight_child = value!({"type": "object", "properties": eight_lists});
        let two_eight = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {"a": eight_child, "b": eight_child},
        });
        let mut eight_walk = Walk::new();
        let eight_grammar = ends.members(&two_eight, Definitions::of(&two_eight), &mut eight_walk);
        assert!(eight_grammar.nodes() <= NODES);
        assert_eq!(eight_walk.values, VALUES - 41);
        assert_eq!(eight_walk.used_open, OPEN_DEPTH);
        let eight_json = eight_grammar.to_json();
        assert_eq!(eight_json["type"], "sequence");
        assert_eq!(eight_json["elements"][0]["elements"][0]["value"], "a:");
        assert_eq!(
            eight_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "b:"
        );
        assert_eq!(
            eight_json["elements"][1]["elements"][1]["elements"][1],
            open_obj
        );

        let union_heavy = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"anyOf": [eight_child, {"type": "null"}]},
                "b": {"anyOf": [eight_child, {"type": "null"}]},
            },
        });
        let union_grammar = members(&union_heavy, OPEN_DEPTH);
        assert!(union_grammar.nodes() <= NODES);
        assert_eq!(
            union_grammar.to_json()["elements"][1]["elements"][1]["elements"][1],
            untyped()
        );

        let fifty_one_lists: serde_json::Map<String, Value> = (0..51)
            .map(|at| {
                (
                    format!("l{at:02}"),
                    value!({"type": "array", "items": three_strings}),
                )
            })
            .collect();
        let sibling_after_overflow = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "object", "properties": fifty_one_lists},
                "b": {"type": "object", "properties": {"k": {"type": "string"}}},
            },
        });
        let overflow_json = members(&sibling_after_overflow, OPEN_DEPTH).to_json();
        assert_eq!(overflow_json["type"], "sequence");
        assert_eq!(overflow_json["elements"][0]["elements"][1], open_obj);
        assert_eq!(
            overflow_json["elements"][1]["elements"][1]["elements"][1]["elements"][0]["value"],
            "{"
        );
        assert!(
            overflow_json["elements"][1]["elements"][1]
                .to_string()
                .contains("\"k:\""),
            "{overflow_json}"
        );

        // Four/five nested open-value children shrink progressively to depth 1 and depth 0.
        let mut child_props = serde_json::Map::new();
        let mut child_req = Vec::new();
        for i in 0..8 {
            let k = format!("s{i}");
            child_props.insert(k.clone(), value!({"type": "string"}));
            child_req.push(k);
        }
        for i in 0..8 {
            child_props.insert(format!("z{i}"), open.clone());
        }
        let child = value!({"type": "object", "required": child_req, "properties": child_props});
        let four = value!({
            "type": "object",
            "required": ["a", "b", "c", "d"],
            "properties": {"a": child, "b": child, "c": child, "d": child},
        });
        assert_eq!(members(&four, OPEN_DEPTH), members(&four, 1));
        let six = value!({
            "type": "object",
            "required": ["a", "b", "c", "d", "e", "f"],
            "properties": {"a": child, "b": child, "c": child, "d": child, "e": child, "f": child},
        });
        let six_grammar = members(&six, OPEN_DEPTH);
        assert!(six_grammar.nodes() <= NODES);
        assert!(six_grammar.to_json().to_string().contains("\"f:\""));

        // 251-value schema with a retrying sibling: restoring `VALUES` keeps `z_nested`'s `id`.
        let mut s_props = serde_json::Map::new();
        let mut s_req = Vec::new();
        let mut r23_props = serde_json::Map::new();
        let mut r23_names = Vec::new();
        for j in 0..23 {
            let name = format!("f{j:02}");
            r23_props.insert(name.clone(), value!({"type": "string"}));
            r23_names.push(name);
        }
        let r23 = value!({"type": "object", "required": r23_names, "properties": r23_props});
        for i in 0..10 {
            let k = format!("s{i:02}");
            s_props.insert(k.clone(), r23.clone());
            s_req.push(k);
        }
        let mut z_props: serde_json::Map<String, Value> =
            (0..6).map(|at| (format!("a{at}"), open.clone())).collect();
        z_props.insert("host".to_string(), value!({"type": "string"}));
        z_props.insert(
            "z_nested".to_string(),
            value!({
                "type": "object",
                "required": ["id"],
                "properties": {"id": {"type": "integer"}, "extra": open},
            }),
        );
        s_props.insert(
            "z_cfg".to_string(),
            value!({"type": "object", "required": ["host", "z_nested"], "properties": z_props}),
        );
        s_req.push("z_cfg".to_string());
        let starve = value!({"type": "object", "required": s_req, "properties": s_props});
        let starve_written = members(&starve, OPEN_DEPTH).to_json().to_string();
        assert!(starve_written.contains("\"id:\""), "{starve_written}");

        // Past `WORK`, deep retries drop straight to depth 0 so walk calls stay bounded.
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
        assert!(chain_grammar.to_json().to_string().contains("\"next:\""));
        assert!(walk.calls < 800, "walked {} values", walk.calls);

        // A non-refundable `VISITS` cap bounds repeated list fallbacks across nested `$defs`.
        let b_props = object(20, &value!({"type": "array", "items": {"type": "string"}}));
        let a_props: serde_json::Map<String, Value> = (0..150)
            .map(|at| {
                (
                    format!("b{at:03}"),
                    value!({"type": "array", "items": {"$ref": "#/$defs/B"}}),
                )
            })
            .collect();
        let a_req: Vec<String> = (0..150).map(|at| format!("b{at:03}")).collect();
        let r_props: serde_json::Map<String, Value> = (0..5)
            .map(|at| {
                (
                    format!("a{at:02}"),
                    value!({"type": "array", "items": {"$ref": "#/$defs/A"}}),
                )
            })
            .collect();
        let r_req: Vec<String> = (0..5).map(|at| format!("a{at:02}")).collect();
        let nested_lists = value!({
            "$defs": {
                "A": {"type": "object", "properties": a_props, "required": a_req},
                "B": b_props,
            },
            "type": "object",
            "properties": r_props,
            "required": r_req,
        });
        let mut visits_walk = Walk::new();
        let nested_grammar = ends.members(
            &nested_lists,
            Definitions::of(&nested_lists),
            &mut visits_walk,
        );
        assert_eq!(visits_walk.visits, 0);
        assert!(
            visits_walk.calls <= 4_300,
            "walked {} values",
            visits_walk.calls
        );
        let nested_json = nested_grammar.to_json();
        assert_eq!(nested_json["type"], "sequence");
        assert_eq!(nested_json["elements"][0]["elements"][1]["begin"], "[");
        for at in 1..5 {
            assert_eq!(
                nested_json["elements"][at]["elements"][1]["elements"][1]["begin"], "[",
                "required array a{at:02} stays an array after VISITS exhaustion"
            );
        }

        // A `$ref` wrapper unions its `required` list with its target chain before fitting.
        let k23: serde_json::Map<String, Value> = (0..23)
            .map(|at| {
                (
                    format!("k{at:02}"),
                    value!({"type": "array", "items": {"type": "string"}}),
                )
            })
            .collect();
        let ref_required = value!({
            "$defs": {"F": {"type": "object", "properties": k23, "required": ["k00"]}},
            "type": "object",
            "required": ["payload"],
            "properties": {
                "filters": {"$ref": "#/$defs/F", "required": ["k22"]},
                "payload": {
                    "type": "object",
                    "required": ["x"],
                    "properties": {
                        "x": {
                            "type": "object",
                            "required": ["y"],
                            "properties": {"y": {"type": "array", "items": {"type": "string"}}},
                        }
                    },
                },
            },
        });
        let ref_req_grammar = members(&ref_required, OPEN_DEPTH);
        assert!(ref_req_grammar.nodes() <= NODES);
        let ref_req_json = ref_req_grammar.to_json();
        assert_eq!(ref_req_json["type"], "or");
        assert_eq!(
            ref_req_json["elements"][1]["elements"][0]["elements"][0]["value"],
            "payload:"
        );
        let filters_body =
            &ref_req_json["elements"][0]["elements"][0]["elements"][1]["elements"][1];
        assert_eq!(filters_body["type"], "sequence");
        assert_eq!(filters_body["elements"][0]["elements"][0]["value"], "k00:");
        assert_eq!(filters_body["elements"][22]["type"], "sequence");
        assert_eq!(
            filters_body["elements"][22]["elements"][1]["elements"][0]["value"],
            "k22:"
        );

        let two_hop_req = value!({
            "$defs": {
                "Mid": {
                    "$ref": "#/$defs/Leaf",
                    "type": "object",
                    "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                },
                "Leaf": {"required": ["a"]},
            },
            "$ref": "#/$defs/Mid",
            "required": ["b"],
        });
        assert_eq!(
            members(&two_hop_req, OPEN_DEPTH).to_json(),
            value!({"type": "sequence", "elements": [pair("a", text()), then(pair("b", text()))]})
        );

        let mid32: serde_json::Map<String, Value> = (0..32)
            .map(|at| (format!("k{at:02}"), value!({"type": "boolean"})))
            .collect();
        let two_hop_leaf_prop = value!({
            "$defs": {
                "Mid": {
                    "$ref": "#/$defs/Leaf",
                    "type": "object",
                    "properties": mid32,
                    "required": ["k00"],
                },
                "Leaf": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                },
            },
            "$ref": "#/$defs/Mid",
            "required": ["k31"],
        });
        let leaf_prop_json = members(&two_hop_leaf_prop, OPEN_DEPTH).to_json();
        assert_eq!(leaf_prop_json["type"], "sequence");
        assert_eq!(leaf_prop_json["elements"][0]["elements"][0]["value"], "id:");
        assert_eq!(leaf_prop_json["elements"][1]["type"], "sequence");
        assert_eq!(
            leaf_prop_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "k00:"
        );
        assert_eq!(leaf_prop_json["elements"][32]["type"], "sequence");
        assert_eq!(
            leaf_prop_json["elements"][32]["elements"][1]["elements"][0]["value"],
            "k31:"
        );

        // Incremental O(1) shrink handles 256 refs to a 40-string enum without quadratic work.
        let enum40: Vec<String> = (0..40).map(|i| format!("v{i:02}")).collect();
        let ref256_props: serde_json::Map<String, Value> = (0..256)
            .map(|i| (format!("p{i:03}"), value!({"$ref": "#/$defs/E"})))
            .collect();
        let ref256_req: Vec<String> = (0..256).map(|i| format!("p{i:03}")).collect();
        let ref256 = value!({
            "$defs": {"E": {"type": "string", "enum": enum40}},
            "type": "object",
            "properties": ref256_props,
            "required": ref256_req,
        });
        let ref256_grammar = members(&ref256, OPEN_DEPTH);
        assert!(ref256_grammar.nodes() <= NODES);
        assert_eq!(ref256_grammar.to_json()["type"], "sequence");

        // Shrinking prefers optional-only `a` over `b` which enforces a required `payload.x.y`.
        let mut b_req_props: serde_json::Map<String, Value> = (0..25)
            .map(|i| (format!("k{i:02}"), value!({"type": "string"})))
            .collect();
        b_req_props.insert(
            "payload".to_string(),
            value!({
                "type": "object",
                "required": ["x"],
                "properties": {
                    "x": {
                        "type": "object",
                        "required": ["y"],
                        "properties": {"y": {"type": "array", "items": {"type": "string"}}},
                    }
                },
            }),
        );
        let pref_opt_shrink = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": object(16, &open),
                "b": {"type": "object", "required": ["payload"], "properties": b_req_props.clone()},
            },
        });
        let pref_grammar = members(&pref_opt_shrink, OPEN_DEPTH);
        assert!(pref_grammar.nodes() <= NODES);
        let pref_json = pref_grammar.to_json();
        assert_eq!(pref_json["elements"][0]["elements"][1], open_obj);
        assert!(
            pref_json["elements"][1]
                .to_string()
                .contains("\"payload:\""),
            "b keeps mandatory payload: {pref_json}"
        );
        let pref_nested_req = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": object(16, &open),
                "b": {"type": "object", "properties": b_req_props},
            },
        });
        let pref_nested_json = members(&pref_nested_req, OPEN_DEPTH).to_json();
        assert_eq!(pref_nested_json["elements"][0]["elements"][1], open_obj);
        assert!(pref_nested_json["elements"][1]
            .to_string()
            .contains("\"payload:\""));

        // Shrinking `a` and refunding `VALUES` rebuilds starved required string array `b`.
        let mut heavy_a_props = serde_json::Map::new();
        let mut heavy_a_req = Vec::new();
        for i in 0..239 {
            let k = format!("b{i:03}");
            heavy_a_props.insert(k.clone(), value!({"type": "boolean"}));
            heavy_a_req.push(k);
        }
        for i in 0..15 {
            heavy_a_props.insert(format!("o{i:02}"), open.clone());
        }
        let rebuild_starved = value!({
            "type": "object",
            "required": ["b"],
            "properties": {
                "a": {
                    "type": "array",
                    "items": {"type": "object", "required": heavy_a_req, "properties": heavy_a_props},
                },
                "b": {"type": "array", "items": {"type": "string"}},
            },
        });
        let rebuilt_grammar = members(&rebuild_starved, OPEN_DEPTH);
        assert!(rebuilt_grammar.nodes() <= NODES);
        let rebuilt_json = rebuilt_grammar.to_json();
        assert_eq!(rebuilt_json["type"], "or");
        assert_eq!(
            rebuilt_json["elements"][1]["elements"][0]["elements"][1]["begin"],
            "["
        );
        let mut exact_a_props = serde_json::Map::new();
        let mut exact_a_req = Vec::new();
        for i in 0..254 {
            let k = format!("e{i:03}");
            let en = if i < 250 {
                value!({"type": "string", "enum": ["a", "b", "c"]})
            } else {
                value!({"type": "string", "enum": ["a", "b", "c", "d"]})
            };
            exact_a_props.insert(k.clone(), en);
            exact_a_req.push(k);
        }
        let rebuild_starved_exact = value!({
            "type": "object",
            "required": ["b"],
            "properties": {
                "a": {
                    "type": "array",
                    "items": {"type": "object", "required": exact_a_req, "properties": exact_a_props},
                },
                "b": {"type": "array", "items": {"type": "string"}},
            },
        });
        let exact_rebuilt = members(&rebuild_starved_exact, OPEN_DEPTH);
        assert!(exact_rebuilt.nodes() <= NODES);
        assert_eq!(
            exact_rebuilt.to_json()["elements"][1]["elements"][0]["elements"][1]["begin"],
            "["
        );

        // Shrinking a container-only `anyOf` keeps both `{...}` and `[...]` branches instead of scalars.
        let enum8: Vec<String> = (0..8).map(|i| format!("e{i}")).collect();
        let mut cu_props: serde_json::Map<String, Value> = (0..21)
            .map(|i| {
                (
                    format!("a{i:02}"),
                    value!({"type": "string", "enum": enum8}),
                )
            })
            .collect();
        cu_props.insert(
            "z".to_string(),
            value!({
                "anyOf": [
                    {"type": "array", "items": {"type": "integer"}},
                    object(16, &open),
                ]
            }),
        );
        let container_union = value!({
            "type": "object",
            "required": ["z"],
            "properties": cu_props,
        });
        let cu_grammar = members(&container_union, OPEN_DEPTH);
        assert!(cu_grammar.nodes() <= NODES);
        let cu_z = &cu_grammar.to_json()["elements"][21]["elements"][0]["elements"][1];
        assert_eq!(cu_z["type"], "or");
        assert_eq!(cu_z["elements"][0]["begin"], "{");
        assert_eq!(cu_z["elements"][1]["begin"], "[");

        // An oversized repeated object item in `list()` falls back to an open object, never scalars.
        let mut rows17_props: serde_json::Map<String, Value> = (0..23)
            .map(|i| (format!("a{i:02}"), value!({"type": "string"})))
            .collect();
        rows17_props.insert(
            "rows".to_string(),
            value!({"type": "array", "minItems": 1, "items": object(17, &open)}),
        );
        let rows17 = value!({
            "type": "object",
            "required": ["rows"],
            "properties": rows17_props,
        });
        let rows17_grammar = members(&rows17, OPEN_DEPTH);
        assert!(rows17_grammar.nodes() <= NODES);
        let rows17_json = rows17_grammar.to_json();
        assert_eq!(rows17_json["type"], "or");
        assert_eq!(
            rows17_json["elements"][23]["elements"][0]["elements"][1]["content"]["content"]
                ["elements"][0]["begin"],
            "{"
        );

        // Depth-independent fallback child `z` shrinks in O(1) without burning `WORK` for sibling `b`.
        let nine_strings: serde_json::Map<String, Value> = (0..9)
            .map(|i| (format!("n{i}"), value!({"type": "string"})))
            .collect();
        let z_lists: serde_json::Map<String, Value> = (0..15)
            .map(|i| {
                (
                    format!("l{i:02}"),
                    value!({"type": "array", "items": {"type": "object", "properties": nine_strings}}),
                )
            })
            .collect();
        let mut a21_props: serde_json::Map<String, Value> = (0..21)
            .map(|i| (format!("s{i:02}"), value!({"type": "string"})))
            .collect();
        a21_props.insert(
            "z".to_string(),
            value!({"type": "object", "properties": z_lists}),
        );
        let fallback_work = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "object", "properties": a21_props},
                "b": sibling_b,
            },
        });
        let mut fw_walk = Walk::new();
        let fw_grammar = ends.members(
            &fallback_work,
            Definitions::of(&fallback_work),
            &mut fw_walk,
        );
        assert!(fw_walk.work > 0);
        assert!(fw_grammar.nodes() <= NODES);
        let fw_b =
            &fw_grammar.to_json()["elements"][1]["elements"][1]["elements"][1]["elements"][1];
        assert_eq!(
            fw_b["content"]["elements"][0]["elements"][0]["elements"][1]["elements"]
                .as_array()
                .expect("x0 choices")
                .len(),
            4
        );

        // Propertyless objects with `allOf`, `patternProperties`, or `$ref + properties: {}` keep
        // the open `any_pairs` fallback so no valid key or pattern regresses from `main`.
        for propertyless in [
            value!({"type": "object", "allOf": [{"properties": {"x": {"type": "integer"}}}], "additionalProperties": false}),
            value!({"type": "object", "patternProperties": {"^a{0}b{0,2}$": {"type": "integer"}}, "additionalProperties": false}),
            value!({"type": "object", "patternProperties": {"^.*$": {"type": "integer"}}, "additionalProperties": false}),
            value!({
                "$ref": "#/$defs/T",
                "properties": {},
                "patternProperties": {"^tag$": {"type": "boolean"}},
                "required": ["tag"],
                "additionalProperties": false,
                "$defs": {"T": {"type": "object", "properties": {"id": {"type": "integer"}}}},
            }),
        ] {
            assert_eq!(
                members(&propertyless, OPEN_DEPTH).to_json(),
                any_pairs(),
                "{propertyless}"
            );
        }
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

        let mut arrays = value!({"type": "string"});
        for _ in 0..10 {
            arrays = value!({"type": "array", "items": arrays});
        }
        let array_written = serde_json::to_string(
            &ends
                .value(&arrays, Definitions::of(&arrays), &mut Walk::new())
                .to_json(),
        )
        .expect("JSON");
        assert!(
            array_written.contains(
                &serde_json::to_string(&untyped_in(&text(), "null", 0, true)).expect("JSON")
            ),
            "{array_written}"
        );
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
