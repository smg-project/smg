//! Gemma's calls, written from the table's markers as Gemma 4's `format_argument` macro writes
//! them; open objects, open lists and untyped values admit nested containers to [`OPEN_DEPTH`]
//! levels, fewer where the object around them would pass `NODES`, before falling back to a string
//! or a bare literal, since structural tags cannot recurse.

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    repeated,
    schema::{joined, joined_nodes, keyword, shape, Definitions, Required, NODES},
    values::compiles,
    CallMarkers, Count, Grammar, Tag,
};
use crate::gemma::Spelling;

const LITERALS: &str = r"-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?|true|false";
const KEY_STAR: &str = r"[^:,{}\[\]<]*";
const KEY: &str = r"[^:,{}\[\]<]+";
const PATTERN_KEY: &str = r"[^:,{}\[\]<\s]+";
const SPACES: &str = "\t\n\u{b}\u{c}\r \u{85}\u{a0}\u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\
    \u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{2028}\u{2029}\u{202f}\
    \u{205f}\u{3000}";
const MAX_PATTERN_DEPTH: usize = 32;
const APPLICATORS: [&str; 7] = [
    "allOf",
    "anyOf",
    "oneOf",
    "if",
    "then",
    "else",
    "dependentSchemas",
];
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

struct Walk {
    expanding: Vec<String>,
    depth: usize,
    values: usize,
    work: usize,
    open: usize,
    used_open: usize,
    used_map: bool,
    flat_maps: bool,
    used_list: bool,
    flat_lists: bool,
    in_tag: bool,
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
            open: OPEN_DEPTH,
            used_open: 0,
            used_map: false,
            flat_maps: false,
            used_list: false,
            flat_lists: false,
            in_tag: false,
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
    /// object takes any pairs only when no level fits. Without named members, a closed object is
    /// empty and a map follows its key patterns and `additionalProperties` within [`NODES`].
    fn members(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        let target = definitions.target_of(schema);
        let Some(properties) = nonempty_object(schema, target, "properties") else {
            return self.unlisted_members(schema, target, definitions, walk);
        };
        let required: Vec<&str> = [Some(schema), target]
            .into_iter()
            .flatten()
            .filter_map(|node| node.get("required").and_then(Value::as_array))
            .flat_map(|names| names.iter().filter_map(Value::as_str))
            .collect();
        let required = Required::from(required);
        let mut sorted: Vec<(&String, &Value)> = properties.iter().collect();
        sorted.sort_by_cached_key(|(key, _)| key.to_lowercase());
        let flags: Vec<bool> = sorted.iter().map(|(key, _)| required.holds(key)).collect();
        let (before_values, outer_map, outer_list) = (walk.values, walk.used_map, walk.used_list);
        walk.used_map = false;
        walk.used_list = false;
        let check = |pairs: &[Grammar]| {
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
        let mut pairs = fit_slots(
            &sorted,
            walk,
            |(key, property), walk| {
                Grammar::Sequence(vec![
                    Grammar::ConstString(format!("{key}:")),
                    self.value(property, definitions, walk),
                ])
            },
            check,
        );
        let retry = |walk: &mut Walk, flat_maps: bool, flat_lists: bool| {
            let (saved_maps, saved_lists) = (walk.flat_maps, walk.flat_lists);
            walk.values = before_values;
            walk.flat_maps |= flat_maps;
            walk.flat_lists |= flat_lists;
            let retried = fit_slots(
                &sorted,
                walk,
                |(key, property), walk| {
                    Grammar::Sequence(vec![
                        Grammar::ConstString(format!("{key}:")),
                        self.value(property, definitions, walk),
                    ])
                },
                check,
            );
            (walk.flat_maps, walk.flat_lists) = (saved_maps, saved_lists);
            retried
        };
        if pairs.is_none() && walk.used_map && !walk.flat_maps {
            pairs = retry(walk, true, false);
        }
        if pairs.is_none() && walk.used_list && !walk.flat_lists {
            pairs = retry(walk, true, true);
        }
        walk.used_map |= outer_map;
        walk.used_list |= outer_list;
        pairs.unwrap_or_else(|| any_pairs(self.open_value(walk)))
    }

    fn unlisted_members(
        &self,
        schema: &Value,
        target: Option<&Value>,
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Grammar {
        const OPEN_PAIR_MIN: usize = 9;
        let extra = keyword(schema, target, "additionalProperties");
        let is_open_schema = |value: &Value| {
            value == &Value::Bool(true) || value.as_object().is_some_and(serde_json::Map::is_empty)
        };
        let extra_min = match extra {
            Some(Value::Bool(false)) => 0,
            Some(values) if values.is_object() && !is_open_schema(values) => 4,
            _ => OPEN_PAIR_MIN,
        };
        let open_extra = extra_min == OPEN_PAIR_MIN;
        let mut rules: Vec<(String, Option<&Value>)> = Vec::new();
        let mut min_sum = extra_min;
        if let Some(patterns) = nonempty_object(schema, target, "patternProperties") {
            for (pattern, value) in patterns {
                let rule_schema = if is_open_schema(value) {
                    if open_extra {
                        continue;
                    }
                    None
                } else if value.is_object() {
                    Some(value)
                } else {
                    continue;
                };
                // At depth 0 an open pair is 9 nodes (1+1+1+6) and a typed pair is at least 4.
                min_sum += if rule_schema.is_none() {
                    OPEN_PAIR_MIN
                } else {
                    4
                };
                if (extra_min > 0 || !rules.is_empty()) && 2 * (1 + min_sum) + 5 > NODES {
                    return any_pairs(self.open_value(walk));
                }
                rules.push((pattern_key(pattern), rule_schema));
            }
        }
        match extra {
            Some(Value::Bool(false)) => {
                if !rules.is_empty() {
                    self.map_members(&rules, definitions, walk)
                } else if applicators_declare_members(
                    schema,
                    target,
                    definitions,
                    DEPTH,
                    &mut VALUES.clone(),
                    &mut target.map(|t| t as *const Value).into_iter().collect(),
                ) {
                    any_pairs(self.open_value(walk))
                } else {
                    Grammar::ConstString(String::new())
                }
            }
            Some(values) if values.is_object() && !is_open_schema(values) => {
                rules.push((KEY.to_string(), Some(values)));
                self.map_members(&rules, definitions, walk)
            }
            _ => {
                if rules.is_empty() {
                    any_pairs(self.open_value(walk))
                } else {
                    rules.push((KEY.to_string(), None));
                    self.map_members(&rules, definitions, walk)
                }
            }
        }
    }

    fn map_members(
        &self,
        rules: &[(String, Option<&Value>)],
        definitions: Definitions<'_>,
        walk: &mut Walk,
    ) -> Grammar {
        if walk.flat_maps {
            return any_pairs(self.open_value(walk));
        }
        let saved_values = walk.values;
        let map = fit_slots(
            rules,
            walk,
            |(key, schema), walk| {
                let value = match schema {
                    Some(schema) => self.value(schema, definitions, walk),
                    None => {
                        walk.work = walk.work.saturating_sub(1);
                        self.open_value(walk)
                    }
                };
                Grammar::Sequence(vec![
                    Grammar::Regex(key.clone()),
                    Grammar::ConstString(":".to_string()),
                    value,
                ])
            },
            |pairs| {
                let nodes = match pairs.len() {
                    1 => pairs[0].nodes(),
                    _ => 1 + pairs.iter().map(Grammar::nodes).sum::<usize>(),
                };
                (2 * nodes + 5 <= NODES).then(|| {
                    let one = match pairs.len() {
                        1 => pairs[0].clone(),
                        _ => Grammar::Or(pairs.to_vec()),
                    };
                    Grammar::Optional(Box::new(repeated(one, ",")))
                })
            },
        );
        if let Some(grammar) = map {
            walk.used_map = true;
            grammar
        } else {
            walk.values = saved_values;
            any_pairs(self.open_value(walk))
        }
    }

    fn value(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        #[cfg(test)]
        {
            walk.calls += 1;
        }
        walk.work = walk.work.saturating_sub(1);
        let (Some(depth), Some(values)) = (walk.depth.checked_sub(1), walk.values.checked_sub(1))
        else {
            return self.any_value(0, walk.in_tag);
        };
        walk.values = values;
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
        let was = walk.in_tag;
        walk.in_tag = true;
        let item = if walk.flat_lists {
            self.open_value(walk)
        } else if let Some(items) =
            keyword(schema, target, "items").filter(|items| items.is_object())
        {
            let saved_values = walk.values;
            let fitted = fit_slots(
                &[items],
                walk,
                |items, walk| self.value(items, definitions, walk),
                |built| (2 * built[0].nodes() + 6 <= NODES).then(|| built[0].clone()),
            );
            if let Some(built) = fitted {
                if built.nodes() > 4 {
                    walk.used_list = true;
                }
                built
            } else {
                walk.values = saved_values;
                self.open_value(walk)
            }
        } else {
            self.open_value(walk)
        };
        walk.in_tag = was;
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

fn fit_slots<T>(
    items: &[T],
    walk: &mut Walk,
    mut build: impl FnMut(&T, &mut Walk) -> Grammar,
    fits: impl Fn(&[Grammar]) -> Option<Grammar>,
) -> Option<Grammar> {
    let (open, outer_used) = (walk.open, walk.used_open);
    let mut grammars = Vec::with_capacity(items.len());
    let mut used = Vec::with_capacity(items.len());
    let mut spent = Vec::with_capacity(items.len());
    for item in items {
        let before = walk.values;
        walk.used_open = 0;
        grammars.push(build(item, walk));
        used.push(walk.used_open);
        spent.push(before.saturating_sub(walk.values));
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
        depth = if walk.work == 0 { 0 } else { shallower };
        walk.open = depth;
        for (index, item) in items.iter().enumerate() {
            if used[index] > depth {
                walk.values += spent[index];
                let before = walk.values;
                walk.used_open = 0;
                grammars[index] = build(item, walk);
                used[index] = walk.used_open;
                spent[index] = before.saturating_sub(walk.values);
            }
        }
    }
    walk.open = open;
    walk.used_open = outer_used;
    None
}

/// Translates a delimiter-safe JSON Schema key pattern into a non-empty full-match Gemma key
/// regex, keeping the non-empty subset of simple nullable patterns and falling back to
/// [`PATTERN_KEY`].
fn pattern_key(pattern: &str) -> String {
    if !compiles(pattern) {
        return PATTERN_KEY.to_string();
    }
    let Some(branches) = split_key_branches(pattern) else {
        return PATTERN_KEY.to_string();
    };
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        let (pre, rest) = branch
            .strip_prefix('^')
            .map_or((KEY_STAR, branch), |rest| ("", rest));
        let (suf, body) = rest
            .strip_suffix('$')
            .map_or((KEY_STAR, rest), |body| ("", body));
        if body.is_empty() || body.starts_with(' ') || body.ends_with(' ') || !safe_key_body(body) {
            return PATTERN_KEY.to_string();
        }
        if blank_key_body(body) {
            if !pre.is_empty() || !suf.is_empty() {
                return PATTERN_KEY.to_string();
            }
            let Some(nonempty) = nonempty_key_body(body) else {
                return PATTERN_KEY.to_string();
            };
            if blank_key_body(&nonempty) {
                return PATTERN_KEY.to_string();
            }
            out.push(nonempty);
        } else {
            out.push(format!("{pre}{body}{suf}"));
        }
    }
    out.join("|")
}

fn nonempty_key_body(body: &str) -> Option<String> {
    if !blank_key_body(body) {
        return Some(body.to_string());
    }
    let bytes = body.as_bytes();
    let atom_end = match *bytes.first()? {
        b'(' => {
            let (mut depth, mut in_class, mut i, mut end) = (0usize, false, 0, None);
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' => i += 2,
                    b'[' if !in_class => {
                        in_class = true;
                        i += 1;
                    }
                    b']' if in_class => {
                        in_class = false;
                        i += 1;
                    }
                    b'(' if !in_class => {
                        depth += 1;
                        i += 1;
                    }
                    b')' if !in_class => {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            end = Some(i);
                            break;
                        }
                    }
                    _ => i += 1,
                }
            }
            end?
        }
        b'[' => body[1..].find(']')? + 2,
        b'\\' => 2.min(bytes.len()),
        _ => body.chars().next()?.len_utf8(),
    };
    let (atom, quant) = (&body[..atom_end], &body[atom_end..]);
    let base = if atom.starts_with('(') && blank_key_body(atom) {
        let inner = &atom[1..atom.len() - 1];
        let parts: Vec<String> = split_key_branches(inner)?
            .into_iter()
            .filter(|part| !part.is_empty())
            .map(nonempty_key_body)
            .collect::<Option<Vec<_>>>()?;
        if parts.is_empty() {
            return None;
        }
        format!("({})", parts.join("|"))
    } else {
        atom.to_string()
    };
    match quant {
        "" => atom.starts_with('(').then_some(base),
        "?" => Some(base),
        "*" | "+" => Some(format!("{base}+")),
        _ if quant.starts_with('{') && quant.ends_with('}') => {
            let inside = &quant[1..quant.len() - 1];
            match inside.split_once(',') {
                Some((_, "")) => Some(format!("{base}+")),
                Some((_, hi)) if hi.parse::<u32>().is_ok_and(|n| n > 0) => {
                    Some(format!("{base}{{1,{hi}}}"))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn nonempty_object<'a>(
    schema: &'a Value,
    target: Option<&'a Value>,
    name: &str,
) -> Option<&'a serde_json::Map<String, Value>> {
    [Some(schema), target]
        .into_iter()
        .flatten()
        .filter_map(|node| node.get(name).and_then(Value::as_object))
        .find(|map| !map.is_empty())
}

fn blank_key_body(body: &str) -> bool {
    let mut at = 0;
    blank_alt(body, &mut at)
}

fn blank_alt(body: &str, at: &mut usize) -> bool {
    let mut any = blank_seq(body, at);
    while body.as_bytes().get(*at) == Some(&b'|') {
        *at += 1;
        any |= blank_seq(body, at);
    }
    any
}

fn blank_seq(body: &str, at: &mut usize) -> bool {
    let bytes = body.as_bytes();
    let mut all = true;
    while let Some(&b) = bytes.get(*at) {
        if matches!(b, b'|' | b')') {
            break;
        }
        let mut item = match b {
            b'(' => {
                *at += 1;
                if bytes.get(*at..*at + 2) == Some(b"?:") {
                    *at += 2;
                }
                let inner = blank_alt(body, at);
                if bytes.get(*at) == Some(&b')') {
                    *at += 1;
                }
                inner
            }
            b'[' => {
                *at += 1;
                while let Some(&c) = bytes.get(*at) {
                    *at += 1;
                    if c == b'\\' {
                        *at = (*at + 1).min(bytes.len());
                    } else if c == b']' {
                        break;
                    }
                }
                false
            }
            b'\\' => {
                *at = (*at + 2).min(bytes.len());
                false
            }
            _ => {
                *at += body[*at..].chars().next().map_or(1, char::len_utf8);
                b == b' '
            }
        };
        match bytes.get(*at) {
            Some(b'*' | b'?') => {
                *at += 1;
                item = true;
            }
            Some(b'+') => *at += 1,
            Some(b'{') => {
                *at += 1;
                let start = *at;
                while bytes.get(*at).is_some_and(|&c| c != b'}') {
                    *at += 1;
                }
                let lo = bytes[start..*at]
                    .split(|&c| c == b',')
                    .next()
                    .unwrap_or_default();
                if bytes.get(*at) == Some(&b'}') {
                    *at += 1;
                }
                if lo.iter().all(|&c| c == b'0') {
                    item = true;
                }
            }
            _ => {}
        }
        all &= item;
    }
    all
}

/// Whether any applicator subschema declares members (`properties` or `patternProperties`),
/// keeping no-op applicators such as `allOf: [{}]` or `allOf: [{"additionalProperties": true}]`
/// closed while failing open when non-cyclic nesting exceeds the depth or node budget.
fn applicators_declare_members(
    schema: &Value,
    target: Option<&Value>,
    definitions: Definitions<'_>,
    depth: usize,
    budget: &mut usize,
    seen: &mut Vec<*const Value>,
) -> bool {
    let mut declares = |sub: &Value| {
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        schema_declares_members(sub, definitions, next, budget, seen)
    };
    for node in [Some(schema), target].into_iter().flatten() {
        for name in APPLICATORS {
            let Some(val) = node.get(name) else {
                continue;
            };
            let found = match name {
                "allOf" | "anyOf" | "oneOf" => val
                    .as_array()
                    .is_some_and(|items| items.iter().any(&mut declares)),
                "if" | "then" | "else" => declares(val),
                "dependentSchemas" => val
                    .as_object()
                    .is_some_and(|map| map.values().any(&mut declares)),
                _ => false,
            };
            if found {
                return true;
            }
        }
    }
    false
}

fn schema_declares_members(
    schema: &Value,
    definitions: Definitions<'_>,
    depth: usize,
    budget: &mut usize,
    seen: &mut Vec<*const Value>,
) -> bool {
    let Some(remaining) = budget.checked_sub(1) else {
        return true;
    };
    *budget = remaining;
    let target = definitions.target_of(schema);
    if nonempty_object(schema, target, "properties").is_some()
        || nonempty_object(schema, target, "patternProperties").is_some()
    {
        return true;
    }
    let active = target.filter(|t| {
        let ptr: *const Value = *t;
        if seen.contains(&ptr) {
            false
        } else {
            seen.push(ptr);
            true
        }
    });
    let found = applicators_declare_members(schema, active, definitions, depth, budget, seen);
    if active.is_some() {
        seen.pop();
    }
    found
}

fn split_key_branches(pattern: &str) -> Option<Vec<&str>> {
    let mut branches = Vec::new();
    let mut start = 0;
    let mut depth = 0usize;
    let mut in_class = false;
    let mut chars = pattern.char_indices();
    while let Some((at, c)) = chars.next() {
        if c == '\\' {
            chars.next()?;
            continue;
        }
        if in_class {
            if c == ']' {
                in_class = false;
            }
            continue;
        }
        match c {
            '[' => in_class = true,
            '(' => {
                depth += 1;
                if depth > MAX_PATTERN_DEPTH {
                    return None;
                }
            }
            ')' => depth = depth.checked_sub(1)?,
            '|' if depth == 0 => {
                branches.push(&pattern[start..at]);
                start = at + 1;
            }
            _ => {}
        }
    }
    (!in_class && depth == 0).then(|| {
        branches.push(&pattern[start..]);
        branches
    })
}

fn safe_key_body(body: &str) -> bool {
    const DELIMS: &str = ":,{}[]<";
    let is_forbidden = |c: char| DELIMS.contains(c) || c.is_whitespace();
    let has_forbidden = |lo: char, hi: char| {
        DELIMS
            .chars()
            .chain(SPACES.chars())
            .any(|d| (lo..=hi).contains(&d))
    };
    let (mut in_class, mut class_item, mut has_atom) = (false, false, false);
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if in_class {
            if c == ']' {
                if !class_item {
                    return false;
                }
                (in_class, has_atom) = (false, true);
                continue;
            }
            let start = if c == '\\' {
                let Some(esc) = chars.next() else {
                    return false;
                };
                if matches!(esc, 'd' | 'w') {
                    // A `-` before `]` is literal (`[\w-]`); `\w` cannot start a range.
                    let mut ahead = chars.clone();
                    if ahead.next() == Some('-') && ahead.next() != Some(']') {
                        return false;
                    }
                    class_item = true;
                    continue;
                }
                if !(esc.is_ascii_punctuation() && !is_forbidden(esc)) {
                    return false;
                }
                esc
            } else {
                if is_forbidden(c) {
                    return false;
                }
                c
            };
            if chars.peek() == Some(&'-') {
                chars.next();
                match chars.next() {
                    Some(']') => (in_class, has_atom) = (false, true),
                    Some(end) => {
                        let end = if end == '\\' {
                            let Some(esc) = chars.next() else {
                                return false;
                            };
                            if !(esc.is_ascii_punctuation() && !is_forbidden(esc)) {
                                return false;
                            }
                            esc
                        } else {
                            if is_forbidden(end) {
                                return false;
                            }
                            end
                        };
                        if end < start || has_forbidden(start, end) {
                            return false;
                        }
                        class_item = true;
                    }
                    None => return false,
                }
            } else {
                class_item = true;
            }
            continue;
        }
        if c == '\\' {
            let Some(esc) = chars.next() else {
                return false;
            };
            if !matches!(esc, 'd' | 'w') && !(esc.is_ascii_punctuation() && !DELIMS.contains(esc)) {
                return false;
            }
            has_atom = true;
            continue;
        }
        if c.is_whitespace() && c != ' ' {
            return false;
        }
        match c {
            '[' if chars.peek() != Some(&'^') => (in_class, class_item) = (true, false),
            '{' if has_atom => {
                let mut raw = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(ch) if ch.is_ascii_digit() || ch == ',' => raw.push(ch),
                        _ => return false,
                    }
                }
                let ok = match raw.split_once(',') {
                    Some((lo, "")) => lo.parse::<u32>().is_ok(),
                    Some((lo, hi)) => match (lo.parse::<u32>(), hi.parse::<u32>()) {
                        (Ok(lo), Ok(hi)) => lo <= hi,
                        _ => false,
                    },
                    None => raw.parse::<u32>().is_ok(),
                };
                if !ok {
                    return false;
                }
                has_atom = false;
            }
            '*' | '+' | '?' if has_atom => has_atom = false,
            '(' | '|' => has_atom = false,
            ')' => has_atom = true,
            '[' | '{' | '*' | '+' | '?' | '.' | '^' | '$' | ':' | ',' | '}' | ']' | '<' => {
                return false;
            }
            _ => has_atom = true,
        }
    }
    true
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
            (&object(9, &open), "k08:", 0),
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
        let map_json = members(&map, OPEN_DEPTH).to_json();
        assert_eq!(map_json["content"]["elements"][0]["type"], "sequence");
        let written = map_json.to_string();
        assert!(!written.contains(r#""begin":"[""#) && !written.contains(r#""begin":"{""#));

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

        let pat_arr = value!({
            "type": "object",
            "patternProperties": {"^n$": {"type": "array"}},
            "additionalProperties": {"type": "boolean"},
        });
        let pat_json = members(&pat_arr, OPEN_DEPTH).to_json();
        let pat_alts = pat_json["content"]["elements"][0]["elements"]
            .as_array()
            .expect("two pair rules");
        assert_eq!(pat_alts[0]["elements"][0]["pattern"], "n");
        assert_eq!(pat_alts[1]["elements"][0]["pattern"], KEY);
        assert_eq!(pat_alts[1]["elements"][2]["elements"][0]["value"], "true");
        let pat_closed = value!({
            "type": "object",
            "patternProperties": {"^n$": {"type": "integer"}},
            "additionalProperties": false,
        });
        let pat_closed_json = members(&pat_closed, OPEN_DEPTH).to_json();
        assert_eq!(
            pat_closed_json["content"]["elements"][0]["elements"][0]["pattern"],
            "n"
        );
        let pat_true = value!({
            "type": "object",
            "patternProperties": {"^a": true},
            "additionalProperties": {"type": "array"},
        });
        let pat_empty = value!({
            "type": "object",
            "patternProperties": {"^a": {}},
            "additionalProperties": {"type": "array"},
        });
        assert_eq!(
            members(&pat_true, OPEN_DEPTH),
            members(&pat_empty, OPEN_DEPTH)
        );
        let pat_default = value!({
            "type": "object",
            "patternProperties": {"^n$": {"type": "array"}},
        });
        assert_eq!(
            members(&pat_default, OPEN_DEPTH).to_json()["content"]["elements"][0]["elements"][0]
                ["elements"][0]["pattern"],
            "n"
        );
        for (raw, expected) in [
            ("^n$", "n"),
            ("^a", &format!("a{KEY_STAR}")),
            ("_id$", &format!("{KEY_STAR}_id")),
            ("num", &format!("{KEY_STAR}num{KEY_STAR}")),
            ("^a|b$", &format!("a{KEY_STAR}|{KEY_STAR}b")),
            ("^[a-z0-9_-]+$", "[a-z0-9_-]+"),
            (r"^x_\d{1,3}$", r"x_\d{1,3}"),
            ("(?!bad)", PATTERN_KEY),
            ("^.*$", PATTERN_KEY),
            ("^a:b$", PATTERN_KEY),
            ("[^a]", PATTERN_KEY),
            ("^[0-Z]+$", PATTERN_KEY),
            ("^[a:b]$", PATTERN_KEY),
            ("^[a-", PATTERN_KEY),
            ("^(a", PATTERN_KEY),
            ("^a)", PATTERN_KEY),
            ("^a^b$", PATTERN_KEY),
            ("^$", PATTERN_KEY),
            (r"^a\s$", PATTERN_KEY),
            (r"^a\:$", PATTERN_KEY),
            ("^a{1,2,3}$", PATTERN_KEY),
            ("^a{}$", PATTERN_KEY),
            ("^[z-a]$", PATTERN_KEY),
            (r"^[a-\:]$", PATTERN_KEY),
            ("^[]$", PATTERN_KEY),
            ("^*a$", PATTERN_KEY),
            ("^a**$", PATTERN_KEY),
            ("^{1}$", PATTERN_KEY),
            ("^a{3,1}$", PATTERN_KEY),
            (r"^\Afoo\z$", PATTERN_KEY),
            (r"^a\x3Ab$", PATTERN_KEY),
            (r"^\u003a$", PATTERN_KEY),
            (r"^\x2c$", PATTERN_KEY),
            (r"^\x7d$", PATTERN_KEY),
            (r"^[a-\x3a]$", PATTERN_KEY),
            (r"^a[\.-A]b$", PATTERN_KEY),
            (r"^[\!-~]+$", PATTERN_KEY),
            (r"^[\|-~]+$", PATTERN_KEY),
            (r"^[\+-/]+$", PATTERN_KEY),
            (r"^[\;-=]+$", PATTERN_KEY),
            (r"^[\\-a]+$", PATTERN_KEY),
            (r"^[\d-a]+$", PATTERN_KEY),
            (r"^[0-\~]+$", PATTERN_KEY),
            (r"^[a-\}]+$", PATTERN_KEY),
            (r"^[a-\d]+$", PATTERN_KEY),
            ("^ +$", PATTERN_KEY),
            ("^\t+$", PATTERN_KEY),
            ("^[ ]+$", PATTERN_KEY),
            ("^a*$", "a+"),
            ("^[a-z]*$", "[a-z]+"),
            ("x?", PATTERN_KEY),
            ("^a?b?$", PATTERN_KEY),
            ("^a{0,3}$", "a{1,3}"),
            ("^a{0,}$", "a+"),
            ("^a{0,0}$", PATTERN_KEY),
            ("^a{0}$", PATTERN_KEY),
            ("^a?$", "a"),
            ("^(a?)+$", "(a)+"),
            ("^(a|)$", "(a)"),
            ("^(?:a|)$", PATTERN_KEY),
            ("^(ab)*$", "(ab)+"),
            (r"^(\)a)*$", r"(\)a)+"),
            ("^([)a])*$", "([)a])+"),
            (r"^[\da-z]*$", r"[\da-z]+"),
            ("^é?$", "é"),
            (r"^\d*$", r"\d+"),
            (r"^\d+$", r"\d+"),
            (r"^\w+$", r"\w+"),
            (r"^a\.b$", r"a\.b"),
            (r"^[\.-/]+$", r"[\.-/]+"),
            (r"^[\d_]+$", r"[\d_]+"),
        ] {
            assert_eq!(pattern_key(raw), expected, "{raw}");
        }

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
        // Hardcode the literal applicator names so dropping any entry from `APPLICATORS` fails.
        let decl = value!({"properties": {"a": {"type": "string"}}});
        let noop = value!({});
        let empty_const = value!({"type": "const_string", "value": ""});
        for (applicator, open_val, closed_val) in [
            ("allOf", value!([decl]), value!([noop])),
            ("anyOf", value!([decl]), value!([noop])),
            ("oneOf", value!([decl]), value!([noop])),
            ("if", decl.clone(), noop.clone()),
            ("then", decl.clone(), noop.clone()),
            ("else", decl.clone(), noop.clone()),
            ("dependentSchemas", value!({"k": decl}), value!({"k": noop})),
        ] {
            let mut open_map = serde_json::Map::new();
            open_map.insert("type".to_string(), value!("object"));
            open_map.insert(applicator.to_string(), open_val);
            open_map.insert("additionalProperties".to_string(), value!(false));
            assert_eq!(
                members(&Value::Object(open_map), OPEN_DEPTH).to_json(),
                any_pairs(),
                "open {applicator}"
            );
            let mut closed_map = serde_json::Map::new();
            closed_map.insert("type".to_string(), value!("object"));
            closed_map.insert(applicator.to_string(), closed_val);
            closed_map.insert("additionalProperties".to_string(), value!(false));
            assert_eq!(
                members(&Value::Object(closed_map), OPEN_DEPTH).to_json(),
                empty_const,
                "closed {applicator}"
            );
        }
        // Applicator subschemas declaring `patternProperties` or `$ref` keep the object open, while
        // inner `additionalProperties: true` and cyclic `$ref` stay closed.
        for open_case in [
            value!({"type": "object", "allOf": [{"patternProperties": {"^a": {"type": "string"}}}], "additionalProperties": false}),
            value!({"type": "object", "allOf": [{"$ref": "#/$defs/A"}], "additionalProperties": false, "$defs": {"A": {"properties": {"x": {"type": "string"}}}}}),
        ] {
            assert_eq!(
                members(&open_case, OPEN_DEPTH).to_json(),
                any_pairs(),
                "{open_case}"
            );
        }
        let inner_ap_true = value!({
            "type": "object",
            "allOf": [{"additionalProperties": true}],
            "additionalProperties": false,
        });
        assert_eq!(members(&inner_ap_true, OPEN_DEPTH).to_json(), empty_const);
        let cyc_app = value!({
            "type": "object",
            "allOf": [{"$ref": "#/$defs/Self"}],
            "additionalProperties": false,
            "$defs": {"Self": {"allOf": [{"$ref": "#/$defs/Self"}]}},
        });
        assert_eq!(members(&cyc_app, OPEN_DEPTH).to_json(), empty_const);
        let mut deep_app = value!({"properties": {"x": {"type": "integer"}}});
        for _ in 0..9 {
            deep_app = value!({"allOf": [deep_app]});
        }
        let deep_root = value!({
            "type": "object",
            "allOf": [deep_app],
            "additionalProperties": false,
        });
        assert_eq!(members(&deep_root, OPEN_DEPTH).to_json(), any_pairs());
        let wide_app = value!({
            "type": "object",
            "allOf": vec![value!({}); VALUES + 5],
            "additionalProperties": false,
        });
        assert_eq!(members(&wide_app, OPEN_DEPTH).to_json(), any_pairs());
        // Root `oneOf` / `anyOf` + `additionalProperties: false` must stay open on Gemma 4.
        for union_key in ["oneOf", "anyOf"] {
            let root = value!({
                "type": "object",
                "additionalProperties": false,
                union_key: [
                    {"properties": {"id": {"type": "string"}}, "required": ["id"]},
                    {"properties": {"name": {"type": "string"}}, "required": ["name"]},
                ],
            });
            let tag = formats::gemma4()
                .grammar(&[tool("f", root)], true, false)
                .expect("a tag")
                .payload();
            assert_ne!(
                tag["format"]["tags"][0]["content"], empty_const,
                "root {union_key}"
            );
        }

        // Redundant open `patternProperties` (`true` / `{}`) under open `additionalProperties`
        // (omitted, `true`, or `{}`) must be elided so 13 optional properties + required `z` keep `z`.
        for prop_schema in [
            value!({"type": "object", "patternProperties": {"^n$": true}}),
            value!({"type": "object", "patternProperties": {"^n$": true}, "additionalProperties": {}}),
        ] {
            let mut props13: serde_json::Map<String, Value> = (0..13)
                .map(|at| (format!("a{at:02}"), prop_schema.clone()))
                .collect();
            props13.insert("z".to_string(), value!({"type": "string"}));
            let redundant = value!({"type": "object", "required": ["z"], "properties": props13});
            let redundant_written = members(&redundant, OPEN_DEPTH).to_json().to_string();
            assert!(redundant_written.contains("\"z:\""), "{redundant_written}");
        }
        let ap_empty = value!({"type": "object", "additionalProperties": {}});
        let mut walk = Walk::new();
        assert_eq!(
            ends.members(&ap_empty, Definitions::of(&ap_empty), &mut walk)
                .to_json(),
            any_pairs()
        );
        assert_eq!(walk.calls, 0);

        // 256 and 10,000 `true` patterns with `additionalProperties: false` bail in O(1) without expanding.
        for count in [256usize, 10_000] {
            let patterns_many: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("^k{at:04}$"), value!(true)))
                .collect();
            let dos_map = value!({
                "type": "object",
                "patternProperties": patterns_many,
                "additionalProperties": false,
            });
            let mut walk = Walk::new();
            assert_eq!(
                ends.members(&dos_map, Definitions::of(&dos_map), &mut walk)
                    .to_json(),
                any_pairs()
            );
            assert_eq!(walk.calls, 0);
            assert_eq!(walk.work, WORK);
        }

        // Every open-value site must record its depth so an enclosing object shrinks instead of
        // dropping its required key.
        let past = object(30, &value!({"type": "string"}));
        let pat_true_only = value!({
            "type": "object",
            "patternProperties": {"^a": true},
            "additionalProperties": false,
        });
        let map_over = value!({"type": "object", "additionalProperties": strings29});
        let mixed_union = value!({"anyOf": [
            {},
            {"type": "object", "properties": {"x": {"type": "string"}}},
        ]});
        for (count, shape) in [
            (5, past.clone()),
            (5, pat_true_only),
            (5, map_over),
            (7, value!({"type": []})),
            (7, value!({"anyOf": []})),
            (7, value!({})),
            (5, value!({"type": "array"})),
            (7, mixed_union),
        ] {
            let mut props: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("a{at}"), shape.clone()))
                .collect();
            props.insert("z_name".to_string(), value!({"type": "string"}));
            let parent = value!({"type": "object", "required": ["z_name"], "properties": props});
            let written = members(&parent, OPEN_DEPTH).to_json().to_string();
            assert!(written.contains("\"z_name:\""), "{shape}: {written}");
        }

        // Retries restore spent values so mid-size schemas never starve later properties.
        let mut req86_props = serde_json::Map::new();
        let mut req86_names = Vec::new();
        for i in 0..86 {
            let k = format!("p{i:02}");
            req86_props.insert(k.clone(), open.clone());
            req86_names.push(k);
        }
        let req86 = value!({"type": "object", "required": req86_names, "properties": req86_props});
        assert_eq!(members(&req86, OPEN_DEPTH), members(&req86, 0));
        let mut child_props = serde_json::Map::new();
        let mut child_req = Vec::new();
        for i in 0..15 {
            let k = format!("s{i:02}");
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
        let five = value!({
            "type": "object",
            "required": ["a", "b", "c", "d", "e"],
            "properties": {"a": child, "b": child, "c": child, "d": child, "e": child},
        });
        assert_eq!(members(&five, OPEN_DEPTH), members(&five, 0));
        // 251-value schema with a retrying sibling: retrying `z_cfg` must not starve `z_nested`.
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
        assert_eq!(chain_grammar, members(&chain, 0));
        assert!(walk.calls < 800, "walked {} values", walk.calls);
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

    #[test]
    fn v7_deep_groups_masked_ref_enclosing_map_and_preflight_hold() {
        let ends = Ends {
            call_exits: &[],
            spelling: Spelling::GEMMA4,
        };
        let build =
            |schema: &Value| ends.members(schema, Definitions::of(schema), &mut Walk::new());

        let ok_32 = format!(
            "^{}a{}$",
            "(".repeat(MAX_PATTERN_DEPTH),
            ")".repeat(MAX_PATTERN_DEPTH)
        );
        let over_33 = format!(
            "^{}a{}$",
            "(".repeat(MAX_PATTERN_DEPTH + 1),
            ")".repeat(MAX_PATTERN_DEPTH + 1)
        );
        assert_eq!(pattern_key(&ok_32), ok_32[1..ok_32.len() - 1]);
        assert_eq!(pattern_key(&over_33), PATTERN_KEY);
        let handle = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let deep = format!("^{}a{}$", "(".repeat(25_000), ")".repeat(25_000));
                assert_eq!(pattern_key(&deep), PATTERN_KEY);
            })
            .expect("spawn");
        handle
            .join()
            .expect("25,000 nested groups finished on 256 KiB stack");

        let masked = value!({
            "$defs": {"T": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
                "additionalProperties": false,
            }},
            "$ref": "#/$defs/T",
            "properties": {},
            "required": [],
            "allOf": [{}],
        });
        assert_eq!(
            build(&masked).to_json(),
            value!({"type": "sequence", "elements": [
                pair("id", value!({"type": "json_schema", "json_schema": {"type": "integer"}})),
            ]})
        );
        let masked_in_allof = value!({
            "$defs": {"T": {"type": "object", "properties": {"id": {"type": "integer"}}}},
            "type": "object",
            "additionalProperties": false,
            "allOf": [{"$ref": "#/$defs/T", "properties": {}}],
        });
        assert_ne!(
            build(&masked_in_allof).to_json(),
            value!({"type": "const_string", "value": ""})
        );

        let mut b_props = serde_json::Map::new();
        for i in 0..21 {
            let ty = if i == 9 { "boolean" } else { "string" };
            b_props.insert(format!("k{i:02}"), value!({"type": ty}));
        }
        let enclosing = value!({
            "type": "object",
            "properties": {
                "m": {
                    "type": "object",
                    "patternProperties": {
                        "^n$": true,
                        "^big$": {"type": "object", "properties": b_props},
                    },
                },
            },
            "required": ["m"],
        });
        let enc_g = build(&enclosing);
        assert!(enc_g.nodes() <= NODES, "nodes={}", enc_g.nodes());
        assert_eq!(
            enc_g.to_json()["elements"][0]["elements"][0],
            value!({"type": "const_string", "value": "m:"})
        );

        let mk_pat = |n: usize| -> serde_json::Map<String, Value> {
            (0..n)
                .map(|i| (format!("^k{i:03}$"), value!(true)))
                .collect()
        };
        let a_map = value!({
            "type": "object",
            "additionalProperties": false,
            "patternProperties": mk_pat(228),
        });
        let b_map = value!({
            "type": "object",
            "additionalProperties": false,
            "patternProperties": mk_pat(12),
        });
        let two_maps = value!({
            "type": "object",
            "properties": {"a": a_map, "b": b_map},
            "required": ["a", "b"],
        });
        let two_g = build(&two_maps);
        assert!(two_g.nodes() <= NODES, "nodes={}", two_g.nodes());
        let b_str = two_g.to_json()["elements"][1].to_string();
        assert!(
            b_str.contains("\"begin\":\"[\""),
            "sibling b must keep depth >= 1: {b_str}"
        );
        let fit_227 = value!({
            "type": "object",
            "additionalProperties": false,
            "patternProperties": mk_pat(227),
        });
        assert!(build(&fit_227).to_json().to_string().contains("k226"));
    }

    #[test]
    fn list_budget_map_values_applicator_boundaries_and_key_patterns_hold() {
        let ends = Ends {
            call_exits: &[],
            spelling: Spelling::GEMMA4,
        };
        let build =
            |schema: &Value| ends.members(schema, Definitions::of(schema), &mut Walk::new());
        let str_arr_obj = |count: usize| -> Value {
            let props: serde_json::Map<String, Value> = (0..count)
                .map(|i| {
                    (
                        format!("k{i:02}"),
                        value!({"type": "array", "items": {"type": "string"}}),
                    )
                })
                .collect();
            value!({"type": "object", "properties": props})
        };

        let direct_list = value!({"type": "array", "items": str_arr_obj(20)});
        assert!(
            ends.value(
                &direct_list,
                Definitions::of(&direct_list),
                &mut Walk::new()
            )
            .nodes()
                <= NODES
        );

        let rows20 = value!({
            "type": "object",
            "required": ["rows", "small"],
            "properties": {
                "rows": {"type": "array", "items": str_arr_obj(20)},
                "small": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
                },
            },
        });
        let rows20_g = build(&rows20);
        assert!(rows20_g.nodes() <= NODES, "nodes={}", rows20_g.nodes());
        let rows20_json = rows20_g.to_json();
        assert_eq!(rows20_json["elements"][0]["elements"][0]["value"], "rows:");
        assert!(rows20_json.to_string().contains("\"begin\":\"{\""));
        assert!(rows20_json.to_string().contains("\"id:\""));

        let two_lists = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "array", "items": str_arr_obj(16)},
                "b": {"type": "array", "items": str_arr_obj(16)},
            },
        });
        let two_lists_g = build(&two_lists);
        assert!(
            two_lists_g.nodes() <= NODES,
            "nodes={}",
            two_lists_g.nodes()
        );
        let two_lists_json = two_lists_g.to_json();
        assert_eq!(two_lists_json["elements"][0]["elements"][0]["value"], "a:");
        assert_eq!(
            two_lists_json["elements"][1]["elements"][1]["elements"][0]["value"],
            "b:"
        );

        let mut b_props = serde_json::Map::new();
        for i in 0..21 {
            let ty = if i == 9 { "boolean" } else { "string" };
            b_props.insert(format!("k{i:02}"), value!({"type": ty}));
        }
        let map_and_list = value!({
            "type": "object",
            "required": ["m", "pad", "rows"],
            "properties": {
                "m": {
                    "type": "object",
                    "patternProperties": {
                        "^n$": true,
                        "^big$": {"type": "object", "properties": b_props},
                    },
                },
                "pad": {
                    "type": "object",
                    "properties": {
                        "p0": {"type": "string"},
                        "p1": {"type": "string"},
                        "p2": {"type": "string"},
                        "p3": {"type": "string"},
                        "p4": {"type": "string"},
                    },
                },
                "rows": {"type": "array", "items": str_arr_obj(16)},
            },
        });
        let ml_g = build(&map_and_list);
        assert!(ml_g.nodes() <= NODES, "nodes={}", ml_g.nodes());
        let ml_json = ml_g.to_json();
        assert_eq!(ml_json["elements"][0]["elements"][0]["value"], "m:");
        assert_eq!(
            ml_json["elements"][2]["elements"][1]["elements"][0]["value"],
            "rows:"
        );

        let list_then_obj = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {"type": "array", "items": str_arr_obj(20)},
                "b": {"type": "object", "additionalProperties": false},
            },
        });
        let mut tight = Walk {
            values: 25,
            ..Walk::new()
        };
        let lto_json = ends
            .members(&list_then_obj, Definitions::of(&list_then_obj), &mut tight)
            .to_json();
        assert_eq!(
            lto_json["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "{"},
                {"type": "const_string", "value": ""},
                {"type": "const_string", "value": "}"},
            ]})
        );

        let mut a_pats = serde_json::Map::new();
        for i in 0..128 {
            a_pats.insert(format!("^t{i:03}$"), value!(true));
        }
        for i in 0..255 {
            a_pats.insert(format!("^s{i:03}$"), value!({"type": ["string", "null"]}));
        }
        let map_then_obj = value!({
            "type": "object",
            "required": ["a", "b"],
            "properties": {
                "a": {
                    "type": "object",
                    "additionalProperties": {},
                    "patternProperties": a_pats,
                },
                "b": {"type": "object", "additionalProperties": false},
            },
        });
        let mut walk = Walk::new();
        let mto_json = ends
            .members(&map_then_obj, Definitions::of(&map_then_obj), &mut walk)
            .to_json();
        assert!(walk.work < WORK);
        assert_eq!(
            mto_json["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "{"},
                {"type": "const_string", "value": ""},
                {"type": "const_string", "value": "}"},
            ]})
        );

        let nest_allof = |mut leaf: Value, depth: usize| -> Value {
            for _ in 1..depth {
                leaf = value!({"allOf": [leaf]});
            }
            value!({
                "type": "object",
                "additionalProperties": false,
                "allOf": [leaf],
            })
        };
        let empty_const = value!({"type": "const_string", "value": ""});
        assert_eq!(build(&nest_allof(value!({}), 8)).to_json(), empty_const);
        assert_eq!(
            build(&nest_allof(value!({"allOf": []}), 8)).to_json(),
            empty_const
        );
        let decl_x = value!({"properties": {"x": {"type": "integer"}}});
        assert_ne!(build(&nest_allof(decl_x.clone(), 8)).to_json(), empty_const);
        assert_ne!(build(&nest_allof(decl_x, 9)).to_json(), empty_const);
        assert_ne!(build(&nest_allof(value!({}), 9)).to_json(), empty_const);

        let ref_plain = value!({"$ref": "#/$defs/T"});
        let ref_with_x = value!({"$ref": "#/$defs/T", "allOf": [{"properties": {"x": {}}}]});
        for order in [
            value!([ref_plain, ref_with_x]),
            value!([ref_with_x, ref_plain]),
        ] {
            let shared = value!({
                "$defs": {"T": {}},
                "type": "object",
                "additionalProperties": false,
                "allOf": order,
            });
            assert_ne!(build(&shared).to_json(), empty_const);
        }
        let cyc_sibling = value!({
            "$defs": {
                "Self": {"allOf": [{"$ref": "#/$defs/Self", "allOf": [{"properties": {"x": {}}}]}]},
            },
            "type": "object",
            "additionalProperties": false,
            "allOf": [{"$ref": "#/$defs/Self"}],
        });
        assert_ne!(build(&cyc_sibling).to_json(), empty_const);
        let sibling_noop_beside_ref = value!({
            "$defs": {"T": {"allOf": [{"properties": {"x": {}}}]}},
            "type": "object",
            "additionalProperties": false,
            "allOf": [{"$ref": "#/$defs/T", "allOf": [{}]}],
        });
        assert_ne!(build(&sibling_noop_beside_ref).to_json(), empty_const);
        let mut chain5 = value!({});
        for _ in 0..5 {
            chain5 = value!({"allOf": [chain5]});
        }
        let mut deep_ref = value!({"$ref": "#/$defs/C5"});
        for _ in 0..4 {
            deep_ref = value!({"allOf": [deep_ref]});
        }
        let shallow_then_deep = value!({
            "$defs": {"C5": chain5},
            "type": "object",
            "additionalProperties": false,
            "allOf": [{"$ref": "#/$defs/C5"}, deep_ref],
        });
        assert_ne!(build(&shallow_then_deep).to_json(), empty_const);
        let mut str30_and_list: serde_json::Map<String, Value> = (0..30)
            .map(|i| (format!("s{i:02}"), value!({"type": "string"})))
            .collect();
        str30_and_list.insert(
            "tags".to_string(),
            value!({"type": "array", "items": {"type": "string"}}),
        );
        let scalar_list_obj = value!({"type": "object", "properties": str30_and_list});
        let mut no_retry = Walk::new();
        ends.members(
            &scalar_list_obj,
            Definitions::of(&scalar_list_obj),
            &mut no_retry,
        );
        assert_eq!(no_retry.calls, 32);

        let mut cyc8_defs = serde_json::Map::new();
        for i in 0..DEPTH {
            let next = (i + 1) % DEPTH;
            cyc8_defs.insert(
                format!("S{i}"),
                value!({"allOf": [{"$ref": format!("#/$defs/S{next}")}]}),
            );
        }
        let root_cyc = value!({
            "$defs": cyc8_defs,
            "$ref": "#/$defs/S0",
            "type": "object",
            "additionalProperties": false,
        });
        assert_eq!(build(&root_cyc).to_json(), empty_const);

        let all_ws: String = ('\0'..=char::MAX).filter(|c| c.is_whitespace()).collect();
        assert_eq!(all_ws, SPACES);
        assert_eq!(SPACES.chars().count(), 25);

        for (raw, expected) in [
            (r"^[\w-]+$", r"[\w-]+"),
            (r"^[\d-]+$", r"[\d-]+"),
            (r"^x-[\w-]+$", r"x-[\w-]+"),
            (r"^[\w-]*$", r"[\w-]+"),
            (r"^[\d-a]+$", PATTERN_KEY),
            (r"^[\w--]+$", PATTERN_KEY),
            (r"^[\w-", PATTERN_KEY),
            ("^first name$", "first name"),
            ("^first ?name$", "first ?name"),
            ("^first  name$", "first  name"),
            ("^(first name)*$", "(first name)+"),
            ("first name", &format!("{KEY_STAR}first name{KEY_STAR}")),
            ("^ +$", PATTERN_KEY),
            ("^ ?$", PATTERN_KEY),
            ("^ *$", PATTERN_KEY),
            ("^ a$", PATTERN_KEY),
            ("^a $", PATTERN_KEY),
            ("^a? b?$", PATTERN_KEY),
            ("^(a| )+$", PATTERN_KEY),
            ("^(a| )?$", PATTERN_KEY),
            ("^(a| +)+$", PATTERN_KEY),
            ("^first\tname$", PATTERN_KEY),
            ("^first\u{a0}name$", PATTERN_KEY),
            ("^[a-z ]+$", PATTERN_KEY),
            ("^[¡-ᙿ]+$", "[¡-ᙿ]+"),
            ("^[\u{9f}-¡]+$", PATTERN_KEY),
            ("^[ᙿ-\u{1681}]+$", PATTERN_KEY),
            ("^[\u{1f}-!]+$", PATTERN_KEY),
        ] {
            assert_eq!(pattern_key(raw), expected, "{raw}");
        }
    }
}
