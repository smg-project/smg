//! Gemma's calls, written from the table's markers as Gemma 4's `format_argument` macro writes
//! them. Open values nest objects and lists up to [`OPEN_DEPTH`] levels deep inside `Tag`
//! containers; every object and list picks the deepest level that stays within [`NODES`] without
//! dropping named members or constraints that fit at depth 0.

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
const OPEN_DEPTH: usize = 2;
const LEVELS: usize = OPEN_DEPTH + 1;
const TYPES: [&str; 7] = [
    "string", "integer", "number", "boolean", "null", "object", "array",
];
/// How many values a tag spells before the rest give way to a string or a bare literal: the walk
/// down a schema is depth first and eager, so this bounds its work whatever the schema's shape.
const VALUES: usize = 256;

const VALUE_TAG: [usize; LEVELS] = [4, 38, 174];
const VALUE_OUT: [usize; LEVELS] = [6, 40, 176];
const OPEN_OBJ: [usize; LEVELS] = [20, 88, 360];
const OPEN_LIST: [usize; LEVELS] = [14, 82, 354];
const ANY_PAIRS: [usize; LEVELS] = [23, 91, 363];

struct Walk {
    expanding: Vec<String>,
    depth: usize,
    values: usize,
    fallback_budget: usize,
    in_tag: bool,
}

impl Walk {
    fn new() -> Self {
        Self {
            expanding: Vec::new(),
            depth: DEPTH,
            values: VALUES,
            fallback_budget: VALUES,
            in_tag: false,
        }
    }
}

/// Intermediate grammar built in one single schema walk; each node carries its exact node counts
/// for open depths `0..=OPEN_DEPTH` so every object and list picks the deepest level that fits
/// within [`NODES`] in O(|Tree|) without re-walking schemas.
struct Pair {
    key: String,
    value: Tree,
    required: bool,
    pick: [usize; LEVELS],
}

enum Tree {
    Fixed {
        grammar: Grammar,
        nodes: usize,
    },
    OpenValue {
        in_tag: bool,
        fixed_scalar: bool,
    },
    OpenObject {
        braced: bool,
    },
    OpenList,
    Members {
        pairs: Vec<Pair>,
        braced: bool,
        has_required: bool,
        costs: [usize; LEVELS],
    },
    List {
        item: Box<Tree>,
        pick: [usize; LEVELS],
        costs: [usize; LEVELS],
    },
    Or {
        branches: Vec<Tree>,
        pick: [usize; LEVELS],
        costs: [usize; LEVELS],
    },
}

fn may_start_of(pairs: &[Pair]) -> usize {
    pairs
        .iter()
        .position(|pair| pair.required)
        .map_or(pairs.len(), |at| at + 1)
}

fn upgrade_step(
    pairs: &[Pair],
    may_start: usize,
    cur: &mut [usize],
    total: &mut usize,
    cap: usize,
    target: usize,
) -> usize {
    let mut upgrades: Vec<(usize, usize)> = Vec::new();
    let mut full_delta = 0usize;
    for (i, pair) in pairs.iter().enumerate() {
        if cur[i] < target {
            let vc = pair.value.costs();
            let delta = (i + 1)
                .min(may_start)
                .saturating_mul(vc[target] - vc[cur[i]]);
            if delta == 0 {
                cur[i] = target;
            } else {
                full_delta = full_delta.saturating_add(delta);
                upgrades.push((delta, i));
            }
        }
    }
    if total.saturating_add(full_delta) <= cap {
        for &(_, i) in &upgrades {
            cur[i] = target;
        }
        *total += full_delta;
        return full_delta;
    }
    upgrades.sort_unstable();
    let mut added = 0usize;
    for (delta, i) in upgrades {
        if total.saturating_add(delta) <= cap {
            cur[i] = target;
            *total += delta;
            added += delta;
        }
    }
    added
}

fn best_pair_collapse(pairs: &[Pair], may_start: usize) -> Option<(usize, bool, usize)> {
    pairs
        .iter()
        .enumerate()
        .filter_map(|(i, pair)| {
            let (inner_req, sav) = best_collapse(&pair.value)?;
            let mult = (i + 1).min(may_start);
            Some((
                pair.required,
                inner_req,
                std::cmp::Reverse(mult.saturating_mul(sav)),
                i,
            ))
        })
        .min()
        .map(|(_, inner_req, std::cmp::Reverse(sav), i)| (i, inner_req, sav))
}

impl Tree {
    fn fixed(grammar: Grammar) -> Self {
        let nodes = grammar.nodes();
        Self::Fixed { grammar, nodes }
    }

    fn has_required(&self) -> bool {
        match self {
            Self::Members { has_required, .. } => *has_required,
            Self::List { item, .. } => item.has_required(),
            Self::Or { branches, .. } => branches.iter().any(Self::has_required),
            Self::Fixed { .. }
            | Self::OpenValue { .. }
            | Self::OpenObject { .. }
            | Self::OpenList => false,
        }
    }

    fn costs(&self) -> [usize; LEVELS] {
        match self {
            Self::Fixed { nodes, .. } => [*nodes; LEVELS],
            Self::OpenValue {
                in_tag,
                fixed_scalar: true,
            } => [if *in_tag { VALUE_TAG[0] } else { VALUE_OUT[0] }; LEVELS],
            Self::OpenValue {
                in_tag: true,
                fixed_scalar: false,
            } => VALUE_TAG,
            Self::OpenValue {
                in_tag: false,
                fixed_scalar: false,
            } => VALUE_OUT,
            Self::OpenObject { braced: true } => OPEN_OBJ,
            Self::OpenObject { braced: false } => ANY_PAIRS,
            Self::OpenList => OPEN_LIST,
            Self::Members { costs, .. } | Self::List { costs, .. } | Self::Or { costs, .. } => {
                *costs
            }
        }
    }

    fn members(mut pairs: Vec<Pair>, braced: bool) -> Self {
        let may_start = may_start_of(&pairs);
        let weights0: Vec<(usize, bool)> = pairs
            .iter()
            .map(|pair| (pair.value.costs()[0] + 2, pair.required))
            .collect();
        let mut total0 = joined_nodes(&weights0);
        while total0 > NODES {
            let Some((index, _, _)) = best_pair_collapse(&pairs, may_start) else {
                break;
            };
            let sav = apply_collapse(&mut pairs[index].value);
            total0 = total0.saturating_sub((index + 1).min(may_start).saturating_mul(sav));
        }
        if total0 > NODES {
            return Self::OpenObject { braced };
        }
        Self::finalize_members(pairs, braced, may_start, total0)
    }

    fn finalize_members(
        mut pairs: Vec<Pair>,
        braced: bool,
        may_start: usize,
        total0: usize,
    ) -> Self {
        let wrap = if braced { 3 } else { 0 };
        let mut costs = [0usize; LEVELS];
        costs[0] = total0 + wrap;
        let mut cur = vec![0usize; pairs.len()];
        let mut total = total0;
        for d in 1..LEVELS {
            upgrade_step(&pairs, may_start, &mut cur, &mut total, NODES, d);
            for (pair, &u) in pairs.iter_mut().zip(&cur) {
                pair.pick[d] = u;
            }
            costs[d] = total + wrap;
        }
        let has_required = pairs
            .iter()
            .any(|pair| pair.required || pair.value.has_required());
        Self::Members {
            pairs,
            braced,
            has_required,
            costs,
        }
    }

    fn list(mut item: Tree) -> Self {
        while item.costs()[0].saturating_mul(2).saturating_add(6) > NODES {
            if best_collapse(&item).is_none() {
                break;
            }
            apply_collapse(&mut item);
        }
        if item.costs()[0].saturating_mul(2).saturating_add(6) > NODES {
            item = container_fallback(&item);
        }
        let item_costs = item.costs();
        let mut pick = [0usize; LEVELS];
        let mut costs = [0usize; LEVELS];
        for d in 0..LEVELS {
            let chosen = (0..=d)
                .rev()
                .find(|&u| item_costs[u].saturating_mul(2).saturating_add(6) <= NODES)
                .unwrap_or(0);
            pick[d] = chosen;
            costs[d] = item_costs[chosen].saturating_mul(2).saturating_add(6);
        }
        Self::List {
            item: Box::new(item),
            pick,
            costs,
        }
    }

    fn or(mut branches: Vec<Tree>, none: impl FnOnce() -> Tree) -> Self {
        match branches.len() {
            0 => none(),
            1 => branches.swap_remove(0),
            _ => {
                loop {
                    let total0 = branches
                        .iter()
                        .fold(1usize, |acc, branch| acc.saturating_add(branch.costs()[0]));
                    if total0 <= NODES {
                        break;
                    }
                    let Some((index, _, _)) = or_collapse(&branches) else {
                        break;
                    };
                    apply_collapse(&mut branches[index]);
                }
                Self::finalize_or(branches)
            }
        }
    }

    fn finalize_or(branches: Vec<Tree>) -> Self {
        let mut totals = [1usize; LEVELS];
        for branch in &branches {
            let c = branch.costs();
            for d in 0..LEVELS {
                totals[d] = totals[d].saturating_add(c[d]);
            }
        }
        let mut pick = [0usize; LEVELS];
        let mut costs = [0usize; LEVELS];
        for d in 0..LEVELS {
            let chosen = (0..=d).rev().find(|&u| totals[u] <= NODES).unwrap_or(0);
            pick[d] = chosen;
            costs[d] = totals[chosen];
        }
        Self::Or {
            branches,
            pick,
            costs,
        }
    }

    fn build(self, ends: &Ends<'_>, depth: usize) -> Grammar {
        let slack = NODES.saturating_sub(self.costs()[depth]);
        self.build_with_slack(ends, depth, slack).0
    }

    fn build_with_slack(self, ends: &Ends<'_>, depth: usize, mut slack: usize) -> (Grammar, usize) {
        match self {
            Self::Fixed { grammar, .. } => (grammar, 0),
            Self::OpenValue {
                in_tag,
                fixed_scalar,
            } => (
                ends.any_value(if fixed_scalar { 0 } else { depth }, in_tag),
                0,
            ),
            Self::OpenObject { braced: true } => (ends.open_object(depth), 0),
            Self::OpenObject { braced: false } => (any_pairs(ends.any_value(depth, false)), 0),
            Self::OpenList => (ends.open_list(depth), 0),
            Self::Members {
                pairs,
                braced,
                costs,
                ..
            } => {
                let wrap = if braced { 3 } else { 0 };
                let may_start = may_start_of(&pairs);
                let mut cur: Vec<usize> = pairs.iter().map(|pair| pair.pick[depth]).collect();
                let mut total = costs[depth].saturating_sub(wrap);
                let cap = total.saturating_add(slack).min(NODES);
                let mut added = 0usize;
                if total < cap {
                    for target in 1..LEVELS {
                        added += upgrade_step(&pairs, may_start, &mut cur, &mut total, cap, target);
                    }
                    slack = cap.saturating_sub(total);
                }
                let built: Vec<(Grammar, bool)> = pairs
                    .into_iter()
                    .zip(cur)
                    .enumerate()
                    .map(|(i, (pair, use_d))| {
                        let mult = (i + 1).min(may_start);
                        let (val_g, child_added) =
                            pair.value.build_with_slack(ends, use_d, slack / mult);
                        let cost = mult.saturating_mul(child_added);
                        slack = slack.saturating_sub(cost);
                        added += cost;
                        let item = Grammar::Sequence(vec![
                            Grammar::ConstString(format!("{}:", pair.key)),
                            val_g,
                        ]);
                        (item, pair.required)
                    })
                    .collect();
                let body = joined(&built, ",");
                let grammar = if braced {
                    Grammar::Sequence(vec![
                        Grammar::ConstString("{".to_string()),
                        body,
                        Grammar::ConstString("}".to_string()),
                    ])
                } else {
                    body
                };
                (grammar, added)
            }
            Self::List { item, pick, .. } => (
                Grammar::Tag(Tag::new(
                    "[".to_string(),
                    Grammar::Optional(Box::new(repeated(
                        item.build_with_slack(ends, pick[depth], 0).0,
                        ",",
                    ))),
                    "]".to_string(),
                )),
                0,
            ),
            Self::Or { branches, pick, .. } => {
                let use_d = pick[depth];
                (
                    Grammar::Or(
                        branches
                            .into_iter()
                            .map(|branch| branch.build_with_slack(ends, use_d, 0).0)
                            .collect(),
                    ),
                    0,
                )
            }
        }
    }
}

fn or_collapse(branches: &[Tree]) -> Option<(usize, bool, usize)> {
    branches
        .iter()
        .enumerate()
        .filter_map(|(i, branch)| {
            let (hr, sav) = best_collapse(branch)?;
            Some((hr, std::cmp::Reverse(sav), i))
        })
        .min()
        .map(|(hr, std::cmp::Reverse(sav), i)| (i, hr, sav))
}

fn best_collapse(tree: &Tree) -> Option<(bool, usize)> {
    match tree {
        Tree::Members {
            pairs,
            has_required,
            costs,
            ..
        } => {
            if *has_required {
                if let Some((_, inner_req, sav)) = best_pair_collapse(pairs, may_start_of(pairs)) {
                    return Some((inner_req, sav));
                }
            }
            let sav = costs[0].checked_sub(OPEN_OBJ[0]).filter(|&s| s > 0)?;
            Some((*has_required, sav))
        }
        Tree::List { item, costs, .. } => {
            if let Some((hr, sav)) = best_collapse(item) {
                return Some((hr, sav.saturating_mul(2)));
            }
            let sav = costs[0].checked_sub(OPEN_LIST[0]).filter(|&s| s > 0)?;
            Some((item.has_required(), sav))
        }
        Tree::Or { branches, .. } => or_collapse(branches).map(|(_, hr, sav)| (hr, sav)),
        Tree::Fixed { .. } | Tree::OpenValue { .. } | Tree::OpenObject { .. } | Tree::OpenList => {
            None
        }
    }
}

fn apply_collapse(tree: &mut Tree) -> usize {
    let before = tree.costs()[0];
    match tree {
        Tree::Members {
            pairs,
            has_required,
            ..
        } => {
            if *has_required {
                let may_start = may_start_of(pairs);
                if let Some((index, _, _)) = best_pair_collapse(pairs, may_start) {
                    let sav = apply_collapse(&mut pairs[index].value);
                    let total0 = before
                        .saturating_sub(3)
                        .saturating_sub((index + 1).min(may_start).saturating_mul(sav));
                    let mut rebuilt = std::mem::take(pairs);
                    for pair in &mut rebuilt {
                        pair.pick = [0; LEVELS];
                    }
                    *tree = Tree::finalize_members(rebuilt, true, may_start, total0);
                    return before.saturating_sub(tree.costs()[0]);
                }
            }
            *tree = Tree::OpenObject { braced: true };
        }
        Tree::List { item, .. } => {
            if best_collapse(item).is_some() {
                apply_collapse(item);
                let inner = std::mem::replace(item.as_mut(), Tree::OpenList);
                *tree = Tree::list(inner);
            } else {
                *tree = Tree::OpenList;
            }
        }
        Tree::Or { branches, .. } => {
            if let Some((index, _, _)) = or_collapse(branches) {
                apply_collapse(&mut branches[index]);
                let rebuilt = std::mem::take(branches);
                *tree = Tree::finalize_or(rebuilt);
            }
        }
        Tree::Fixed { .. } | Tree::OpenValue { .. } | Tree::OpenObject { .. } | Tree::OpenList => {}
    }
    before.saturating_sub(tree.costs()[0])
}

fn open_union(has_obj: bool, has_list: bool, in_tag: bool) -> Tree {
    let mut out = Vec::new();
    if has_obj {
        out.push(Tree::OpenObject { braced: true });
    }
    if has_list {
        out.push(Tree::OpenList);
    }
    Tree::or(out, || Tree::OpenValue {
        in_tag,
        fixed_scalar: false,
    })
}

fn container_fallback(tree: &Tree) -> Tree {
    let (mut has_obj, mut has_list, mut all_containers) = (false, false, true);
    fn classify(tree: &Tree, has_obj: &mut bool, has_list: &mut bool, all: &mut bool) {
        match tree {
            Tree::Members { braced: true, .. } | Tree::OpenObject { braced: true } => {
                *has_obj = true;
            }
            Tree::List { .. } | Tree::OpenList => *has_list = true,
            Tree::Or { branches, .. } if !branches.is_empty() => {
                for branch in branches {
                    classify(branch, has_obj, has_list, all);
                }
            }
            _ => *all = false,
        }
    }
    classify(tree, &mut has_obj, &mut has_list, &mut all_containers);
    if all_containers {
        open_union(has_obj, has_list, true)
    } else {
        Tree::OpenValue {
            in_tag: true,
            fixed_scalar: false,
        }
    }
}

fn schema_open_fallback(
    schema: &Value,
    definitions: Definitions<'_>,
    in_tag: bool,
    budget: &mut usize,
) -> Tree {
    fn mark(ty: &str, has_obj: &mut bool, has_list: &mut bool) -> bool {
        match ty {
            "object" => {
                *has_obj = true;
                true
            }
            "array" => {
                *has_list = true;
                true
            }
            _ => false,
        }
    }
    fn classify(
        schema: &Value,
        definitions: Definitions<'_>,
        depth: usize,
        budget: &mut usize,
        has_obj: &mut bool,
        has_list: &mut bool,
    ) -> bool {
        let Some(next) = budget.checked_sub(1) else {
            return false;
        };
        *budget = next;
        let mut seen: Vec<&str> = Vec::new();
        let mut node = schema;
        for _ in 0..=DEPTH {
            let target = definitions.target_of(node);
            if let Some(ty) = keyword(node, target, "type").and_then(Value::as_str) {
                return mark(ty, has_obj, has_list);
            }
            if let Some(types) = keyword(node, target, "type").and_then(Value::as_array) {
                if types.is_empty() || types.len() > *budget {
                    return false;
                }
                *budget -= types.len();
                return types
                    .iter()
                    .all(|one| one.as_str().is_some_and(|ty| mark(ty, has_obj, has_list)));
            }
            for union in ["anyOf", "oneOf"] {
                if let Some(members) = keyword(node, target, union).and_then(Value::as_array) {
                    let Some(below) = depth.checked_sub(1) else {
                        return false;
                    };
                    return !members.is_empty()
                        && members.len() <= *budget
                        && members.iter().all(|member| {
                            classify(member, definitions, below, budget, has_obj, has_list)
                        });
                }
            }
            let Some(pointer) = node.get("$ref").and_then(Value::as_str) else {
                break;
            };
            if seen.contains(&pointer) {
                break;
            }
            seen.push(pointer);
            let Some(next_node) = target else {
                break;
            };
            node = next_node;
        }
        false
    }
    let (mut has_obj, mut has_list) = (false, false);
    if classify(
        schema,
        definitions,
        DEPTH,
        budget,
        &mut has_obj,
        &mut has_list,
    ) {
        open_union(has_obj, has_list, in_tag)
    } else {
        Tree::OpenValue {
            in_tag,
            fixed_scalar: false,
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
    /// object takes any pairs.
    fn members(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        self.members_tree(schema, definitions, walk, false)
            .build(self, OPEN_DEPTH)
    }

    #[cfg(test)]
    fn value(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Grammar {
        self.value_tree(schema, definitions, walk)
            .build(self, OPEN_DEPTH)
    }

    fn members_tree(
        &self,
        schema: &Value,
        definitions: Definitions<'_>,
        walk: &mut Walk,
        braced: bool,
    ) -> Tree {
        let target = definitions.target_of(schema);
        let properties = keyword(schema, target, "properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty());
        let Some(properties) = properties else {
            return Tree::OpenObject { braced };
        };
        let required: Vec<&str> = keyword(schema, target, "required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let required = Required::from(required);
        let mut sorted: Vec<(&String, &Value)> = properties.iter().collect();
        sorted.sort_by_cached_key(|(key, _)| key.to_lowercase());
        let req_flags: Vec<bool> = sorted.iter().map(|(key, _)| required.holds(key)).collect();
        // Walk required properties first so an oversized optional sibling cannot exhaust `values`.
        let mut values: Vec<Option<Tree>> = (0..sorted.len()).map(|_| None).collect();
        for pass in [true, false] {
            for (i, &is_req) in req_flags.iter().enumerate() {
                if is_req == pass {
                    values[i] = Some(self.value_tree(sorted[i].1, definitions, walk));
                }
            }
        }
        let pairs: Vec<Pair> = sorted
            .into_iter()
            .zip(values)
            .zip(req_flags)
            .filter_map(|(((key, _), value), required)| {
                Some(Pair {
                    key: key.clone(),
                    value: value?,
                    required,
                    pick: [0; LEVELS],
                })
            })
            .collect();
        Tree::members(pairs, braced)
    }

    fn value_tree(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Tree {
        let Some(depth) = walk.depth.checked_sub(1) else {
            return Tree::OpenValue {
                in_tag: walk.in_tag,
                fixed_scalar: true,
            };
        };
        let Some(values) = walk.values.checked_sub(1) else {
            return schema_open_fallback(
                schema,
                definitions,
                walk.in_tag,
                &mut walk.fallback_budget,
            );
        };
        walk.values = values;
        let pointer = schema.get("$ref").and_then(Value::as_str);
        if let Some(pointer) = pointer {
            if walk.expanding.iter().any(|seen| seen == pointer) {
                return Tree::OpenValue {
                    in_tag: walk.in_tag,
                    fixed_scalar: true,
                };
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
            return Tree::or(branches, || Tree::OpenValue {
                in_tag: walk.in_tag,
                fixed_scalar: false,
            });
        }
        for union in ["anyOf", "oneOf"] {
            if let Some(members) = keyword(schema, target, union).and_then(Value::as_array) {
                let mut branches = Vec::with_capacity(members.len().min(walk.values.max(1)));
                for member in members {
                    if walk.values == 0 {
                        branches.push(Tree::OpenValue {
                            in_tag: walk.in_tag,
                            fixed_scalar: true,
                        });
                        break;
                    }
                    branches.push(self.value_tree(member, definitions, walk));
                }
                return Tree::or(branches, || Tree::OpenValue {
                    in_tag: walk.in_tag,
                    fixed_scalar: false,
                });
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
        match shape(schema, definitions, || {
            if in_tag {
                self.string_tag()
            } else {
                self.string()
            }
        }) {
            Some(("boolean", _)) => Tree::fixed(Grammar::Or(vec![
                Grammar::ConstString("true".to_string()),
                Grammar::ConstString("false".to_string()),
            ])),
            Some(("object", _)) => self.members_tree(schema, definitions, walk, true),
            Some(("array", _)) => self.list_tree(schema, definitions, walk),
            Some(("null", _)) => Tree::fixed(Grammar::ConstString(self.spelling.null.to_string())),
            Some((_, value)) => Tree::fixed(value),
            None => Tree::OpenValue {
                in_tag,
                fixed_scalar: false,
            },
        }
    }

    fn list_tree(&self, schema: &Value, definitions: Definitions<'_>, walk: &mut Walk) -> Tree {
        let target = definitions.target_of(schema);
        let Some(items) = keyword(schema, target, "items").filter(|items| items.is_object()) else {
            return Tree::OpenList;
        };
        let was = walk.in_tag;
        walk.in_tag = true;
        let item = self.value_tree(items, definitions, walk);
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

    /// Containers use `Tag` so xgrammar 0.1.33 compiles repeated items before `}` / `]`; strings
    /// inside them use `Tag` too so `}` and `]` stay allowed inside string text.
    fn any_value(&self, depth: usize, in_tag: bool) -> Grammar {
        let string = if in_tag {
            self.string_tag()
        } else {
            self.string()
        };
        let mut choices = vec![string, Grammar::Regex(self.literal())];
        if let Some(below) = depth.checked_sub(1) {
            choices.push(self.open_object(below));
            choices.push(self.open_list(below));
        }
        Grammar::Or(choices)
    }

    fn open_object(&self, depth: usize) -> Grammar {
        Grammar::Tag(Tag::new(
            "{".to_string(),
            any_pairs(self.any_value(depth, true)),
            "}".to_string(),
        ))
    }

    fn open_list(&self, depth: usize) -> Grammar {
        Grammar::Tag(Tag::new(
            "[".to_string(),
            Grammar::Optional(Box::new(repeated(self.any_value(depth, true), ","))),
            "]".to_string(),
        ))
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

    fn literal() -> String {
        format!("{LITERALS}|null")
    }

    fn untyped_with(string: &Value, tagged: &Value, literal: &str, depth: usize) -> Value {
        let mut choices = vec![
            string.clone(),
            value!({"type": "regex", "pattern": literal}),
        ];
        if let Some(below) = depth.checked_sub(1) {
            let inner = untyped_with(tagged, tagged, literal, below);
            let pair = value!({"type": "sequence", "elements": [
                {"type": "regex", "pattern": KEY},
                {"type": "const_string", "value": ":"},
                inner,
            ]});
            choices.push(value!({
                "type": "tag",
                "begin": "{",
                "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                    pair,
                    {"type": "star", "content": then(pair)},
                ]}},
                "end": "}",
            }));
            choices.push(value!({
                "type": "tag",
                "begin": "[",
                "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                    inner,
                    {"type": "star", "content": then(inner)},
                ]}},
                "end": "]",
            }));
        }
        value!({"type": "or", "elements": choices})
    }

    fn scalar() -> Value {
        untyped_with(&text(), &text_tag(), &literal(), 0)
    }

    fn scalar_tag() -> Value {
        untyped_with(&text_tag(), &text_tag(), &literal(), 0)
    }

    fn untyped() -> Value {
        untyped_with(&text(), &text_tag(), &literal(), OPEN_DEPTH)
    }

    fn untyped_tag() -> Value {
        untyped_with(&text_tag(), &text_tag(), &literal(), OPEN_DEPTH)
    }

    fn list_tag(item: Value) -> Value {
        value!({
            "type": "tag",
            "begin": "[",
            "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                item,
                {"type": "star", "content": then(item)},
            ]}},
            "end": "]",
        })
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
        let string_tag = value!({
            "type": "tag",
            "begin": "<escape>",
            "content": {"type": "any_text", "excludes": ["<escape>", "<end_function_call>"]},
            "end": "<escape>",
        });
        let extra = untyped_with(
            &string,
            &string_tag,
            &format!("{LITERALS}|None"),
            OPEN_DEPTH,
        );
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
        assert_eq!(members[2], then(pair("recipients", list_tag(text_tag()))));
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
            untyped_tag()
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
                    list_tag(text_tag()),
                    {"type": "const_string", "value": "null"},
                ]})
            ))
        );
        assert_eq!(members[3], then(pair("tree", list_tag(scalar_tag()))));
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
        assert!(grammar.nodes() <= NODES, "{} nodes", grammar.nodes());
        let written = serde_json::to_string(&grammar.to_json()).expect("JSON");
        for i in 0..10 {
            assert!(written.contains(&format!("\"o{i}:\"")), "{written}");
        }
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
    fn precomputed_open_node_counts_match_built_grammars() {
        let ends = Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        };
        for d in 0..LEVELS {
            assert_eq!(
                ends.any_value(d, true).nodes(),
                VALUE_TAG[d],
                "VALUE_TAG[{d}]"
            );
            assert_eq!(
                ends.any_value(d, false).nodes(),
                VALUE_OUT[d],
                "VALUE_OUT[{d}]"
            );
            assert_eq!(ends.open_object(d).nodes(), OPEN_OBJ[d], "OPEN_OBJ[{d}]");
            assert_eq!(ends.open_list(d).nodes(), OPEN_LIST[d], "OPEN_LIST[{d}]");
            assert_eq!(
                super::any_pairs(ends.any_value(d, false)).nodes(),
                ANY_PAIRS[d],
                "ANY_PAIRS[{d}]"
            );
        }
    }

    fn gemma4_ends() -> Ends<'static> {
        Ends {
            call_exits: &["<tool_call|>"],
            spelling: Spelling::GEMMA4,
        }
    }

    fn obj_of(count: usize, property: Value) -> Value {
        let mut properties = serde_json::Map::new();
        for i in 0..count {
            properties.insert(format!("k{i:02}"), property.clone());
        }
        value!({"type": "object", "properties": properties})
    }

    #[test]
    fn open_values_shrink_before_an_object_loses_its_names_and_lists_stay_within_the_cap() {
        let ends = gemma4_ends();

        let fetch = value!({
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST"]},
                "headers": {"type": "object"},
                "params": {"type": "object"},
                "body": {"type": "object"},
                "extra": {"type": "object"},
            },
            "required": ["url"],
        });
        let g = ends.members(&fetch, Definitions::of(&fetch), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        let deep_obj =
            serde_json::to_string(&ends.open_object(OPEN_DEPTH).to_json()).expect("JSON");
        assert!(json.contains(&deep_obj), "fetch keeps full OPEN_DEPTH");
        assert!(json.contains("\"url:\"") && json.contains("\"method:\""));

        let nine = obj_of(9, value!({"type": "object"}));
        let g = ends.members(&nine, Definitions::of(&nine), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        let d1_obj = serde_json::to_string(&ends.open_object(1).to_json()).expect("JSON");
        assert!(json.contains(&d1_obj), "9 open objects shrink to depth 1");
        for i in 0..9 {
            assert!(json.contains(&format!("\"k{i:02}:\"")));
        }

        let rows20 = value!({
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": obj_of(20, value!({"type": "array", "items": {"type": "string"}}))},
            },
            "required": ["rows"],
        });
        let g = ends.members(&rows20, Definitions::of(&rows20), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"rows:\""));
        assert!(json.contains("\"begin\":\"[\""));

        let tagged_list = value!({
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"]}},
            },
            "required": ["items"],
        });
        let g = ends.members(
            &tagged_list,
            Definitions::of(&tagged_list),
            &mut Walk::new(),
        );
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(
            json.contains(&serde_json::to_string(&text_tag()).expect("JSON")),
            "strings inside tagged lists use string_tag so ] and }} stay valid"
        );

        for open_schema in [
            value!({"type": "object", "allOf": [{"properties": {"a": {"type": "string"}}}]}),
            value!({"type": "object", "patternProperties": {"^.*$": {"type": "integer"}}}),
            value!({
                "type": "object",
                "$defs": {"T": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}},
                "$ref": "#/$defs/T",
                "properties": {},
            }),
        ] {
            let g = ends.members(
                &open_schema,
                Definitions::of(&open_schema),
                &mut Walk::new(),
            );
            assert_eq!(g.to_json(), any_pairs());
        }
    }

    #[test]
    fn oversized_containers_collapse_without_dropping_enums_or_required_subtrees() {
        let ends = gemma4_ends();

        let method_and_z = value!({
            "type": "object",
            "properties": {
                "method": {"type": "string", "enum": ["e0", "e1", "e2", "e3", "e4", "e5"]},
                "z": {
                    "type": "object",
                    "properties": (0..23).map(|i| (format!("k{i:02}"), value!({"type": "array", "items": {"type": "string"}}))).collect::<serde_json::Map<_, _>>(),
                    "required": ["k22"],
                },
            },
            "required": ["z"],
        });
        let g = ends.members(
            &method_and_z,
            Definitions::of(&method_and_z),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("<|\\\"|>e5<|\\\"|>"), "method enum preserved");
        assert!(json.contains("\"z:\""));

        let payload_obj = value!({
            "type": "object",
            "properties": {
                "x": {"type": "object", "properties": {"y": {"type": "array", "items": {"type": "string"}}}, "required": ["y"]}
            },
            "required": ["x"],
        });
        let mut bp = serde_json::Map::new();
        for i in 0..25 {
            bp.insert(format!("k{i:02}"), value!({"type": "string"}));
        }
        bp.insert("payload".into(), payload_obj.clone());
        let req_b = value!({"type": "object", "properties": bp, "required": ["payload"]});

        let a_no_req = obj_of(16, value!({"type": "object"}));
        let req_priority = value!({
            "type": "object",
            "properties": {"a": a_no_req, "b": req_b.clone()},
            "required": ["a", "b"],
        });
        let g = ends.members(
            &req_priority,
            Definitions::of(&req_priority),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"payload:\"") && json.contains("\"y:\""));

        let mut zp = serde_json::Map::new();
        for i in 0..16 {
            zp.insert(format!("z{i:02}"), value!({"type": "object"}));
        }
        let opt_z = value!({"type": "object", "properties": zp, "required": ["z10"]});
        let opt_vs_req = value!({
            "type": "object",
            "properties": {"b": req_b, "z": opt_z},
            "required": ["b"],
        });
        let g = ends.members(&opt_vs_req, Definitions::of(&opt_vs_req), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"payload:\"") && json.contains("\"y:\""));
        assert!(!json.contains("\"z10:\""), "optional z collapsed first");

        let mut big_req_sub = obj_of(12, value!({"type": "object"}));
        big_req_sub["required"] = value!(["k11"]);
        let mut b_big_sub = serde_json::Map::new();
        b_big_sub.insert("a_payload".into(), big_req_sub);
        for i in 0..18 {
            b_big_sub.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        let mut small_opt_z = obj_of(10, value!({"type": "object"}));
        small_opt_z["required"] = value!(["k09"]);
        let opt_small_vs_req_big = value!({
            "type": "object",
            "properties": {
                "b": {"type": "object", "properties": b_big_sub, "required": ["a_payload"]},
                "c": {"type": "string", "enum": (0..1200).map(|i| format!("m{i:04}")).collect::<Vec<_>>()},
                "z": small_opt_z,
            },
            "required": ["b", "c"],
        });
        let g = ends.members(
            &opt_small_vs_req_big,
            Definitions::of(&opt_small_vs_req_big),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(
            json.contains("\"k11:\""),
            "smaller optional z collapses before larger required b.a_payload"
        );

        let nested_opt_in_req = value!({
            "type": "object",
            "properties": {
                "b": {
                    "type": "object",
                    "properties": {
                        "a_sub": obj_of(16, value!({"type": "object"})),
                        "payload": payload_obj,
                    },
                    "required": ["payload"],
                },
                "c": {"type": "string", "enum": (0..700).map(|i| format!("v{i:03}")).collect::<Vec<_>>()},
            },
            "required": ["b", "c"],
        });
        let g = ends.members(
            &nested_opt_in_req,
            Definitions::of(&nested_opt_in_req),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"payload:\"") && json.contains("\"y:\"") && json.contains("v699"));
        assert!(!json.contains("\"k00:\""), "inner optional a_sub collapsed");

        let e8: Vec<Value> = (0..8).map(|i| value!(format!("v{i}"))).collect();
        let mut anyof_props = serde_json::Map::new();
        for i in 0..21 {
            anyof_props.insert(format!("a{i:02}"), value!({"type": "string", "enum": e8}));
        }
        anyof_props.insert(
            "z".into(),
            value!({"anyOf": [
                {"type": "array", "items": {"type": "integer"}},
                obj_of(16, value!({"type": "object"})),
            ]}),
        );
        let anyof_schema = value!({"type": "object", "properties": anyof_props, "required": ["z"]});
        let g = ends.members(
            &anyof_schema,
            Definitions::of(&anyof_schema),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"type\":\"integer\""), "int[] branch kept");
        assert!(json.contains("\"a20:\""), "optional enums kept");

        let mut rows_props = serde_json::Map::new();
        for i in 0..23 {
            rows_props.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        rows_props.insert(
            "rows".into(),
            value!({"type": "array", "items": obj_of(17, value!({"type": "object"}))}),
        );
        let rows_schema =
            value!({"type": "object", "properties": rows_props, "required": ["rows"]});
        let g = ends.members(
            &rows_schema,
            Definitions::of(&rows_schema),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"rows:\"") && json.contains("\"begin\":\"{\""));

        let mut defs = serde_json::Map::new();
        defs.insert("L0".into(), obj_of(3, value!({"type": "string"})));
        for i in 1..=100 {
            defs.insert(
                format!("L{i}"),
                value!({"type": "array", "items": {"$ref": format!("#/$defs/L{}", i - 1)}}),
            );
        }
        let mut arr5 = serde_json::Map::new();
        let mut req5 = Vec::new();
        for i in 0..5 {
            let k = format!("a{i:03}");
            arr5.insert(k.clone(), value!({"$ref": "#/$defs/L100"}));
            req5.push(value!(k));
        }
        let nested_lists =
            value!({"type": "object", "$defs": defs, "properties": arr5, "required": req5});
        let g = ends.members(
            &nested_lists,
            Definitions::of(&nested_lists),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        for i in 0..5 {
            assert!(json.contains(&format!("\"a{i:03}:\"")));
        }
    }

    #[test]
    fn required_properties_walk_before_optional_and_exhausted_budget_preserves_containers() {
        let ends = gemma4_ends();

        let mut huge_props = serde_json::Map::new();
        let mut huge_req = Vec::new();
        for i in 0..255 {
            let k = format!("p{i:03}");
            huge_props.insert(k.clone(), value!({"type": "boolean"}));
            huge_req.push(value!(k));
        }
        let huge_arr = value!({"type": "array", "items": {"type": "object", "properties": huge_props, "required": huge_req}});
        let opt_a_req_b = value!({
            "type": "object",
            "properties": {
                "a": huge_arr.clone(),
                "b": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["b"],
        });
        let g = ends.members(
            &opt_a_req_b,
            Definitions::of(&opt_a_req_b),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        let str_list = serde_json::to_string(&list_tag(text_tag())).expect("JSON");
        assert!(
            json.contains(&str_list),
            "required b walked before optional a"
        );

        let both_req = value!({
            "type": "object",
            "$defs": {
                "AliasArr": {"$ref": "#/$defs/LeafArr"},
                "LeafArr": {"type": "array", "items": {"type": "string"}},
                "Cycle": {"$ref": "#/$defs/Cycle"},
            },
            "properties": {
                "a": huge_arr,
                "b_arr": {"$ref": "#/$defs/AliasArr"},
                "c_obj": {"type": "object"},
                "d_union": {"type": ["object", "array"]},
                "e_nested": {"anyOf": [
                    {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "array", "items": {"type": "boolean"}}]},
                    {"type": "object"},
                ]},
                "f_cycle": {"$ref": "#/$defs/Cycle"},
                "g_mixed": {"anyOf": [{"type": "array"}, {"type": "string"}]},
            },
            "required": ["a", "b_arr", "c_obj", "d_union", "e_nested", "f_cycle", "g_mixed"],
        });
        let g = ends.members(&both_req, Definitions::of(&both_req), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let root_elems = g.to_json()["elements"]
            .as_array()
            .expect("7 required pairs")
            .clone();
        assert_eq!(root_elems.len(), 7);
        let val_of = |idx: usize| &root_elems[idx]["elements"][1]["elements"][1];
        assert_eq!(val_of(1)["type"], "tag");
        assert_eq!(val_of(1)["begin"], "[");
        assert_eq!(val_of(2)["type"], "tag");
        assert_eq!(val_of(2)["begin"], "{");
        assert_eq!(val_of(3)["type"], "or");
        assert_eq!(val_of(3)["elements"][0]["begin"], "{");
        assert_eq!(val_of(3)["elements"][1]["begin"], "[");
        assert_eq!(val_of(4)["type"], "or");
        assert_eq!(val_of(4)["elements"][0]["begin"], "{");
        assert_eq!(val_of(4)["elements"][1]["begin"], "[");
        assert_eq!(val_of(5)["type"], "or");
        assert_eq!(val_of(6)["type"], "or");

        let union_4096: Vec<Value> = (0..4096).map(|_| value!({"type": "array"})).collect();
        let mut dos_props = serde_json::Map::new();
        for i in 0..256 {
            dos_props.insert(format!("k{i:04}"), value!({"type": "boolean"}));
        }
        dos_props.insert("u_big".into(), value!({"$ref": "#/$defs/U"}));
        dos_props.insert("z_arr".into(), value!({"type": "array"}));
        let dos = value!({
            "type": "object",
            "$defs": {"U": {"anyOf": union_4096}},
            "properties": dos_props,
            "required": (0..256).map(|i| format!("k{i:04}")).chain(["u_big".to_string(), "z_arr".to_string()]).collect::<Vec<_>>(),
        });
        let mut walk = Walk::new();
        let g = ends.members(&dos, Definitions::of(&dos), &mut walk);
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        assert_eq!(walk.values, 0);
        assert!(
            walk.fallback_budget > 0,
            "oversized anyOf bailed in O(1) without draining fallback_budget"
        );
        let dos_json = g.to_json();
        let z_val =
            &dos_json["elements"].as_array().expect("258 pairs")[257]["elements"][1]["elements"][1];
        assert_eq!(z_val["type"], "tag");
        assert_eq!(z_val["begin"], "[");
    }

    #[test]
    fn per_child_upgrade_top_down_slack_and_tree_costs_stay_exact() {
        let ends = gemma4_ends();

        let nine_str = obj_of(9, value!({"type": "string"}));
        let fifteen_lists = obj_of(15, value!({"type": "array", "items": nine_str}));
        let mut ap = serde_json::Map::new();
        for i in 0..21 {
            ap.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        ap.insert(
            "z".into(),
            value!({"type": "array", "items": fifteen_lists}),
        );
        let mut bp = serde_json::Map::new();
        for i in 0..7 {
            bp.insert(format!("x{i}"), value!({}));
        }
        let attack_c = value!({
            "type": "object",
            "properties": {
                "a": {"type": "object", "properties": ap},
                "b": {"type": "object", "properties": bp},
            },
            "required": ["a", "b"],
        });
        let g = ends.members(&attack_c, Definitions::of(&attack_c), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        let x0_d1 = serde_json::to_string(&pair(
            "x0",
            untyped_with(&text(), &text_tag(), &literal(), 1),
        ))
        .expect("JSON");
        assert!(
            json.contains(&x0_d1),
            "top-down slack upgrades b.x0 to depth 1"
        );

        let big_or = value!({
            "type": "object",
            "properties": {
                "x": {"anyOf": (0..20).map(|_| value!({"type": "object"})).collect::<Vec<_>>()},
                "y": {},
            },
            "required": ["x", "y"],
        });
        let tree = ends.members_tree(&big_or, Definitions::of(&big_or), &mut Walk::new(), false);
        let costs = tree.costs();
        for (d, &want) in costs.iter().enumerate() {
            let built = ends
                .members_tree(&big_or, Definitions::of(&big_or), &mut Walk::new(), false)
                .build_with_slack(&ends, d, 0)
                .0;
            assert_eq!(built.nodes(), want, "exact cost at depth {d}");
        }
        let g = tree.build(&ends, OPEN_DEPTH);
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());

        let big_enum_list = value!({
            "type": "object",
            "properties": {
                "xs": {"type": "array", "items": {"type": "string", "enum": (0..2100).map(|i| format!("w{i:04}")).collect::<Vec<_>>()}},
            },
            "required": ["xs"],
        });
        let g = ends.members(
            &big_enum_list,
            Definitions::of(&big_enum_list),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());

        let list_of_or = value!({
            "type": "object",
            "properties": {
                "xs": {"type": "array", "items": {"anyOf": [
                    {"type": "array", "items": {"type": "integer"}},
                    obj_of(16, value!({"type": "object"})),
                ]}},
            },
            "required": ["xs"],
        });
        let g = ends.members(&list_of_or, Definitions::of(&list_of_or), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(
            json.contains("\"type\":\"integer\""),
            "list keeps int[] branch when collapsing sibling"
        );

        let or_over_nodes = value!({
            "type": "object",
            "properties": {
                "u": {"anyOf": [
                    obj_of(16, value!({"type": "object"})),
                    obj_of(16, value!({"type": "object"})),
                ]},
            },
            "required": ["u"],
        });
        let g = ends.members(
            &or_over_nodes,
            Definitions::of(&or_over_nodes),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());

        assert!(
            ends.value(
                &big_enum_list["properties"]["xs"],
                Definitions::of(&big_enum_list),
                &mut Walk::new(),
            )
            .nodes()
                <= NODES
        );
        assert!(
            ends.value(
                &or_over_nodes["properties"]["u"],
                Definitions::of(&or_over_nodes),
                &mut Walk::new(),
            )
            .nodes()
                <= NODES
        );
        assert!(
            ends.value(
                &big_or["properties"]["x"],
                Definitions::of(&big_or),
                &mut Walk::new(),
            )
            .nodes()
                <= NODES
        );

        let small_braced = obj_of(2, value!({"type": "string"}));
        let braced_tree = ends.value_tree(
            &small_braced,
            Definitions::of(&small_braced),
            &mut Walk::new(),
        );
        let braced_costs = braced_tree.costs();
        for (d, &want) in braced_costs.iter().enumerate() {
            let built = ends
                .value_tree(
                    &small_braced,
                    Definitions::of(&small_braced),
                    &mut Walk::new(),
                )
                .build_with_slack(&ends, d, 0)
                .0;
            assert_eq!(built.nodes(), want, "braced cost at {d}");
        }

        let mut ap_obj = serde_json::Map::new();
        for i in 0..21 {
            ap_obj.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        let fifteen_lists2 = obj_of(
            15,
            value!({"type": "array", "items": obj_of(9, value!({"type": "string"}))}),
        );
        ap_obj.insert("z".into(), fifteen_lists2);
        let partial_schema = value!({
            "type": "object",
            "properties": {
                "a": {"type": "object", "properties": ap_obj},
                "b": {"type": "object", "properties": bp},
            },
            "required": ["a", "b"],
        });
        let ptree = ends.members_tree(
            &partial_schema,
            Definitions::of(&partial_schema),
            &mut Walk::new(),
            false,
        );
        let pcosts = ptree.costs();
        let pbuilt = ptree.build_with_slack(&ends, OPEN_DEPTH, 0).0;
        assert_eq!(pbuilt.nodes(), pcosts[OPEN_DEPTH]);
        assert!(
            serde_json::to_string(&pbuilt.to_json())
                .expect("JSON")
                .contains(&x0_d1),
            "finalize_members partial upgrade bumps b to depth 1 without slack"
        );

        let mut list_item_props = serde_json::Map::new();
        for i in 0..19 {
            list_item_props.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        list_item_props.insert("z_payload".into(), value!({"type": "string"}));
        let list_req_wrapper = value!({
            "type": "object",
            "properties": {
                "a": obj_of(14, value!({"type": "object"})),
                "b": {"type": "object", "properties": {
                    "items": {"type": "array", "items": {
                        "type": "object", "properties": list_item_props, "required": ["z_payload"],
                    }},
                }},
            },
            "required": ["a", "b"],
        });
        let g = ends.members(
            &list_req_wrapper,
            Definitions::of(&list_req_wrapper),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        assert!(
            serde_json::to_string(&g.to_json())
                .expect("JSON")
                .contains("\"z_payload:\""),
            "List::has_required protects nested required payload"
        );

        let mut or_obj_props = serde_json::Map::new();
        for i in 0..26 {
            or_obj_props.insert(format!("s{i:02}"), value!({"type": "string"}));
        }
        or_obj_props.insert("z_payload".into(), value!({"type": "string"}));
        let or_req_wrapper = value!({
            "type": "object",
            "properties": {
                "a": obj_of(14, value!({"type": "object"})),
                "b": {"type": "object", "properties": {
                    "u": {"anyOf": [
                        {"type": "null"},
                        {"type": "object", "properties": or_obj_props, "required": ["z_payload"]},
                    ]},
                }},
            },
            "required": ["a", "b"],
        });
        let g = ends.members(
            &or_req_wrapper,
            Definitions::of(&or_req_wrapper),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        assert!(
            serde_json::to_string(&g.to_json())
                .expect("JSON")
                .contains("\"z_payload:\""),
            "Or::has_required protects nested required payload"
        );

        let mut d_props = serde_json::Map::new();
        for i in 0..15 {
            d_props.insert(format!("d{i:02}"), value!({"type": "object"}));
        }
        let d_req_obj = value!({"type": "object", "properties": d_props, "required": ["d14"]});
        let inner_vs_d = value!({
            "type": "object",
            "properties": {
                "b": {"type": "object", "properties": {
                    "a_sub": obj_of(12, value!({"type": "object"})),
                    "payload": {"type": "string"},
                }, "required": ["payload"]},
                "d": d_req_obj.clone(),
            },
            "required": ["b", "d"],
        });
        let g = ends.members(&inner_vs_d, Definitions::of(&inner_vs_d), &mut Walk::new());
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"payload:\"") && json.contains("\"d14:\""));

        let list_inner_vs_d = value!({
            "type": "object",
            "properties": {
                "b": {"type": "array", "items": {"type": "object", "properties": {
                    "a_sub": obj_of(10, value!({"type": "object"})),
                    "payload": {"type": "string"},
                }, "required": ["payload"]}},
                "d": d_req_obj,
            },
            "required": ["b", "d"],
        });
        let g = ends.members(
            &list_inner_vs_d,
            Definitions::of(&list_inner_vs_d),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(json.contains("\"payload:\"") && json.contains("\"d14:\""));

        let small_list_req = value!({
            "type": "object",
            "properties": {
                "a": {"type": "array", "items": {"type": "object", "properties": {"s": {"type": "string"}}}},
                "b": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "id2": {"type": "string"}}, "required": ["id", "id2"]}},
                "c": {"type": "string", "enum": (0..4035).map(|i| format!("e{i:04}")).collect::<Vec<_>>()},
            },
            "required": ["a", "b", "c"],
        });
        let g = ends.members(
            &small_list_req,
            Definitions::of(&small_list_req),
            &mut Walk::new(),
        );
        assert!(g.nodes() <= NODES, "{} nodes", g.nodes());
        let json = serde_json::to_string(&g.to_json()).expect("JSON");
        assert!(
            json.contains("\"id:\""),
            "small required list item protected"
        );
    }
}
