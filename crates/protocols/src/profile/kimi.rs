//! Kimi/Moonshot contract rules (Kimi-Vendor-Verifier).
//!
//! The sampling, thinking and strict tool schema rules are K3's alone; other
//! Kimi and Moonshot models keep OpenAI's ranges. The stream usage default is
//! Kimi-wide, as the verifier expects. Only requests entering through
//! `ValidatedJson` reach these rules; the Responses conversion builds its chat
//! request without them.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::{invalid, invalid_at, Tool},
    ext::kimi::DeclaredTools,
};

/// Tool names longer than this are rejected (KVV pins 257).
const MAX_TOOL_NAME_LEN: usize = 256;

/// Sampling defaults the K3 serving requirements fix to the official values;
/// applied when the client omits the field so a self-hosted engine does not
/// substitute its own. `max_tokens` is left to the engine: the manual's
/// documented default is inconsistent (262144 vs 32768).
const DEFAULT_TEMPERATURE: f32 = TEMPERATURES[2];
const DEFAULT_TOP_P: f32 = TOP_P;

/// Sampling values the verifier requires accepted (KVV tests/params
/// IMMUTABLE_PARAMS, thinking and non-thinking sets combined); anything else
/// must be rejected. The official API pins temperature to 1.0 alone, but the
/// verifier asserts 0.0 and 0.6 accepted too.
const TEMPERATURES: [f32; 3] = [0.0, 0.6, 1.0];
const TOP_P: f32 = 0.95;

/// `thinking.effort` levels the K3 renderer accepts.
const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];

pub(super) fn normalize_chat(req: &mut ChatCompletionRequest) {
    // KVV tests/prompt_tokens reads usage from streams sent without stream_options.
    if req.stream {
        req.stream_options
            .get_or_insert_default()
            .include_usage
            .get_or_insert(true);
    }
    if !is_k3(&req.model) {
        return;
    }
    req.temperature.get_or_insert(DEFAULT_TEMPERATURE);
    req.top_p.get_or_insert(DEFAULT_TOP_P);
    req.presence_penalty.get_or_insert(0.0);
    req.frequency_penalty.get_or_insert(0.0);
    req.n.get_or_insert(1);
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if is_k3(&req.model) {
        validate_sampling(req)?;
        validate_thinking(req)?;
        validate_strict_tool_schemas(req)?;
    }
    validate_message_tools(req)
}

/// K3 dynamic tools: the tools declared on system and developer messages, in
/// message order. They stand next to the request-level `tools` everywhere a
/// tool name is resolved after validation (the response spec, tool-call
/// parsing, the `tool_choice` constraint). Malformed declarations are
/// [`validate_message_tools`]'s business and are skipped here.
pub(super) fn dynamic_tools(req: &ChatCompletionRequest) -> impl Iterator<Item = &Tool> {
    req.messages.iter().flat_map(|message| match message {
        ChatMessage::System { ext, .. } => ext
            .tools
            .as_ref()
            .and_then(DeclaredTools::typed)
            .unwrap_or_default(),
        ChatMessage::Developer { ext, .. } => ext
            .tools
            .as_ref()
            .and_then(DeclaredTools::typed)
            .unwrap_or_default(),
        _ => &[],
    })
}

/// K3 dynamic tools (KVV test_dynamic_tools): rejected on user/assistant; on system
/// and developer they must be unique `function` tools with identifier names and empty content.
fn validate_message_tools(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    // Request-level names only seed the duplicate set; their shape is not judged.
    let mut seen: HashSet<&str> = req
        .tools
        .as_deref()
        .into_iter()
        .flatten()
        .map(|t| t.function.name.as_str())
        .collect();
    for (i, msg) in req.messages.iter().enumerate() {
        let (role, content, tools) = match msg {
            ChatMessage::User { ext, .. } if ext.tools.is_some() => {
                return Err(on_role("tools_role_restricted", "user", "is not allowed"));
            }
            ChatMessage::Assistant { ext, .. } if ext.tools.is_some() => {
                return Err(on_role(
                    "tools_role_restricted",
                    "assistant",
                    "is not allowed",
                ));
            }
            ChatMessage::System { content, ext, .. } => ("system", content, ext.tools.as_ref()),
            ChatMessage::Developer { content, ext, .. } => {
                ("developer", content, ext.tools.as_ref())
            }
            _ => continue,
        };
        let tools = match tools {
            None => continue,
            Some(DeclaredTools::Malformed(_)) => {
                return Err(on_role(
                    "tools_malformed",
                    role,
                    "must be a list of tool declarations",
                ));
            }
            Some(DeclaredTools::Tools(tools)) => tools,
        };
        // An empty list renders as a plain system message, so its content stays legal.
        if tools.is_empty() {
            continue;
        }
        if has_content(content) {
            return Err(on_role(
                "tools_content_conflict",
                role,
                "requires empty content",
            ));
        }
        for (j, tool) in tools.iter().enumerate() {
            let at = || format!("messages[{i}].tools[{j}]");
            if tool.tool_type != "function" {
                return Err(invalid(
                    "tool_type_unsupported",
                    format!("{}: tool type must be 'function'", at()),
                ));
            }
            let name = tool.function.name.as_str();
            if !is_valid_tool_name(name) {
                return Err(invalid(
                    "tool_name_invalid",
                    format!(
                        "{}: tool name must match [A-Za-z_][A-Za-z0-9_]* and be at most {MAX_TOOL_NAME_LEN} characters",
                        at()
                    ),
                ));
            }
            if !seen.insert(name) {
                return Err(invalid(
                    "tool_name_duplicate",
                    format!("{}: duplicate tool name '{name}'", at()),
                ));
            }
        }
    }
    Ok(())
}

fn has_content(content: &MessageContent) -> bool {
    match content {
        MessageContent::Text(text) => !text.is_empty(),
        MessageContent::Parts(parts) => !parts.is_empty(),
    }
}

/// `[A-Za-z_][A-Za-z0-9_]*`, at most [`MAX_TOOL_NAME_LEN`] bytes.
fn is_valid_tool_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= MAX_TOOL_NAME_LEN
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn on_role(code: &'static str, role: &str, rule: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("'tools' on a message with role '{role}' {rule}"),
    )
}

/// Whether a model id names Kimi K3, the only Kimi model with pinned sampling and thinking rules.
fn is_k3_name(model: &str) -> bool {
    model.split('/').any(|segment| {
        super::starts_with_ignore_ascii_case(segment, "kimi-k3")
            || super::starts_with_ignore_ascii_case(segment, "kimi_k3")
    })
}

/// Whether `model` is served as Kimi K3: by a name that carries its contract
/// (an opaque alias of a K3 served model is K3), else by its own name.
fn is_k3(model: &str) -> bool {
    super::served_under(model, is_k3_name)
}

/// Immutable sampling parameters: the contract fixes them, so any other value
/// is a 400 rather than a silently different sampling regime.
fn validate_sampling(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if let Some(t) = req.temperature {
        if !TEMPERATURES.iter().any(|allowed| approx_eq(t, *allowed)) {
            return Err(pinned(
                "temperature_not_allowed",
                "temperature",
                "0, 0.6 or 1",
            ));
        }
    }
    if req.top_p.is_some_and(|p| !approx_eq(p, TOP_P)) {
        return Err(pinned("top_p_not_allowed", "top_p", "0.95"));
    }
    if req.presence_penalty.is_some_and(|p| !approx_eq(p, 0.0)) {
        return Err(pinned(
            "presence_penalty_not_allowed",
            "presence_penalty",
            "0",
        ));
    }
    if req.frequency_penalty.is_some_and(|p| !approx_eq(p, 0.0)) {
        return Err(pinned(
            "frequency_penalty_not_allowed",
            "frequency_penalty",
            "0",
        ));
    }
    if req.n.is_some_and(|n| n != 1) {
        return Err(pinned("n_not_allowed", "n", "1"));
    }
    Ok(())
}

/// K3 takes `effort` in low/high/max and no `adaptive`; `keep` is left to the renderer.
fn validate_thinking(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    let Some(thinking) = &req.thinking else {
        return Ok(());
    };
    if thinking.r#type == Some(ThinkingType::Adaptive) {
        return Err(pinned(
            "thinking_type_not_supported",
            "thinking.type",
            "enabled or disabled",
        ));
    }
    if thinking
        .effort
        .as_deref()
        .is_some_and(|effort| !THINKING_EFFORTS.contains(&effort))
    {
        return Err(pinned(
            "thinking_effort_invalid",
            "thinking.effort",
            "low, high or max",
        ));
    }
    Ok(())
}

/// A strict tool whose parameters declare a schema no finite value satisfies
/// is refused: a value of such a schema would nest without end, as its
/// required properties, the `prefixItems` entries before the `minItems` of an
/// array or its items where `minItems` exceeds the length of `prefixItems`
/// lead back into the recursion. Only that recursion is judged; keywords that
/// conflict otherwise are left to the engine. The request-level tools and the
/// tools declared on system and developer messages are judged alike.
fn validate_strict_tool_schemas(
    req: &ChatCompletionRequest,
) -> Result<(), validator::ValidationError> {
    for (index, tool) in req.tools.as_deref().into_iter().flatten().enumerate() {
        validate_strict_tool_schema(tool, || format!("tools[{index}]"))?;
    }
    for (at, message) in req.messages.iter().enumerate() {
        let declared = match message {
            ChatMessage::System { ext, .. } => ext.tools.as_ref().and_then(DeclaredTools::typed),
            ChatMessage::Developer { ext, .. } => ext.tools.as_ref().and_then(DeclaredTools::typed),
            _ => None,
        };
        for (index, tool) in declared.into_iter().flatten().enumerate() {
            validate_strict_tool_schema(tool, || format!("messages[{at}].tools[{index}]"))?;
        }
    }
    Ok(())
}

/// Refuses `tool` when it is strict and its parameters declare a schema no
/// finite value satisfies; `place` names where the request holds the tool.
fn validate_strict_tool_schema(
    tool: &Tool,
    place: impl FnOnce() -> String,
) -> Result<(), validator::ValidationError> {
    if tool.function.strict != Some(true) {
        return Ok(());
    }
    let Some(parameters) = &tool.function.parameters else {
        return Ok(());
    };
    if SchemaGraph::read(parameters).every_declared_schema_is_finite() {
        return Ok(());
    }
    let field = format!("{}.function.parameters", place());
    let message = format!(
        "Invalid schema for function '{}' ({field}): a schema it declares recurses without \
         end, so no finite value satisfies it",
        tool.function.name
    );
    Err(invalid_at(field, "invalid_function_parameters", message))
}

/// The schemas a tool's parameters declare, each read once: a schema is known
/// by its place in the parameters, and a `$ref` to `#` or to a pointer into
/// them (`#/$defs/...`, `#/definitions/...`) stands for the schema it points
/// at. The parameters are schema 0.
struct SchemaGraph<'a> {
    root: &'a Value,
    ids: HashMap<*const Value, usize>,
    nodes: Vec<SchemaNode>,
}

/// One schema of a [`SchemaGraph`], by the ids of the schemas it names.
#[derive(Default)]
struct SchemaNode {
    /// Schemas every value of this one holds a value of: the required
    /// properties of an object, the `prefixItems` entries before the
    /// `minItems` of an array and its items where `minItems` exceeds the
    /// length of `prefixItems`, each `allOf` branch and the `$ref` target.
    needs: Vec<usize>,
    /// The branches of each `anyOf` and `oneOf`, and the two kinds of a `type`
    /// list of object and array: a value holds one of them.
    alternatives: Vec<Vec<usize>>,
    /// Schemas judged in their own right wherever this one is: every property,
    /// required or not, and the `prefixItems` entries and the items where the
    /// type names one kind, each `allOf` branch and the `$ref` target.
    /// A branch of an alternative is judged only through the schema that holds
    /// it, which needs one finite branch.
    declares: Vec<usize>,
}

impl<'a> SchemaGraph<'a> {
    fn read(root: &'a Value) -> Self {
        let mut graph = Self {
            root,
            ids: HashMap::new(),
            nodes: Vec::new(),
        };
        let mut pending = Vec::new();
        graph.id(root, &mut pending);
        while let Some((index, schema)) = pending.pop() {
            graph.nodes[index] = graph.node(schema, &mut pending);
        }
        graph
    }

    /// The id of `schema`, queued in `pending` to be read when it is new.
    fn id(&mut self, schema: &'a Value, pending: &mut Vec<(usize, &'a Value)>) -> usize {
        let key = std::ptr::from_ref(schema);
        if let Some(&index) = self.ids.get(&key) {
            return index;
        }
        let index = self.nodes.len();
        self.nodes.push(SchemaNode::default());
        self.ids.insert(key, index);
        pending.push((index, schema));
        index
    }

    /// What `schema` names. A schema without a `type` takes the kinds that its
    /// `allOf` branches and its `$ref` target all allow, where one of them
    /// names a `type`, and else the one its keywords name: `properties` or
    /// `required` an object, else `items` or `minItems` an array. A `type`
    /// list is read as an `anyOf` of its kinds: a value takes one kind and
    /// holds what that kind needs, so a list that names a kind other than
    /// object and array needs nothing, and its properties and items are judged
    /// only through the kind that holds them. The required names and the
    /// properties of an object and of its `allOf` branches are read together;
    /// a name required, a property or a `type` given deeper (an `allOf` inside
    /// a branch, a branch behind a `$ref`) is not read with them.
    fn node(&mut self, schema: &'a Value, pending: &mut Vec<(usize, &'a Value)>) -> SchemaNode {
        let mut node = SchemaNode::default();
        let Some(object) = schema.as_object() else {
            return node;
        };
        let all_of = object.get("allOf").and_then(Value::as_array);
        let target = object
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix('#'))
            .and_then(|pointer| self.root.pointer(pointer));
        let given = all_of.into_iter().flatten().chain(target);
        let kinds = match named_kinds(object).or_else(|| allowed_kinds(given)) {
            Some(kinds) => kinds,
            None if object.contains_key("properties") || object.contains_key("required") => {
                vec!["object"]
            }
            None if object.contains_key("items") || object.contains_key("minItems") => {
                vec!["array"]
            }
            None => Vec::new(),
        };
        let items = object.get("items").filter(|items| !items.is_array());
        let min_items = object.get("minItems").and_then(Value::as_u64);
        // Beside `prefixItems`, `items` holds only the elements past the prefix,
        // and every value holds the prefix entries before `minItems`.
        let prefix_items = object.get("prefixItems").and_then(Value::as_array);
        let prefix = prefix_items.map_or(0, Vec::len);
        let items_needed = min_items.is_some_and(|min| min > prefix as u64);
        let held = usize::try_from(min_items.unwrap_or(0)).unwrap_or(usize::MAX);
        if kinds == ["object"] {
            let properties = object.get("properties").and_then(Value::as_object);
            for property in properties.into_iter().flat_map(Map::values) {
                let id = self.id(property, pending);
                node.declares.push(id);
            }
            node.needs = self.required_properties(object, all_of, pending);
        }
        if kinds == ["array"] {
            for (at, entry) in prefix_items.into_iter().flatten().enumerate() {
                let id = self.id(entry, pending);
                node.declares.push(id);
                if at < held {
                    node.needs.push(id);
                }
            }
            if let Some(items) = items {
                let id = self.id(items, pending);
                node.declares.push(id);
                if items_needed {
                    node.needs.push(id);
                }
            }
        }
        if kinds == ["array", "object"] {
            let object_needs = self.required_properties(object, all_of, pending);
            let items = items.filter(|_| items_needed);
            let prefix_needed = prefix_items.into_iter().flatten().take(held);
            let array_needs = prefix_needed
                .chain(items)
                .map(|schema| self.id(schema, pending))
                .collect();
            node.alternatives
                .push(vec![self.kind(object_needs), self.kind(array_needs)]);
        }
        for branch in all_of.into_iter().flatten() {
            let id = self.id(branch, pending);
            node.needs.push(id);
            node.declares.push(id);
        }
        if let Some(target) = target {
            let id = self.id(target, pending);
            node.needs.push(id);
            node.declares.push(id);
        }
        for key in ["anyOf", "oneOf"] {
            let branches = object.get(key).and_then(Value::as_array);
            if let Some(branches) = branches.filter(|branches| !branches.is_empty()) {
                let ids = branches
                    .iter()
                    .map(|branch| self.id(branch, pending))
                    .collect();
                node.alternatives.push(ids);
            }
        }
        node
    }

    /// The properties a value of `object` holds: those of `object` and of its
    /// `allOf` branches whose name one of them requires. The required names
    /// are gathered once and each map of properties is read once against
    /// them, so there are no more needs than properties given.
    fn required_properties(
        &mut self,
        object: &'a Map<String, Value>,
        all_of: Option<&'a Vec<Value>>,
        pending: &mut Vec<(usize, &'a Value)>,
    ) -> Vec<usize> {
        let parts = move || {
            std::iter::once(object).chain(all_of.into_iter().flatten().filter_map(Value::as_object))
        };
        let required: HashSet<&str> = parts()
            .filter_map(|part| part.get("required").and_then(Value::as_array))
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        parts()
            .filter_map(|part| part.get("properties").and_then(Value::as_object))
            .flatten()
            .filter(|(name, _)| required.contains(name.as_str()))
            .map(|(_, property)| self.id(property, pending))
            .collect()
    }

    /// A schema no place of the parameters holds: one kind of a `type` list,
    /// holding `needs`.
    fn kind(&mut self, needs: Vec<usize>) -> usize {
        self.nodes.push(SchemaNode {
            needs,
            ..SchemaNode::default()
        });
        self.nodes.len() - 1
    }

    /// Whether every schema the parameters declare has a finite value. The
    /// schemas with one grow from those that need nothing: a schema joins once
    /// each of its needs and one branch of each of its alternatives has
    /// joined, so each reference between schemas is visited once.
    fn every_declared_schema_is_finite(&self) -> bool {
        let count = self.nodes.len();
        let mut waiting: Vec<usize> = Vec::with_capacity(count);
        let mut needed_by: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut alternatives: Vec<(usize, bool)> = Vec::new();
        let mut branch_of: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (index, node) in self.nodes.iter().enumerate() {
            waiting.push(node.needs.len() + node.alternatives.len());
            for &need in &node.needs {
                needed_by[need].push(index);
            }
            for branches in &node.alternatives {
                for &branch in branches {
                    branch_of[branch].push(alternatives.len());
                }
                alternatives.push((index, false));
            }
        }
        let mut finite = vec![false; count];
        let mut joined: Vec<usize> = (0..count).filter(|&index| waiting[index] == 0).collect();
        for &index in &joined {
            finite[index] = true;
        }
        while let Some(index) = joined.pop() {
            let met = branch_of[index].iter().filter_map(|&alternative| {
                let (holder, met) = &mut alternatives[alternative];
                (!std::mem::replace(met, true)).then_some(*holder)
            });
            for holder in needed_by[index].iter().copied().chain(met) {
                waiting[holder] -= 1;
                if waiting[holder] == 0 {
                    finite[holder] = true;
                    joined.push(holder);
                }
            }
        }
        let mut seen = vec![false; count];
        seen[0] = true;
        let mut declared = vec![0];
        while let Some(index) = declared.pop() {
            if !finite[index] {
                return false;
            }
            for &next in &self.nodes[index].declares {
                if !std::mem::replace(&mut seen[next], true) {
                    declared.push(next);
                }
            }
        }
        true
    }
}

/// The kinds the `type` of `schema` names, sorted and each once: the one of a
/// string, the strings of a list; `None` where it names none that way.
fn named_kinds(schema: &Map<String, Value>) -> Option<Vec<&str>> {
    let mut kinds: Vec<&str> = match schema.get("type")? {
        Value::String(kind) => vec![kind.as_str()],
        Value::Array(list) => list.iter().filter_map(Value::as_str).collect(),
        _ => return None,
    };
    kinds.sort_unstable();
    kinds.dedup();
    Some(kinds)
}

/// The kinds that every schema of `schemas` naming a `type` allows, sorted and
/// each once; `None` where none of them names one.
fn allowed_kinds<'s>(schemas: impl Iterator<Item = &'s Value>) -> Option<Vec<&'s str>> {
    schemas
        .filter_map(Value::as_object)
        .filter_map(named_kinds)
        .reduce(|allowed, kinds| {
            allowed
                .into_iter()
                .filter(|kind| kinds.contains(kind))
                .collect()
        })
}

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

fn pinned(code: &'static str, field: &str, allowed: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("invalid {field}: only {allowed} is allowed for this model"),
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_all_of_merge_needs_no_more_than_its_branches_give() {
        let branch = json!({"required": ["x", "x"], "properties": {"x": {}}});
        let branches = vec![branch; 3];
        let given = branches.len()
            + branches
                .iter()
                .filter_map(|branch| branch["properties"].as_object())
                .map(Map::len)
                .sum::<usize>();
        let schema = json!({"type": "object", "required": ["x", "x"], "allOf": branches});
        let needs = SchemaGraph::read(&schema).nodes[0].needs.len();
        assert!(
            needs <= given,
            "{needs} needs for {given} branches and properties"
        );
    }
}
