//! Kimi/Moonshot contract rules (Kimi-Vendor-Verifier).
//!
//! The sampling and thinking rules are K3's alone; other Kimi and Moonshot
//! models keep OpenAI's ranges. The stream usage default is Kimi-wide, as the
//! verifier expects. Only requests entering through `ValidatedJson` reach
//! these rules; the Responses conversion builds its chat request without them.

use std::collections::HashSet;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::{invalid, Tool},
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
    bound_pairs::drop_empty(req);
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if is_k3(&req.model) {
        validate_sampling(req)?;
        validate_thinking(req)?;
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

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

fn pinned(code: &'static str, field: &str, allowed: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("invalid {field}: only {allowed} is allowed for this model"),
    )
}

/// Pairs of bounds no value lies within (`minimum` above `maximum`,
/// `minItems` above `maxItems`, and the like), taken out of the parameters of
/// a strict tool, given in `tools` or declared on a system or developer
/// message: the engine compiles the schema into the call's constraint and
/// fails on such a pair, so the call is served without it, and the prompt
/// reads the schema without it too. Values a schema holds as data (`enum`,
/// `const`, `default`, `examples`) are not read; the entries of a map of
/// named schemas (`properties`, `$defs` and the like) are schemas whatever
/// their names. Two bounds are compared exactly, an integer as an integer.
mod bound_pairs {
    use std::{cmp::Ordering, sync::Arc};

    use serde_json::{Map, Value};

    use crate::{
        chat::{ChatCompletionRequest, ChatMessage},
        common::Tool,
        ext::kimi::DeclaredTools,
    };

    /// The bound keywords a schema may hold, each at its slot.
    pub(super) const BOUNDS: [&str; 10] = [
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    ];

    /// The pairs a schema may hold, by slot: low bound, high bound, and
    /// whether either is exclusive.
    const PAIRS: [(usize, usize, bool); 7] = [
        (0, 1, false),
        (2, 3, false),
        (4, 5, false),
        (6, 7, false),
        (8, 7, true),
        (6, 9, true),
        (8, 9, true),
    ];

    /// The value of each bound keyword a schema gives, by slot.
    type Slots = [Option<Bound>; BOUNDS.len()];

    /// A bound as the schema gives it: an integer exactly, any other number
    /// as a float.
    #[derive(Clone, Copy)]
    enum Bound {
        Integer(i128),
        Float(f64),
    }

    impl Bound {
        fn read(value: &Value) -> Option<Self> {
            let Value::Number(number) = value else {
                return None;
            };
            if let Some(integer) = number.as_i64() {
                return Some(Self::Integer(integer.into()));
            }
            if let Some(integer) = number.as_u64() {
                return Some(Self::Integer(integer.into()));
            }
            number.as_f64().map(Self::Float)
        }
    }

    /// Drops every such pair from the strict tools of `req`, those of `tools`
    /// and those declared on a system or developer message. A list is read
    /// first; where a tool holds a pair, the list of `tools` is edited in place
    /// when the request holds it alone, as a parsed body does, and copied only
    /// when it is shared (a declared list is the request's own); the tools from
    /// the first that holds a pair are walked again. The other keywords keep
    /// their order.
    pub(super) fn drop_empty(req: &mut ChatCompletionRequest) {
        if let Some(list) = req.tools.as_mut() {
            drop_from_list(list);
        }
        for message in &mut req.messages {
            let declared = match message {
                ChatMessage::System { ext, .. } => ext.tools.as_mut(),
                ChatMessage::Developer { ext, .. } => ext.tools.as_mut(),
                _ => None,
            };
            let Some(DeclaredTools::Tools(tools)) = declared else {
                continue;
            };
            if let Some(first) = first_holding(tools) {
                drop_from(&mut tools[first..]);
            }
        }
    }

    /// Drops every such pair from the strict tools of the shared list `list`.
    fn drop_from_list(list: &mut Arc<[Tool]>) {
        let Some(first) = first_holding(list) else {
            return;
        };
        if Arc::get_mut(list).is_none() {
            *list = list.to_vec().into();
        }
        if let Some(tools) = Arc::get_mut(list) {
            drop_from(&mut tools[first..]);
        }
    }

    /// Drops every such pair from the strict tools of `tools`.
    fn drop_from(tools: &mut [Tool]) {
        for tool in tools {
            if tool.function.strict != Some(true) {
                continue;
            }
            if let Some(root) = tool.function.parameters.as_mut() {
                drop_in(root);
            }
        }
    }

    /// The index of the first strict tool whose parameters hold such a pair.
    /// One stack serves the whole list, and only objects and arrays go on it,
    /// each marked when it is a map of named schemas.
    fn first_holding(tools: &[Tool]) -> Option<usize> {
        let mut pending: Vec<(&Value, bool)> = Vec::new();
        tools.iter().position(|tool| {
            if tool.function.strict != Some(true) {
                return false;
            }
            let Some(root) = tool.function.parameters.as_ref() else {
                return false;
            };
            pending.clear();
            pending.push((root, false));
            while let Some((value, by_name)) = pending.pop() {
                match value {
                    Value::Object(map) if by_name => {
                        pending.extend(
                            map.values()
                                .filter(|child| nests(child))
                                .map(|child| (child, false)),
                        );
                    }
                    Value::Object(schema) => {
                        let mut slots: Slots = [None; BOUNDS.len()];
                        let mut named = false;
                        for (key, child) in schema {
                            if let Some(slot) = slot(key) {
                                slots[slot] = Bound::read(child);
                                named = true;
                            }
                            if is_schema(key, child) {
                                pending.push((child, names_schemas(key, child)));
                            }
                        }
                        if named && PAIRS.into_iter().any(|pair| leaves_no_value(&slots, pair)) {
                            return true;
                        }
                    }
                    Value::Array(items) => {
                        pending.extend(
                            items
                                .iter()
                                .filter(|item| nests(item))
                                .map(|item| (item, false)),
                        );
                    }
                    _ => {}
                }
            }
            false
        })
    }

    /// Drops every such pair under `root`.
    fn drop_in(root: &mut Value) {
        let mut pending: Vec<(&mut Value, bool)> = vec![(root, false)];
        while let Some((value, by_name)) = pending.pop() {
            match value {
                // One arm for both readings of an object: a guard on a
                // mutable binding would hold its borrow into the next arm.
                Value::Object(schema) => {
                    if by_name {
                        pending.extend(
                            schema
                                .values_mut()
                                .filter(|child| nests(child))
                                .map(|child| (child, false)),
                        );
                        continue;
                    }
                    let mut slots = slots(schema);
                    for pair @ (low, high, _) in PAIRS {
                        if leaves_no_value(&slots, pair) {
                            schema.shift_remove(BOUNDS[low]);
                            schema.shift_remove(BOUNDS[high]);
                            slots[low] = None;
                            slots[high] = None;
                        }
                    }
                    pending.extend(
                        schema
                            .iter_mut()
                            .filter(|(key, child)| is_schema(key, child))
                            .map(|(key, child)| {
                                let by_name = names_schemas(key, child);
                                (child, by_name)
                            }),
                    );
                }
                Value::Array(items) => {
                    pending.extend(
                        items
                            .iter_mut()
                            .filter(|item| nests(item))
                            .map(|item| (item, false)),
                    );
                }
                _ => {}
            }
        }
    }

    /// The bounds `schema` gives, read in one pass over its entries.
    fn slots(schema: &Map<String, Value>) -> Slots {
        let mut slots: Slots = [None; BOUNDS.len()];
        for (key, value) in schema {
            if let Some(slot) = slot(key) {
                slots[slot] = Bound::read(value);
            }
        }
        slots
    }

    /// The slot of a bound keyword in [`BOUNDS`].
    pub(super) fn slot(key: &str) -> Option<usize> {
        match key {
            "minItems" => Some(0),
            "maxItems" => Some(1),
            "minLength" => Some(2),
            "maxLength" => Some(3),
            "minProperties" => Some(4),
            "maxProperties" => Some(5),
            "minimum" => Some(6),
            "maximum" => Some(7),
            "exclusiveMinimum" => Some(8),
            "exclusiveMaximum" => Some(9),
            _ => None,
        }
    }

    /// Whether the slots hold both bounds of `pair` with no value between them.
    fn leaves_no_value(slots: &Slots, (low, high, exclusive): (usize, usize, bool)) -> bool {
        match (slots[low], slots[high]) {
            (Some(low), Some(high)) => match order(low, high) {
                Some(Ordering::Greater) => true,
                Some(Ordering::Equal) => exclusive,
                _ => false,
            },
            _ => false,
        }
    }

    /// The order of `low` to `high`, exact between two integers and between
    /// an integer and a float.
    fn order(low: Bound, high: Bound) -> Option<Ordering> {
        match (low, high) {
            (Bound::Integer(low), Bound::Integer(high)) => Some(low.cmp(&high)),
            (Bound::Float(low), Bound::Float(high)) => low.partial_cmp(&high),
            (Bound::Integer(low), Bound::Float(high)) => against_float(low, high),
            (Bound::Float(low), Bound::Integer(high)) => {
                against_float(high, low).map(Ordering::reverse)
            }
        }
    }

    /// The order of `integer` to `float` with the integer not rounded: the
    /// whole part of the float is compared first, then its fraction. The cast
    /// saturates, and an integer of JSON lies far inside `i128`.
    fn against_float(integer: i128, float: f64) -> Option<Ordering> {
        let whole = float.trunc();
        match integer.cmp(&(whole as i128)) {
            Ordering::Equal => whole.partial_cmp(&float),
            unequal => Some(unequal),
        }
    }

    /// Whether `child`, under `key` of a schema, is a schema or holds schemas:
    /// data (`enum`, `const`, `default`, `examples`) is not read, and a value
    /// that is neither an object nor an array holds none.
    fn is_schema(key: &str, child: &Value) -> bool {
        !matches!(key, "enum" | "const" | "default" | "examples") && nests(child)
    }

    /// Whether `child`, under `key` of a schema, maps names to schemas, so
    /// that every entry is a schema whatever its name.
    fn names_schemas(key: &str, child: &Value) -> bool {
        matches!(
            key,
            "properties"
                | "patternProperties"
                | "$defs"
                | "definitions"
                | "dependentSchemas"
                | "dependencies"
        ) && child.is_object()
    }

    /// Whether `value` is an object or an array.
    fn nests(value: &Value) -> bool {
        value.is_object() || value.is_array()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_bound_keyword_reads_at_its_own_slot() {
        for (index, bound) in bound_pairs::BOUNDS.into_iter().enumerate() {
            assert_eq!(bound_pairs::slot(bound), Some(index), "{bound}");
        }
        assert_eq!(bound_pairs::slot("type"), None);
    }
}
