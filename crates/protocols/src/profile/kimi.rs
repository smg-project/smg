//! Kimi/Moonshot contract rules (Kimi-Vendor-Verifier).
//!
//! The sampling, thinking and strict tool schema rules are K3's alone; other
//! Kimi and Moonshot models keep OpenAI's ranges. The stream usage default is
//! Kimi-wide, as the verifier expects. Only requests entering through
//! `ValidatedJson` reach these rules; the Responses conversion builds its chat
//! request without them.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{hash_map::Entry, HashMap, HashSet, VecDeque},
    ptr::from_ref,
    rc::Rc,
};

use indexmap::{IndexMap, IndexSet};
use serde_json::{Map, Number, Value};
use url::Url;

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
    req.messages.iter().flat_map(message_tools)
}

fn message_tools(message: &ChatMessage) -> &[Tool] {
    let declared = match message {
        ChatMessage::System { ext, .. } => ext.tools.as_ref(),
        ChatMessage::Developer { ext, .. } => ext.tools.as_ref(),
        _ => None,
    };
    declared.and_then(DeclaredTools::typed).unwrap_or_default()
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

/// Only required cycles, and schemas too costly to check for one, are protocol
/// errors. Other conflicts stay with the engine.
fn validate_strict_tool_schemas(
    req: &ChatCompletionRequest,
) -> Result<(), validator::ValidationError> {
    let root = (None, req.tools.as_deref().unwrap_or_default());
    let messages = req.messages.iter().enumerate();
    let messages = messages.map(|(i, msg)| (Some(i), message_tools(msg)));
    let mut left = WORK_PER_REQUEST;
    for (message, tools) in std::iter::once(root).chain(messages) {
        for (index, tool) in tools.iter().enumerate() {
            let function = &tool.function;
            let (Some(true), Some(parameters)) = (function.strict, &function.parameters) else {
                continue;
            };
            let reason = match judge(parameters, &mut left) {
                Verdict::Finite => continue,
                Verdict::Endless => "a schema it declares recurses without end, so no finite value satisfies it",
                Verdict::Unchecked => "checking that a finite value satisfies it takes more work than the strict tools of one request may",
            };
            let prefix = message.map_or_else(String::new, |i| format!("messages[{i}]."));
            let field = format!("{prefix}tools[{index}].function.parameters");
            let name = &function.name;
            let message = format!("Invalid schema for function '{name}' ({field}): {reason}");
            return Err(invalid_at(field, "invalid_function_parameters", message));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Finite,
    Endless,
    /// The walk ran out of work before it could tell.
    Unchecked,
}

/// Only a schema whose references close a cycle can recurse. Its walk runs on
/// all the work the request has `left`, and one that runs out refuses its
/// tool, so whether a request is served depends neither on which work a walk
/// reached first nor on the order of its tools.
fn judge(schema: &Value, left: &mut usize) -> Verdict {
    if !holds_a_reference(schema) {
        return Verdict::Finite;
    }
    let mut graph = SchemaGraph::new(Resources::new(schema));
    graph.left = *left;
    let cycle = graph.closes_a_reference_cycle();
    *left = graph.left;
    match cycle {
        Ok(true) => {}
        Ok(false) => return Verdict::Finite,
        Err(WorkLimit) => return Verdict::Unchecked,
    }
    graph.read(*left);
    let endless = graph.has_endless_schema();
    *left = graph.left;
    match (endless, graph.stopped) {
        (true, _) => Verdict::Endless,
        (false, true) => Verdict::Unchecked,
        (false, false) => Verdict::Finite,
    }
}

/// Whether a schema object of the root resource, not literal data, holds a
/// reference. It keeps no index, so a schema without one allocates none.
fn holds_a_reference(root: &Value) -> bool {
    let dialect = Dialect::declared(root);
    let mut pending = vec![root];
    while let Some(value) = pending.pop() {
        let Value::Object(schema) = value else {
            continue;
        };
        if !std::ptr::eq(value, root) && dialect.resource_id(schema).is_some() {
            continue;
        }
        if schema.keys().any(|key| reference(key)) {
            return true;
        }
        dialect.push_subschemas(schema, true, &mut pending);
    }
    false
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Dialect {
    Draft4,
    Draft6,
    Draft7,
    Draft2019,
    #[default]
    Draft2020,
}

impl Dialect {
    fn declared(root: &Value) -> Self {
        let uri = root.get("$schema").and_then(Value::as_str).unwrap_or("");
        match without_empty_fragment(uri).split_once("://json-schema.org/") {
            Some(("http" | "https", "draft-04/schema")) => Self::Draft4,
            Some(("http" | "https", "draft-06/schema")) => Self::Draft6,
            Some(("http" | "https", "draft-07/schema")) => Self::Draft7,
            Some(("http" | "https", "draft/2019-09/schema")) => Self::Draft2019,
            _ => Self::Draft2020,
        }
    }

    fn resource_id(self, schema: &Keywords) -> Option<&str> {
        self.identifier(schema)
            .filter(|_| self.legacy_anchor(schema).is_none())
    }

    /// Before 2019-09 an identifier of a plain-name fragment names a schema
    /// within its resource, as `$anchor` does later, and starts no resource.
    fn legacy_anchor(self, schema: &Keywords) -> Option<&str> {
        let name = self.identifier(schema)?.strip_prefix('#')?;
        let plain = !name.is_empty() && !name.starts_with('/');
        (self.ignores_ref_siblings() && plain).then_some(name)
    }

    fn identifier(self, schema: &Keywords) -> Option<&str> {
        self.local_keywords(schema)?
            .get(self.identifier_keyword())?
            .as_str()
    }

    fn identifier_keyword(self) -> &'static str {
        if self == Self::Draft4 {
            "id"
        } else {
            "$id"
        }
    }

    /// The keywords whose rules apply once a named property is present.
    fn dependency_keywords(self) -> &'static [&'static str] {
        match self {
            Self::Draft4 | Self::Draft6 | Self::Draft7 => &["dependencies"],
            _ => &["dependentRequired", "dependentSchemas"],
        }
    }

    fn ignores_ref_siblings(self) -> bool {
        matches!(self, Self::Draft4 | Self::Draft6 | Self::Draft7)
    }

    /// A draft that predates a keyword reads it as asserting nothing.
    fn defines(self, keyword: &str) -> bool {
        match keyword {
            "const" | "contains" | "propertyNames" => self != Self::Draft4,
            "if" | "then" | "else" => !matches!(self, Self::Draft4 | Self::Draft6),
            _ => true,
        }
    }

    /// The keywords that ask something of a value beyond its type.
    fn asserted(self, schema: &Keywords) -> impl Iterator<Item = (&String, &Value)> + '_ {
        schema.iter().filter(move |&(word, value)| {
            word != "type"
                && !annotation(word)
                && self.defines(word)
                && !holds_for_every_value(word, value)
        })
    }

    fn asks_nothing(self, schema: &Value) -> bool {
        match schema {
            Value::Bool(holds) => *holds,
            Value::Object(keywords) => {
                !keywords.contains_key("type") && self.asserted(keywords).next().is_none()
            }
            _ => false,
        }
    }

    /// Ignored siblings cannot introduce resources or constrain a value.
    fn local_keywords(self, schema: &Keywords) -> Option<&Keywords> {
        let ignore =
            self.ignores_ref_siblings() && schema.get("$ref").is_some_and(Value::is_string);
        (!ignore).then_some(schema)
    }

    fn array_schemas(self, part: &Keywords) -> (&[Value], Option<&Value>) {
        let items = part.get("items");
        if self == Self::Draft2020 {
            (list(part, "prefixItems"), items.filter(|v| !v.is_array()))
        } else if let Some(Value::Array(tuple)) = items {
            (tuple, part.get("additionalItems"))
        } else {
            (&[], items)
        }
    }

    /// Pushes the schemas a schema object holds, also in ignored siblings: a
    /// pointer can still reach a resource there. A definition applies to a
    /// value only through a reference, so `definitions` may leave it out.
    fn push_subschemas<'a>(
        self,
        schema: &'a Keywords,
        definitions: bool,
        pending: &mut Vec<&'a Value>,
    ) {
        let modern = !self.ignores_ref_siblings();
        let (prefix, items) = self.array_schemas(schema);
        pending.extend(prefix.iter().chain(items));
        for (keyword, child) in schema {
            match keyword.as_str() {
                "$defs" | "dependentSchemas" if !modern => {}
                "$defs" | "definitions" if !definitions => {}
                "dependencies" if self == Self::Draft2020 => {}
                "properties" | "patternProperties" | "definitions" | "$defs"
                | "dependentSchemas" | "dependencies" => {
                    pending.extend(child.as_object().into_iter().flat_map(Map::values));
                }
                "allOf" | "anyOf" | "oneOf" => {
                    pending.extend(child.as_array().into_iter().flatten());
                }
                "additionalProperties" | "not" => pending.push(child),
                "contains" | "propertyNames" | "if" | "then" | "else" if self.defines(keyword) => {
                    pending.push(child);
                }
                "unevaluatedItems" | "unevaluatedProperties" | "contentSchema" if modern => {
                    pending.push(child);
                }
                _ => {}
            }
        }
    }

    fn contains(self, part: &Keywords) -> Option<(u64, u64, &Value)> {
        let schema = part.get("contains")?;
        match self {
            Self::Draft4 => None,
            Self::Draft6 | Self::Draft7 => Some((1, u64::MAX, schema)),
            _ => Some((
                limit(part, "minContains", 1),
                limit(part, "maxContains", u64::MAX),
                schema,
            )),
        }
    }
}

type Keywords = Map<String, Value>;
type ReferenceAndKeywords<'a> = (Vec<Option<&'a Value>>, Option<&'a Keywords>);

fn values_in(value: &Value) -> impl Iterator<Item = &Value> {
    let mut pending = vec![value];
    std::iter::from_fn(move || {
        let value = pending.pop()?;
        match value {
            Value::Object(map) => pending.extend(map.values()),
            Value::Array(list) => pending.extend(list),
            _ => {}
        }
        Some(value)
    })
}

fn annotation(key: &str) -> bool {
    matches!(key, "$schema" | "$id" | "$anchor")
        || matches!(key, "$dynamicAnchor" | "$recursiveAnchor")
        || matches!(key, "$defs" | "definitions" | "$comment")
        || matches!(key, "title" | "description" | "default")
        || matches!(key, "example" | "examples")
        || matches!(key, "deprecated" | "readOnly" | "writeOnly")
}

/// A keyword every value meets: a member schema of `true` or `{}`, an
/// empty map of member schemas or list of names, or a size floor of zero.
fn holds_for_every_value(key: &str, value: &Value) -> bool {
    let member_schema = matches!(key, "additionalProperties" | "propertyNames" | "items")
        || matches!(
            key,
            "additionalItems" | "unevaluatedProperties" | "unevaluatedItems"
        );
    let named_members = matches!(key, "properties" | "patternProperties" | "required")
        || matches!(
            key,
            "dependentRequired" | "dependentSchemas" | "dependencies"
        );
    let count_floor = matches!(key, "minProperties" | "minItems" | "minLength");
    match value {
        Value::Bool(true) => member_schema,
        Value::Object(map) => map.is_empty() && (member_schema || named_members),
        Value::Array(list) => list.is_empty() && named_members,
        Value::Number(floor) => count_floor && floor.as_f64() == Some(0.0),
        _ => false,
    }
}

/// Keywords whose lists name a set: their order and repeats mean nothing.
fn unordered(key: &str) -> bool {
    matches!(key, "required" | "type" | "enum" | "allOf" | "anyOf")
}

/// Two matches fail a `oneOf`, so its repeats count while its order does not.
fn counted_in_any_order(key: &str) -> bool {
    key == "oneOf"
}

fn reference(key: &str) -> bool {
    REFERENCES.contains(&key)
}

fn reference_or_annotation(key: &str) -> bool {
    reference(key) || annotation(key)
}

/// The schema a `not` of a `not` negates, beside which the inner negation
/// asserts nothing. A negation with its own identifier would move the base
/// of what it negates.
fn negated_twice(negation: &Value, dialect: Dialect) -> Option<&Value> {
    let negation = negation
        .as_object()
        .filter(|map| dialect.resource_id(map).is_none())?;
    let mut asserted = negation.iter().filter(|(key, _)| !annotation(key));
    match (asserted.next(), asserted.next()) {
        (Some((key, negated)), None) if key == "not" => Some(negated),
        _ => None,
    }
}

/// The schema a part's `not` of a `not` holds, and whether it applies no
/// subschema, where the walk reads it: such a plain schema, or the part's
/// only assertion, which reference sharing would otherwise unwrap.
fn held_through_negations(part: &Keywords, dialect: Dialect) -> Option<(&Value, bool)> {
    let negation = part.get("not")?;
    if let Some(plain) = twice_negated(negation, dialect) {
        return Some((plain, true));
    }
    let sole = part.keys().all(|key| key == "not" || annotation(key));
    negated_twice(negation, dialect)
        .filter(|_| sole)
        .map(|held| (held, false))
}

/// The schema a `not` of nothing but another `not` holds, when that schema
/// applies no subschema: a negation drops only the annotations subschemas make.
fn twice_negated(negation: &Value, dialect: Dialect) -> Option<&Value> {
    let inner = negated_twice(negation, dialect)?;
    match inner {
        Value::Bool(_) => Some(inner),
        _ => inner
            .as_object()
            .filter(|schema| dialect.resource_id(schema).is_none() && !applies_a_subschema(schema))
            .map(|_| inner),
    }
}

/// The keywords that apply a subschema, whose annotations are the only ones
/// an `unevaluated*` keyword reads.
const SUBSCHEMA_KEYWORDS: [&str; 23] = [
    "$ref",
    "$dynamicRef",
    "$recursiveRef",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "dependentSchemas",
    "dependencies",
    "properties",
    "patternProperties",
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "contains",
    "contentSchema",
];

/// Looked up by key, so its cost does not grow with the schema.
fn applies_a_subschema(schema: &Keywords) -> bool {
    SUBSCHEMA_KEYWORDS
        .iter()
        .any(|&key| schema.contains_key(key))
}

fn reads_annotations(schema: &Keywords) -> bool {
    schema.contains_key("unevaluatedProperties") || schema.contains_key("unevaluatedItems")
}

/// Whether a schema, read in its own dialect, holds an `unevaluated*`
/// keyword where a schema stands, never in literal data.
fn schema_reads_annotations(resource: &Value, inherited: Dialect) -> bool {
    let mut pending = vec![(resource, inherited)];
    while let Some((value, outer)) = pending.pop() {
        let Value::Object(schema) = value else {
            continue;
        };
        let dialect = if schema.contains_key("$schema") {
            Dialect::declared(value)
        } else {
            outer
        };
        if !dialect.ignores_ref_siblings() && reads_annotations(schema) {
            return true;
        }
        let mut subschemas = Vec::new();
        dialect.push_subschemas(schema, true, &mut subschemas);
        pending.extend(subschemas.into_iter().map(|subschema| (subschema, dialect)));
    }
    false
}

/// The one member of a join, or the schema a `not` of a `not` negates,
/// beside which a schema asserts nothing, and which therefore means the same
/// as the schema. A negation drops the annotations an `unevaluated*` keyword
/// reads, so where one may read them only a schema that makes none unwraps.
fn sole_conjunct(schema: &Keywords, annotations_read: bool, dialect: Dialect) -> Option<&Value> {
    let mut asserted = schema.iter().filter(|(key, _)| !annotation(key));
    match (asserted.next(), asserted.next()) {
        (Some((key, Value::Array(list))), None)
            if matches!(key.as_str(), "allOf" | "anyOf" | "oneOf") =>
        {
            match list.as_slice() {
                [member] => Some(member),
                _ => None,
            }
        }
        (Some((key, negation)), None) if key == "not" && annotations_read => {
            twice_negated(negation, dialect)
        }
        (Some((key, negation)), None) if key == "not" => negated_twice(negation, dialect),
        _ => None,
    }
}

/// A container's size interval past a settled cap or below a settled floor.
fn narrowed((minimum, maximum): (u64, u64), bound: Option<Miss<'_>>) -> (u64, u64) {
    match bound {
        Some(Miss::Above(cap)) => (minimum.max(cap.saturating_add(1)), maximum),
        Some(Miss::Below(floor)) => (minimum, maximum.min(floor - 1)),
        _ => (minimum, maximum),
    }
}

/// The items of the two least keys, in no order.
fn two_least<K: Ord, T>(mut entries: Vec<(K, T)>) -> impl Iterator<Item = T> {
    if entries.len() > 2 {
        entries.select_nth_unstable_by(1, |(a, _), (b, _)| a.cmp(b));
        entries.truncate(2);
    }
    entries.into_iter().map(|(_, item)| item)
}

/// Bounds a request's time and memory: its strict schemas share this work.
const WORK_PER_REQUEST: usize = 1 << 18;
const BYTES_PER_STEP: usize = 64;

/// Intersect all constraints on one value before expanding its container kind.
/// Unsupported assertions may hide a cycle but cannot prove one.
#[derive(Default)]
struct SchemaGraph<'a> {
    root: &'a Value,
    local_bases: HashMap<&'a str, bool>,
    dialect: Dialect,
    resources: Resources<'a>,
    ids: HashMap<IdKey, usize>,
    conjunctions: HashMap<(usize, usize), usize>,
    /// The children every finite branch of a node holds, once read.
    held: HashMap<usize, Option<HashSet<usize>>>,
    property_names: IndexSet<&'a str>,
    property_ids: HashMap<*const str, usize>,
    nodes: Vec<SchemaNode>,
    named: HashMap<*const Value, ValueBounds>,
    /// Negations of one literal table, keyed by the table it keeps alive.
    negations: HashMap<(*const LiteralBounds, KindBounds), (Rc<LiteralBounds>, ValueBounds)>,
    /// Settled readings by resolved schema, kind, and whether the value holds the schema.
    settled: HashMap<(*const Value, Kinds, bool), Option<Miss<'a>>>,
    unchecked: HashMap<*const Keywords, Kinds>,
    /// The kinds a `not` among a schema's conjuncts may exclude in part.
    negatable: HashMap<*const Value, Kinds>,
    literals: IndexMap<LiteralKey<'a>, &'a Value>,
    literal_ids: HashMap<*const Value, Literal>,
    targets: HashMap<*const str, Option<&'a Value>>,
    aliases: HashMap<*const Value, &'a Value>,
    branches: HashMap<*const Keywords, Vec<Rc<Branches<'a>>>>,
    /// The names each literal `propertyNames` admits, by rule.
    name_lists: HashMap<*const Value, Option<Rc<IndexSet<&'a str>>>>,
    /// What a schema that may apply to a required name may change, by schema.
    unread_effects: HashMap<*const Value, UnreadRule>,
    siblings: HashMap<(*const Branches<'a>, Kinds), Rc<[&'a Value]>>,
    /// Up to two members of a list a value may take, by list, kind and size.
    fitting: HashMap<FittingKey<'a>, Rc<[&'a Value]>>,
    required: VecDeque<NodeToRead<'a>>,
    deferred: [VecDeque<Deferred<'a>>; PHASES],
    left: usize,
    stopped: bool,
}

/// Where a root's schemas, embedded resources and anchors sit, and its base
/// URI.
#[derive(Default)]
struct Resources<'a> {
    root: &'a Value,
    root_id: Option<Url>,
    dialect: Dialect,
    anchors: IndexMap<&'a str, Option<&'a Value>>,
    schema_objects: HashSet<*const Value>,
    embedded: HashSet<*const Value>,
    /// Whether an `unevaluatedProperties` or `unevaluatedItems` may read
    /// the annotations of a schema here.
    annotations_read: bool,
}

impl<'a> Resources<'a> {
    /// A nested resource can change both the base URI and the dialect. Leave it
    /// to the engine without losing the rest of the root resource.
    fn new(root: &'a Value) -> Self {
        let dialect = Dialect::declared(root);
        let id = root.as_object().and_then(|map| dialect.resource_id(map));
        let mut resources = Self {
            root,
            root_id: id.and_then(|uri| Url::parse(without_empty_fragment(uri)).ok()),
            dialect,
            ..Self::default()
        };
        let modern = !dialect.ignores_ref_siblings();
        let mut pending = vec![root];
        while let Some(value) = pending.pop() {
            let Value::Object(schema) = value else {
                continue;
            };
            if !std::ptr::eq(value, root) && dialect.resource_id(schema).is_some() {
                resources.annotations_read |= schema_reads_annotations(value, dialect);
                for nested in values_in(value) {
                    if nested.is_object() {
                        resources.embedded.insert(from_ref(nested));
                    }
                }
                continue;
            }
            resources.annotations_read |= reads_annotations(schema);
            resources.schema_objects.insert(from_ref(value));
            let anchor = |keyword: &str, read: bool| schema.get(keyword).filter(|_| read);
            let anchors = [
                anchor("$anchor", modern).and_then(Value::as_str),
                anchor("$dynamicAnchor", dialect == Dialect::Draft2020).and_then(Value::as_str),
                dialect.legacy_anchor(schema),
            ];
            for name in anchors.into_iter().flatten() {
                let entry = resources.anchors.entry(name);
                entry.and_modify(|slot| *slot = None).or_insert(Some(value));
            }
            dialect.push_subschemas(schema, true, &mut pending);
        }
        resources
    }
}

/// Each task waits for every queued node, so what a requirement, a name or a
/// clause proves alone is recorded before work that combines them.
#[derive(Clone, Copy)]
enum Phase {
    Counts,
    Choices,
    Expansions,
    Optional,
}

const PHASES: usize = Phase::Optional as usize + 1;

/// The branches of one list by target. A `oneOf` list also keeps all it
/// holds, since a value that takes one of them must miss the rest.
struct Branches<'a> {
    members: IndexMap<*const Value, &'a Value>,
    one_of: Option<&'a [Value]>,
}
/// A list, the kinds a value may take, and the value's size interval.
type FittingKey<'a> = (*const Branches<'a>, Kinds, (u64, u64));
type IdKey = (Vec<*const Value>, Kinds, Vec<*const Value>);

#[derive(Clone)]
struct NodeToRead<'a> {
    index: usize,
    schemas: Vec<&'a Value>,
    named: Kinds,
    excluded: Vec<&'a Value>,
    nonempty: Kinds,
}

#[derive(Clone)]
enum Deferred<'a> {
    Branches(NodeToRead<'a>, Vec<Rc<Branches<'a>>>),
    Properties(usize, Box<ObjectFields<'a>>),
    Counts(usize, Positions<'a>),
    Array(usize, Positions<'a>),
}

#[derive(Debug)]
struct WorkLimit;

type WalkResult<T = ()> = Result<T, WorkLimit>;

#[derive(Clone, Default)]
struct SchemaNode {
    impossible: bool,
    needs: Vec<usize>,
    alternatives: Vec<Requirement>,
    /// A name or position counted alone may carry more constraints, so
    /// these prove cycles but declare nothing.
    counts: Vec<Requirement>,
    optional: Vec<usize>,
    /// Optional names that fit only with others: each is declared when enough
    /// of the others are finite to meet the size minimum beside it.
    filling: Option<(u64, Vec<usize>)>,
    /// Each choice reads this same value with one more branch or a single kind.
    branches: Vec<Requirement>,
    /// The child that reads this same value with the branches it must take.
    in_place: Option<usize>,
    /// A miss its kinds or `settled_miss` do not settle may rule out every optional child.
    unsettled_miss: bool,
    /// Needed children whose value a rule the walk does not read may narrow.
    unsettled_needs: HashSet<usize>,
    name_counts: Vec<NameCount>,
}

impl SchemaNode {
    /// The optional children this node declares: its optional names, and the
    /// filling names enough finite others meet the size minimum beside.
    fn declarable<'n>(&'n self, gates: &'n [Gate]) -> impl Iterator<Item = usize> + 'n {
        let finite = move |id: usize| gates[id].outcome() == Some(true);
        let filled = self.filling.iter().flat_map(move |(minimum, names)| {
            let count = names.iter().filter(|&&id| finite(id)).count() as u64;
            let fills = move |id: usize| count - u64::from(finite(id)) + 1 >= *minimum;
            names.iter().copied().filter(move |&id| fills(id))
        });
        self.optional.iter().copied().chain(filled)
    }
}

/// Names every value of a node holds, and the dependency rules waiting on
/// names not yet held.
#[derive(Default)]
struct HeldNames<'a> {
    held: HashSet<usize>,
    waiting: HashMap<usize, Vec<&'a Value>>,
}

/// A weight counts interchangeable positions without expanding a large minimum.
type Requirement = (u64, Vec<(usize, u64)>);

/// An object's count of names past the required ones: met by finite whole
/// groups whose sizes sum within the bounds, or by any finite other name.
#[derive(Clone)]
struct NameCount {
    minimum: u64,
    maximum: u64,
    /// Each group's size and the conjunction of the names it brings.
    groups: Vec<(usize, usize)>,
    others: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Miss<'a> {
    /// The container holds more entries than this.
    Above(u64),
    /// The container holds fewer entries than this.
    Below(u64),
    /// The object holds this property, and its value misses the schema.
    Property(&'a str, &'a Value),
    /// The object lacks this property.
    Absent(&'a str),
    /// The container is not empty, and it misses literals the walk does not settle.
    Nonempty,
}

enum LiteralCheck<'a> {
    Apply(&'a Value, Literal),
    Count(usize, Join),
    Negate,
    Finish(usize, (*const Value, Literal)),
}

type Dependencies = IndexMap<usize, Vec<usize>>;

/// The schema no value meets, for a property a miss rules out.
static NEVER: Value = Value::Bool(false);

#[derive(Clone, Default)]
struct ObjectFields<'a> {
    required: IndexSet<usize>,
    dependencies: Dependencies,
    fields: IndexMap<Property, Vec<&'a Value>>,
    /// The node a name's count read, reused while the rules add nothing to it.
    counted_nodes: HashMap<Property, usize>,
    rules: Vec<&'a Keywords>,
    /// Triggers whose dependent schema may rule them out, so they declare nothing.
    maybe_forbidden: HashSet<usize>,
    /// The dependent schema of a trigger the object holds, or its size may
    /// force, asks what the walk does not read.
    unread_dependent: bool,
    /// The names every literal `propertyNames` list admits.
    listed: Option<IndexSet<&'a str>>,
    /// A `propertyNames` the walk cannot list may forbid any name.
    unlisted: bool,
    minimum: u64,
    maximum: u64,
    counted: bool,
}

fn patterns(part: &Keywords) -> Option<&Keywords> {
    part.get("patternProperties")?
        .as_object()
        .filter(|map| !map.is_empty())
}

/// Whether a schema asserts no more than a least number of items. Such a
/// schema rules out no child of a value that must exist: every longer value
/// it allowed stays.
fn only_raises_a_length(schema: &Value, dialect: Dialect) -> bool {
    match schema {
        Value::Bool(holds) => *holds,
        Value::Object(keywords) => {
            !keywords.contains_key("type")
                && dialect
                    .asserted(keywords)
                    .all(|(word, _)| word == "minItems")
        }
        _ => false,
    }
}

/// The keywords `object_fields` takes from a part about its names.
fn names_part_keyword(word: &str, dialect: Dialect) -> bool {
    matches!(word, "required" | "minProperties" | "maxProperties")
        || matches!(
            word,
            "properties" | "patternProperties" | "additionalProperties"
        )
        || dialect.dependency_keywords().contains(&word)
}

/// A `propertyNames` the walk does not read may forbid any name, save one
/// that asserts no more than that a name is a string.
fn limits_names(part: &Keywords, dialect: Dialect) -> bool {
    let rule = part
        .get("propertyNames")
        .filter(|_| dialect.defines("propertyNames"));
    let names_a_string = |kinds: &Value| match kinds {
        Value::String(kind) => kind == "string",
        Value::Array(kinds) => kinds.iter().any(|kind| kind == "string"),
        _ => false,
    };
    rule.is_some_and(|rule| match rule {
        Value::Bool(accepted) => !accepted,
        Value::Object(map) => !map
            .iter()
            .filter(|(key, _)| !annotation(key))
            .all(|(key, kinds)| key == "type" && names_a_string(kinds)),
        _ => false,
    })
}

/// Whether every value meets a condition, or none does.
fn decided_condition(condition: &Value) -> Option<bool> {
    match condition {
        Value::Bool(holds) => Some(*holds),
        Value::Object(keywords) if keywords.is_empty() => Some(true),
        _ => None,
    }
}

/// The schema a part holds of the names its own `properties` and patterns
/// leave, unless it asks nothing. Where no subschema of the part applies in
/// place to evaluate more names, `unevaluatedProperties` is that schema as
/// `additionalProperties` is.
fn additional(part: &Keywords, dialect: Dialect) -> Option<&Value> {
    let unevaluated = || {
        let read = !dialect.ignores_ref_siblings() && !evaluates_in_place(part);
        part.get("unevaluatedProperties").filter(|_| read)
    };
    part.get("additionalProperties")
        .or_else(unevaluated)
        .filter(|schema| !dialect.asks_nothing(schema))
}

/// Whether a subschema the part applies in place may evaluate a name. A
/// conditional's own schemas evaluate one only through a subschema of theirs;
/// a negation passes on no annotation.
fn evaluates_in_place(part: &Keywords) -> bool {
    let joined = ["allOf", "anyOf", "oneOf", "dependentSchemas"];
    let conditional = ["if", "then", "else"]
        .iter()
        .filter_map(|&key| part.get(key));
    REFERENCES
        .iter()
        .chain(&joined)
        .any(|&key| part.contains_key(key))
        || conditional
            .filter_map(Value::as_object)
            .any(applies_a_subschema)
}

const REFERENCES: [&str; 3] = ["$ref", "$dynamicRef", "$recursiveRef"];

/// The last slot covers the interchangeable tail.
#[derive(Clone, Default)]
struct Positions<'a> {
    minimum: u64,
    maximum: u64,
    /// The kinds every position is left with.
    kinds: Kinds,
    entries: Vec<ArrayEntry<'a>>,
    matches: Vec<(u64, u64, &'a Value)>,
    excluded: Vec<&'a Value>,
    counted: bool,
}

impl Positions<'_> {
    /// The prefix positions before the tail, and how many the tail may hold.
    fn tail(&self) -> (u64, u64) {
        let before = self.entries.len().saturating_sub(1) as u64;
        let room = match self.maximum {
            u64::MAX => u64::MAX,
            max => max - before,
        };
        (before, room)
    }

    /// Matching a single clause is counted alone; several combine.
    fn matching_phase(&self) -> Phase {
        match self.matches.len() {
            1 => Phase::Counts,
            _ => Phase::Choices,
        }
    }
}

#[derive(Clone, Default)]
struct SlotMatch<'a> {
    kinds: Kinds,
    schemas: Vec<&'a Value>,
    hits: Vec<usize>,
    excluded: Vec<&'a Value>,
}

#[derive(Clone, Default)]
struct ArrayEntry<'a> {
    prefix: Vec<&'a Value>,
    items_starting_here: Vec<&'a Value>,
}

#[derive(Clone, Eq, Hash, PartialEq)]
enum Property {
    Named(usize),
    Other(String),
}

/// What a rule the walk cannot read may change about a required name.
#[derive(Clone, Copy)]
enum UnreadRule {
    Harmless,
    /// The name's value: nothing below it is declared optional.
    MayNarrowValue,
    /// Whether the name, and so the object, may occur at all.
    MayForbidName,
}

/// Names that bring one another through the rules, each set with the names
/// past it that bring none; a set whose names bring a longer chain is left
/// out. Linear in the rules (Tarjan's strongly connected components).
fn sets_brought_together(
    rules: &Dependencies,
    required: &IndexSet<usize>,
) -> Vec<(IndexSet<usize>, IndexSet<usize>)> {
    let rule = |name: usize| rules.get(&name).map_or(&[][..], Vec::as_slice);
    let brings = |name: usize| {
        rule(name)
            .iter()
            .copied()
            .filter(|name| !required.contains(name))
    };
    // Each visited name's place in the visit and the earliest place it reaches.
    let mut places: HashMap<usize, (usize, usize)> = HashMap::new();
    let (mut open, mut sets) = (IndexSet::new(), Vec::new());
    for &start in rules.keys() {
        if places.contains_key(&start) {
            continue;
        }
        places.insert(start, (places.len(), places.len()));
        open.insert(start);
        let mut calls = vec![(start, 0)];
        while let Some((name, at)) = calls.pop() {
            if let Some(&next) = rule(name).get(at) {
                calls.push((name, at + 1));
                if required.contains(&next) {
                    continue;
                }
                match places.get(&next) {
                    None => {
                        places.insert(next, (places.len(), places.len()));
                        open.insert(next);
                        calls.push((next, 0));
                    }
                    Some(&(place, _)) if open.contains(&next) => {
                        if let Some((_, earliest)) = places.get_mut(&name) {
                            *earliest = (*earliest).min(place);
                        }
                    }
                    Some(_) => {}
                }
                continue;
            }
            let (place, earliest) = places[&name];
            if let Some((_, reached)) = calls.last().and_then(|(caller, _)| places.get_mut(caller))
            {
                *reached = (*reached).min(earliest);
            }
            if let Some(first) = open.get_index_of(&name).filter(|_| place == earliest) {
                sets.push(open.split_off(first));
            }
        }
    }
    let brings_none: HashSet<usize> = (rules.keys().copied())
        .filter(|&name| brings(name).next().is_none())
        .collect();
    let closed = sets.into_iter().filter_map(|members| {
        let past = members.iter().flat_map(|&name| brings(name));
        let past: IndexSet<usize> = past.filter(|name| !members.contains(name)).collect();
        let ends = |name: &usize| !rules.contains_key(name) || brings_none.contains(name);
        past.iter().all(ends).then_some((members, past))
    });
    closed.collect()
}

/// An unknown pattern cannot prove that additionalProperties governs the name.
fn literal_pattern(pattern: &str) -> Option<(&str, bool, bool)> {
    let text = pattern.strip_prefix('^').unwrap_or(pattern);
    let text = text.strip_suffix('$').unwrap_or(text);
    (!text.contains([
        '^', '$', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|', '\\',
    ]))
    .then_some((text, pattern.starts_with('^'), pattern.ends_with('$')))
}

/// Whether a pattern matches a name, where the walk can read the pattern.
fn literal_match(pattern: &str, name: &str) -> Option<bool> {
    let (text, anchored_start, anchored_end) = literal_pattern(pattern)?;
    Some(match (anchored_start, anchored_end) {
        (true, true) => name == text,
        (true, false) => name.starts_with(text),
        (false, true) => name.ends_with(text),
        (false, false) => name.contains(text),
    })
}

/// A single alternative constrains the same value just like an allOf branch.
fn joins(schema: &Keywords) -> impl Iterator<Item = (Join, &[Value])> {
    use Join::{All, Any, One};
    [("allOf", All), ("anyOf", Any), ("oneOf", One)]
        .into_iter()
        .filter_map(move |(key, join)| {
            let branches = schema.get(key)?.as_array()?.as_slice();
            Some((if branches.len() == 1 { All } else { join }, branches))
        })
}

impl<'a> SchemaGraph<'a> {
    fn new(resources: Resources<'a>) -> Self {
        let (root, dialect) = (resources.root, resources.dialect);
        Self {
            root,
            dialect,
            resources,
            ..Self::default()
        }
    }

    /// Reads the schema, phase by phase, on `budget` steps and returns the
    /// steps spent.
    fn read(&mut self, budget: usize) -> usize {
        self.left = budget;
        self.stopped = self.read_nodes().is_err();
        budget - self.left
    }

    fn read_nodes(&mut self) -> WalkResult {
        self.id(&[self.root], ANY, &[])?;
        loop {
            while let Some(next) = self.required.pop_front() {
                self.read_node(next)?;
            }
            let mut queued = self.deferred.iter_mut();
            let Some(task) = queued.find_map(VecDeque::pop_front) else {
                return Ok(());
            };
            match task {
                Deferred::Branches(node, lists) => self.alternatives(node, lists),
                Deferred::Properties(id, fields) => self.property_choices(id, *fields),
                Deferred::Counts(id, slots) => self.clause_counts(id, &slots).map(|()| {
                    self.defer(slots.matching_phase(), Deferred::Array(id, slots));
                }),
                Deferred::Array(id, slots) => self.array_choices(id, slots),
            }?;
        }
    }

    fn defer(&mut self, phase: Phase, task: Deferred<'a>) {
        self.deferred[phase as usize].push_back(task);
    }

    fn spend(&mut self, steps: usize) -> WalkResult {
        self.left = self.left.checked_sub(steps).ok_or(WorkLimit)?;
        Ok(())
    }

    fn new_node(&mut self) -> usize {
        let id = self.nodes.len();
        self.nodes.push(SchemaNode::default());
        id
    }

    /// A literal must satisfy the same constraints across every branch that uses it.
    fn id(
        &mut self,
        schemas: &[&'a Value],
        mut outer: Kinds,
        excluded: &[&'a Value],
    ) -> WalkResult<usize> {
        self.spend(schemas.len() + excluded.len())?;
        let mut distinct = IndexMap::with_capacity(schemas.len());
        for &schema in schemas {
            let target = self.resolved(schema)?;
            distinct.insert(from_ref(target), target);
        }
        self.spend(sort_cost(distinct.len()) - distinct.len())?;
        let (mut places, schemas): (Vec<_>, Vec<_>) = distinct.into_iter().unzip();
        places.sort_unstable();
        let mut exclusions = Vec::with_capacity(excluded.len());
        let mut uncounted_scalars = SCALARS;
        for &schema in excluded {
            let kinds = self.named_bounds(schema)?.kinds;
            outer &= !kinds.guaranteed;
            uncounted_scalars &= !kinds.possible;
            exclusions.push(from_ref(schema));
        }
        if !exclusions.is_sorted() {
            self.spend(sort_cost(exclusions.len()) - exclusions.len())?;
            exclusions.sort_unstable();
        }
        let bounds = schemas.iter().map(|&schema| self.named_bounds(schema));
        let bounds = bounds.collect::<WalkResult<Vec<_>>>()?;
        for &schema in &schemas {
            uncounted_scalars &= !self.negatable_kinds(schema);
        }
        let combined = self.combine(Join::All, &bounds)?;
        let named = outer & combined.other.possible;
        let key = (places, outer & combined.kinds.possible, exclusions);
        if let Some(&index) = self.ids.get(&key) {
            return Ok(index);
        }
        let index = self.new_node();
        self.ids.insert(key, index);
        if named & uncounted_scalars != 0 {
            return Ok(index);
        }
        // A size of zero leaves the empty object or array as an exit.
        let mut nonempty = 0;
        for (&literal, bounds) in combined.literals.iter().flat_map(|values| values.iter()) {
            self.spend(1)?;
            if bounds.possible & outer != 0
                && (bounds.guaranteed != 0 && excluded.is_empty()
                    || self.accepts_literal(&schemas, excluded, literal)?)
            {
                return Ok(index);
            }
            if bounds.possible == 0 && is_empty_container(self.literals[literal.1]) {
                nonempty |= literal.0;
            }
        }
        if named == 0 {
            self.nodes[index].impossible = true;
        } else {
            self.required.push_back(NodeToRead {
                index,
                schemas,
                named,
                excluded: excluded.to_vec(),
                nonempty,
            });
        }
        Ok(index)
    }

    /// Follow references and conjunctions once per value, even in a cycle.
    fn read_node(&mut self, next: NodeToRead<'a>) -> WalkResult {
        let (index, named) = (next.index, next.named);
        self.spend(1 + next.schemas.len())?;
        if named == OBJECT_OR_ARRAY {
            self.defer(Phase::Choices, Deferred::Branches(next, Vec::new()));
            return Ok(());
        }
        // A position that must miss a contains clause cannot require that same schema.
        let (mut seen, mut forbidden) = (HashSet::new(), HashSet::new());
        for &schema in &next.excluded {
            let target = self.resolved(schema)?;
            forbidden.insert(self.index_literal(target)?);
        }
        let mut pending: Vec<_> = next.schemas.iter().rev().copied().collect();
        let (mut parts, mut lists) = (Vec::new(), Vec::new());
        let (mut held, mut held_schemas) = (HeldNames::default(), Vec::new());
        while let Some(schema) = pending.pop() {
            self.spend(1)?;
            if !seen.insert(from_ref(schema)) {
                continue;
            }
            if !forbidden.is_empty() && forbidden.contains(&self.index_literal(schema)?) {
                self.nodes[index].impossible = true;
                return Ok(());
            }
            let (targets, local) = self.reference_and_keywords(schema)?;
            pending.extend(targets.into_iter().flatten());
            let Some(part) = local else { continue };
            // A condition every value meets, or none does, applies one branch
            // as a conjunct. The walk reads no other `if`, so its `then` or
            // `else` may rule out what the value declares.
            if let Some(condition) = part.get("if").filter(|_| self.dialect.defines("if")) {
                let dialect = self.dialect;
                let narrows = |word| {
                    part.get(word)
                        .is_some_and(|b| !only_raises_a_length(b, dialect))
                };
                let chosen = match decided_condition(condition) {
                    Some(true) => part.get("then"),
                    Some(false) => part.get("else"),
                    None => {
                        if narrows("then") || narrows("else") {
                            self.nodes[index].unsettled_miss = true;
                        }
                        None
                    }
                };
                // Reading the branch's bounds indexes the choices it holds.
                if let Some(branch) = chosen {
                    self.named_bounds(branch)?;
                    pending.push(branch);
                }
            }
            parts.push(part);
            held_schemas.push(schema);
            if named == OBJECT {
                self.hold_names(part, &mut held, &mut pending)?;
            }
            if let Some(choices) = self.branches.get(&from_ref(part)) {
                lists.extend_from_slice(choices);
            }
            for (_, list) in joins(part).filter(|(join, _)| matches!(join, Join::All)) {
                self.spend(list.len())?;
                pending.extend(list);
            }
            // Its annotations dropped, a held schema whose `unevaluated*`
            // readers may miss them declares nothing optional.
            if let Some((held, plain)) = held_through_negations(part, self.dialect) {
                if !plain && self.resources.annotations_read {
                    self.nodes[index].unsettled_miss = true;
                }
                pending.push(held);
            }
        }
        // No value holds a schema its own `not` names, and no branch equal to one is chosen.
        let mut negated = HashSet::new();
        for schema in parts.iter().filter_map(|&part| part.get("not")) {
            let target = self.resolved(schema)?;
            negated.insert(self.index_literal(target)?);
        }
        if !negated.is_empty() {
            for &schema in &held_schemas {
                if negated.contains(&self.index_literal(schema)?) {
                    self.nodes[index].impossible = true;
                    return Ok(());
                }
            }
            forbidden.extend(negated);
        }
        let mut size = (u64::from(next.nonempty & named != 0), u64::MAX);
        let (mut missed_properties, mut absent, mut unsettled) = (Vec::new(), Vec::new(), false);
        // A value misses the schema of its `not` as it misses an excluded one,
        // save one that negates a schema the value then holds.
        let dialect = self.dialect;
        let negated = parts
            .iter()
            .filter(|&&part| held_through_negations(part, dialect).is_none())
            .filter_map(|&part| part.get("not"));
        for schema in next.excluded.iter().copied().chain(negated) {
            let kinds = self.named_bounds(schema)?.kinds;
            if kinds.possible & named & !kinds.guaranteed == 0 {
                continue;
            }
            match self.settled_miss(schema, named)? {
                bound @ Some(Miss::Above(_) | Miss::Below(_)) => size = narrowed(size, bound),
                Some(Miss::Property(name, missed)) => missed_properties.push((name, missed)),
                Some(Miss::Absent(name)) => absent.push(name),
                Some(Miss::Nonempty) => {
                    size.0 = size.0.max(1);
                    unsettled = true;
                }
                None => unsettled = true,
            }
        }
        // Branches are pruned against every size the value holds, its own
        // limits and those of literals it holds as much as those it misses.
        if let Some((least, most)) = size_keywords(named) {
            for part in &parts {
                size = overlap(size, (limit(part, least, 0), limit(part, most, u64::MAX)));
            }
            for &schema in &held_schemas {
                size = narrowed(size, self.settled_hold(schema, named)?);
            }
            if size.0 > size.1 {
                self.nodes[index].impossible = true;
                return Ok(());
            }
        }
        let Some(lists) = self.record_forced_branches(&next, lists, &forbidden, size)? else {
            return Ok(());
        };
        if unsettled {
            self.nodes[index].unsettled_miss = true;
        }
        match named {
            OBJECT => {
                let missed = (missed_properties.as_slice(), absent.as_slice());
                self.properties(index, &parts, size, missed, &held.held)?;
            }
            ARRAY => self.array(index, &parts, size)?,
            _ => {}
        }
        if !lists.is_empty() {
            self.defer(Phase::Choices, Deferred::Branches(next, lists));
        }
        Ok(())
    }

    /// What missing a schema asks of a container of this kind, when the
    /// schema asks only for a size cap, of one named property or for literals.
    /// Read once per resolved schema and kind, however many positions or
    /// references miss it.
    fn settled_miss(&mut self, schema: &'a Value, kind: Kinds) -> WalkResult<Option<Miss<'a>>> {
        self.settled(schema, kind, false)
    }

    fn settled(
        &mut self,
        schema: &'a Value,
        kind: Kinds,
        held: bool,
    ) -> WalkResult<Option<Miss<'a>>> {
        let target = self.resolved(schema)?;
        let key = (from_ref(target), kind, held);
        if let Some(&miss) = self.settled.get(&key) {
            return Ok(miss);
        }
        let miss = if held {
            self.read_settled_hold(target, kind)?
        } else {
            self.read_settled_miss(target, kind)?
        };
        self.settled.insert(key, miss);
        Ok(miss)
    }

    fn read_settled_miss(
        &mut self,
        schema: &'a Value,
        kind: Kinds,
    ) -> WalkResult<Option<Miss<'a>>> {
        let (mut target, mut seen) = (schema, HashSet::new());
        let (keywords, word, value) = loop {
            let (_, Some(keywords)) = self.reference_and_keywords(target)? else {
                return Ok(None);
            };
            self.spend(keywords.len())?;
            let mut asked = self.dialect.asserted(keywords);
            let (Some((word, value)), None) = (asked.next(), asked.next()) else {
                return Ok(None);
            };
            // Missing a conjunction of one schema is missing that schema.
            match (word.as_str(), value.as_array().map(Vec::as_slice)) {
                ("allOf", Some([only])) if seen.insert(from_ref(target)) => {
                    target = self.resolved(only)?;
                }
                _ => break (keywords, word, value),
            }
        };
        Ok(match (kind, word.as_str(), value) {
            (OBJECT, "maxProperties", _) | (ARRAY, "maxItems", _) => {
                let cap = limit(keywords, word, u64::MAX);
                (cap < u64::MAX).then_some(Miss::Above(cap))
            }
            (OBJECT, "minProperties", _) | (ARRAY, "minItems", _) => {
                let floor = limit(keywords, word, 0);
                (floor > 0).then_some(Miss::Below(floor))
            }
            // Alone, these admit no member, as a cap of zero does.
            (OBJECT, "additionalProperties", Value::Bool(false))
            | (ARRAY, "items", Value::Bool(false)) => Some(Miss::Above(0)),
            (OBJECT, "properties", Value::Object(properties)) if properties.len() == 1 => {
                let first = properties.iter().next();
                first.map(|(name, missed)| Miss::Property(name.as_str(), missed))
            }
            (OBJECT, "required", Value::Array(names)) => match names.as_slice() {
                [name] => name.as_str().map(Miss::Absent),
                _ => None,
            },
            (OBJECT | ARRAY, "not", _) => self.settled_hold(value, kind)?,
            // Missing only the empty container of this kind leaves larger ones.
            (OBJECT | ARRAY, "const" | "enum", _) => {
                match self.literal_sizes(word, value, kind)? {
                    (true, false) => Some(Miss::Above(0)),
                    (true, true) => Some(Miss::Nonempty),
                    (false, _) => None,
                }
            }
            _ => None,
        })
    }

    /// Missing a `not` is holding the schema it negates, so a size bound held
    /// alone, or literals only the empty container of this kind meets, is a
    /// miss of that bound's other side. No other hold is settled. Read once
    /// per resolved schema and kind, as a miss is.
    fn settled_hold(&mut self, held: &'a Value, kind: Kinds) -> WalkResult<Option<Miss<'a>>> {
        self.settled(held, kind, true)
    }

    fn read_settled_hold(
        &mut self,
        target: &'a Value,
        kind: Kinds,
    ) -> WalkResult<Option<Miss<'a>>> {
        let (_, Some(keywords)) = self.reference_and_keywords(target)? else {
            return Ok(None);
        };
        self.spend(1)?;
        let mut asked = self.dialect.asserted(keywords);
        let (Some((word, value)), None) = (asked.next(), asked.next()) else {
            return Ok(None);
        };
        Ok(match (kind, word.as_str()) {
            (OBJECT, "minProperties") | (ARRAY, "minItems") => {
                limit(keywords, word, 0).checked_sub(1).map(Miss::Above)
            }
            (OBJECT, "maxProperties") | (ARRAY, "maxItems") => limit(keywords, word, u64::MAX)
                .checked_add(1)
                .map(Miss::Below),
            (OBJECT | ARRAY, "const" | "enum") => {
                let only_empty = self.literal_sizes(word, value, kind)? == (true, false);
                only_empty.then_some(Miss::Below(1))
            }
            _ => None,
        })
    }

    /// Whether a `const` or `enum` admits the empty container of this kind,
    /// and whether it admits a larger one.
    fn literal_sizes(
        &mut self,
        word: &str,
        value: &Value,
        kind: Kinds,
    ) -> WalkResult<(bool, bool)> {
        let literals = match value {
            Value::Array(list) if word == "enum" => list.as_slice(),
            _ => std::slice::from_ref(value),
        };
        self.spend(literals.len())?;
        let (mut empty, mut larger) = (false, false);
        for literal in literals.iter().filter(|&literal| kind_of(literal) == kind) {
            if is_empty_container(literal) {
                empty = true;
            } else {
                larger = true;
            }
        }
        Ok((empty, larger))
    }

    /// A list the value already meets asks nothing more, and one with no branch
    /// or a single branch of the value's kinds, beside those it must miss and
    /// those whose size bound its size misses, is no choice. Single branches
    /// make one child that reads the value in its place; else the rest are
    /// choices.
    fn record_forced_branches(
        &mut self,
        node: &NodeToRead<'a>,
        lists: Vec<Rc<Branches<'a>>>,
        forbidden: &HashSet<Literal>,
        size: (u64, u64),
    ) -> WalkResult<Option<Vec<Rc<Branches<'a>>>>> {
        let mut choices = Vec::with_capacity(lists.len());
        let (mut forced, mut excluded) = (node.schemas.clone(), node.excluded.clone());
        let mut missed: HashSet<_> = excluded.iter().map(|&s| from_ref(s)).collect();
        for list in lists {
            self.spend(node.schemas.len())?;
            let mut held = (node.schemas.iter()).filter_map(|&s| list.members.get(&from_ref(s)));
            if let Some(&taken) = held.next() {
                // The value holds every schema of its node, so a held `oneOf`
                // member is its one match, and a second held member leaves none.
                if list.one_of.is_some() {
                    if held.any(|&other| !std::ptr::eq(other, taken)) {
                        self.nodes[node.index].impossible = true;
                    }
                    let siblings = self.rival_siblings(&list, node.named)?;
                    self.spend(siblings.len())?;
                    let others = siblings
                        .iter()
                        .copied()
                        .filter(|&s| !std::ptr::eq(s, taken));
                    excluded.extend(others.filter(|&s| missed.insert(from_ref(s))));
                }
                continue;
            }
            let fitting = self.fitting_branches(&list, node.named, forbidden, size)?;
            match fitting[..] {
                [] => self.nodes[node.index].impossible = true,
                [branch] => {
                    forced.push(branch);
                    let siblings = self.rival_siblings(&list, node.named)?;
                    let others = siblings
                        .iter()
                        .copied()
                        .filter(|&s| !std::ptr::eq(s, branch));
                    excluded.extend(others.filter(|&s| missed.insert(from_ref(s))));
                }
                _ => choices.push(list),
            }
        }
        if forced.len() > node.schemas.len() || excluded.len() > node.excluded.len() {
            let child = self.id(&forced, node.named, &excluded)?;
            self.nodes[node.index].needs.push(child);
            self.nodes[node.index].in_place = Some(child);
            return Ok(None);
        }
        Ok(Some(choices))
    }

    /// Up to two members of `list` a value of kind `named` within `size` may
    /// take. Without forbidden literals the answer is shared by every value
    /// that reads the list, so the members are scanned once.
    fn fitting_branches(
        &mut self,
        list: &Rc<Branches<'a>>,
        named: Kinds,
        forbidden: &HashSet<Literal>,
        size: (u64, u64),
    ) -> WalkResult<Rc<[&'a Value]>> {
        let key = (Rc::as_ptr(list), named, size);
        if let Some(fitting) = self.fitting.get(&key).filter(|_| forbidden.is_empty()) {
            return Ok(Rc::clone(fitting));
        }
        let mut fitting = Vec::with_capacity(2);
        for &branch in list.members.values() {
            self.spend(1)?;
            if named & self.bounds_of(branch).kinds.possible == 0 {
                continue;
            }
            if !forbidden.is_empty() {
                let target = self.resolved(branch)?;
                if forbidden.contains(&self.index_literal(target)?) {
                    continue;
                }
            }
            if size != (0, u64::MAX) {
                let (minimum, maximum) = narrowed(size, self.settled_hold(branch, named)?);
                if minimum > maximum {
                    continue;
                }
            }
            fitting.push(branch);
            if fitting.len() == 2 {
                break;
            }
        }
        let fitting: Rc<[&'a Value]> = fitting.into();
        if forbidden.is_empty() {
            self.fitting.insert(key, Rc::clone(&fitting));
        }
        Ok(fitting)
    }

    fn array(
        &mut self,
        owner: usize,
        parts: &[&'a Keywords],
        (minimum, maximum): (u64, u64),
    ) -> WalkResult {
        let mut slots = Positions {
            minimum,
            maximum,
            kinds: ANY,
            ..Positions::default()
        };
        let entries = &mut slots.entries;
        for part in parts {
            let (prefix, items) = self.dialect.array_schemas(part);
            self.spend(1 + prefix.len())?;
            entries.resize_with(entries.len().max(prefix.len() + 1), ArrayEntry::default);
            for (slot, entry) in entries.iter_mut().zip(prefix) {
                slot.prefix.push(entry);
            }
            if let Some(items) = items {
                if matches!(items, Value::Bool(false)) {
                    slots.maximum = slots.maximum.min(prefix.len() as u64);
                }
                entries[prefix.len()].items_starting_here.push(items);
            }
            slots.minimum = slots.minimum.max(limit(part, "minItems", 0));
            slots.maximum = slots.maximum.min(limit(part, "maxItems", u64::MAX));
        }
        // A clause every value meets counts every position, so it only bounds the size.
        let (dialect, mut clauses) = (self.dialect, Vec::new());
        for (min, max, schema) in parts.iter().filter_map(|part| dialect.contains(part)) {
            let meets_any = self.named_bounds(schema)?.kinds.guaranteed == ANY;
            clauses.push((min, max, schema, min > max || meets_any));
        }
        // Every size cap is known before a clause is matched against it.
        for &(min, max, _, sizes_only) in &clauses {
            slots.minimum = slots.minimum.max(min);
            if sizes_only {
                slots.maximum = slots.maximum.min(max);
            }
        }
        for (min, max, schema, sizes_only) in clauses {
            if sizes_only {
                continue;
            } else if max == 0 {
                slots.excluded.push(schema);
            } else if min > 0 || max < slots.maximum {
                slots.matches.push((min, max, schema));
            }
        }
        if slots.matches.len() > 1 {
            let mut counts = HashMap::from([(0_u16, 0_u64)]);
            for &(count, _, schema) in &slots.matches {
                if slots.minimum >= entries.len() as u64 {
                    break;
                }
                let kinds = self.named_bounds(schema)?.kinds.possible;
                self.spend(counts.len())?;
                for (used, previous) in counts.clone() {
                    if used & kinds == 0 {
                        let needed = counts.entry(used | kinds).or_default();
                        *needed = (*needed).max(previous.saturating_add(count));
                        slots.minimum = slots.minimum.max(*needed);
                    }
                }
            }
        }
        if slots.minimum > slots.maximum {
            self.nodes[owner].impossible = true;
            return Ok(());
        }
        entries.truncate(usize::try_from(slots.maximum).unwrap_or(usize::MAX));
        if !self.hold_forced_matches(&mut slots)? {
            self.nodes[owner].impossible = true;
            return Ok(());
        }
        let required = usize::try_from(slots.minimum).unwrap_or(usize::MAX);
        let mut active = Vec::new();
        for entry in slots.entries.iter().take(required) {
            let schemas = self.at_position(&mut active, entry)?;
            if !schemas.is_empty() || !slots.excluded.is_empty() || slots.kinds != ANY {
                let child = self.id(&schemas, slots.kinds, &slots.excluded)?;
                self.nodes[owner].needs.push(child);
            }
        }
        if !slots.matches.is_empty() {
            self.defer(Phase::Counts, Deferred::Counts(owner, slots));
        } else if required < slots.entries.len() {
            self.defer(Phase::Optional, Deferred::Array(owner, slots));
        }
        Ok(())
    }

    /// A clause that only as many positions can hold as its minimum asks holds
    /// at each of them: it joins their schemas, or narrows their kinds when its
    /// kinds say all it asks, before any position is declared, and is no
    /// placement choice. A position no value can hold ends the array before
    /// it. False when the array cannot be as long as it must, or fewer
    /// positions can hold a clause than it asks.
    fn hold_forced_matches(&mut self, slots: &mut Positions<'a>) -> WalkResult<bool> {
        let mut slot_kinds = Vec::with_capacity(slots.entries.len());
        let (mut items, mut item_sizes) = (slots.kinds, (0, u64::MAX));
        for entry in &slots.entries {
            self.spend(1 + entry.items_starting_here.len() + entry.prefix.len())?;
            for &schema in &entry.items_starting_here {
                items &= self.named_bounds(schema)?.kinds.possible;
                item_sizes = overlap(item_sizes, self.array_sizes(schema)?);
            }
            let (mut kinds, mut sizes) = (items, item_sizes);
            for &schema in &entry.prefix {
                kinds &= self.named_bounds(schema)?.kinds.possible;
                sizes = overlap(sizes, self.array_sizes(schema)?);
            }
            if sizes.0 > sizes.1 {
                kinds &= !ARRAY;
            }
            slot_kinds.push((kinds, sizes));
        }
        if let Some(end) = slot_kinds.iter().position(|&(kinds, _)| kinds == 0) {
            slots.maximum = slots.maximum.min(end as u64);
            if slots.minimum > slots.maximum {
                return Ok(false);
            }
            slots.entries.truncate(end);
            slot_kinds.truncate(end);
        }
        let (_, room) = slots.tail();
        let Some((&tail, prefix)) = slot_kinds.split_last() else {
            return Ok(true);
        };
        // Prefix positions by kind and array size, and how many of them each
        // clause meets: an array position holds a match only at a size both allow.
        let mut by_kind: IndexMap<(Kinds, (u64, u64)), u64> = IndexMap::new();
        for &slot in prefix {
            *by_kind.entry(slot).or_default() += 1;
        }
        let mut prefix_holders: HashMap<(Kinds, (u64, u64)), u64> = HashMap::new();
        let mut placed = Vec::new();
        for (min, max, schema) in std::mem::take(&mut slots.matches) {
            let bounds = self.named_bounds(schema)?.kinds;
            let match_sizes = self.array_sizes(schema)?;
            let holds = |(kinds, sizes): (Kinds, (u64, u64))| {
                let shared = kinds & bounds.possible;
                let (least, most) = overlap(sizes, match_sizes);
                shared & !ARRAY != 0 || shared & ARRAY != 0 && least <= most
            };
            let in_tail = if holds(tail) { room } else { 0 };
            if in_tail > min {
                placed.push((min, max, schema));
                continue;
            }
            let in_prefix = match prefix_holders.get(&(bounds.possible, match_sizes)) {
                Some(&count) => count,
                None => {
                    self.spend(1 + by_kind.len())?;
                    let held = by_kind.iter().filter(|&(&slot, _)| holds(slot));
                    let count = held.map(|(_, &count)| count).sum();
                    prefix_holders.insert((bounds.possible, match_sizes), count);
                    count
                }
            };
            let holders = in_prefix.saturating_add(in_tail);
            let every_slot = in_prefix == prefix.len() as u64 && in_tail > 0;
            let exact = bounds.possible == bounds.guaranteed;
            if holders < min {
                return Ok(false);
            } else if holders > min || (exact && !every_slot) {
                placed.push((min, max, schema));
                continue;
            }
            if in_tail > 0 {
                slots.minimum = slots.maximum;
            } else if let Some(last) = prefix.iter().rposition(|&slot| holds(slot)) {
                slots.minimum = slots.minimum.max(last as u64 + 1);
            }
            if exact {
                slots.kinds &= bounds.possible;
            } else if every_slot {
                if let Some(first) = slots.entries.first_mut() {
                    first.items_starting_here.push(schema);
                }
            } else {
                self.spend(slot_kinds.len())?;
                for (entry, &slot) in slots.entries.iter_mut().zip(prefix) {
                    if holds(slot) {
                        entry.prefix.push(schema);
                    }
                }
                if let Some(tail) = slots.entries.last_mut().filter(|_| in_tail > 0) {
                    tail.items_starting_here.push(schema);
                }
            }
        }
        slots.matches = placed;
        Ok(true)
    }

    /// The array sizes a schema's own keywords allow.
    fn array_sizes(&mut self, schema: &'a Value) -> WalkResult<(u64, u64)> {
        let target = self.resolved(schema)?;
        let (_, local) = self.reference_and_keywords(target)?;
        Ok(local.map_or((0, u64::MAX), |part| {
            (
                limit(part, "minItems", 0),
                limit(part, "maxItems", u64::MAX),
            )
        }))
    }

    fn at_position(
        &mut self,
        active: &mut Vec<&'a Value>,
        position: &ArrayEntry<'a>,
    ) -> WalkResult<Vec<&'a Value>> {
        let count = active.len() + position.items_starting_here.len() + position.prefix.len();
        self.spend(1 + count)?;
        active.extend_from_slice(&position.items_starting_here);
        Ok(active.iter().chain(&position.prefix).copied().collect())
    }

    /// One value must witness every match credited to a position. Prefixes
    /// that leave the same counts outstanding share the rest of the walk.
    fn array_choices(&mut self, owner: usize, mut positions: Positions<'a>) -> WalkResult {
        let clauses = &positions.matches;
        let counts: Vec<_> = clauses.iter().map(|&(min, max, _)| (min, max)).collect();
        let minima = counts.iter().map(|&(min, _)| min);
        let total = minima.fold(0, u64::saturating_add);
        let bounded = counts.iter().any(|&(_, max)| max < positions.maximum);
        let (_, room) = positions.tail();
        let expands = clauses.len() > 1 && total.max(positions.minimum) > 0;
        if expands && (bounded || room < total) && !positions.counted {
            positions.counted = true;
            self.tail_counts(owner, &positions)?;
            self.defer(Phase::Expansions, Deferred::Array(owner, positions));
            return Ok(());
        }
        let mut states = IndexMap::new();
        if expands {
            states.insert(counts, owner);
        }
        let mut active = Vec::new();
        let mut options = Vec::new();
        let mut prefix = None;
        let single = clauses.len() == 1;
        let (mut hits, mut misses) = (Vec::new(), Vec::new());
        let mut excluded = positions.excluded;
        // By the kinds of bounded clauses: the tightest bound, and how many
        // positions so far may match. Clauses of one kind count alike.
        let mut caps: HashMap<Kinds, (u64, u64)> = HashMap::new();
        for &(_, max, schema) in clauses
            .iter()
            .filter(|&&(_, max, _)| max < positions.maximum)
        {
            let kinds = self.named_bounds(schema)?.kinds.possible;
            let (tightest, _) = caps.entry(kinds).or_insert((max, 0));
            *tightest = (*tightest).min(max);
        }
        for (at, entry) in positions.entries.iter().enumerate() {
            let mut schemas = self.at_position(&mut active, entry)?;
            let before = prefix;
            let last = at + 1 == positions.entries.len();
            let required = positions.minimum.saturating_sub(at as u64);
            if !caps.is_empty() {
                let mut kinds = positions.kinds;
                self.spend(schemas.len() + caps.len())?;
                for &schema in &schemas {
                    kinds &= self.named_bounds(schema)?.kinds.possible;
                }
                for (clause_kinds, (_, may_match)) in &mut caps {
                    *may_match += u64::from(kinds & *clause_kinds != 0);
                }
            }
            if required == 0 && !schemas.is_empty() {
                // A position holds a value only when every one before it does.
                let child = self.id(&schemas, positions.kinds, &excluded)?;
                let reached = self.require_both(prefix, child);
                // Positions that may match a bounded clause more often than it
                // allows may keep this one out of every value.
                if caps.values().all(|&(max, may_match)| may_match <= max) {
                    self.nodes[owner].optional.push(reached);
                }
                if !last {
                    prefix = Some(reached);
                }
            }
            let capacity = match (last, positions.maximum) {
                (false, _) => 1,
                (true, u64::MAX) => u64::MAX,
                (true, max) => max - at as u64,
            };
            if !single && states.is_empty() {
                continue;
            }
            if single || last {
                // Interchangeable tail slots can supply independent matches.
                for (index, &(min, max, schema)) in clauses.iter().enumerate() {
                    if single && max < positions.minimum && required > 0 {
                        excluded.push(schema);
                        let child = self.id(&schemas, positions.kinds, &excluded)?;
                        excluded.pop();
                        misses.push((child, capacity.min(required)));
                    }
                    if min == 0 {
                        continue;
                    }
                    self.spend(states.len())?;
                    let bounds = self.named_bounds(schema)?.kinds;
                    let start = schemas.len();
                    if bounds.possible != bounds.guaranteed {
                        schemas.push(schema);
                    }
                    let child = self.id(&schemas, bounds.possible & positions.kinds, &excluded)?;
                    schemas.truncate(start);
                    if single {
                        hits.push((self.require_both(before, child), capacity));
                    }
                    for (remaining, &parent) in &states {
                        if remaining[index].0 > 0 {
                            self.nodes[parent].needs.push(child);
                        }
                    }
                }
                if single {
                    continue;
                }
                if !bounded && capacity >= total {
                    return Ok(());
                }
            }
            if options.is_empty() {
                options = self.match_options(clauses, positions.kinds, &excluded)?;
            }
            let mut children = Vec::new();
            for option in &options {
                self.spend(1 + option.schemas.len())?;
                let start = schemas.len();
                schemas.extend_from_slice(&option.schemas);
                let child = self.id(&schemas, option.kinds, &option.excluded)?;
                schemas.truncate(start);
                if !self.nodes[child].impossible {
                    children.push((child, &option.hits));
                }
            }
            let slots = capacity.min(total.max(required));
            self.spend(usize::try_from(slots).map_err(|_| WorkLimit)?)?;
            for step in 0..slots {
                let mut next = IndexMap::new();
                for (remaining, parent) in states {
                    let mut choices = Vec::new();
                    for &(child, hits) in &children {
                        self.spend(2 * remaining.len() + hits.len())?;
                        if hits.iter().any(|&hit| remaining[hit].1 == 0) {
                            continue;
                        }
                        let mut need = remaining.clone();
                        for &hit in hits {
                            let (min, max) = &mut need[hit];
                            *min = min.saturating_sub(1);
                            if *max != u64::MAX {
                                *max -= 1;
                            }
                        }
                        let more =
                            bounded && step + 1 < required || need.iter().any(|&(min, _)| min > 0);
                        let rest =
                            more.then(|| *next.entry(need).or_insert_with(|| self.new_node()));
                        choices.push((self.require_both(rest, child), 1));
                    }
                    self.nodes[parent].alternatives.push((1, choices));
                }
                states = next;
                if states.is_empty() {
                    break;
                }
            }
        }
        if let &[(min, max, _)] = clauses.as_slice() {
            for (count, choices) in [(min, hits), (positions.minimum.saturating_sub(max), misses)] {
                if count > 0 {
                    self.nodes[owner].alternatives.push((count, choices));
                }
            }
        }
        for parent in states.into_values() {
            self.nodes[parent].impossible = true;
        }
        Ok(())
    }

    /// The schemas every position past the prefix must satisfy.
    fn tail_schemas(&mut self, entries: &[ArrayEntry<'a>]) -> WalkResult<Vec<&'a Value>> {
        let mut schemas = Vec::new();
        for entry in entries {
            self.spend(1 + entry.items_starting_here.len())?;
            schemas.extend_from_slice(&entry.items_starting_here);
        }
        schemas.extend(entries.last().into_iter().flat_map(|e| &e.prefix));
        Ok(schemas)
    }

    /// Each match clause alone, at a cost linear in the clauses: the tail
    /// holds the hits no prefix position can make, and the misses beyond the
    /// clause's maximum that the required prefix positions cannot make.
    fn clause_counts(&mut self, owner: usize, positions: &Positions<'a>) -> WalkResult {
        let (before, room) = positions.tail();
        let required = positions.minimum.min(before);
        // Prefix positions by kind: all of them, and the required ones.
        let mut prefix_kinds: IndexMap<Kinds, (u64, u64)> = IndexMap::new();
        let mut items = positions.kinds;
        for (at, entry) in (0..before).zip(&positions.entries) {
            self.spend(1 + entry.items_starting_here.len() + entry.prefix.len())?;
            for &schema in &entry.items_starting_here {
                items &= self.named_bounds(schema)?.kinds.possible;
            }
            let mut kinds = items;
            for &schema in &entry.prefix {
                kinds &= self.named_bounds(schema)?.kinds.possible;
            }
            let count = prefix_kinds.entry(kinds).or_default();
            count.0 += 1;
            count.1 += u64::from(at < required);
        }
        let mut tail = self.tail_schemas(&positions.entries)?;
        let mut excluded = positions.excluded.clone();
        for &(min, max, schema) in &positions.matches {
            let kinds = self.named_bounds(schema)?.kinds;
            self.spend(1 + prefix_kinds.len())?;
            let (mut may_hit, mut must_hit, mut may_miss) = (0, 0, 0);
            for (&prefix, &(all, required)) in &prefix_kinds {
                if prefix & kinds.possible != 0 {
                    may_hit += all;
                }
                if prefix & !kinds.guaranteed == 0 {
                    must_hit += all;
                } else {
                    may_miss += required;
                }
            }
            let hits = min.saturating_sub(may_hit);
            if hits > 0 {
                let start = tail.len();
                if kinds.possible != kinds.guaranteed {
                    tail.push(schema);
                }
                let child =
                    self.id(&tail, kinds.possible & positions.kinds, &positions.excluded)?;
                tail.truncate(start);
                let weight = room.min(max.saturating_sub(must_hit));
                self.nodes[owner].counts.push((hits, vec![(child, weight)]));
            }
            let misses = positions
                .minimum
                .saturating_sub(max)
                .saturating_sub(may_miss);
            if misses > 0 {
                excluded.push(schema);
                let child = self.id(&tail, positions.kinds, &excluded)?;
                excluded.pop();
                self.nodes[owner].counts.push((misses, vec![(child, room)]));
            }
        }
        Ok(())
    }

    /// Tail positions are interchangeable: every minimum they must still meet
    /// is counted by weight, each match capped by the clauses it adds to. Each
    /// option settles every clause, so one no placement avoids is declared.
    fn tail_counts(&mut self, owner: usize, positions: &Positions<'a>) -> WalkResult {
        let (before, room) = positions.tail();
        let clauses = &positions.matches;
        let mut schemas = self.tail_schemas(&positions.entries)?;
        let options = self.match_options(clauses, positions.kinds, &positions.excluded)?;
        // The last list counts every option against the size minimum.
        let mut counted = vec![Vec::new(); clauses.len() + 1];
        for option in &options {
            self.spend(1 + option.schemas.len() + option.hits.len())?;
            let start = schemas.len();
            schemas.extend_from_slice(&option.schemas);
            let child = self.id(&schemas, option.kinds, &option.excluded)?;
            schemas.truncate(start);
            let weight = option
                .hits
                .iter()
                .map(|&hit| clauses[hit].1)
                .fold(room, u64::min);
            for &hit in option.hits.iter().chain([&clauses.len()]) {
                counted[hit].push((child, weight));
            }
        }
        let minima = clauses
            .iter()
            .map(|&(min, ..)| min)
            .chain([positions.minimum]);
        for (minimum, choices) in minima.zip(counted) {
            let needed = minimum.saturating_sub(before);
            if needed > 0 {
                self.nodes[owner].alternatives.push((needed, choices));
            }
        }
        Ok(())
    }

    fn match_options(
        &mut self,
        clauses: &[(u64, u64, &'a Value)],
        kinds: Kinds,
        excluded: &[&'a Value],
    ) -> WalkResult<Vec<SlotMatch<'a>>> {
        let mut options = vec![SlotMatch {
            kinds,
            excluded: excluded.to_vec(),
            ..SlotMatch::default()
        }];
        for (index, &(_, max, schema)) in clauses.iter().enumerate() {
            let bounds = self.named_bounds(schema)?.kinds;
            self.spend(options.len())?;
            for i in 0..options.len() {
                let common = options[i].kinds & bounds.possible;
                if common == 0 {
                    continue;
                }
                options[i].kinds &= !bounds.guaranteed;
                if options[i].kinds != 0 {
                    self.spend(options[i].hits.len() + options[i].excluded.len())?;
                    let mut miss = options[i].clone();
                    if max != u64::MAX && common & !bounds.guaranteed != 0 {
                        miss.excluded.push(schema);
                    }
                    options.push(miss);
                }
                let matched = &mut options[i];
                matched.kinds = common;
                matched.hits.push(index);
                if common & !bounds.guaranteed != 0 {
                    matched.schemas.push(schema);
                }
            }
        }
        Ok(options)
    }

    /// A match and the positions needed to reach the other matches must all be finite.
    /// One node per pair, so branches that hold the same pair hold one child.
    fn require_both(&mut self, prefix: Option<usize>, child: usize) -> usize {
        let Some(previous) = prefix.filter(|&id| id != child) else {
            return child;
        };
        if let Some(&id) = self.conjunctions.get(&(previous, child)) {
            return id;
        }
        let id = self.new_node();
        self.nodes[id].needs = vec![previous, child];
        self.conjunctions.insert((previous, child), id);
        id
    }

    /// Adds the names a part requires, and applies the dependency rules of
    /// every name held so far: a list holds more names, and a schema applies
    /// to the value as an `allOf` member does.
    fn hold_names(
        &mut self,
        part: &'a Keywords,
        names: &mut HeldNames<'a>,
        pending: &mut Vec<&'a Value>,
    ) -> WalkResult {
        let required = list(part, "required").iter().filter_map(Value::as_str);
        let mut added: Vec<usize> = required.map(|name| self.property_id(name)).collect();
        let mut rules = Vec::new();
        for keyword in self.dialect.dependency_keywords() {
            let by_name = part.get(*keyword).and_then(Value::as_object);
            self.spend(by_name.map_or(0, Map::len))?;
            for (name, rule) in by_name.into_iter().flatten() {
                let id = self.property_id(name);
                if names.held.contains(&id) {
                    rules.push(rule);
                } else {
                    names.waiting.entry(id).or_default().push(rule);
                }
            }
        }
        loop {
            for rule in rules.drain(..) {
                match rule {
                    Value::Array(more) => {
                        self.spend(more.len())?;
                        let more = more.iter().filter_map(Value::as_str);
                        added.extend(more.map(|name| self.property_id(name)));
                    }
                    // Read as an `allOf` member is, so its own choices are known.
                    schema => {
                        self.named_bounds(schema)?;
                        pending.push(schema);
                    }
                }
            }
            let Some(id) = added.pop() else {
                return Ok(());
            };
            self.spend(1)?;
            if names.held.insert(id) {
                rules.extend(names.waiting.remove(&id).into_iter().flatten());
            }
        }
    }

    /// The other names a dependent schema only lengthens, when that is all it
    /// asks beside its required names, its size and the trigger's own value.
    fn names_only_lengthened(&mut self, trigger: &str, rule: &'a Keywords) -> Option<Vec<usize>> {
        let mut names = Vec::new();
        for (word, value) in self.dialect.asserted(rule) {
            match (word.as_str(), value) {
                ("required" | "minProperties" | "maxProperties", _) => {}
                ("properties", Value::Object(named)) => {
                    for (name, schema) in named.iter().filter(|(name, _)| *name != trigger) {
                        if !only_raises_a_length(schema, self.dialect) {
                            return None;
                        }
                        names.push(self.property_id(name));
                    }
                }
                _ => return None,
            }
        }
        Some(names)
    }

    fn property_id(&mut self, name: &'a str) -> usize {
        *self
            .property_ids
            .entry(from_ref(name))
            .or_insert_with(|| self.property_names.insert_full(name).0)
    }

    fn object_fields(
        &mut self,
        parts: &[&'a Keywords],
        (required, held): (IndexSet<usize>, &HashSet<usize>),
        (minimum, maximum): (u64, u64),
    ) -> WalkResult<ObjectFields<'a>> {
        let mut object = ObjectFields {
            required,
            minimum,
            maximum,
            ..ObjectFields::default()
        };
        let mut dependent_sizes = Vec::new();
        for part in parts {
            object.minimum = object.minimum.max(limit(part, "minProperties", 0));
            object.maximum = object.maximum.min(limit(part, "maxProperties", u64::MAX));
            let names = list(part, "required");
            let properties = part.get("properties").and_then(Value::as_object);
            self.spend(1 + names.len() + properties.map_or(0, Map::len))?;
            for name in names.iter().filter_map(Value::as_str) {
                object.required.insert(self.property_id(name));
            }
            for keyword in self.dialect.dependency_keywords() {
                let rules_by_name = part.get(*keyword).and_then(Value::as_object);
                for (trigger, rule) in rules_by_name.into_iter().flatten() {
                    self.spend(1 + trigger.len() / BYTES_PER_STEP)?;
                    let id = self.property_id(trigger);
                    if let Value::Array(names) = rule {
                        self.spend(names.len())?;
                        let active = object.dependencies.entry(id).or_default();
                        let keys = names.iter().filter_map(Value::as_str);
                        active.extend(keys.map(|name| self.property_id(name)));
                    } else if self.named_bounds(rule)?.kinds.possible & OBJECT == 0 {
                        // No object holds a name whose dependent schema no object meets.
                        object
                            .fields
                            .entry(Property::Named(id))
                            .or_default()
                            .push(&NEVER);
                    } else {
                        // The trigger is present wherever its schema applies, so
                        // what the schema asks of the trigger's value holds, and
                        // so do its required names.
                        let target = self.resolved(rule)?;
                        let (_, Some(rule)) = self.reference_and_keywords(target)? else {
                            continue;
                        };
                        let names = list(rule, "required");
                        self.spend(names.len())?;
                        if !names.is_empty() {
                            let active = object.dependencies.entry(id).or_default();
                            let names = names.iter().filter_map(Value::as_str);
                            active.extend(names.map(|name| self.property_id(name)));
                        }
                        let field = Property::Named(id);
                        let declared = rule.get("properties").and_then(|named| named.get(trigger));
                        let mut own: Vec<_> = declared.into_iter().collect();
                        let read = self.apply_rules(&field, &mut own, &[rule])?;
                        // A dependent schema asking more of the object than its
                        // required names, its size and the trigger's own value
                        // may rule the trigger out beside the names it needs.
                        let sizes = (
                            limit(rule, "minProperties", 0),
                            limit(rule, "maxProperties", u64::MAX),
                        );
                        let asks_more =
                            (self.dialect.asserted(rule)).any(|(word, value)| {
                                match word.as_str() {
                                    "required" | "minProperties" | "maxProperties" => false,
                                    "properties" => !(value.as_object()).is_some_and(|named| {
                                        named.keys().all(|name| name == trigger)
                                    }),
                                    _ => true,
                                }
                            });
                        if !read || asks_more || sizes != (0, u64::MAX) {
                            object.maybe_forbidden.insert(id);
                        }
                        // The node reads a held trigger's schema as one of its
                        // parts, all but the keywords that say nothing of names.
                        let unread = if held.contains(&id) {
                            (self.dialect.asserted(rule))
                                .any(|(word, _)| !names_part_keyword(word, self.dialect))
                        } else {
                            asks_more
                        };
                        let lengthened = (unread && !held.contains(&id))
                            .then(|| self.names_only_lengthened(trigger, rule))
                            .flatten();
                        dependent_sizes.push((id, sizes, unread, lengthened));
                        object.fields.entry(field).or_default().extend(own);
                    }
                }
            }
            for (name, schema) in properties.into_iter().flatten() {
                let field = Property::Named(self.property_id(name));
                object.fields.entry(field).or_default().push(schema);
            }
            if patterns(part).is_some()
                || additional(part, self.dialect).is_some()
                || limits_names(part, self.dialect)
            {
                object.rules.push(part);
            }
        }
        self.expand_names(&mut object.required, &object.dependencies)?;
        // A trigger's dependent schema holds of every object with the trigger:
        // every required trigger bounds the object before any trigger is judged,
        // and limits the object cannot meet rule a trigger out.
        self.spend(2 * dependent_sizes.len())?;
        let dependent_sizes: Vec<_> = (dependent_sizes.into_iter())
            .map(|(id, sizes, unread, lengthened)| {
                let required =
                    |names: &Vec<usize>| names.iter().all(|name| object.required.contains(name));
                (
                    id,
                    sizes,
                    unread && !lengthened.as_ref().is_some_and(required),
                )
            })
            .collect();
        for &(id, sizes, unread) in &dependent_sizes {
            if object.required.contains(&id) {
                let bounds = (object.minimum, object.maximum);
                (object.minimum, object.maximum) = overlap(bounds, sizes);
                object.unread_dependent |= unread;
            }
        }
        let names_forced = object.minimum > object.required.len() as u64;
        for (id, sizes, unread) in dependent_sizes {
            object.unread_dependent |= names_forced && unread;
            let (least, most) = overlap((object.minimum, object.maximum), sizes);
            if least > most {
                let field = object.fields.entry(Property::Named(id)).or_default();
                field.push(&NEVER);
            }
        }
        Ok(object)
    }

    /// A dependency requires another name in the same object, even in a cycle.
    fn expand_names(&mut self, names: &mut IndexSet<usize>, rules: &Dependencies) -> WalkResult {
        let mut at = 0;
        while let Some(trigger) = names.get_index(at) {
            if let Some(more) = rules.get(trigger) {
                self.spend(more.len())?;
                names.extend(more.iter().copied());
            }
            at += 1;
        }
        Ok(())
    }

    /// The optional names that come with `id`, itself first, read until they
    /// fill more than `room`.
    fn names_brought_by(
        &mut self,
        id: usize,
        required: &IndexSet<usize>,
        rules: &Dependencies,
        room: u64,
    ) -> WalkResult<IndexSet<usize>> {
        let mut names = IndexSet::from([id]);
        let mut at = 0;
        while let Some(trigger) = names.get_index(at) {
            if names.len() as u64 > room {
                break;
            }
            if let Some(more) = rules.get(trigger) {
                self.spend(more.len())?;
                // The required names already hold every name they bring.
                names.extend(more.iter().filter(|name| !required.contains(*name)));
            }
            at += 1;
        }
        Ok(names)
    }

    fn properties(
        &mut self,
        owner: usize,
        parts: &[&'a Keywords],
        (minimum, maximum): (u64, u64),
        (missed, absent): (&[(&'a str, &'a Value)], &[&'a str]),
        held: &HashSet<usize>,
    ) -> WalkResult {
        let mut misses: IndexMap<usize, Vec<&'a Value>> = IndexMap::new();
        for &(name, schema) in missed {
            misses
                .entry(self.property_id(name))
                .or_default()
                .push(schema);
        }
        let required = misses.keys().copied().collect();
        let mut object = self.object_fields(parts, (required, held), (minimum, maximum))?;
        if object.unread_dependent {
            self.nodes[owner].unsettled_miss = true;
        }
        for &name in absent {
            let field = Property::Named(self.property_id(name));
            object.fields.entry(field).or_default().push(&NEVER);
        }
        self.read_name_rules(&mut object)?;
        let (fields, rules) = (&mut object.fields, &object.rules);
        let names = &self.property_names;
        let forbidden_name = |&id: &usize| {
            (object.listed.as_ref()).is_some_and(|listed| !listed.contains(names[id]))
        };
        if object.maximum < object.minimum.max(object.required.len() as u64)
            || object.required.iter().any(forbidden_name)
        {
            self.nodes[owner].impossible = true;
            return Ok(());
        }
        // Visit narrow requirements before expensive merges. Ids order names
        // in constant time, where comparing two names would read both.
        self.spend(sort_cost(object.required.len()))?;
        object.required.sort_by_cached_key(|&id| {
            let count = fields.get(&Property::Named(id)).map_or(0, Vec::len);
            (count, id)
        });
        let has_patterns = rules.iter().any(|rule| patterns(rule).is_some());
        // Required names no rule declares read the same schemas, once. Such a
        // name stands for every other undeclared name only where no
        // `propertyNames` may leave none.
        let names_limited = object.listed.is_some() || object.unlisted;
        let mut read_default = false;
        let required = &object.required;
        for &id in required {
            let name = Property::Named(id);
            let mut schemas = fields.swap_remove(&name).unwrap_or_default();
            let excluded = misses.swap_remove(&id).unwrap_or_default();
            if schemas.is_empty()
                && excluded.is_empty()
                && !has_patterns
                && std::mem::replace(&mut read_default, true)
            {
                continue;
            }
            let mut unsettled_value = false;
            let mut unread = Vec::new();
            if !self.read_rules(&name, &mut schemas, rules, &mut unread)? {
                let effect = self.unread_rule(object.unlisted, &unread)?;
                let possible = matches!(effect, UnreadRule::MayNarrowValue)
                    && excluded.is_empty()
                    && self.stays_possible(&schemas, &unread)?;
                match effect {
                    UnreadRule::MayNarrowValue if possible => unsettled_value = true,
                    UnreadRule::MayNarrowValue | UnreadRule::MayForbidName => {
                        self.nodes[owner].unsettled_miss = true;
                    }
                    UnreadRule::Harmless => {}
                }
            }
            if !schemas.is_empty() || !excluded.is_empty() {
                let child = self.id(&schemas, ANY, &excluded)?;
                self.nodes[owner].needs.push(child);
                if unsettled_value {
                    self.nodes[owner].unsettled_needs.insert(child);
                }
            }
        }
        let mut extra = object.minimum.saturating_sub(required.len() as u64);
        if (read_default && !names_limited) || rules.is_empty() {
            extra = 0;
        } else if !has_patterns && extra > fields.len() as u64 {
            let defaults: Vec<_> = rules
                .iter()
                .filter_map(|rule| additional(rule, self.dialect))
                .collect();
            let child = self.id(&defaults, ANY, &[])?;
            self.nodes[owner].needs.push(child);
            extra = 0;
        }
        if extra > 0 || !fields.is_empty() {
            object.minimum = extra;
            object.maximum -= required.len() as u64;
            // A count over the declared names alone misses names that patterns add.
            object.counted = has_patterns;
            let phase = match extra {
                0 => Phase::Optional,
                _ if has_patterns => Phase::Expansions,
                _ => Phase::Counts,
            };
            self.defer(phase, Deferred::Properties(owner, Box::new(object)));
        }
        Ok(())
    }

    /// The names a local `propertyNames` of only a `const` or an `enum`
    /// admits, read once per rule.
    /// Reads the object's `propertyNames` rules once: a literal one admits
    /// only the names every list holds.
    fn read_name_rules(&mut self, object: &mut ObjectFields<'a>) -> WalkResult {
        let mut lists = Vec::new();
        for &rule in &object.rules {
            match self.listed_names(rule)? {
                Some(names) => lists.push(names),
                None => object.unlisted |= limits_names(rule, self.dialect),
            }
        }
        self.spend(lists.len())?;
        let shortest = (0..lists.len()).min_by_key(|&at| lists[at].len());
        if let Some(at) = shortest {
            let first = lists.swap_remove(at);
            self.spend(first.len() * (lists.len() + 1))?;
            let names = first.iter().copied();
            let names = names.filter(|name| lists.iter().all(|list| list.contains(name)));
            object.listed = Some(names.collect());
        }
        Ok(())
    }

    fn listed_names(&mut self, part: &'a Keywords) -> WalkResult<Option<Rc<IndexSet<&'a str>>>> {
        let defined = self.dialect.defines("propertyNames");
        let Some(rule) = part.get("propertyNames").filter(|_| defined) else {
            return Ok(None);
        };
        let address = from_ref(rule);
        if let Some(names) = self.name_lists.get(&address) {
            return Ok(names.clone());
        }
        // An embedded resource may read its keywords in another dialect.
        let local = rule
            .as_object()
            .filter(|_| !self.resources.embedded.contains(&address));
        let mut asserted = local
            .into_iter()
            .flatten()
            .filter(|(key, _)| !annotation(key));
        let values = match (asserted.next(), asserted.next()) {
            (Some((key, name)), None) if key == "const" => Some(std::slice::from_ref(name)),
            (Some((key, Value::Array(names))), None) if key == "enum" => Some(names.as_slice()),
            _ => None,
        };
        let names: Option<Rc<IndexSet<&'a str>>> = match values {
            Some(values) => {
                self.spend(values.len())?;
                Some(Rc::new(values.iter().filter_map(Value::as_str).collect()))
            }
            None => None,
        };
        self.name_lists.insert(address, names.clone());
        Ok(names)
    }

    /// A name a closed part forbids is no choice. Other rules, dependencies
    /// and groups only narrow this count of each name alone.
    fn name_count(&mut self, owner: usize, object: &mut ObjectFields<'a>) -> WalkResult {
        let closed: Vec<_> = (object.rules.iter().copied())
            .filter(|rule| matches!(additional(rule, self.dialect), Some(Value::Bool(false))))
            .collect();
        let listed = object.listed.take();
        let mut choices = Vec::with_capacity(object.fields.len() + 1);
        for (name, schemas) in &object.fields {
            let admitted = match (name, &listed) {
                (Property::Named(id), Some(names)) => names.contains(self.property_names[*id]),
                (_, listed) => listed.is_none(),
            };
            let mut forbidden = Vec::new();
            self.apply_rules(name, &mut forbidden, &closed)?;
            if admitted && !forbidden.iter().any(|s| matches!(s, Value::Bool(false))) {
                let child = self.id(schemas, ANY, &[])?;
                object.counted_nodes.insert(name.clone(), child);
                choices.push((child, 1));
            }
        }
        if let Some(names) = &listed {
            // A listed name the object does not declare takes the rules' schemas.
            for &name in names {
                let id = self.property_id(name);
                let field = Property::Named(id);
                if object.required.contains(&id) || object.fields.contains_key(&field) {
                    continue;
                }
                let mut schemas = Vec::new();
                self.apply_rules(&field, &mut schemas, &object.rules)?;
                if !schemas.iter().any(|s| matches!(s, Value::Bool(false))) {
                    choices.push((self.id(&schemas, ANY, &[])?, 1));
                }
            }
        } else {
            let rules = object.rules.iter();
            let defaults: Vec<_> = rules
                .filter_map(|rule| additional(rule, self.dialect))
                .collect();
            if !defaults.iter().any(|s| matches!(s, Value::Bool(false))) {
                choices.push((self.id(&defaults, ANY, &[])?, object.minimum));
            }
        }
        object.listed = listed;
        self.nodes[owner].counts.push((object.minimum, choices));
        Ok(())
    }

    /// The names a size minimum may add beside the declared ones. A dot cannot
    /// occur in a literal pattern. Separate the longest prefix and suffix and
    /// any matching substrings to avoid extra hits.
    fn candidate_names(&mut self, object: &mut ObjectFields<'a>) -> WalkResult {
        let mut open = vec![".".to_owned()];
        let mut seen = HashSet::new();
        for (pattern, _) in object
            .rules
            .iter()
            .filter_map(|rule| patterns(rule))
            .flatten()
        {
            self.spend(1 + pattern.len() / BYTES_PER_STEP)?;
            let Some((text, start, end)) = literal_pattern(pattern) else {
                continue;
            };
            if start && end {
                let id = self.property_id(text);
                if !object.required.contains(&id) {
                    object.fields.entry(Property::Named(id)).or_default();
                }
            } else if !text.is_empty() && seen.insert(pattern) {
                for i in 0..open.len() {
                    let key = &open[i];
                    self.spend(1 + (key.len() + text.len()) / BYTES_PER_STEP)?;
                    let next = match (start, end) {
                        (true, _) if key.starts_with('.') => format!("{text}{key}"),
                        (_, true) if key.ends_with('.') => format!("{key}{text}"),
                        (false, false) => key.replacen('.', &format!(".{text}."), 1),
                        _ => continue,
                    };
                    open.push(next);
                }
            }
        }
        for key in open {
            object.fields.insert(Property::Other(key), Vec::new());
        }
        for &id in object.dependencies.values().flatten() {
            if !object.required.contains(&id) {
                object.fields.entry(Property::Named(id)).or_default();
            }
        }
        Ok(())
    }

    fn property_choices(&mut self, owner: usize, mut object: ObjectFields<'a>) -> WalkResult {
        let minimum = object.minimum;
        if minimum > 0 && !object.counted {
            object.counted = true;
            self.name_count(owner, &mut object)?;
            let object = Box::new(object);
            self.defer(Phase::Expansions, Deferred::Properties(owner, object));
            return Ok(());
        }
        if minimum > 0 {
            self.candidate_names(&mut object)?;
        }
        let mut named = IndexMap::new();
        let mut closures = IndexMap::new();
        let mut choices = Vec::new();
        let (mut optional, mut bringing, mut alone) = (Vec::new(), Vec::new(), Vec::new());
        let mut unread = HashSet::new();
        // The limits here count names past the required ones. Optional names fit
        // when every other name this object knows fits under the cap, when they
        // alone meet both limits, or when enough names that bring none meet them
        // together. Past that no search runs, so they are not declared.
        let known = object.fields.keys().filter_map(|name| match name {
            Property::Named(id) => Some(*id),
            Property::Other(_) => None,
        });
        let dependencies = object.dependencies.iter();
        let brought = dependencies.flat_map(|(&id, names)| names.iter().copied().chain([id]));
        let known: HashSet<usize> = known
            .chain(object.required.iter().copied())
            .chain(brought)
            .collect();
        self.spend(known.len())?;
        let others = (known.len() - object.required.len()) as u64;
        let (lowest, highest) = (object.minimum, object.maximum);
        let fits = |extra: u64| highest >= others || (lowest..=highest).contains(&extra);
        for (name, mut schemas) in object.fields {
            let (declared, before) = (!schemas.is_empty(), schemas.len());
            // A pattern the walk cannot read may forbid the name.
            let read = self.apply_rules(&name, &mut schemas, &object.rules)?;
            let counted =
                (object.counted_nodes.get(&name).copied()).filter(|_| schemas.len() == before);
            if let Property::Named(id) = name {
                let child = match counted {
                    Some(child) => child,
                    None => self.id(&schemas, ANY, &[])?,
                };
                let (required, rules) = (&object.required, &object.dependencies);
                if !read || object.maybe_forbidden.contains(&id) {
                    unread.insert(id);
                } else if declared && rules.contains_key(&id) {
                    bringing.push(id);
                } else if declared {
                    alone.push((id, child));
                }
                named.insert(id, child);
                if minimum > 0 {
                    let closure = self.names_brought_by(id, required, rules, object.maximum)?;
                    closures.insert(id, closure);
                }
            } else if !schemas.iter().any(|s| matches!(s, Value::Bool(false))) {
                choices.push((self.id(&schemas, ANY, &[])?, minimum));
            }
        }
        if fits(1) {
            optional.extend(alone.into_iter().map(|(_, child)| child));
        } else if lowest.max(1) <= highest {
            let alone = alone
                .into_iter()
                .filter(|(id, _)| !object.required.contains(id));
            let children = alone.map(|(_, child)| child).collect();
            self.nodes[owner].filling = Some((lowest, children));
        }
        // A name that brings others is declared with every name they bring in
        // turn, when all fit and those past its own group bring none.
        let rules = &object.dependencies;
        let sets = if bringing.is_empty() {
            Vec::new()
        } else {
            self.spend(rules.len() + rules.values().map(Vec::len).sum::<usize>())?;
            sets_brought_together(rules, &object.required)
        };
        let set_of: HashMap<usize, usize> = (sets.iter().enumerate())
            .flat_map(|(set, (members, _))| members.iter().map(move |&name| (name, set)))
            .collect();
        let mut read_sets = HashSet::new();
        for id in bringing {
            let Some(&set) = set_of.get(&id).filter(|&&set| read_sets.insert(set)) else {
                continue;
            };
            let (members, brought) = &sets[set];
            let together: Vec<usize> = members.iter().chain(brought).copied().collect();
            self.spend(together.len())?;
            // A brought name the object does not declare takes the rules' schemas.
            for &name in &together {
                if !named.contains_key(&name) {
                    let mut schemas = Vec::new();
                    if !self.apply_rules(&Property::Named(name), &mut schemas, &object.rules)? {
                        unread.insert(name);
                    }
                    named.insert(name, self.id(&schemas, ANY, &[])?);
                }
            }
            let reachable =
                fits(together.len() as u64) && together.iter().all(|name| !unread.contains(name));
            if reachable {
                let mut child = named[&together[0]];
                for name in &together[1..] {
                    child = self.require_both(Some(child), named[name]);
                }
                optional.push(child);
            }
        }
        self.nodes[owner].optional.extend(optional);
        let other_names = choices.len();
        // Names that require each other occur together, so they count as one group.
        let mut groups = Vec::new();
        for (&id, closure) in &closures {
            if closure.len() as u64 > object.maximum {
                continue;
            }
            self.spend(closure.len())?;
            if closure
                .iter()
                .any(|name| self.nodes[named[name]].impossible)
            {
                continue;
            }
            let mut child = named[&id];
            for name in closure.iter().skip(1) {
                child = self.require_both(Some(child), named[name]);
            }
            choices.push((child, 1));
            let group = closure
                .iter()
                .filter(|&&name| closures[&name].contains(&id));
            if group.clone().all(|&name| name >= id) {
                groups.push((group.count(), child));
            }
        }
        let sizes: Vec<_> = groups.iter().map(|&(size, _)| size).collect();
        // One sum of whole groups tells whether a count fits.
        let single_count = sizes.iter().filter(|&&size| size == 1).count() as u64;
        let group_sum = self.largest_group_sum(&sizes, object.maximum, minimum)?;
        if group_sum + single_count < minimum {
            choices.truncate(other_names);
        } else if minimum > 0 {
            // Other names fill any gap as single names do, so any of them stands
            // in for a needed group and for the single names.
            let others = (other_names > 0).then(|| {
                let id = self.new_node();
                let names = choices[..other_names].iter().map(|&(child, _)| (child, 1));
                self.nodes[id].alternatives.push((1, names.collect()));
                id
            });
            // Each size needs as many of its groups as the count that fits with
            // the fewest of them, single names included.
            let mut groups_by_size: IndexMap<usize, Vec<(usize, u64)>> = IndexMap::new();
            for &(size, child) in &groups {
                groups_by_size.entry(size).or_default().push((child, 1));
            }
            for (size, mut fillers) in groups_by_size {
                self.spend(sizes.len())?;
                let rest: Vec<_> = sizes
                    .iter()
                    .copied()
                    .filter(|&other| other != size)
                    .collect();
                let fewest =
                    self.fewest_groups(&rest, size, fillers.len(), minimum, object.maximum)?;
                if fewest > 0 {
                    fillers.extend(others.map(|others| (others, fewest)));
                    self.nodes[owner].alternatives.push((fewest, fillers));
                }
            }
        }
        // With every group a single name, the weighted gate on the same
        // choices decides the count alone.
        if minimum > 0 && groups.iter().any(|&(size, _)| size > 1) {
            let others = choices[..other_names].iter().map(|&(child, _)| child);
            self.nodes[owner].name_counts.push(NameCount {
                minimum,
                maximum: object.maximum,
                groups,
                others: others.collect(),
            });
        }
        if minimum > 0 {
            self.nodes[owner].alternatives.push((minimum, choices));
        }
        Ok(())
    }

    /// The fewest of `count` groups of `size` that, beside whole groups of the
    /// other sizes, make a count within the bounds; more groups only add counts.
    fn fewest_groups(
        &mut self,
        other_sizes: &[usize],
        size: usize,
        count: usize,
        minimum: u64,
        maximum: u64,
    ) -> WalkResult<u64> {
        let (mut fewest, mut enough) = (0, count);
        let mut sizes = other_sizes.to_vec();
        while fewest < enough {
            let middle = (fewest + enough) / 2;
            sizes.truncate(other_sizes.len());
            sizes.resize(other_sizes.len() + middle, size);
            self.spend(sizes.len())?;
            if self.groups_fit(&sizes, minimum, maximum)? {
                enough = middle;
            } else {
                fewest = middle + 1;
            }
        }
        Ok(fewest as u64)
    }

    /// Whether whole groups of these sizes can make a count within the bounds.
    fn groups_fit(&mut self, sizes: &[usize], minimum: u64, maximum: u64) -> WalkResult<bool> {
        // Single names fill any gap up to the maximum.
        let singles = sizes.iter().filter(|&&size| size == 1).count() as u64;
        let wanted = minimum.saturating_sub(singles);
        Ok(self.largest_group_sum(sizes, maximum, wanted)? >= wanted)
    }

    /// The largest sum of whole groups of more than one name within the
    /// maximum, counted no further than `enough`.
    fn largest_group_sum(&mut self, sizes: &[usize], maximum: u64, enough: u64) -> WalkResult<u64> {
        let larger = sizes.iter().filter(|&&size| size > 1);
        let total = larger.clone().sum::<usize>() as u64;
        let within = usize::try_from(maximum)
            .ok()
            .filter(|_| enough > 0 && maximum < total);
        let Some(maximum) = within else {
            return Ok(total.min(enough));
        };
        // Groups of one size are interchangeable, so each size is read once.
        let mut groups_of_size: IndexMap<usize, usize> = IndexMap::new();
        for &size in larger {
            *groups_of_size.entry(size).or_default() += 1;
        }
        let mut reachable = vec![false; maximum + 1];
        reachable[0] = true;
        let mut largest = 0;
        for (&size, &count) in &groups_of_size {
            self.spend(maximum + 1)?;
            for start in 0..size.min(maximum + 1) {
                // Groups added since the last sum reached without this size.
                let mut added = None;
                for sum in (start..=maximum).step_by(size) {
                    if reachable[sum] {
                        added = Some(0);
                    } else if let Some(groups) = added.as_mut().filter(|groups| **groups < count) {
                        *groups += 1;
                        reachable[sum] = true;
                        largest = largest.max(sum as u64);
                    } else {
                        added = None;
                    }
                }
            }
            if largest >= enough {
                return Ok(enough);
            }
        }
        Ok(largest)
    }

    /// Whether a rule the walk cannot read may forbid a required name: a
    /// `propertyNames` the walk cannot list, or a pattern or fallback that
    /// may apply and accepts nothing; or else rule out a child of its value,
    /// where such a schema narrows.
    fn unread_rule(&mut self, unlisted: bool, unread: &[&'a Value]) -> WalkResult<UnreadRule> {
        if unlisted {
            return Ok(UnreadRule::MayForbidName);
        }
        let mut found = UnreadRule::Harmless;
        for &schema in unread {
            let effect = match self.unread_effects.get(&from_ref(schema)) {
                Some(&effect) => effect,
                None => {
                    let effect = if self.named_bounds(schema)?.kinds.possible == 0 {
                        UnreadRule::MayForbidName
                    } else if only_raises_a_length(schema, self.dialect) {
                        UnreadRule::Harmless
                    } else {
                        UnreadRule::MayNarrowValue
                    };
                    self.unread_effects.insert(from_ref(schema), effect);
                    effect
                }
            };
            match effect {
                UnreadRule::MayForbidName => return Ok(effect),
                UnreadRule::MayNarrowValue => found = effect,
                UnreadRule::Harmless => {}
            }
        }
        Ok(found)
    }

    /// Whether a value stays possible beside the unread rules that may narrow
    /// it: its schemas ask nothing, or allow a kind every rule lets through.
    fn stays_possible(&mut self, schemas: &[&'a Value], unread: &[&'a Value]) -> WalkResult<bool> {
        if schemas
            .iter()
            .all(|schema| self.dialect.asks_nothing(schema))
        {
            return Ok(true);
        }
        let mut kinds = ANY;
        for &schema in schemas {
            kinds &= self.named_bounds(schema)?.kinds.possible;
        }
        for &schema in unread {
            kinds &= self.named_bounds(schema)?.kinds.guaranteed;
        }
        Ok(kinds != 0)
    }

    /// Only declarations and patterns in this part exempt a name from its fallback.
    fn apply_rules(
        &mut self,
        name: &Property,
        schemas: &mut Vec<&'a Value>,
        rules: &[&'a Keywords],
    ) -> WalkResult<bool> {
        self.read_rules(name, schemas, rules, &mut Vec::new())
    }

    /// As `apply_rules`, noting each schema that may apply to the name: an
    /// unread pattern's, and the fallback of a part none of whose
    /// declarations or literal patterns covers the name.
    fn read_rules(
        &mut self,
        name: &Property,
        schemas: &mut Vec<&'a Value>,
        rules: &[&'a Keywords],
        unread: &mut Vec<&'a Value>,
    ) -> WalkResult<bool> {
        let mut certain = true;
        let candidate = match name {
            Property::Named(id) => self.property_names[*id],
            Property::Other(key) => key.as_str(),
        };
        for rule in rules {
            self.spend(1 + candidate.len() / BYTES_PER_STEP)?;
            certain &= !limits_names(rule, self.dialect);
            let declared = rule.get("properties").and_then(|p| p.get(candidate));
            let mut covered = matches!(name, Property::Named(_)) && declared.is_some();
            let (mut surely_covered, unread_before) = (covered, unread.len());
            for (pattern, schema) in patterns(rule).into_iter().flatten() {
                self.spend(1 + (pattern.len() + candidate.len()) / BYTES_PER_STEP)?;
                match literal_match(pattern, candidate) {
                    Some(false) => continue,
                    Some(true) => {
                        schemas.push(schema);
                        surely_covered = true;
                    }
                    None => {
                        certain = false;
                        unread.push(schema);
                    }
                }
                covered = true;
            }
            if unread.len() > unread_before && !surely_covered {
                unread.extend(additional(rule, self.dialect));
            }
            if !covered {
                schemas.extend(additional(rule, self.dialect));
            }
        }
        Ok(certain)
    }

    /// Index branches to avoid rescans. An unread branch could still end a cycle.
    fn alternatives(&mut self, node: NodeToRead<'a>, lists: Vec<Rc<Branches<'a>>>) -> WalkResult {
        let (index, mut schemas, named) = (node.index, node.schemas, node.named);
        if named == OBJECT_OR_ARRAY {
            let object = self.id(&schemas, OBJECT, &node.excluded)?;
            let array = self.id(&schemas, ARRAY, &node.excluded)?;
            let kinds = vec![(object, 1), (array, 1)];
            self.nodes[index].branches.push((1, kinds));
        }
        for list in lists {
            let siblings = self.rival_siblings(&list, named)?;
            let mut taken = Vec::new();
            for &branch in list.members.values() {
                self.spend(1)?;
                if named & self.bounds_of(branch).kinds.possible != 0 {
                    self.spend(siblings.len())?;
                    let mut excluded = node.excluded.clone();
                    let others = siblings
                        .iter()
                        .filter(|&&other| !std::ptr::eq(other, branch));
                    excluded.extend(others);
                    schemas.push(branch);
                    taken.push((self.id(&schemas, named, &excluded)?, 1));
                    schemas.pop();
                }
            }
            self.nodes[index].branches.push((1, taken));
        }
        Ok(())
    }

    /// The `oneOf` siblings a branch's value must also miss: one every value
    /// of these kinds matches, one whose miss settles what the value holds, or
    /// one the list repeats, which every value must miss. Two unsettled
    /// siblings stand for the rest, so every branch misses one and declares
    /// nothing optional; the two tightest size bounds of each direction give
    /// every branch the bound all of them give. Read once per list and kinds,
    /// and kept in address order, so the misses of each branch need no sort of
    /// their own.
    fn rival_siblings(&mut self, list: &Branches<'a>, named: Kinds) -> WalkResult<Rc<[&'a Value]>> {
        let key = (from_ref(list), named);
        if let Some(siblings) = self.siblings.get(&key) {
            return Ok(Rc::clone(siblings));
        }
        let (mut siblings, mut unsettled, mut repeated) = (Vec::new(), 0, HashSet::new());
        let (mut caps, mut floors) = (Vec::new(), Vec::new());
        for other in list.one_of.into_iter().flatten() {
            self.spend(1)?;
            let kinds = self.named_bounds(other)?.kinds;
            if named & kinds.possible == 0 {
                continue;
            }
            // Repeated targets are left out of the members.
            let target = from_ref(self.resolved(other)?);
            if !list.members.contains_key(&target) {
                if repeated.insert(target) {
                    siblings.push(other);
                }
                continue;
            }
            if named & !kinds.guaranteed == 0 {
                siblings.push(other);
                continue;
            }
            match self.settled_miss(other, named)? {
                Some(Miss::Below(floor)) => caps.push((floor, other)),
                Some(Miss::Above(cap)) => floors.push((Reverse(cap), other)),
                Some(_) => siblings.push(other),
                None if unsettled < 2 => {
                    unsettled += 1;
                    siblings.push(other);
                }
                None => {}
            }
        }
        siblings.extend(two_least(caps));
        siblings.extend(two_least(floors));
        self.spend(sort_cost(siblings.len()))?;
        siblings.sort_unstable_by_key(|&sibling| from_ref(sibling));
        let siblings: Rc<[&'a Value]> = siblings.into();
        self.siblings.insert(key, Rc::clone(&siblings));
        Ok(siblings)
    }

    /// Whether schema keywords and references lead from the root back to a
    /// schema on the way. Without such a cycle every path through the schema
    /// ends, so no value has to nest without end. It reads every schema that
    /// applies before it answers, so its cost does not depend on their order.
    /// It reads each schema and edge once, so like parsing it costs time and
    /// memory in proportion to the schema; only reference bytes spend work.
    fn closes_a_reference_cycle(&mut self) -> WalkResult<bool> {
        let root = self.root;
        let mut cycle = false;
        // Whether every path from a schema has ended.
        let mut ended = HashMap::from([(from_ref(root), false)]);
        let mut path = vec![(root, self.subschemas_and_targets(root)?)];
        while let Some((schema, next)) = path.last_mut() {
            let Some(child) = next.pop() else {
                ended.insert(from_ref(*schema), true);
                path.pop();
                continue;
            };
            match ended.entry(from_ref(child)) {
                Entry::Occupied(entry) if !*entry.get() => cycle = true,
                Entry::Occupied(_) => {}
                Entry::Vacant(entry) => {
                    entry.insert(false);
                    let next = self.subschemas_and_targets(child)?;
                    path.push((child, next));
                }
            }
        }
        Ok(cycle)
    }

    /// The edges the walk follows: targets, which may lie in ignored siblings,
    /// and the schemas of applied keywords. A definition counts only as a target.
    fn subschemas_and_targets(&mut self, value: &'a Value) -> WalkResult<Vec<&'a Value>> {
        let (targets, local) = self.reference_and_keywords(value)?;
        let mut next: Vec<_> = targets.into_iter().flatten().collect();
        if let Some(schema) = local {
            // A pointer may reach a schema outside those the resources index.
            self.resources.annotations_read |= reads_annotations(schema);
            self.dialect.push_subschemas(schema, false, &mut next);
        }
        Ok(next)
    }

    /// Only references without sibling constraints share their target's identity.
    /// Each link of a chain ends where the chain does, so it is followed once.
    /// A cycle closes where it is entered, so each of its links ends at itself.
    fn resolved(&mut self, mut at: &'a Value) -> WalkResult<&'a Value> {
        let (mut chain, mut places) = (Vec::new(), HashMap::new());
        let end = loop {
            if let Some(&end) = self.aliases.get(&from_ref(at)) {
                break end;
            }
            if let Some(&entry) = places.get(&from_ref(at)) {
                let cycle = chain.split_off(entry);
                self.aliases
                    .extend(cycle.into_iter().map(|link| (from_ref(link), link)));
                break at;
            }
            places.insert(from_ref(at), chain.len());
            chain.push(at);
            let (targets, local) = self.reference_and_keywords(at)?;
            let target = match targets.as_slice() {
                &[Some(target)]
                    if !local
                        .is_some_and(|map| map.keys().any(|key| !reference_or_annotation(key))) =>
                {
                    target
                }
                [] => match local.and_then(|map| {
                    sole_conjunct(map, self.resources.annotations_read, self.dialect)
                }) {
                    Some(member) => member,
                    None => break at,
                },
                _ => break at,
            };
            self.spend(1)?;
            at = target;
        };
        self.aliases
            .extend(chain.into_iter().map(|link| (from_ref(link), end)));
        Ok(end)
    }

    /// Only the root resource participates in dynamic scope here.
    fn reference_and_keywords(&mut self, value: &'a Value) -> WalkResult<ReferenceAndKeywords<'a>> {
        let map = value.as_object();
        let local = !self.resources.embedded.contains(&from_ref(value));
        let Some(schema) = map.filter(|_| local) else {
            return Ok((Vec::new(), None));
        };
        let mut targets = Vec::new();
        let keys: &[&str] = match self.dialect {
            Dialect::Draft2019 => &["$ref", "$recursiveRef"],
            Dialect::Draft2020 => &["$ref", "$dynamicRef"],
            _ => &["$ref"],
        };
        for &key in keys {
            if let Some(Value::String(reference)) = schema.get(key) {
                targets.push(self.target(reference)?);
            }
        }
        Ok((targets, self.dialect.local_keywords(schema)))
    }

    fn target(&mut self, reference: &'a str) -> WalkResult<Option<&'a Value>> {
        let key = from_ref(reference);
        if let Some(&target) = self.targets.get(&key) {
            return Ok(target);
        }
        self.spend(reference.len() / BYTES_PER_STEP)?;
        let (base, fragment) = reference.split_once('#').unwrap_or((reference, ""));
        let local = self.resolves_to_root(base)?;
        let fragment = local.then(|| percent_decoded(fragment)).flatten();
        let target = match fragment.as_deref() {
            Some(f) if f.is_empty() || f.starts_with('/') => self.root.pointer(f),
            Some(name) => self.resources.anchors.get(name).copied().flatten(),
            None => None,
        };
        self.targets.insert(key, target);
        Ok(target)
    }

    /// Joining a short relative path can copy the entire root URI.
    fn resolves_to_root(&mut self, base: &'a str) -> WalkResult<bool> {
        if base.is_empty() {
            return Ok(true);
        }
        if let Some(&local) = self.local_bases.get(base) {
            return Ok(local);
        }
        let bytes = self
            .resources
            .root_id
            .as_ref()
            .map_or(0, |id| id.as_str().len());
        self.spend(bytes / BYTES_PER_STEP)?;
        let local = self
            .resources
            .root_id
            .as_ref()
            .is_some_and(|root| root.join(base).is_ok_and(|resolved| resolved == *root));
        self.local_bases.insert(base, local);
        Ok(local)
    }

    /// Share completed bounds. Back edges to unfinished schemas guarantee nothing.
    fn named_bounds(&mut self, schema: &'a Value) -> WalkResult<ValueBounds> {
        let mut pending = vec![(schema, false)];
        while let Some((schema, read)) = pending.pop() {
            self.spend(1)?;
            let key = from_ref(schema);
            if read {
                let named = self.read_named(schema)?;
                self.named.insert(key, named);
            } else if let Entry::Vacant(unread) = self.named.entry(key) {
                unread.insert(ValueBounds::default());
                pending.push((schema, true));
                let (targets, local) = self.reference_and_keywords(schema)?;
                pending.extend(targets.into_iter().flatten().map(|target| (target, false)));
                if let Some(map) = local {
                    self.spend(list(map, "type").len() + list(map, "enum").len())?;
                    pending.extend(map.get("not").map(|negated| (negated, false)));
                    for (_, branches) in joins(map) {
                        self.spend(branches.len())?;
                        pending.extend(branches.iter().map(|branch| (branch, false)));
                    }
                }
            }
        }
        Ok(self.bounds_of(schema))
    }

    fn negatable_kinds(&self, schema: &Value) -> Kinds {
        self.negatable.get(&from_ref(schema)).copied().unwrap_or(0)
    }

    fn bounds_of(&self, schema: &Value) -> ValueBounds {
        self.named[&from_ref(schema)].clone()
    }

    /// Every `not` of one target shares its negated literals, paid for once.
    fn negation(&mut self, bounds: ValueBounds) -> WalkResult<ValueBounds> {
        let Some(literals) = bounds.literals else {
            return Ok(bounds.other.negated().into());
        };
        let key = (Rc::as_ptr(&literals), bounds.other);
        if let Some((_, negated)) = self.negations.get(&key) {
            return Ok(negated.clone());
        }
        self.spend(literals.len())?;
        let values = literals
            .iter()
            .map(|(&key, &bounds)| (key, bounds.negated()));
        let negated = ValueBounds::new(bounds.other.negated(), values.collect());
        self.negations.insert(key, (literals, negated.clone()));
        Ok(negated)
    }

    fn read_named(&mut self, schema: &'a Value) -> WalkResult<ValueBounds> {
        if let Value::Bool(accepted) = schema {
            return Ok(KindBounds::exactly(if *accepted { ANY } else { 0 }).into());
        }
        let (targets, local) = self.reference_and_keywords(schema)?;
        let mut negatable = targets
            .iter()
            .flatten()
            .fold(0, |kinds, &target| kinds | self.negatable_kinds(target));
        if let Some(map) = local {
            let negated = map.get("not").map(|negated| self.bounds_of(negated).kinds);
            negatable |= negated.map_or(0, |kinds| kinds.possible & !kinds.guaranteed);
            for (_, members) in joins(map).filter(|(join, _)| matches!(join, Join::All)) {
                negatable |= members
                    .iter()
                    .fold(0, |kinds, member| kinds | self.negatable_kinds(member));
            }
        }
        if negatable != 0 {
            self.negatable.insert(from_ref(schema), negatable);
        }
        let bound = |target: Option<&Value>| target.map(|v| self.bounds_of(v)).unwrap_or_default();
        let mut all: Vec<_> = targets.into_iter().map(bound).collect();
        let Some(map) = local else {
            return Ok(all.pop().unwrap_or_default());
        };
        let mut kinds = type_bounds(map.get("type"), self.dialect);
        let mut checked = kinds.guaranteed;
        for (key, value) in map {
            kinds.guaranteed &= unaffected(key, value, false);
            checked &= unaffected(key, value, true);
        }
        let unknown = kinds.possible & !checked;
        if unknown != 0 {
            self.unchecked.insert(from_ref(map), unknown);
        }
        if kinds != KindBounds::EVERY {
            all.push(kinds.into());
        }
        if let Some(value) = map.get("const").filter(|_| self.dialect.defines("const")) {
            all.push(self.literal_bounds(std::slice::from_ref(value))?);
        }
        if let Some(list) = map.get("enum").and_then(Value::as_array) {
            all.push(self.literal_bounds(list)?);
        }
        // A kind or literal its `not` accepts in full is none of this schema.
        if let Some(negated) = map.get("not") {
            let negated = self.bounds_of(negated);
            all.push(self.negation(negated)?);
        }
        for (join, list) in joins(map) {
            if matches!(join, Join::All) {
                all.extend(list.iter().map(|v| self.bounds_of(v)));
                continue;
            }
            let choices: Vec<_> = list.iter().map(|branch| self.bounds_of(branch)).collect();
            all.push(self.combine(join, &choices)?);
            let mut members = IndexMap::new();
            let mut seen = HashMap::new();
            for branch in list {
                let target = self.resolved(branch)?;
                let id = from_ref(target);
                if matches!(join, Join::One) {
                    if let Some(first) = seen.insert(self.index_literal(target)?, id) {
                        members.swap_remove(&first);
                        continue;
                    }
                }
                members.insert(id, branch);
            }
            // Equal branches count against other matches but cannot win oneOf.
            if matches!(join, Join::One) && members.len() < list.len() {
                let eligible: Vec<_> = members.values().map(|v| self.bounds_of(v)).collect();
                all.push(self.combine(Join::Any, &eligible)?);
            }
            let lists = self.branches.entry(from_ref(map)).or_default();
            let one_of = matches!(join, Join::One).then_some(list);
            lists.push(Rc::new(Branches { members, one_of }));
        }
        self.combine(Join::All, &all)
    }

    /// A fixed value can turn a possible match into a certain one, even through a reference.
    fn accepts_literal(
        &mut self,
        schemas: &[&'a Value],
        excluded: &[&'a Value],
        key: Literal,
    ) -> WalkResult<bool> {
        use LiteralCheck::{Apply, Count, Finish, Negate};

        let inputs = schemas.iter().chain(excluded);
        let mut work: Vec<_> = inputs.map(|&s| Apply(s, key)).collect();
        let mut results: Vec<KindBounds> = Vec::new();
        let mut known = HashMap::new();
        while let Some(check) = work.pop() {
            self.spend(1)?;
            let (schema, key) = match check {
                Count(len, join) => {
                    let mut count = Matches::default();
                    for bounds in results.drain(results.len() - len..) {
                        count.add(bounds, ANY, 1);
                    }
                    results.push(count.bounds(join, len, ANY));
                    continue;
                }
                Negate => {
                    let missed = results.pop().map(KindBounds::negated);
                    results.extend(missed);
                    continue;
                }
                Finish(start, id) => {
                    let parts = results.drain(start..);
                    let result = parts.fold(KindBounds::EVERY, KindBounds::and);
                    known.insert(id, result);
                    results.push(result);
                    continue;
                }
                Apply(schema, key) => (schema, key),
            };
            let id = (from_ref(schema), key);
            if let Some(&bounds) = known.get(&id) {
                results.push(bounds);
                continue;
            }
            let bounds = self.named_bounds(schema)?.at(key);
            if bounds.possible & key.0 == 0 || bounds.guaranteed & key.0 != 0 {
                let matched = bounds.guaranteed & key.0 != 0;
                results.push(KindBounds::exactly(if matched { ANY } else { 0 }));
                continue;
            }
            known.insert(id, KindBounds::default());
            work.push(Finish(results.len(), id));
            let (targets, local) = self.reference_and_keywords(schema)?;
            if targets.iter().any(Option::is_none) || targets.is_empty() && local.is_none() {
                results.push(KindBounds::default());
            }
            work.extend(targets.into_iter().flatten().map(|v| Apply(v, key)));
            let Some(part) = local else { continue };
            for (join, branches) in joins(part) {
                self.spend(branches.len())?;
                work.push(Count(branches.len(), join));
                work.extend(branches.iter().map(|branch| Apply(branch, key)));
            }
            if let Some(negated) = part.get("not") {
                work.extend([Negate, Apply(negated, key)]);
            }
            let value = self.literals[key.1];
            let unchecked = self.unchecked.get(&from_ref(part)).copied().unwrap_or(0);
            let mut certain = unchecked & key.0 == 0;
            let possible = match value {
                Value::Object(map) => {
                    self.spend(map.len())?;
                    let names = map.keys().map(|name| self.property_id(name)).collect();
                    let none = HashSet::new();
                    let mut object = self.object_fields(&[part], (names, &none), (0, u64::MAX))?;
                    for (name, child) in map {
                        let field = Property::Named(self.property_id(name));
                        let mut schemas = object.fields.swap_remove(&field).unwrap_or_default();
                        certain &= self.apply_rules(&field, &mut schemas, &object.rules)?;
                        work.extend(schemas.into_iter().map(|s| Apply(s, self.literal(child))));
                    }
                    object.required.len() == map.len()
                        && (object.minimum..=object.maximum).contains(&(map.len() as u64))
                }
                Value::Array(list) => {
                    self.spend(list.len())?;
                    let (prefix, items) = self.dialect.array_schemas(part);
                    for (index, child) in list.iter().enumerate() {
                        if let Some(rule) = prefix.get(index).or(items) {
                            work.push(Apply(rule, self.literal(child)));
                        }
                    }
                    if let Some((min, max, rule)) = self.dialect.contains(part) {
                        work.push(Count(list.len(), Join::Contains(min, max)));
                        work.extend(list.iter().map(|v| Apply(rule, self.literal(v))));
                    }
                    size_allowed(part, "minItems", "maxItems", list.len())
                }
                Value::String(text) => {
                    self.spend(text.len() / BYTES_PER_STEP)?;
                    size_allowed(part, "minLength", "maxLength", text.chars().count())
                }
                _ => true,
            };
            results.push(KindBounds {
                possible: if possible { ANY } else { 0 },
                guaranteed: if possible && certain { ANY } else { 0 },
            });
        }
        let (negative, positive) = results.split_at(excluded.len());
        Ok(positive.iter().all(|b| b.possible != 0) && negative.iter().all(|b| b.guaranteed == 0))
    }

    fn literal(&self, value: &Value) -> Literal {
        self.literal_ids[&from_ref(value)]
    }

    /// Intern children first so an ancestor never hashes the whole subtree again.
    /// Only schema objects omit annotations. Literal data and property maps keep every key.
    fn index_literal(&mut self, root: &'a Value) -> WalkResult<Literal> {
        let mut pending = vec![root];
        let mut ordered = Vec::new();
        while let Some(value) = pending.pop() {
            if self.literal_ids.contains_key(&from_ref(value)) {
                continue;
            }
            let list = value.as_array();
            let map = value.as_object();
            self.spend(1 + list.map_or(0, Vec::len) + sort_cost(map.map_or(0, Map::len)))?;
            pending.extend(list.into_iter().flatten());
            pending.extend(map.into_iter().flat_map(Map::values));
            ordered.push(value);
        }
        for value in ordered.into_iter().rev() {
            let address = from_ref(value);
            let key = match value {
                _ if self.resources.embedded.contains(&address) => LiteralKey::Embedded(address),
                Value::Array(list) => {
                    LiteralKey::Array(list.iter().map(|v| self.literal(v)).collect())
                }
                Value::Object(map) => {
                    let schema = self.resources.schema_objects.contains(&address);
                    let mut fields = Vec::with_capacity(map.len());
                    for (name, child) in map {
                        // A keyword the dialect predates asserts nothing.
                        if schema && (annotation(name) || !self.dialect.defines(name)) {
                            continue;
                        }
                        let literal = match child {
                            Value::Array(list) if schema && unordered(name) => {
                                self.literal_set(child, list, true)?
                            }
                            Value::Array(list) if schema && counted_in_any_order(name) => {
                                self.literal_set(child, list, false)?
                            }
                            // One type name reads as the list of that name.
                            Value::String(_) if schema && name == "type" => {
                                self.literal_set(child, std::slice::from_ref(child), true)?
                            }
                            _ => self.literal(child),
                        };
                        fields.push((self.property_id(name), literal));
                    }
                    fields.sort_unstable();
                    LiteralKey::Object(schema, fields)
                }
                _ => LiteralKey::Scalar(literal_key(value)),
            };
            let id = self.literals.insert_full(key, value).0;
            self.literal_ids.insert(address, (kind_of(value), id));
        }
        Ok(self.literal(root))
    }

    /// A keyword list JSON Schema reads without order, keyed by its sorted
    /// members, each once when `distinct`.
    fn literal_set(
        &mut self,
        value: &'a Value,
        list: &[Value],
        distinct: bool,
    ) -> WalkResult<Literal> {
        self.spend(sort_cost(list.len()))?;
        let mut members: Vec<_> = list.iter().map(|member| self.literal(member)).collect();
        members.sort_unstable();
        if distinct {
            members.dedup();
        }
        Ok((
            ARRAY,
            self.literals.insert_full(LiteralKey::Set(members), value).0,
        ))
    }

    fn literal_bounds(&mut self, list: &'a [Value]) -> WalkResult<ValueBounds> {
        let mut singletons = 0;
        let mut values = LiteralBounds::new();
        for value in list {
            let kind = kind_of(value);
            if kind & SINGLETONS != 0 {
                singletons |= kind;
            } else {
                values.insert(self.index_literal(value)?, KindBounds::exactly(kind));
            }
        }
        Ok(ValueBounds::new(KindBounds::exactly(singletons), values))
    }

    /// A literal changes only the counts where it differs from the rest of its kind.
    fn combine(&mut self, join: Join, parts: &[ValueBounds]) -> WalkResult<ValueBounds> {
        if let [only] = parts {
            return Ok(only.clone());
        }
        if matches!(join, Join::All) && parts.iter().all(|p| p.literals.is_none()) {
            let kinds = parts.iter().map(|p| p.kinds);
            return Ok(kinds.fold(KindBounds::EVERY, KindBounds::and).into());
        }
        let mut counts = [Matches::default(); ANY.count_ones() as usize];
        let mut overrides = IndexMap::new();
        for part in parts {
            for (index, count) in counts.iter_mut().enumerate() {
                count.add(part.other, 1 << index, 1);
            }
            if let Some(literals) = &part.literals {
                let key = Rc::as_ptr(literals);
                let base = (part.other, literals.as_ref(), 0_isize);
                overrides.entry(key).or_insert(base).2 += 1;
            }
        }
        let mut changes: IndexMap<Literal, Matches> = IndexMap::new();
        for (base, literals, copies) in overrides.into_values() {
            self.spend(literals.len())?;
            for (&key, &bounds) in literals {
                let change = changes.entry(key).or_default();
                change.add(base, key.0, -copies);
                change.add(bounds, key.0, copies);
            }
        }
        let mut other = KindBounds::exactly(0);
        for (index, count) in counts.iter().enumerate() {
            let bounds = count.bounds(join, parts.len(), 1 << index);
            other.possible |= bounds.possible;
            other.guaranteed |= bounds.guaranteed;
        }
        let mut values = LiteralBounds::new();
        for ((kind, id), mut change) in changes {
            let base = counts[kind.trailing_zeros() as usize];
            change.possible += base.possible;
            change.guaranteed += base.guaranteed;
            let bounds = change.bounds(join, parts.len(), kind);
            if bounds != other.and(KindBounds::exactly(kind)) {
                values.insert((kind, id), bounds);
            }
        }
        Ok(ValueBounds::new(other, values))
    }

    /// Only cycles are errors. An impossible child rules out its branch.
    /// An unread node has no dependencies, so it cannot prove a cycle.
    fn has_endless_schema(&mut self) -> bool {
        let mut gates = vec![Gate::default(); self.nodes.len()];
        let mut owners = vec![Vec::new(); gates.len()];
        // A stopped walk's name counts may be partial, so they gate nothing.
        let read_counts = !self.stopped;
        let (mut name_counts, mut counts_of) = (IndexMap::new(), vec![Vec::new(); gates.len()]);
        for (index, node) in self.nodes.iter().enumerate() {
            let requirements = node
                .alternatives
                .iter()
                .chain(&node.branches)
                .chain(&node.counts);
            let name_count_gates = if read_counts {
                node.name_counts.len()
            } else {
                0
            };
            let count = node.needs.len() + node.alternatives.len() + node.branches.len();
            let count = (count + node.counts.len() + name_count_gates) as u64;
            let needed = count + u64::from(node.impossible);
            let available = u128::from(count);
            gates[index] = Gate { needed, available };
            for &need in &node.needs {
                owners[need].push((index, 1));
            }
            for (minimum, choices) in requirements {
                let needed = *minimum;
                let mut available = 0;
                for &(branch, weight) in choices {
                    owners[branch].push((gates.len(), weight));
                    available += u128::from(weight);
                }
                gates.push(Gate { needed, available });
                owners.push(vec![(index, 1)]);
            }
            for name_count in node.name_counts.iter().take(name_count_gates) {
                let groups = name_count.groups.iter().map(|&(_, child)| child);
                for child in groups.chain(name_count.others.iter().copied()) {
                    counts_of[child].push(gates.len());
                }
                name_counts.insert(gates.len(), name_count.clone());
                gates.push(Gate {
                    needed: 1,
                    available: 1,
                });
                owners.push(vec![(index, 1)]);
            }
        }
        let mut settled: Vec<_> = (0..gates.len())
            .filter(|&index| gates[index].outcome().is_some())
            .collect();
        let mut changed: IndexSet<usize> = name_counts.keys().copied().collect();
        loop {
            while let Some(index) = settled.pop() {
                let outcome = gates[index].outcome();
                for &(owner, weight) in &owners[index] {
                    let gate = &mut gates[owner];
                    if gate.outcome().is_none() {
                        gate.available -= u128::from(weight);
                        if outcome == Some(true) {
                            gate.needed = gate.needed.saturating_sub(weight);
                        }
                        if gate.outcome().is_some() {
                            settled.push(owner);
                        }
                    }
                }
                changed.extend(counts_of.get(index).into_iter().flatten());
            }
            let Ok(opened) = self.settle_name_counts(&mut gates, &name_counts, &mut changed) else {
                self.stopped = true;
                return false;
            };
            if opened.is_empty() {
                break;
            }
            settled = opened;
        }
        // A partial set of optional declarations would depend on key order.
        if self.stopped {
            return gates.first().is_some_and(|gate| gate.outcome().is_none());
        }
        // Below a miss its kinds do not settle, nothing is declared optional:
        // the miss may rule out what the node needs as well. A node is read at
        // most twice, once in each state.
        let mut seen = vec![[false; 2]; self.nodes.len()];
        let mut declared = vec![(0, true)];
        while let Some((index, declares)) = declared.pop() {
            if seen[index][1] || std::mem::replace(&mut seen[index][usize::from(declares)], true) {
                continue;
            }
            match gates[index].outcome() {
                None => return true,
                Some(false) => continue,
                Some(true) => {}
            }
            let Ok(held) = self.children_every_branch_holds(index, &gates) else {
                self.stopped = true;
                return false;
            };
            let node = &self.nodes[index];
            let declares = declares && !node.unsettled_miss;
            let kept = |id: &usize| declares && held.as_ref().is_none_or(|held| held.contains(id));
            let settled = |id: &usize| kept(id) && !node.unsettled_needs.contains(id);
            declared.extend(node.needs.iter().map(|id| (*id, settled(id))));
            let optional = node.declarable(&gates).filter(|id| kept(id));
            declared.extend(optional.map(|id| (id, true)));
            // A choice is indispensable when the others cannot meet the minimum
            // without it, wherever it stands among them.
            let children = node.alternatives.iter().map(|choices| (choices, false));
            let branches = node.branches.iter().map(|choices| (choices, true));
            for ((minimum, choices), branch) in children.chain(branches) {
                let mut weights: IndexMap<usize, u128> = IndexMap::new();
                for &(id, weight) in choices {
                    if gates[id].outcome() != Some(false) {
                        *weights.entry(id).or_default() += u128::from(weight);
                    }
                }
                let available: u128 = weights.values().sum();
                for (&id, &weight) in &weights {
                    if available - weight < u128::from(*minimum) {
                        declared.push((id, if branch { declares } else { kept(&id) }));
                    }
                }
            }
        }
        false
    }

    /// Settles the name counts whose children changed since they were last
    /// read: true once finite groups or a finite other name meet the bounds,
    /// false once no undecided child is left. Returns the settled gates.
    fn settle_name_counts(
        &mut self,
        gates: &mut [Gate],
        name_counts: &IndexMap<usize, NameCount>,
        changed: &mut IndexSet<usize>,
    ) -> WalkResult<Vec<usize>> {
        let mut settled = Vec::new();
        for gate in std::mem::take(changed) {
            let count = &name_counts[&gate];
            if gates[gate].outcome().is_some() {
                continue;
            }
            self.spend(count.groups.len() + count.others.len())?;
            let undecided = |child: usize| gates[child].outcome().is_none();
            let finite = |child: usize| gates[child].outcome() == Some(true);
            let pending = count.groups.iter().any(|&(_, child)| undecided(child))
                || count.others.iter().any(|&child| undecided(child));
            let sizes: Vec<_> = (count.groups.iter())
                .filter(|&&(_, child)| finite(child))
                .map(|&(size, _)| size)
                .collect();
            let met = count.others.iter().any(|&child| finite(child))
                || self.groups_fit(&sizes, count.minimum, count.maximum)?;
            if met {
                gates[gate].needed = 0;
            } else if !pending {
                gates[gate].available = 0;
            } else {
                continue;
            }
            settled.push(gate);
        }
        Ok(settled)
    }

    /// A branch may narrow a child; one every finite branch holds unchanged it
    /// does not. A branch holds an optional child only when its own finite
    /// branches all hold it, and a branch's unsettled miss may rule out any
    /// child. `None` when no branch is finite. Each node is read once, on the budget.
    fn children_every_branch_holds(
        &mut self,
        index: usize,
        gates: &[Gate],
    ) -> WalkResult<Option<HashSet<usize>>> {
        let mut visiting = HashSet::new();
        let mut stack = vec![index];
        while let Some(&node) = stack.last() {
            if self.held.contains_key(&node) {
                stack.pop();
                continue;
            }
            let choices = self.nodes[node].branches.iter().flat_map(|(_, c)| c);
            let mut branches: Vec<usize> = choices
                .map(|&(id, _)| id)
                .filter(|&id| gates[id].outcome() == Some(true))
                .collect();
            self.spend(branches.len())?;
            // A branch read in its place declares what its reader declares.
            for id in &mut branches {
                while let Some(reader) = self.nodes[*id].in_place {
                    self.spend(1)?;
                    *id = reader;
                }
            }
            branches.sort_unstable();
            branches.dedup();
            // A branch that leads back here holds its optional children unnarrowed.
            if visiting.insert(node) {
                let unread = branches.iter().copied();
                let unread =
                    unread.filter(|id| !self.held.contains_key(id) && !visiting.contains(id));
                stack.extend(unread);
                continue;
            }
            stack.pop();
            let mut held: Option<HashSet<usize>> = None;
            for id in branches {
                let branch = &self.nodes[id];
                if branch.unsettled_miss {
                    held = Some(HashSet::new());
                    break;
                }
                let filling = branch.filling.as_ref().map_or(0, |(_, names)| names.len());
                self.spend(branch.needs.len() + branch.optional.len() + filling)?;
                let branch = &self.nodes[id];
                let narrowed = self.held.get(&id).and_then(Option::as_ref);
                // A branch's own choices, or a rule it does not read, may narrow a required child.
                let needs = branch.needs.iter().copied();
                let settled = needs.filter(|child| !branch.unsettled_needs.contains(child));
                let children = (settled.chain(branch.declarable(gates)))
                    .filter(|child| narrowed.is_none_or(|narrowed| narrowed.contains(child)));
                held = Some(match held {
                    None => children.collect(),
                    Some(held) => children.filter(|id| held.contains(id)).collect(),
                });
            }
            self.held.insert(node, held);
        }
        Ok(self.held[&index].clone())
    }
}

/// Enough finite children settle a gate true, too few possible ones settle
/// it false. Only a dependency cycle can keep a gate unresolved.
#[derive(Clone, Copy, Default)]
struct Gate {
    needed: u64,
    available: u128,
}

impl Gate {
    fn outcome(&self) -> Option<bool> {
        (self.needed == 0 || self.available < u128::from(self.needed)).then_some(self.needed == 0)
    }
}

/// One bit per distinct kind makes intersections constant time.
type Kinds = u16;
const OBJECT: Kinds = 1;
const ARRAY: Kinds = 1 << 1;
const STRING: Kinds = 1 << 2;
const FALSE: Kinds = 1 << 3;
const NULL: Kinds = 1 << 4;
const INTEGER: Kinds = 1 << 5;
/// A number may be an integer.
const NUMBER: Kinds = INTEGER | (1 << 6);
const OBJECT_OR_ARRAY: Kinds = OBJECT | ARRAY;
const TRUE: Kinds = 1 << 7;
const BOOLEAN: Kinds = FALSE | TRUE;
const SINGLETONS: Kinds = NULL | BOOLEAN;
const SCALARS: Kinds = SINGLETONS | STRING | NUMBER;
const ANY: Kinds = OBJECT_OR_ARRAY | SCALARS;

/// `possible` includes every kind the schema might accept. Only kinds accepted
/// in full are `guaranteed`, so two guarantees exclude a kind from `oneOf`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct KindBounds {
    possible: Kinds,
    guaranteed: Kinds,
}

impl Default for KindBounds {
    fn default() -> Self {
        Self {
            possible: ANY,
            guaranteed: 0,
        }
    }
}

impl KindBounds {
    const EVERY: Self = Self::exactly(ANY);

    const fn exactly(kinds: Kinds) -> Self {
        Self {
            possible: kinds,
            guaranteed: kinds,
        }
    }

    fn and(self, other: Self) -> Self {
        Self {
            possible: self.possible & other.possible,
            guaranteed: self.guaranteed & other.guaranteed,
        }
    }

    /// The bounds of a value's miss of a schema with these bounds.
    fn negated(self) -> Self {
        Self {
            possible: ANY & !self.guaranteed,
            guaranteed: ANY & !self.possible,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum LiteralKey<'a> {
    Embedded(*const Value),
    Scalar(Cow<'a, Value>),
    Array(Vec<Literal>),
    Set(Vec<Literal>),
    Object(bool, Vec<(usize, Literal)>),
}

type Literal = (Kinds, usize);
type LiteralBounds = IndexMap<Literal, KindBounds>;

/// Named values override the default for their kind.
#[derive(Clone, Default)]
struct ValueBounds {
    kinds: KindBounds,
    other: KindBounds,
    literals: Option<Rc<LiteralBounds>>,
}

impl From<KindBounds> for ValueBounds {
    fn from(kinds: KindBounds) -> Self {
        Self::new(kinds, LiteralBounds::new())
    }
}

impl ValueBounds {
    fn at(&self, key: Literal) -> KindBounds {
        self.literals
            .as_ref()
            .and_then(|values| values.get(&key))
            .copied()
            .unwrap_or(self.other)
    }

    /// A literal's bounds name its own kind only, however they were derived.
    fn new(other: KindBounds, mut literals: LiteralBounds) -> Self {
        let mut kinds = other;
        for (&(kind, _), bounds) in &mut literals {
            *bounds = bounds.and(KindBounds::exactly(kind));
            kinds.possible |= bounds.possible;
            kinds.guaranteed &= !kind | bounds.guaranteed;
        }
        Self {
            kinds,
            other,
            literals: (!literals.is_empty()).then(|| Rc::new(literals)),
        }
    }
}

#[derive(Clone, Copy)]
enum Join {
    All,
    Any,
    One,
    Contains(u64, u64),
}

#[derive(Clone, Copy, Default)]
struct Matches {
    possible: isize,
    guaranteed: isize,
}

impl Matches {
    fn add(&mut self, bounds: KindBounds, kind: Kinds, change: isize) {
        if bounds.possible & kind != 0 {
            self.possible += change;
        }
        if bounds.guaranteed & kind != 0 {
            self.guaranteed += change;
        }
    }

    fn bounds(self, join: Join, total: usize, kind: Kinds) -> KindBounds {
        let (min, max) = match join {
            Join::All => (total as u64, total as u64),
            Join::Any => (1, u64::MAX),
            Join::One => (1, 1),
            Join::Contains(min, max) => (min, max),
        };
        let (least, most) = (self.guaranteed as u64, self.possible as u64);
        let overlaps = min.max(least) <= max.min(most);
        KindBounds {
            possible: if overlaps { kind } else { 0 },
            guaranteed: if min <= least && most <= max { kind } else { 0 },
        }
    }
}

/// Only assertions decided for the concrete value can guarantee a match.
fn unaffected(key: &str, value: &Value, concrete: bool) -> Kinds {
    let unchecked = |kind: Kinds| if concrete { ANY } else { ANY & !kind };
    match key {
        _ if holds_for_every_value(key, value) => ANY,
        "type" | "const" | "enum" | "not" | "allOf" | "anyOf" | "oneOf" => ANY,
        "properties" | "additionalProperties" | "patternProperties" => unchecked(OBJECT),
        "required" | "minProperties" | "maxProperties" | "dependentRequired" => unchecked(OBJECT),
        "items" | "prefixItems" | "additionalItems" | "minItems" | "maxItems" => unchecked(ARRAY),
        "contains" | "minContains" | "maxContains" => unchecked(ARRAY),
        "minLength" | "maxLength" => unchecked(STRING),
        "dependentSchemas" | "dependencies" => ANY & !OBJECT,
        "propertyNames" | "unevaluatedProperties" => ANY & !OBJECT,
        "uniqueItems" | "unevaluatedItems" => ANY & !ARRAY,
        "pattern" => ANY & !STRING,
        "minimum" | "maximum" | "multipleOf" => ANY & !NUMBER,
        "exclusiveMinimum" | "exclusiveMaximum" => ANY & !NUMBER,
        key if reference_or_annotation(key) => ANY,
        _ => 0,
    }
}

/// An unknown type cannot rule out a real kind or guarantee a match.
fn type_bounds(of_type: Option<&Value>, dialect: Dialect) -> KindBounds {
    let names = match of_type {
        None => return KindBounds::EVERY,
        Some(Value::Array(list)) => list.as_slice(),
        Some(name) => std::slice::from_ref(name),
    };
    let mut kinds = 0;
    for name in names {
        kinds |= match name.as_str() {
            Some("object") => OBJECT,
            Some("array") => ARRAY,
            Some("string") => STRING,
            Some("boolean") => BOOLEAN,
            Some("null") => NULL,
            Some("integer") => INTEGER,
            Some("number") => NUMBER,
            _ => return KindBounds::default(),
        };
    }
    let mut bounds = KindBounds::exactly(kinds);
    if dialect == Dialect::Draft4 && kinds & NUMBER == INTEGER {
        bounds.guaranteed &= !INTEGER;
    }
    bounds
}

/// JSON Schema equates 1 and 1.0. Converting the integer to a float would
/// also equate distinct integers above 2^53.
fn literal_key(value: &Value) -> Cow<'_, Value> {
    let float = value.as_f64().filter(|_| value.is_f64());
    if let Some(n) = float.filter(|n| n.fract() == 0.0) {
        if let Some(integer) = Number::from_i128(n as i128) {
            return Cow::Owned(Value::Number(integer));
        }
    }
    Cow::Borrowed(value)
}

fn list<'a>(part: &'a Keywords, key: &str) -> &'a [Value] {
    match part.get(key) {
        Some(Value::Array(values)) => values,
        _ => &[],
    }
}

fn size_allowed(part: &Keywords, min: &str, max: &str, size: usize) -> bool {
    (limit(part, min, 0)..=limit(part, max, u64::MAX)).contains(&(size as u64))
}

/// The keywords bounding a container's size, for a value read as one.
fn size_keywords(kind: Kinds) -> Option<(&'static str, &'static str)> {
    match kind {
        OBJECT => Some(("minProperties", "maxProperties")),
        ARRAY => Some(("minItems", "maxItems")),
        _ => None,
    }
}

fn overlap((least, most): (u64, u64), (floor, cap): (u64, u64)) -> (u64, u64) {
    (least.max(floor), most.min(cap))
}

/// A whole number can also be written as 1.0.
fn limit(part: &Keywords, key: &str, default: u64) -> u64 {
    match part.get(key) {
        Some(n) if n.is_u64() => n.as_u64().unwrap_or(default),
        Some(n) => n
            .as_f64()
            .filter(|x| *x >= 0.0 && x.fract() == 0.0)
            .map_or(default, |x| x as u64),
        None => default,
    }
}

fn is_empty_container(value: &Value) -> bool {
    match value {
        Value::Object(map) => map.is_empty(),
        Value::Array(list) => list.is_empty(),
        _ => false,
    }
}

fn kind_of(value: &Value) -> Kinds {
    match value {
        Value::Object(_) => OBJECT,
        Value::Array(_) => ARRAY,
        Value::String(_) => STRING,
        Value::Bool(false) => FALSE,
        Value::Bool(true) => TRUE,
        Value::Null => NULL,
        Value::Number(n) if n.as_f64().is_some_and(|x| x.fract() != 0.0) => NUMBER & !INTEGER,
        Value::Number(_) => INTEGER,
    }
}

fn sort_cost(len: usize) -> usize {
    len * (1 + len.checked_ilog2().unwrap_or(0) as usize)
}

fn without_empty_fragment(uri: &str) -> &str {
    uri.strip_suffix('#').unwrap_or(uri)
}

/// Decode URI bytes before reading a pointer, rejecting malformed escapes and non-UTF-8.
fn percent_decoded(fragment: &str) -> Option<Cow<'_, str>> {
    if !fragment.contains('%') {
        return Some(Cow::Borrowed(fragment));
    }
    let digit = |byte: u8| char::from(byte).to_digit(16);
    let mut bytes = fragment.bytes();
    let mut decoded = Vec::with_capacity(fragment.len());
    while let Some(byte) = bytes.next() {
        decoded.push(match byte {
            b'%' => (digit(bytes.next()?)? * 16 + digit(bytes.next()?)?) as u8,
            _ => byte,
        });
    }
    String::from_utf8(decoded).ok().map(Cow::Owned)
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
mod tests;
