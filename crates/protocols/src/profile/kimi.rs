//! Kimi/Moonshot contract rules (Kimi-Vendor-Verifier).
//!
//! The sampling, thinking and strict tool schema rules are K3's alone; other
//! Kimi and Moonshot models keep OpenAI's ranges. The stream usage default is
//! Kimi-wide, as the verifier expects. Only requests entering through
//! `ValidatedJson` reach these rules; the Responses conversion builds its chat
//! request without them.

use std::{
    borrow::Cow,
    collections::{hash_map::Entry, HashMap, HashSet, VecDeque},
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

/// A strict tool is refused if it declares a schema that requires values to
/// nest without end through a required property or array entry. Other schema
/// conflicts are left to the engine. Tools on requests and on system or
/// developer messages follow the same rule.
fn validate_strict_tool_schemas(
    req: &ChatCompletionRequest,
) -> Result<(), validator::ValidationError> {
    for (index, tool) in req.tools.as_deref().into_iter().flatten().enumerate() {
        validate_strict_tool_schema(tool, || format!("tools[{index}]"))?;
    }
    for (at, message) in req.messages.iter().enumerate() {
        for (index, tool) in message_tools(message).iter().enumerate() {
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
    if !SchemaGraph::read(parameters).has_endless_schema() {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Draft4,
    Draft6Or7,
    Draft2019,
    Draft2020,
}

impl Dialect {
    fn declared(root: &Value) -> Self {
        let uri = root
            .get("$schema")
            .and_then(Value::as_str)
            .map(without_empty_fragment)
            .and_then(|uri| {
                uri.strip_prefix("https://")
                    .or_else(|| uri.strip_prefix("http://"))
            });
        match uri {
            Some("json-schema.org/draft-04/schema") => Self::Draft4,
            Some("json-schema.org/draft-06/schema" | "json-schema.org/draft-07/schema") => {
                Self::Draft6Or7
            }
            Some("json-schema.org/draft/2019-09/schema") => Self::Draft2019,
            _ => Self::Draft2020,
        }
    }

    fn resource_id(self, schema: &Map<String, Value>) -> Option<&str> {
        let key = if self == Self::Draft4 { "id" } else { "$id" };
        self.local_keywords(schema)?.get(key)?.as_str()
    }

    fn ignores_ref_siblings(self) -> bool {
        matches!(self, Self::Draft4 | Self::Draft6Or7)
    }

    fn reference_keys(self) -> &'static [&'static str] {
        match self {
            Self::Draft4 | Self::Draft6Or7 => &["$ref"],
            Self::Draft2019 => &["$ref", "$recursiveRef"],
            Self::Draft2020 => &["$ref", "$dynamicRef"],
        }
    }

    /// Ignored siblings cannot introduce resources or constrain a value.
    fn local_keywords(self, schema: &Map<String, Value>) -> Option<&Map<String, Value>> {
        let ignore =
            self.ignores_ref_siblings() && schema.get("$ref").is_some_and(Value::is_string);
        (!ignore).then_some(schema)
    }

    fn array_schemas(self, part: &Map<String, Value>) -> (Option<&[Value]>, Option<&Value>) {
        let items = part.get("items");
        if self == Self::Draft2020 {
            let prefix = part.get("prefixItems").and_then(Value::as_array);
            (
                prefix.map(Vec::as_slice),
                items.filter(|items| !items.is_array()),
            )
        } else if let Some(tuple) = items.and_then(Value::as_array) {
            (Some(tuple), part.get("additionalItems"))
        } else {
            (None, items)
        }
    }

    fn required_match(self, part: &Map<String, Value>) -> Option<(u64, &Value)> {
        let schema = part.get("contains")?;
        let count = match self {
            Self::Draft4 => return None,
            Self::Draft6Or7 => 1,
            Self::Draft2019 | Self::Draft2020 => {
                part.get("minContains").and_then(count_of).unwrap_or(1)
            }
        };
        (count > 0).then_some((count, schema))
    }
}

type Anchors<'a> = IndexMap<&'a str, Option<&'a Value>>;
type EmbeddedSchemas = HashSet<*const Map<String, Value>>;
type ReferenceAndKeywords<'a> = (Vec<Option<&'a Value>>, Option<&'a Map<String, Value>>);

/// A nested resource can change both the base URI and the dialect. Leave it
/// to the engine without losing the rest of the root resource.
fn index_resources(parameters: &Value, dialect: Dialect) -> (Anchors<'_>, EmbeddedSchemas) {
    let supports_anchors = !dialect.ignores_ref_siblings();
    let mut anchors = Anchors::new();
    let mut embedded = EmbeddedSchemas::new();
    let mut pending = vec![parameters];
    while let Some(value) = pending.pop() {
        let Some(schema) = value.as_object() else {
            continue;
        };
        if !std::ptr::eq(value, parameters) && dialect.resource_id(schema).is_some() {
            embedded.extend(
                values_in(value)
                    .filter_map(Value::as_object)
                    .map(std::ptr::from_ref),
            );
            continue;
        }
        if supports_anchors {
            let keywords = if dialect == Dialect::Draft2020 {
                &["$anchor", "$dynamicAnchor"][..]
            } else {
                &["$anchor"][..]
            };
            for name in keywords
                .iter()
                .filter_map(|key| schema.get(*key).and_then(Value::as_str))
            {
                anchors
                    .entry(name)
                    .and_modify(|initial| *initial = None)
                    .or_insert(Some(value));
            }
        }
        // A pointer can name a definition inside an ignored sibling. Its own
        // resource boundary still applies when reached through that pointer.
        let (prefix, items) = dialect.array_schemas(schema);
        pending.extend(prefix.into_iter().flatten().chain(items));
        for (keyword, child) in schema {
            match keyword.as_str() {
                "properties" | "patternProperties" | "definitions" => {
                    pending.extend(child.as_object().into_iter().flat_map(Map::values));
                }
                "$defs" | "dependentSchemas" if supports_anchors => {
                    pending.extend(child.as_object().into_iter().flat_map(Map::values));
                }
                "dependencies" if dialect != Dialect::Draft2020 => {
                    pending.extend(child.as_object().into_iter().flat_map(Map::values));
                }
                "allOf" | "anyOf" | "oneOf" => {
                    pending.extend(child.as_array().into_iter().flatten());
                }
                "additionalProperties" | "not" => pending.push(child),
                "contains" | "propertyNames" | "if" | "then" | "else"
                    if dialect != Dialect::Draft4 =>
                {
                    pending.push(child);
                }
                "unevaluatedItems" | "unevaluatedProperties" | "contentSchema"
                    if supports_anchors =>
                {
                    pending.push(child);
                }
                _ => {}
            }
        }
    }
    (anchors, embedded)
}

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

/// One reference with only metadata has the same identity as its target.
const ANNOTATIONS: &[&str] = &[
    "$ref",
    "$dynamicRef",
    "$recursiveRef",
    "$recursiveAnchor",
    "$schema",
    "$id",
    "$anchor",
    "$dynamicAnchor",
    "$comment",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "example",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
];

/// The steps the walk may take for each value of the parameters. Some shapes
/// make many values read the same large parts together.
const WORK_PER_VALUE: usize = 32;
const BYTES_PER_STEP: usize = 64;

/// Each value must satisfy every applicable schema together. A minimum counts
/// only distinct names or reachable positions that admit compatible children.
/// Container rules apply only to their kind. Keywords outside the walk can
/// still rule out possible exits.
struct SchemaGraph<'a> {
    root: &'a Value,
    root_id: Option<Url>,
    local_bases: HashMap<&'a str, bool>,
    dialect: Dialect,
    anchors: Anchors<'a>,
    embedded: EmbeddedSchemas,
    /// The same schemas can describe different children when a parent
    /// restricts their kind or fixes their literal value.
    ids: HashMap<IdKey, usize>,
    schema_order: HashMap<*const Value, usize>,
    property_names: IndexSet<&'a str>,
    property_ids: HashMap<*const str, usize>,
    nodes: Vec<SchemaNode>,
    named: HashMap<*const Value, ValueBounds>,
    literals: IndexMap<LiteralKey<'a>, &'a Value>,
    literal_ids: HashMap<*const Value, Literal>,
    targets: HashMap<*const str, Option<&'a Value>>,
    branches_by_list: HashMap<*const [Value], Rc<Branches<'a>>>,
    left: usize,
    stopped: bool,
}

type Branches<'a> = IndexMap<*const Value, &'a Value>;
type IdKey = (Vec<usize>, Kinds, Option<Literal>);

struct NodeToRead<'a> {
    index: usize,
    schemas: Vec<&'a Value>,
    named: Kinds,
    literal: Option<Literal>,
    candidates: Option<Rc<LiteralBounds>>,
}

#[derive(Default)]
struct Pending<'a> {
    required: VecDeque<NodeToRead<'a>>,
    choices: VecDeque<Deferred<'a>>,
    optional: VecDeque<Deferred<'a>>,
}

enum Deferred<'a> {
    Branches(NodeToRead<'a>, Vec<Rc<Branches<'a>>>),
    Properties {
        owner: usize,
        fields: IndexMap<usize, Vec<&'a Value>>,
        rules: Vec<PropertyRule<'a>>,
        requirement: Option<Requirement>,
    },
    Array(usize, Positions<'a>, Option<&'a [Value]>),
}

#[derive(Debug)]
struct WorkLimit;

/// One value of a [`SchemaGraph`], by the ids of the values it names.
#[derive(Default)]
struct SchemaNode {
    impossible: bool,
    needs: Vec<usize>,
    alternatives: Vec<Requirement>,
    optional: Vec<usize>,
}

/// A tail or an unnamed property can supply many interchangeable values.
/// Its capacity is a weight, so a large minimum never expands the graph.
struct Requirement {
    minimum: u64,
    choices: Vec<(usize, u64)>,
}

impl Requirement {
    fn one(choices: Vec<usize>) -> Self {
        Self {
            minimum: 1,
            choices: choices.into_iter().map(|id| (id, 1)).collect(),
        }
    }
}

struct PropertyRule<'a> {
    declared: HashSet<usize>,
    patterns: Option<&'a Map<String, Value>>,
    additional: Option<&'a Value>,
}

struct Positions<'a> {
    minimum: u64,
    maximum: u64,
    entries: Vec<ArrayEntry<'a>>,
    matches: Vec<(&'a Value, Requirement)>,
}

#[derive(Default)]
struct ArrayEntry<'a> {
    prefix: Vec<&'a Value>,
    items_starting_here: Vec<&'a Value>,
}

/// Only literal patterns with optional anchors are decided here. An unknown
/// match cannot prove that additionalProperties governs the name.
fn property_matches(pattern: &str, name: &str) -> Option<bool> {
    let start = pattern.starts_with('^');
    let end = pattern.ends_with('$');
    let text = pattern.strip_prefix('^').unwrap_or(pattern);
    let text = text.strip_suffix('$').unwrap_or(text);
    if text.contains([
        '^', '$', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|', '\\',
    ]) {
        return None;
    }
    Some(match (start, end) {
        (true, true) => name == text,
        (true, false) => name.starts_with(text),
        (false, true) => name.ends_with(text),
        (false, false) => name.contains(text),
    })
}

/// The `allOf` branches of `schema`; an `anyOf` or `oneOf` of one branch is an
/// `allOf` of it.
fn branches_of(schema: &Map<String, Value>) -> impl Iterator<Item = &Value> {
    let all = schema.get("allOf").and_then(Value::as_array);
    let alone = ["anyOf", "oneOf"].into_iter().filter_map(move |key| {
        let list = schema.get(key)?.as_array()?;
        list.first().filter(|_| list.len() == 1)
    });
    all.into_iter().flatten().chain(alone)
}

impl<'a> SchemaGraph<'a> {
    fn read(root: &'a Value) -> Self {
        let dialect = Dialect::declared(root);
        let (anchors, embedded) = index_resources(root, dialect);
        let mut graph = Self {
            root,
            root_id: root
                .as_object()
                .and_then(|map| dialect.resource_id(map))
                .and_then(|uri| Url::parse(without_empty_fragment(uri)).ok()),
            local_bases: HashMap::new(),
            dialect,
            anchors,
            embedded,
            ids: HashMap::new(),
            schema_order: HashMap::new(),
            property_names: IndexSet::new(),
            property_ids: HashMap::new(),
            nodes: Vec::new(),
            named: HashMap::new(),
            literals: IndexMap::new(),
            literal_ids: HashMap::new(),
            targets: HashMap::new(),
            branches_by_list: HashMap::new(),
            left: WORK_PER_VALUE * values_in(root).count(),
            stopped: false,
        };
        graph.stopped = graph.read_nodes().is_err();
        graph
    }

    /// Finish unconditional descendants before expanding choices, then check
    /// optional declarations. A wide choice can spend the entire budget.
    fn read_nodes(&mut self) -> Result<(), WorkLimit> {
        let mut pending = Pending::default();
        self.id(&[self.root], ANY, None, &mut pending)?;
        loop {
            while let Some(next) = pending.required.pop_front() {
                self.read_node(next, &mut pending)?;
            }
            let Some(next) = pending
                .choices
                .pop_front()
                .or_else(|| pending.optional.pop_front())
            else {
                return Ok(());
            };
            match next {
                Deferred::Branches(node, lists) => self.alternatives(node, lists, &mut pending)?,
                Deferred::Properties {
                    owner,
                    fields,
                    rules,
                    mut requirement,
                } => {
                    for (name, mut schemas) in fields {
                        self.apply_rules(name, &mut schemas, &rules)?;
                        let child = self.id(&schemas, ANY, None, &mut pending)?;
                        self.nodes[owner].optional.push(child);
                        if let Some(group) = &mut requirement {
                            group.choices.push((child, 1));
                        }
                    }
                    self.nodes[owner].alternatives.extend(requirement);
                }
                Deferred::Array(owner, positions, value) => {
                    self.array_choices(owner, positions, value, &mut pending)?;
                }
            }
        }
    }

    fn spend(&mut self, steps: usize) -> Result<(), WorkLimit> {
        self.left = self.left.checked_sub(steps).ok_or(WorkLimit)?;
        Ok(())
    }

    /// A selected literal stays fixed through every branch and child.
    fn id(
        &mut self,
        schemas: &[&'a Value],
        outer: Kinds,
        literal: Option<Literal>,
        pending: &mut Pending<'a>,
    ) -> Result<usize, WorkLimit> {
        self.spend(sort_cost(schemas.len()))?;
        let mut ordered = Vec::with_capacity(schemas.len());
        for schema in schemas {
            let schema = self.resolved(schema)?;
            let next = self.schema_order.len();
            let order = *self
                .schema_order
                .entry(std::ptr::from_ref(schema))
                .or_insert(next);
            ordered.push((order, schema));
        }
        ordered.sort_unstable_by_key(|&(order, _)| order);
        ordered.dedup_by_key(|(order, _)| *order);
        let (places, schemas): (Vec<_>, Vec<_>) = ordered.into_iter().unzip();
        let mut bounds = Vec::with_capacity(schemas.len());
        for schema in &schemas {
            bounds.push(self.named_bounds(schema)?);
        }
        let (named, candidates) = if let Some(key) = literal {
            let named = bounds
                .iter()
                .fold(outer & key.0, |kinds, part| kinds & part.at(key).possible);
            (named, None)
        } else {
            let combined = self.combine(Join::All, &bounds)?;
            let named = outer & combined.kinds.possible;
            let candidates = combined
                .literals
                .filter(|_| named & combined.other.possible == 0);
            (named, candidates)
        };
        let key = (places, named, literal);
        if let Some(&index) = self.ids.get(&key) {
            return Ok(index);
        }
        let index = self.nodes.len();
        self.nodes.push(SchemaNode::default());
        self.ids.insert(key, index);
        pending.required.push_back(NodeToRead {
            index,
            schemas,
            named,
            literal,
            candidates,
        });
        Ok(index)
    }

    /// Keep each required edge as soon as it is known, but publish a choice
    /// only after reading every branch. An unread branch could end a cycle.
    fn read_node(
        &mut self,
        next: NodeToRead<'a>,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let NodeToRead {
            index,
            ref schemas,
            named,
            literal,
            ..
        } = next;
        self.spend(1 + schemas.len())?;
        if named == 0 {
            self.nodes[index].impossible = true;
            return Ok(());
        }
        // Scalars need no children. Objects and arrays may need different branches.
        if named & SCALARS != 0 {
            return Ok(());
        }
        if named == OBJECT_OR_ARRAY || next.candidates.is_some() {
            pending
                .choices
                .push_back(Deferred::Branches(next, Vec::new()));
            return Ok(());
        }
        let mut parts = Vec::new();
        let mut seen = HashSet::new();
        for own in schemas.iter().copied().filter_map(Value::as_object) {
            self.add_parts(own, &mut seen, &mut parts)?;
        }
        let value = literal.map(|(_, id)| self.literals[id]);
        if named == OBJECT {
            self.properties(index, &parts, value.and_then(Value::as_object), pending)?;
        } else {
            self.array(
                index,
                &parts,
                value.and_then(Value::as_array).map(Vec::as_slice),
                pending,
            )?;
        }
        let mut lists = Vec::new();
        for part in parts {
            for key in ["anyOf", "oneOf"] {
                if let Some(list) = part
                    .get(key)
                    .and_then(Value::as_array)
                    .filter(|l| l.len() > 1)
                {
                    let key = std::ptr::from_ref(list.as_slice());
                    lists.push(Rc::clone(&self.branches_by_list[&key]));
                }
            }
        }
        if !lists.is_empty() {
            pending.choices.push_back(Deferred::Branches(next, lists));
        }
        Ok(())
    }

    fn array(
        &mut self,
        owner: usize,
        parts: &[&'a Map<String, Value>],
        literal: Option<&'a [Value]>,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let positions = self.entries(parts, literal.map(<[Value]>::len))?;
        if positions.minimum > positions.maximum {
            self.nodes[owner].impossible = true;
            return Ok(());
        }
        let mut active = Vec::new();
        let minimum = usize::try_from(positions.minimum).unwrap_or(usize::MAX);
        for (at, entry) in positions.entries.iter().take(minimum).enumerate() {
            let schemas = self.at_position(&mut active, entry)?;
            if !schemas.is_empty() {
                let value = literal.map(|values| self.literal(&values[at]));
                let child = self.id(&schemas, ANY, value, pending)?;
                self.nodes[owner].needs.push(child);
            }
        }
        if !positions.matches.is_empty() {
            pending
                .choices
                .push_back(Deferred::Array(owner, positions, literal));
        } else if minimum < positions.entries.len() {
            pending
                .optional
                .push_back(Deferred::Array(owner, positions, literal));
        }
        Ok(())
    }

    fn array_choices(
        &mut self,
        owner: usize,
        positions: Positions<'a>,
        literal: Option<&'a [Value]>,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let Positions {
            minimum,
            maximum,
            entries,
            mut matches,
        } = positions;
        let mut active = Vec::new();
        let mut prefix = None;
        for (at, entry) in entries.iter().enumerate() {
            let mut schemas = self.at_position(&mut active, entry)?;
            let mut through = prefix;
            if (at as u64) >= minimum && !schemas.is_empty() {
                let child = self.id(&schemas, ANY, None, pending)?;
                self.nodes[owner].optional.push(child);
                if !matches.is_empty() && at + 1 < entries.len() {
                    through = Some(self.after_prefix(prefix, child));
                }
            }
            let capacity = if at + 1 < entries.len() {
                1
            } else if maximum == u64::MAX {
                u64::MAX
            } else {
                maximum - at as u64
            };
            let value = literal.map(|values| self.literal(&values[at]));
            for (schema, group) in &mut matches {
                schemas.push(*schema);
                let child = self.id(&schemas, ANY, value, pending)?;
                schemas.pop();
                group
                    .choices
                    .push((self.after_prefix(prefix, child), capacity));
            }
            prefix = through;
        }
        self.nodes[owner]
            .alternatives
            .extend(matches.into_iter().map(|(_, group)| group));
        Ok(())
    }

    /// A match at a later position has to be reachable through every earlier one.
    fn after_prefix(&mut self, prefix: Option<usize>, child: usize) -> usize {
        let Some(previous) = prefix.filter(|&id| id != child) else {
            return child;
        };
        let id = self.nodes.len();
        self.nodes.push(SchemaNode {
            needs: vec![previous, child],
            ..SchemaNode::default()
        });
        id
    }

    fn property_id(&mut self, name: &'a str) -> usize {
        *self
            .property_ids
            .entry(std::ptr::from_ref(name))
            .or_insert_with(|| self.property_names.insert_full(name).0)
    }

    fn properties(
        &mut self,
        owner: usize,
        parts: &[&'a Map<String, Value>],
        literal: Option<&'a Map<String, Value>>,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let mut required = IndexSet::new();
        let mut fields: IndexMap<usize, Vec<&Value>> = IndexMap::new();
        let mut rules = Vec::new();
        let mut minimum = 0;
        let mut maximum = u64::MAX;
        for part in parts {
            minimum = minimum.max(part.get("minProperties").and_then(count_of).unwrap_or(0));
            maximum = maximum.min(
                part.get("maxProperties")
                    .and_then(count_of)
                    .unwrap_or(u64::MAX),
            );
            let names = part.get("required").and_then(Value::as_array);
            let properties = part.get("properties").and_then(Value::as_object);
            let patterns = part
                .get("patternProperties")
                .and_then(Value::as_object)
                .filter(|map| !map.is_empty());
            let additional = part
                .get("additionalProperties")
                .filter(|value| !matches!(value, Value::Bool(true)));
            self.spend(1 + names.map_or(0, Vec::len) + properties.map_or(0, Map::len))?;
            required.extend(
                names
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(|name| self.property_id(name)),
            );
            let mut declared = HashSet::new();
            for (name, schema) in properties.into_iter().flatten() {
                let id = self.property_id(name);
                fields.entry(id).or_default().push(schema);
                if additional.is_some() {
                    declared.insert(id);
                }
            }
            if patterns.is_some() || additional.is_some() {
                rules.push(PropertyRule {
                    declared,
                    patterns,
                    additional,
                });
            }
        }
        if let Some(value) = literal {
            self.spend(value.len() + required.len())?;
            if (value.len() as u64) < minimum
                || required
                    .iter()
                    .any(|&id| !value.contains_key(self.property_names[id]))
            {
                self.nodes[owner].impossible = true;
                return Ok(());
            }
            required.extend(value.keys().map(|name| self.property_id(name)));
        }
        if maximum < minimum.max(required.len() as u64) {
            self.nodes[owner].impossible = true;
            return Ok(());
        }
        let extra = minimum.saturating_sub(required.len() as u64);
        let mut defaults = Vec::new();
        if extra > 0 {
            for rule in &rules {
                let mut fallback = rule.additional;
                for (pattern, schema) in rule.patterns.into_iter().flatten() {
                    self.spend(1 + pattern.len() / BYTES_PER_STEP)?;
                    let exact = pattern.strip_prefix('^').and_then(|p| p.strip_suffix('$'));
                    if let Some(name) =
                        exact.filter(|name| property_matches(pattern, name) == Some(true))
                    {
                        fields.entry(self.property_id(name)).or_default();
                    } else {
                        // A pattern may cover other names in this part only.
                        fallback = None;
                        if matches!(pattern.as_str(), "" | "^" | "$") {
                            defaults.push(schema);
                        }
                    }
                }
                defaults.extend(fallback);
            }
        }
        // Visit narrow requirements before expensive merges, in a stable order.
        self.spend(sort_cost(required.len()))?;
        required.sort_by_cached_key(|&id| {
            (fields.get(&id).map_or(0, Vec::len), self.property_names[id])
        });
        let has_patterns = rules.iter().any(|rule| rule.patterns.is_some());
        let mut read_default = false;
        for id in required {
            let mut schemas = fields.swap_remove(&id).unwrap_or_default();
            if schemas.is_empty()
                && !has_patterns
                && literal.is_none()
                && std::mem::replace(&mut read_default, true)
            {
                continue;
            }
            self.apply_rules(id, &mut schemas, &rules)?;
            if !schemas.is_empty() {
                let value = literal
                    .and_then(|map| map.get(self.property_names[id]))
                    .map(|value| self.literal(value));
                let child = self.id(&schemas, ANY, value, pending)?;
                self.nodes[owner].needs.push(child);
            }
        }
        if literal.is_some() {
            return Ok(());
        }
        let mut requirement = None;
        if !read_default && !defaults.is_empty() {
            let other = self.id(&defaults, ANY, None, pending)?;
            if extra > fields.len() as u64 {
                self.nodes[owner].needs.push(other);
            } else {
                requirement = Some(Requirement {
                    minimum: extra,
                    choices: vec![(other, extra)],
                });
            }
        }
        if !fields.is_empty() {
            let jobs = if requirement.is_some() {
                &mut pending.choices
            } else {
                &mut pending.optional
            };
            jobs.push_back(Deferred::Properties {
                owner,
                fields,
                rules,
                requirement,
            });
        }
        Ok(())
    }

    /// Required and optional names share the same rules. Only a declaration
    /// or a matching pattern in this part exempts a name from its fallback.
    fn apply_rules(
        &mut self,
        id: usize,
        schemas: &mut Vec<&'a Value>,
        rules: &[PropertyRule<'a>],
    ) -> Result<(), WorkLimit> {
        self.spend(rules.len())?;
        for rule in rules {
            let mut covered = rule.declared.contains(&id);
            for (pattern, schema) in rule.patterns.into_iter().flatten() {
                let name = self.property_names[id];
                self.spend(1 + (name.len() + pattern.len()) / BYTES_PER_STEP)?;
                match property_matches(pattern, name) {
                    Some(true) => schemas.push(schema),
                    Some(false) => continue,
                    None => {}
                }
                covered = true;
            }
            if !covered {
                schemas.extend(rule.additional);
            }
        }
        Ok(())
    }

    /// A branch already selected is a conjunct. Test its identity without
    /// scanning the whole list again for every branch.
    fn alternatives(
        &mut self,
        node: NodeToRead<'a>,
        lists: Vec<Rc<Branches<'a>>>,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let NodeToRead {
            index,
            schemas,
            named,
            literal,
            candidates,
        } = node;
        if let Some(values) = candidates {
            self.spend(values.len())?;
            let mut taken = Vec::new();
            for (&key, bounds) in values.as_ref() {
                if named & bounds.possible != 0 {
                    taken.push(self.id(&schemas, named, Some(key), pending)?);
                }
            }
            self.nodes[index].alternatives.push(Requirement::one(taken));
        } else if named == OBJECT_OR_ARRAY {
            let object = self.id(&schemas, OBJECT, None, pending)?;
            let array = self.id(&schemas, ARRAY, None, pending)?;
            self.nodes[index]
                .alternatives
                .push(Requirement::one(vec![object, array]));
        }
        for list in lists {
            self.spend(schemas.len())?;
            if schemas
                .iter()
                .any(|schema| list.contains_key(&std::ptr::from_ref(*schema)))
            {
                continue;
            }
            let mut taken = Vec::new();
            for &branch in list.values() {
                self.spend(1)?;
                if named & self.bounds_of(branch).kinds.possible != 0 {
                    self.spend(schemas.len())?;
                    let mut together = Vec::with_capacity(schemas.len() + 1);
                    together.extend_from_slice(&schemas);
                    together.push(branch);
                    taken.push(self.id(&together, named, literal, pending)?);
                }
            }
            self.nodes[index].alternatives.push(Requirement::one(taken));
        }
        Ok(())
    }

    /// A fixed array has one slot per value. Otherwise the last slot stands
    /// for every position after the longest prefix.
    fn entries(
        &mut self,
        parts: &[&'a Map<String, Value>],
        length: Option<usize>,
    ) -> Result<Positions<'a>, WorkLimit> {
        let mut entries = vec![ArrayEntry::default()];
        let mut minimum = length.unwrap_or(0) as u64;
        let mut maximum = length.map_or(u64::MAX, |len| len as u64);
        if let Some(length) = length {
            self.spend(length)?;
            entries.resize_with(length.max(1), ArrayEntry::default);
        }
        for part in parts {
            let (prefix, items) = self.dialect.array_schemas(part);
            let past_prefix = prefix.map_or(0, <[Value]>::len);
            self.spend(1 + past_prefix)?;
            if entries.len() <= past_prefix {
                entries.resize_with(past_prefix + 1, ArrayEntry::default);
            }
            for (slot, entry) in entries.iter_mut().zip(prefix.into_iter().flatten()) {
                slot.prefix.push(entry);
            }
            if let Some(items) = items {
                if matches!(items, Value::Bool(false)) {
                    maximum = maximum.min(past_prefix as u64);
                }
                entries[past_prefix].items_starting_here.push(items);
            }
            minimum = minimum.max(part.get("minItems").and_then(count_of).unwrap_or(0));
            maximum = maximum.min(part.get("maxItems").and_then(count_of).unwrap_or(u64::MAX));
        }
        let mut matches = Vec::new();
        for (count, schema) in parts
            .iter()
            .filter_map(|part| self.dialect.required_match(part))
        {
            minimum = minimum.max(count);
            if maximum == count && maximum != u64::MAX {
                entries[0].items_starting_here.push(schema);
            } else if !matches!(schema, Value::Bool(true)) {
                matches.push((
                    schema,
                    Requirement {
                        minimum: count,
                        choices: Vec::new(),
                    },
                ));
            }
        }
        entries.truncate(usize::try_from(maximum).unwrap_or(usize::MAX));
        Ok(Positions {
            minimum,
            maximum,
            entries,
            matches,
        })
    }

    fn at_position(
        &mut self,
        active: &mut Vec<&'a Value>,
        position: &ArrayEntry<'a>,
    ) -> Result<Vec<&'a Value>, WorkLimit> {
        let count = active.len() + position.items_starting_here.len() + position.prefix.len();
        self.spend(1 + count)?;
        active.extend_from_slice(&position.items_starting_here);
        let mut schemas = Vec::with_capacity(count);
        schemas.extend_from_slice(active);
        schemas.extend_from_slice(&position.prefix);
        Ok(schemas)
    }

    /// Adds to `parts` `schema` and the `allOf` branches and `$ref` targets
    /// inside it at any depth that `seen` does not hold yet, `schema` first.
    fn add_parts(
        &mut self,
        schema: &'a Map<String, Value>,
        seen: &mut HashSet<*const Map<String, Value>>,
        parts: &mut Vec<&'a Map<String, Value>>,
    ) -> Result<(), WorkLimit> {
        let mut pending = vec![schema];
        while let Some(part) = pending.pop() {
            self.spend(1)?;
            if seen.insert(std::ptr::from_ref(part)) {
                let (targets, local) = self.reference_and_keywords(part)?;
                pending.extend(targets.into_iter().flatten().filter_map(Value::as_object));
                if let Some(keywords) = local {
                    parts.push(keywords);
                    for branch in branches_of(keywords) {
                        self.spend(1)?;
                        pending.extend(branch.as_object());
                    }
                }
            }
        }
        Ok(())
    }

    /// `schema`, or the schema it points at where it is a `$ref` and nothing
    /// else, as far as such references go: every reference shares the target.
    fn resolved(&mut self, schema: &'a Value) -> Result<&'a Value, WorkLimit> {
        let mut at = schema;
        let mut seen = HashSet::new();
        while let Some(own) = at.as_object() {
            let (targets, local) = self.reference_and_keywords(own)?;
            let &[Some(target)] = targets.as_slice() else {
                break;
            };
            if local.is_some_and(|map| {
                map.len() > ANNOTATIONS.len()
                    || map.keys().any(|key| !ANNOTATIONS.contains(&key.as_str()))
            }) || !seen.insert(std::ptr::from_ref(at))
            {
                break;
            }
            self.spend(1)?;
            at = target;
        }
        Ok(at)
    }

    /// The walk stays in the root resource, so dynamic scope has just one
    /// resource. Every applicable reference constrains the same value.
    fn reference_and_keywords(
        &mut self,
        schema: &'a Map<String, Value>,
    ) -> Result<ReferenceAndKeywords<'a>, WorkLimit> {
        if self.embedded.contains(&std::ptr::from_ref(schema)) {
            return Ok((Vec::new(), None));
        }
        let mut targets = Vec::new();
        for &key in self.dialect.reference_keys() {
            if let Some(reference) = schema.get(key).and_then(Value::as_str) {
                targets.push(self.target(reference)?);
            }
        }
        Ok((targets, self.dialect.local_keywords(schema)))
    }

    fn target(&mut self, reference: &'a str) -> Result<Option<&'a Value>, WorkLimit> {
        let key = std::ptr::from_ref(reference);
        if let Some(&target) = self.targets.get(&key) {
            return Ok(target);
        }
        let (base, fragment) = reference.split_once('#').unwrap_or((reference, ""));
        let target = if self.resolves_to_root(base)? {
            percent_decoded(fragment).and_then(|fragment| {
                if fragment.is_empty() || fragment.starts_with('/') {
                    self.root.pointer(&fragment)
                } else {
                    self.anchors.get(fragment.as_ref()).copied().flatten()
                }
            })
        } else {
            None
        };
        self.targets.insert(key, target);
        Ok(target)
    }

    /// Joining a short relative path can copy the entire root URI.
    fn resolves_to_root(&mut self, base: &'a str) -> Result<bool, WorkLimit> {
        if base.is_empty() {
            return Ok(true);
        }
        if let Some(&local) = self.local_bases.get(base) {
            return Ok(local);
        }
        self.spend(self.root_id.as_ref().map_or(0, |root| root.as_str().len()) / BYTES_PER_STEP)?;
        let local = self
            .root_id
            .as_ref()
            .is_some_and(|root| root.join(base).is_ok_and(|resolved| resolved == *root));
        self.local_bases.insert(base, local);
        Ok(local)
    }

    /// A reference back to a schema still being read cannot rule out or
    /// guarantee any kind. Completed bounds are shared by all its referrers.
    fn named_bounds(&mut self, schema: &'a Value) -> Result<ValueBounds, WorkLimit> {
        let mut pending = vec![(schema, false)];
        while let Some((schema, read)) = pending.pop() {
            self.spend(1)?;
            let key = std::ptr::from_ref(schema);
            if read {
                let named = self.read_named(schema)?;
                self.named.insert(key, named);
            } else if let Entry::Vacant(unread) = self.named.entry(key) {
                unread.insert(ValueBounds::default());
                pending.push((schema, true));
                let Some(map) = schema.as_object() else {
                    continue;
                };
                let (targets, local) = self.reference_and_keywords(map)?;
                pending.extend(targets.into_iter().flatten().map(|target| (target, false)));
                if let Some(map) = local {
                    for key in ["allOf", "anyOf", "oneOf", "type", "enum"] {
                        if let Some(list) = map.get(key).and_then(Value::as_array) {
                            self.spend(list.len())?;
                            if key != "type" && key != "enum" {
                                pending.extend(list.iter().map(|branch| (branch, false)));
                            }
                        }
                    }
                }
            }
        }
        Ok(self.bounds_of(schema))
    }

    fn bounds_of(&self, schema: &Value) -> ValueBounds {
        self.named
            .get(&std::ptr::from_ref(schema))
            .cloned()
            .unwrap_or_default()
    }

    fn read_named(&mut self, schema: &'a Value) -> Result<ValueBounds, WorkLimit> {
        let map = match schema {
            Value::Object(map) => map,
            Value::Bool(false) => return Ok(KindBounds::exactly(0).into()),
            Value::Bool(true) => return Ok(KindBounds::EVERY.into()),
            _ => return Ok(ValueBounds::default()),
        };
        let (targets, local) = self.reference_and_keywords(map)?;
        let mut all: Vec<_> = targets
            .into_iter()
            .map(|target| {
                target
                    .map(|value| self.bounds_of(value))
                    .unwrap_or_default()
            })
            .collect();
        let Some(map) = local else {
            return Ok(all.pop().unwrap_or_default());
        };
        let kinds = kinds_named(map, self.dialect);
        if kinds != KindBounds::EVERY {
            all.push(kinds.into());
        }
        if let Some(value) = map.get("const").filter(|_| self.dialect != Dialect::Draft4) {
            all.push(self.literal_bounds(std::slice::from_ref(value))?);
        }
        if let Some(list) = map.get("enum").and_then(Value::as_array) {
            all.push(self.literal_bounds(list)?);
        }
        let branches = map.get("allOf").and_then(Value::as_array);
        for branch in branches.into_iter().flatten() {
            all.push(self.bounds_of(branch));
        }
        for (key, join) in [("anyOf", Join::Any), ("oneOf", Join::One)] {
            let Some(list) = map
                .get(key)
                .and_then(Value::as_array)
                .filter(|list| !list.is_empty())
            else {
                continue;
            };
            let choices: Vec<_> = list.iter().map(|branch| self.bounds_of(branch)).collect();
            all.push(self.combine(join, &choices)?);
            if list.len() > 1 {
                let mut members = Branches::new();
                let mut repeated = HashSet::new();
                for branch in list {
                    let id = std::ptr::from_ref(self.resolved(branch)?);
                    if members.insert(id, branch).is_some() && matches!(join, Join::One) {
                        repeated.insert(id);
                    }
                }
                // Repeated targets still count against other oneOf matches,
                // but none can be the unique match, even for a single value.
                if !repeated.is_empty() {
                    members.retain(|id, _| !repeated.contains(id));
                    let eligible: Vec<_> = members.values().map(|v| self.bounds_of(v)).collect();
                    all.push(self.combine(Join::Any, &eligible)?);
                }
                self.branches_by_list
                    .insert(std::ptr::from_ref(list.as_slice()), Rc::new(members));
            }
        }
        self.combine(Join::All, &all)
    }

    fn literal(&self, value: &Value) -> Literal {
        self.literal_ids[&std::ptr::from_ref(value)]
    }

    /// Store children before parents. An enclosing literal holds their ids
    /// so nested data is never cloned or hashed once per ancestor.
    fn index_literal(&mut self, root: &'a Value) -> Result<Literal, WorkLimit> {
        let mut pending = Vec::new();
        for value in values_in(root) {
            self.spend(1)?;
            pending.push(value);
        }
        for value in pending.into_iter().rev() {
            let key = match value {
                Value::Array(list) => {
                    LiteralKey::Array(list.iter().map(|v| self.literal(v)).collect())
                }
                Value::Object(map) => {
                    self.spend(sort_cost(map.len()))?;
                    let mut fields = Vec::with_capacity(map.len());
                    for (name, child) in map {
                        fields.push((self.property_id(name), self.literal(child)));
                    }
                    fields.sort_unstable();
                    LiteralKey::Object(fields)
                }
                _ => LiteralKey::Scalar(literal_key(value)),
            };
            let id = self.literals.insert_full(key, value).0;
            self.literal_ids
                .insert(std::ptr::from_ref(value), (kind_of(value), id));
        }
        Ok(self.literal(root))
    }

    fn literal_bounds(&mut self, list: &'a [Value]) -> Result<ValueBounds, WorkLimit> {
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

    /// Count matches for whole kinds once. Each named literal changes only
    /// the counts of branches where it differs from the rest of its kind.
    fn combine(&mut self, join: Join, parts: &[ValueBounds]) -> Result<ValueBounds, WorkLimit> {
        if let [only] = parts {
            return Ok(only.clone());
        }
        if matches!(join, Join::All) && parts.iter().all(|part| part.literals.is_none()) {
            return Ok(parts
                .iter()
                .fold(KindBounds::EVERY, |all, part| all.and(part.kinds))
                .into());
        }
        let mut counts = [Matches::default(); ANY.count_ones() as usize];
        let mut overrides = IndexMap::new();
        for part in parts {
            for (index, count) in counts.iter_mut().enumerate() {
                count.add(part.other, 1 << index, 1);
            }
            if let Some(literals) = &part.literals {
                let (_, _, copies) = overrides.entry(Rc::as_ptr(literals)).or_insert((
                    part.other,
                    literals.as_ref(),
                    0_isize,
                ));
                *copies += 1;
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
    fn has_endless_schema(&self) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let count = self.nodes.len();
        let mut gates: Vec<Gate> = self
            .nodes
            .iter()
            .map(|node| {
                let needs = (node.needs.len() + node.alternatives.len()) as u64;
                Gate {
                    needed: needs + u64::from(node.impossible),
                    available: u128::from(needs),
                }
            })
            .collect();
        let mut owners = vec![Vec::new(); count];
        for (index, node) in self.nodes.iter().enumerate() {
            for &need in &node.needs {
                owners[need].push((index, 1));
            }
            for requirement in &node.alternatives {
                let mut available = 0;
                for &(branch, weight) in &requirement.choices {
                    owners[branch].push((gates.len(), weight));
                    available += u128::from(weight);
                }
                gates.push(Gate {
                    needed: requirement.minimum,
                    available,
                });
                owners.push(vec![(index, 1)]);
            }
        }
        let mut settled: Vec<_> = (0..gates.len())
            .filter(|&index| gates[index].outcome() != Outcome::Unresolved)
            .collect();
        while let Some(index) = settled.pop() {
            let outcome = gates[index].outcome();
            for &(owner, weight) in &owners[index] {
                let gate = &mut gates[owner];
                if gate.outcome() == Outcome::Unresolved {
                    gate.available -= u128::from(weight);
                    if outcome == Outcome::Finite {
                        gate.needed = gate.needed.saturating_sub(weight);
                    }
                    if gate.outcome() != Outcome::Unresolved {
                        settled.push(owner);
                    }
                }
            }
        }
        // A partial set of optional declarations would depend on key order.
        if self.stopped {
            return gates[0].outcome() == Outcome::Unresolved;
        }
        let mut seen = vec![false; count];
        seen[0] = true;
        let mut declared = vec![0];
        while let Some(index) = declared.pop() {
            match gates[index].outcome() {
                Outcome::Unresolved => return true,
                Outcome::Impossible => continue,
                Outcome::Finite => {}
            }
            let node = &self.nodes[index];
            let mut visit = |next: usize| {
                if !std::mem::replace(&mut seen[next], true) {
                    declared.push(next);
                }
            };
            for &next in node.needs.iter().chain(&node.optional) {
                visit(next);
            }
            for group in &node.alternatives {
                let possible = group
                    .choices
                    .iter()
                    .copied()
                    .filter(|&(id, _)| gates[id].outcome() != Outcome::Impossible);
                let available: u128 = possible.clone().map(|(_, weight)| u128::from(weight)).sum();
                for (id, weight) in possible {
                    if available - u128::from(weight) < u128::from(group.minimum) {
                        visit(id);
                    }
                }
            }
        }
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Unresolved,
    Impossible,
    Finite,
}

/// A gate settles when enough children are finite or too few remain possible.
struct Gate {
    needed: u64,
    available: u128,
}

impl Gate {
    fn outcome(&self) -> Outcome {
        if self.needed == 0 {
            Outcome::Finite
        } else if self.available < u128::from(self.needed) {
            Outcome::Impossible
        } else {
            Outcome::Unresolved
        }
    }
}

/// The kinds of value a schema allows, one bit each: two sets meet in one step.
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
#[derive(Clone, Copy, PartialEq, Eq)]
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
}

#[derive(PartialEq, Eq, Hash)]
enum LiteralKey<'a> {
    Scalar(Cow<'a, Value>),
    Array(Vec<Literal>),
    Object(Vec<(usize, Literal)>),
}

type Literal = (Kinds, usize);
type LiteralBounds = IndexMap<Literal, KindBounds>;

/// The summary drives container dispatch. For conjunctions and choices the
/// exact named values override the bounds for other values of their kind.
#[derive(Clone, Default)]
struct ValueBounds {
    kinds: KindBounds,
    other: KindBounds,
    literals: Option<Rc<LiteralBounds>>,
}

impl From<KindBounds> for ValueBounds {
    fn from(kinds: KindBounds) -> Self {
        Self {
            kinds,
            other: kinds,
            literals: None,
        }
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

    fn new(other: KindBounds, literals: LiteralBounds) -> Self {
        let mut kinds = other;
        for (&(kind, _), bounds) in &literals {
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
        let (possible, guaranteed) = match join {
            Join::All => (
                self.possible == total as isize,
                self.guaranteed == total as isize,
            ),
            Join::Any => (self.possible > 0, self.guaranteed > 0),
            Join::One => (
                self.possible > 0 && self.guaranteed <= 1,
                self.possible == 1 && self.guaranteed == 1,
            ),
        };
        KindBounds {
            possible: if possible { kind } else { 0 },
            guaranteed: if guaranteed { kind } else { 0 },
        }
    }
}

fn kinds_named(schema: &Map<String, Value>, dialect: Dialect) -> KindBounds {
    let mut bounds = schema
        .get("type")
        .map_or(KindBounds::EVERY, |of_type| type_bounds(of_type, dialect));
    for key in schema.keys() {
        bounds.guaranteed &= match key.as_str() {
            "type" | "const" | "enum" | "allOf" | "anyOf" | "oneOf" => ANY,
            "properties"
            | "required"
            | "additionalProperties"
            | "patternProperties"
            | "minProperties"
            | "maxProperties"
            | "dependentRequired"
            | "dependentSchemas"
            | "dependencies"
            | "propertyNames"
            | "unevaluatedProperties" => ANY & !OBJECT,
            "items" | "prefixItems" | "additionalItems" | "contains" | "minItems" | "maxItems"
            | "minContains" | "maxContains" | "uniqueItems" | "unevaluatedItems" => ANY & !ARRAY,
            "minLength" | "maxLength" | "pattern" => ANY & !STRING,
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
                ANY & !NUMBER
            }
            annotation if ANNOTATIONS.contains(&annotation) => ANY,
            _ => 0,
        };
    }
    bounds
}

/// An unknown type cannot rule out a real kind or guarantee a match.
fn type_bounds(of_type: &Value, dialect: Dialect) -> KindBounds {
    let names = match of_type {
        Value::Array(list) => list.as_slice(),
        name => std::slice::from_ref(name),
    };
    let kinds = names
        .iter()
        .try_fold(0, |kinds, name| Some(kinds | kind_named(name.as_str()?)?));
    let Some(kinds) = kinds else {
        return KindBounds::default();
    };
    let mut bounds = KindBounds::exactly(kinds);
    if dialect == Dialect::Draft4 && kinds & NUMBER == INTEGER {
        bounds.guaranteed &= !INTEGER;
    }
    bounds
}

/// JSON Schema equates 1 and 1.0. Converting the integer to a float would
/// also equate distinct integers above 2^53.
fn literal_key(value: &Value) -> Cow<'_, Value> {
    match value {
        Value::Number(number) if number.is_f64() => number
            .as_f64()
            .filter(|float| float.fract() == 0.0)
            .and_then(|float| Number::from_i128(float as i128))
            .map_or(Cow::Borrowed(value), |integer| {
                Cow::Owned(Value::Number(integer))
            }),
        _ => Cow::Borrowed(value),
    }
}

/// The whole number `value` is, as `1` and `1.0` are.
fn count_of(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let float = value.as_f64()?;
        (float >= 0.0 && float.fract() == 0.0).then_some(float as u64)
    })
}

fn kind_named(name: &str) -> Option<Kinds> {
    match name {
        "object" => Some(OBJECT),
        "array" => Some(ARRAY),
        "string" => Some(STRING),
        "boolean" => Some(BOOLEAN),
        "null" => Some(NULL),
        "integer" => Some(INTEGER),
        "number" => Some(NUMBER),
        _ => None,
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
        Value::Number(number) => {
            let whole = number.is_i64()
                || number.is_u64()
                || number.as_f64().is_some_and(|float| float.fract() == 0.0);
            if whole {
                INTEGER
            } else {
                NUMBER & !INTEGER
            }
        }
    }
}

fn sort_cost(len: usize) -> usize {
    len * (1 + len.checked_ilog2().unwrap_or(0) as usize)
}

fn without_empty_fragment(uri: &str) -> &str {
    uri.strip_suffix('#').unwrap_or(uri)
}

/// The fragment of a URI reference with each `%XX` read as the byte it stands
/// for, the form a JSON pointer takes there; `None` where that is no text.
fn percent_decoded(fragment: &str) -> Option<Cow<'_, str>> {
    if !fragment.contains('%') {
        return Some(Cow::Borrowed(fragment));
    }
    let digit = |byte: u8| char::from(byte).to_digit(16);
    let mut bytes = fragment.bytes();
    let mut decoded = Vec::with_capacity(fragment.len());
    while let Some(byte) = bytes.next() {
        if byte == b'%' {
            let value = digit(bytes.next()?)? * 16 + digit(bytes.next()?)?;
            decoded.push(u8::try_from(value).ok()?);
        } else {
            decoded.push(byte);
        }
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
#[path = "../../tests/unit/kimi.rs"]
mod tests;
