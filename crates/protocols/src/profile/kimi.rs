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
    vec::IntoIter,
};

use indexmap::{IndexMap, IndexSet};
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

    fn identifier(self) -> &'static str {
        if self == Self::Draft4 {
            "id"
        } else {
            "$id"
        }
    }

    fn ignores_ref_siblings(self) -> bool {
        matches!(self, Self::Draft4 | Self::Draft6Or7)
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
}

type Anchors<'a> = IndexMap<&'a str, Option<&'a Value>>;

/// Index the document's schema locations. A nested resource changes the base
/// for its references, so leave a document with one to the engine.
fn local_anchors(parameters: &Value, dialect: Dialect) -> Option<Anchors<'_>> {
    let supports_anchors = !dialect.ignores_ref_siblings();
    let mut anchors = Anchors::new();
    let mut pending = vec![parameters];
    while let Some(value) = pending.pop() {
        let Some(schema) = value.as_object() else {
            continue;
        };
        if !std::ptr::eq(value, parameters)
            && schema
                .get(dialect.identifier())
                .is_some_and(Value::is_string)
        {
            return None;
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
    Some(anchors)
}

/// How many values `value` holds, itself included.
fn values_in(value: &Value) -> usize {
    let mut count = 0;
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        count += 1;
        match value {
            Value::Object(map) => pending.extend(map.values()),
            Value::Array(list) => pending.extend(list),
            _ => {}
        }
    }
    count
}

/// The keywords that constrain no value: a schema of a `$ref` and only these
/// is its target.
const ANNOTATIONS: &[&str] = &[
    "$ref",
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

/// One graph node per set of schemas and kinds that describe the same value.
/// Conjunctive constraints share that value's kind and children. Alternatives
/// are checked in that context, with optional declarations judged separately
/// when only one branch is compatible.
///
/// Container keywords apply only once the constraints force that kind.
/// Keywords outside the walk can still eliminate possible terminating values.
struct SchemaGraph<'a> {
    root: &'a Value,
    root_id: Option<&'a str>,
    dialect: Dialect,
    anchors: Anchors<'a>,
    /// A value is read once for each set of kinds it is named to take: that
    /// of its holder, which may be narrower than its own. It is known by the
    /// addresses of the schemas that describe it.
    ids: HashMap<IdKey, usize>,
    schema_order: HashMap<*const Value, usize>,
    property_names: IndexSet<&'a str>,
    property_ids: HashMap<*const str, usize>,
    nodes: Vec<SchemaNode>,
    /// The kinds [`Self::named_kinds`] has read, by schema.
    named: HashMap<*const Value, KindBounds>,
    targets: HashMap<*const Map<String, Value>, Option<&'a Value>>,
    /// The steps the walk may still take.
    left: usize,
    declarations: Declarations,
    /// Whether the walk ran out of steps before it had read every schema.
    #[cfg(test)]
    stopped: bool,
}

type IdKey = (Vec<usize>, Kinds);

struct NodeToRead<'a> {
    index: usize,
    schemas: Vec<&'a Value>,
    named: Kinds,
}

#[derive(Default)]
struct Pending<'a> {
    required: VecDeque<NodeToRead<'a>>,
    optional: VecDeque<Optional<'a>>,
}

enum Optional<'a> {
    Property {
        owner: usize,
        schemas: Vec<&'a Value>,
    },
    ArrayTail {
        owner: usize,
        active: Vec<&'a Value>,
        positions: IntoIter<ArrayEntry<'a>>,
    },
}

#[derive(Debug)]
struct WorkLimit;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Declarations {
    Unchecked,
    Required,
    All,
}

/// One value of a [`SchemaGraph`], by the ids of the values it names.
#[derive(Default)]
struct SchemaNode {
    impossible: bool,
    /// Values every value of this one holds a value of: the required
    /// properties of an object, the entries an array holds before its
    /// `minItems`.
    needs: Vec<usize>,
    /// The value read with each branch of a list of alternatives, and as each
    /// of the two kinds of a `type` list of object and array: one must be finite.
    alternatives: Vec<Vec<usize>>,
    optional: Vec<usize>,
}

#[derive(Default)]
struct ArrayEntry<'a> {
    prefix: Vec<&'a Value>,
    items_starting_here: Vec<&'a Value>,
}

struct Child<'a> {
    required: bool,
    schemas: Vec<&'a Value>,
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
        let anchors = local_anchors(root, dialect);
        let single_resource = anchors.is_some();
        let mut graph = Self {
            root,
            root_id: root
                .get(dialect.identifier())
                .and_then(Value::as_str)
                .map(without_empty_fragment),
            dialect,
            anchors: anchors.unwrap_or_default(),
            ids: HashMap::new(),
            schema_order: HashMap::new(),
            property_names: IndexSet::new(),
            property_ids: HashMap::new(),
            nodes: Vec::new(),
            named: HashMap::new(),
            targets: HashMap::new(),
            left: WORK_PER_VALUE * values_in(root),
            declarations: Declarations::Unchecked,
            #[cfg(test)]
            stopped: false,
        };
        if !single_resource {
            return graph;
        }
        let result = graph.read_nodes();
        #[cfg(test)]
        {
            graph.stopped = result.is_err();
        }
        let _ = result;
        graph
    }

    /// Optional declarations share a second phase. If it runs out of work,
    /// only the mandatory graph decides the error, regardless of key order.
    fn read_nodes(&mut self) -> Result<(), WorkLimit> {
        let mut pending = Pending::default();
        self.id(&[self.root], ANY, &mut pending)?;
        self.read_required(&mut pending)?;
        self.declarations = Declarations::Required;
        while let Some(optional) = pending.optional.pop_front() {
            match optional {
                Optional::Property { owner, schemas } => {
                    self.read_optional(owner, &schemas, &mut pending)?;
                }
                Optional::ArrayTail {
                    owner,
                    mut active,
                    positions,
                } => {
                    for position in positions {
                        let schemas = self.at_position(&mut active, position)?;
                        self.read_optional(owner, &schemas, &mut pending)?;
                    }
                }
            }
        }
        self.declarations = Declarations::All;
        Ok(())
    }

    fn read_required(&mut self, pending: &mut Pending<'a>) -> Result<(), WorkLimit> {
        while let Some(next) = pending.required.pop_front() {
            let index = next.index;
            self.nodes[index] = self.node(next, pending)?;
        }
        Ok(())
    }

    fn read_optional(
        &mut self,
        owner: usize,
        schemas: &[&'a Value],
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        if !schemas.is_empty() {
            let id = self.id(schemas, ANY, pending)?;
            self.nodes[owner].optional.push(id);
            self.read_required(pending)?;
        }
        Ok(())
    }

    fn spend(&mut self, steps: usize) -> Result<(), WorkLimit> {
        self.left = self.left.checked_sub(steps).ok_or(WorkLimit)?;
        Ok(())
    }

    /// The id of the value that `schemas` describe together, as a value of the
    /// kinds that `outer` names beside their own, queued in `pending` to be
    /// read when it is new.
    fn id(
        &mut self,
        schemas: &[&'a Value],
        outer: Kinds,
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
        let mut named = outer;
        for schema in &schemas {
            named &= self.named_kinds(schema)?;
        }
        let key = (places, named);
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
        });
        Ok(index)
    }

    /// What a value needs that `schemas` describe together. It takes the
    /// kinds allowed by every conjunct. Only a forced container adds children.
    fn node(
        &mut self,
        next: NodeToRead<'a>,
        pending: &mut Pending<'a>,
    ) -> Result<SchemaNode, WorkLimit> {
        let NodeToRead {
            index,
            schemas,
            named,
        } = next;
        let mut node = SchemaNode::default();
        self.spend(1 + schemas.len())?;
        if named == 0 {
            node.impossible = true;
            return Ok(node);
        }
        if named == OBJECT_OR_ARRAY {
            // The alternatives that suit an object do not suit an array: read it as each.
            node.alternatives.push(vec![
                self.id(&schemas, OBJECT, pending)?,
                self.id(&schemas, ARRAY, pending)?,
            ]);
            return Ok(node);
        }
        let mut parts = Vec::new();
        let mut seen = HashSet::new();
        for own in schemas.iter().copied().filter_map(Value::as_object) {
            self.add_parts(own, &mut seen, &mut parts)?;
        }
        self.alternatives(&schemas, &parts, named, &mut node, pending)?;
        self.holds(index, named, &parts, &mut node, pending)?;
        Ok(node)
    }

    fn holds(
        &mut self,
        index: usize,
        named: Kinds,
        parts: &[&'a Map<String, Value>],
        node: &mut SchemaNode,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        if named == OBJECT {
            for Child { required, schemas } in self.properties(parts)? {
                if required {
                    node.needs.push(self.id(&schemas, ANY, pending)?);
                } else {
                    pending.optional.push_back(Optional::Property {
                        owner: index,
                        schemas,
                    });
                }
            }
        } else if named == ARRAY {
            let (min_items, entries) = self.entries(parts)?;
            let mandatory = usize::try_from(min_items).unwrap_or(usize::MAX);
            let mut active = Vec::new();
            let mut positions = entries.into_iter();
            for position in positions.by_ref().take(mandatory) {
                let schemas = self.at_position(&mut active, position)?;
                if !schemas.is_empty() {
                    node.needs.push(self.id(&schemas, ANY, pending)?);
                }
            }
            if !positions.as_slice().is_empty() {
                pending.optional.push_back(Optional::ArrayTail {
                    owner: index,
                    active,
                    positions,
                });
            }
        }
        Ok(())
    }

    fn property_id(&mut self, name: &'a str) -> usize {
        *self
            .property_ids
            .entry(std::ptr::from_ref(name))
            .or_insert_with(|| self.property_names.insert_full(name).0)
    }

    fn properties(
        &mut self,
        parts: &[&'a Map<String, Value>],
    ) -> Result<Vec<Child<'a>>, WorkLimit> {
        let mut required = HashSet::new();
        let mut properties: IndexMap<usize, Vec<&Value>> = IndexMap::new();
        for part in parts {
            let names = part.get("required").and_then(Value::as_array);
            let fields = part.get("properties").and_then(Value::as_object);
            self.spend(1 + names.map_or(0, Vec::len) + fields.map_or(0, Map::len))?;
            required.extend(
                names
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(|name| self.property_id(name)),
            );
            for (name, schema) in fields.into_iter().flatten() {
                properties
                    .entry(self.property_id(name))
                    .or_default()
                    .push(schema);
            }
        }
        Ok(properties
            .into_iter()
            .map(|(name, schemas)| Child {
                required: required.contains(&name),
                schemas,
            })
            .collect())
    }

    /// Gives `node` its alternatives: for each list of `anyOf` or `oneOf` in
    /// `parts` with no branch in the value yet, the value read with each
    /// branch that its `holder` kinds leave, one of which must be finite.
    /// A branch whose kinds conflict with them, `false` among them, cannot be
    /// taken; where none can, the conflict is left to the engine.
    fn alternatives(
        &mut self,
        schemas: &[&'a Value],
        parts: &[&'a Map<String, Value>],
        holder: Kinds,
        node: &mut SchemaNode,
        pending: &mut Pending<'a>,
    ) -> Result<(), WorkLimit> {
        let held: HashSet<*const Value> = schemas
            .iter()
            .map(|part| std::ptr::from_ref(*part))
            .collect();
        for part in parts {
            for key in ["anyOf", "oneOf"] {
                let list = part.get(key).and_then(Value::as_array);
                let Some(list) = list.filter(|list| list.len() > 1) else {
                    continue;
                };
                self.spend(list.len())?;
                let branches = list
                    .iter()
                    .map(|branch| self.resolved(branch))
                    .collect::<Result<Vec<_>, _>>()?;
                if branches
                    .iter()
                    .any(|b| held.contains(&std::ptr::from_ref(*b)))
                {
                    continue;
                }
                let mut taken = Vec::new();
                for branch in branches {
                    if holder & self.named_kinds(branch)? != 0 {
                        let count = schemas.len() + 1;
                        self.spend(count)?;
                        let mut together = Vec::with_capacity(count);
                        together.extend_from_slice(schemas);
                        together.push(branch);
                        taken.push(self.id(&together, holder, pending)?);
                    }
                }
                if taken.is_empty() {
                    node.impossible = true;
                } else {
                    node.alternatives.push(taken);
                }
            }
        }
        Ok(())
    }

    /// The last position represents the whole tail.
    fn entries(
        &mut self,
        parts: &[&'a Map<String, Value>],
    ) -> Result<(u64, Vec<ArrayEntry<'a>>), WorkLimit> {
        let mut entries: Vec<ArrayEntry<'a>> = Vec::new();
        let mut min_items = 0;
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
                entries[past_prefix].items_starting_here.push(items);
            }
            min_items = min_items.max(part.get("minItems").and_then(count_of).unwrap_or(0));
        }
        Ok((min_items, entries))
    }

    fn at_position(
        &mut self,
        active: &mut Vec<&'a Value>,
        position: ArrayEntry<'a>,
    ) -> Result<Vec<&'a Value>, WorkLimit> {
        let count = active.len() + position.items_starting_here.len() + position.prefix.len();
        self.spend(1 + count)?;
        active.extend(position.items_starting_here);
        let mut schemas = Vec::with_capacity(count);
        schemas.extend_from_slice(active);
        schemas.extend(position.prefix);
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
                pending.extend(self.target(part).and_then(Value::as_object));
                if let Some(keywords) = self.local_keywords(part) {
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
            let target = self.target(own).filter(|_| {
                self.local_keywords(own).is_none()
                    || (own.len() <= ANNOTATIONS.len()
                        && own.keys().all(|key| ANNOTATIONS.contains(&key.as_str())))
            });
            let Some(target) = target.filter(|_| seen.insert(std::ptr::from_ref(at))) else {
                break;
            };
            self.spend(1)?;
            at = target;
        }
        Ok(at)
    }

    fn local_keywords(&self, schema: &'a Map<String, Value>) -> Option<&'a Map<String, Value>> {
        let ignore =
            self.dialect.ignores_ref_siblings() && schema.get("$ref").is_some_and(Value::is_string);
        (!ignore).then_some(schema)
    }

    /// The schema a `$ref` of `schema` points at, where it points into this
    /// document: a fragment, with no URI or with the `$id` of the root.
    fn target(&mut self, schema: &'a Map<String, Value>) -> Option<&'a Value> {
        let reference = schema.get("$ref")?.as_str()?;
        *self
            .targets
            .entry(std::ptr::from_ref(schema))
            .or_insert_with(|| {
                let (base, fragment) = reference.split_once('#').unwrap_or((reference, ""));
                if !base.is_empty() && self.root_id != Some(base) {
                    return None;
                }
                let fragment = percent_decoded(fragment)?;
                if fragment.is_empty() || fragment.starts_with('/') {
                    self.root.pointer(&fragment)
                } else {
                    self.anchors.get(fragment.as_ref()).copied().flatten()
                }
            })
    }

    /// The kinds `schema` names, read once and remembered: those of its own
    /// `type`, `const` and `enum`, of its `allOf` branches, of its `$ref`
    /// target, and of its alternatives where one names some, a branch that
    /// names none allowing any. A schema that its own references lead back to
    /// names none by that way.
    fn named_kinds(&mut self, schema: &'a Value) -> Result<Kinds, WorkLimit> {
        let mut pending = vec![(schema, false)];
        while let Some((schema, read)) = pending.pop() {
            self.spend(1)?;
            let key = std::ptr::from_ref(schema);
            if read {
                let named = self.read_named(schema);
                self.named.insert(key, named);
            } else if let Entry::Vacant(unread) = self.named.entry(key) {
                unread.insert(KindBounds::default());
                pending.push((schema, true));
                let map = schema.as_object();
                pending.extend(
                    map.and_then(|map| self.target(map))
                        .map(|target| (target, false)),
                );
                if let Some(map) = map.and_then(|map| self.local_keywords(map)) {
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
        Ok(self.bounds_of(schema).possible)
    }

    fn bounds_of(&self, schema: &Value) -> KindBounds {
        self.named
            .get(&std::ptr::from_ref(schema))
            .copied()
            .unwrap_or_default()
    }

    fn read_named(&mut self, schema: &'a Value) -> KindBounds {
        let map = match schema {
            Value::Object(map) => map,
            Value::Bool(false) => {
                return KindBounds {
                    possible: 0,
                    guaranteed: 0,
                }
            }
            Value::Bool(true) => {
                return KindBounds {
                    guaranteed: SCALARS,
                    ..KindBounds::default()
                }
            }
            _ => return KindBounds::default(),
        };
        let target = self.target(map).map(|target| self.bounds_of(target));
        let referenced = target.unwrap_or_else(|| {
            if map.contains_key("$ref") {
                KindBounds::default()
            } else {
                KindBounds {
                    guaranteed: SCALARS,
                    ..KindBounds::default()
                }
            }
        });
        let Some(map) = self.local_keywords(map) else {
            return referenced;
        };
        let mut bounds = kinds_named(map, self.dialect).and(referenced);
        let branches = map.get("allOf").and_then(Value::as_array);
        for branch in branches.into_iter().flatten() {
            bounds = bounds.and(self.bounds_of(branch));
        }
        for key in ["anyOf", "oneOf"] {
            let Some(list) = map
                .get(key)
                .and_then(Value::as_array)
                .filter(|list| !list.is_empty())
            else {
                continue;
            };
            let mut possible = 0;
            let mut guaranteed = 0;
            let mut possibly_shared = 0;
            let mut certainly_shared = 0;
            for branch in list {
                let branch = self.bounds_of(branch);
                possibly_shared |= possible & branch.possible;
                certainly_shared |= guaranteed & branch.guaranteed;
                possible |= branch.possible;
                guaranteed |= branch.guaranteed;
            }
            if key == "oneOf" {
                possible &= !certainly_shared;
                guaranteed &= !possibly_shared;
            }
            bounds = bounds.and(KindBounds {
                possible,
                guaranteed,
            });
        }
        bounds
    }

    /// Only cycles are errors. An impossible child rules out its branch
    /// without becoming either a finite exit or a cycle.
    fn has_endless_schema(&self) -> bool {
        if self.declarations == Declarations::Unchecked {
            return false;
        }
        let count = self.nodes.len();
        let mut gates: Vec<Gate> = self
            .nodes
            .iter()
            .map(|node| Gate {
                remaining: node.needs.len() + node.alternatives.len(),
                short_circuit: Outcome::Impossible,
                outcome: if node.impossible {
                    Outcome::Impossible
                } else if node.needs.is_empty() && node.alternatives.is_empty() {
                    Outcome::Finite
                } else {
                    Outcome::Unresolved
                },
            })
            .collect();
        let mut owners: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (index, node) in self.nodes.iter().enumerate() {
            for &need in &node.needs {
                owners[need].push(index);
            }
            for branches in &node.alternatives {
                let alternative = gates.len();
                for &branch in branches {
                    owners[branch].push(alternative);
                }
                gates.push(Gate {
                    remaining: branches.len(),
                    short_circuit: Outcome::Finite,
                    outcome: Outcome::Unresolved,
                });
                owners.push(vec![index]);
            }
        }
        let mut settled: Vec<_> = (0..count)
            .filter(|&index| gates[index].outcome != Outcome::Unresolved)
            .collect();
        while let Some(index) = settled.pop() {
            let outcome = gates[index].outcome;
            for &owner in &owners[index] {
                let gate = &mut gates[owner];
                if gate.outcome == Outcome::Unresolved {
                    gate.remaining -= 1;
                    if outcome == gate.short_circuit || gate.remaining == 0 {
                        gate.outcome = outcome;
                        settled.push(owner);
                    }
                }
            }
        }
        let mut seen = vec![false; count];
        seen[0] = true;
        let mut declared = vec![0];
        while let Some(index) = declared.pop() {
            match gates[index].outcome {
                Outcome::Unresolved => return true,
                Outcome::Impossible => continue,
                Outcome::Finite => {}
            }
            let node = &self.nodes[index];
            let optional = (self.declarations == Declarations::All).then_some(&node.optional);
            let sole_branches = node.alternatives.iter().filter_map(|branches| {
                let mut possible = branches
                    .iter()
                    .filter(|&&branch| gates[branch].outcome != Outcome::Impossible);
                let first = possible.next()?;
                possible.next().is_none().then_some(first)
            });
            for &next in node
                .needs
                .iter()
                .chain(optional.into_iter().flatten())
                .chain(sole_branches)
            {
                if !std::mem::replace(&mut seen[next], true) {
                    declared.push(next);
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

struct Gate {
    remaining: usize,
    short_circuit: Outcome,
    outcome: Outcome,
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
/// Every name that is no JSON Schema type, so two of them meet.
const UNKNOWN: Kinds = 1 << 7;
const TRUE: Kinds = 1 << 8;
const BOOLEAN: Kinds = FALSE | TRUE;
const SINGLETONS: Kinds = NULL | BOOLEAN;
const SCALARS: Kinds = SINGLETONS | STRING | NUMBER;
const ANY: Kinds = OBJECT | ARRAY | UNKNOWN | SCALARS;

/// A kind disappears from `oneOf` only if two branches are known to accept
/// every value of that kind.
#[derive(Clone, Copy)]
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
    fn and(self, other: Self) -> Self {
        Self {
            possible: self.possible & other.possible,
            guaranteed: self.guaranteed & other.guaranteed,
        }
    }
}

fn kinds_named(schema: &Map<String, Value>, dialect: Dialect) -> KindBounds {
    let of_type = match schema.get("type") {
        Some(Value::String(name)) => Some(kind_named(name)),
        Some(Value::Array(list)) => {
            let names = list.iter().filter_map(Value::as_str);
            Some(names.fold(0, |kinds, name| kinds | kind_named(name)))
        }
        _ => None,
    };
    let of_const = schema
        .get("const")
        .filter(|_| dialect != Dialect::Draft4)
        .map(kind_of);
    let of_enum = schema
        .get("enum")
        .and_then(Value::as_array)
        .map(|list| list.iter().fold(0, |kinds, value| kinds | kind_of(value)));
    let possible = of_type.unwrap_or(ANY) & of_const.unwrap_or(ANY) & of_enum.unwrap_or(ANY);
    let mut guaranteed = possible & SCALARS;
    if of_const.is_some() || of_enum.is_some() {
        guaranteed &= SINGLETONS;
    }
    if dialect == Dialect::Draft4 && of_type.is_some_and(|kinds| kinds & NUMBER == INTEGER) {
        guaranteed &= !INTEGER;
    }
    for key in schema.keys() {
        guaranteed &= match key.as_str() {
            "type"
            | "const"
            | "enum"
            | "allOf"
            | "anyOf"
            | "oneOf"
            | "properties"
            | "required"
            | "additionalProperties"
            | "patternProperties"
            | "minProperties"
            | "maxProperties"
            | "dependentRequired"
            | "dependentSchemas"
            | "dependencies"
            | "propertyNames"
            | "unevaluatedProperties"
            | "items"
            | "prefixItems"
            | "additionalItems"
            | "contains"
            | "minItems"
            | "maxItems"
            | "minContains"
            | "maxContains"
            | "uniqueItems"
            | "unevaluatedItems" => SCALARS,
            "minLength" | "maxLength" | "pattern" => SCALARS & !STRING,
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
                SCALARS & !NUMBER
            }
            annotation if ANNOTATIONS.contains(&annotation) => SCALARS,
            _ => 0,
        };
    }
    KindBounds {
        possible,
        guaranteed,
    }
}

/// The whole number `value` is, as `1` and `1.0` are.
fn count_of(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        let float = value.as_f64()?;
        (float >= 0.0 && float.fract() == 0.0).then_some(float as u64)
    })
}

fn kind_named(name: &str) -> Kinds {
    match name {
        "object" => OBJECT,
        "array" => ARRAY,
        "string" => STRING,
        "boolean" => BOOLEAN,
        "null" => NULL,
        "integer" => INTEGER,
        "number" => NUMBER,
        _ => UNKNOWN,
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
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn work_is_reserved_before_it_starts() {
        let root = json!({});
        let mut graph = SchemaGraph::read(&root);
        graph.left = 3;
        assert!(graph.spend(2).is_ok());
        assert_eq!(graph.left, 1);
        assert!(graph.spend(2).is_err());
        assert_eq!(graph.left, 1);
        assert!(graph.spend(1).is_ok());
        assert_eq!(graph.left, 0);
    }

    #[test]
    fn an_unfinished_walk_keeps_a_proven_cycle() {
        let branch = json!({"anyOf": [{}, {}]});
        for (required, endless) in [(vec![], false), (vec!["next"], true)] {
            for other in ["a", "z"] {
                let next = json!({
                    "type": "object", "required": ["child"],
                    "properties": {"child": {"$ref": "#"}}
                });
                let expensive = json!({"type": "object", "allOf": vec![&branch; 12]});
                for properties in [
                    json!({"next": next, (other): expensive}),
                    json!({(other): expensive, "next": next}),
                ] {
                    let schema = json!({
                        "type": "object", "required": required,
                        "properties": properties
                    });
                    let graph = SchemaGraph::read(&schema);
                    assert!(graph.stopped, "{required:?}, {other}");
                    assert_eq!(graph.has_endless_schema(), endless, "{required:?}, {other}");
                }
            }
        }
    }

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

    #[test]
    fn kind_intersection_and_shared_type_lists_fit_the_work_budget() {
        const MANY: usize = 200_000;
        let kinds: Vec<String> = (0..MANY).map(|at| format!("kind{at}")).collect();
        let to_root: Map<String, Value> = (0..MANY)
            .map(|at| (format!("p{at}"), json!({"$ref": "#"})))
            .collect();
        for (shape, schema, endless) in [
            (
                "two allOf branches that name the same many kinds",
                json!({"allOf": [{"type": kinds}, {"type": kinds}]}),
                false,
            ),
            (
                "references to a schema whose type is a long list",
                json!({"type": vec!["object"; MANY], "properties": to_root, "required": ["p0"]}),
                true,
            ),
        ] {
            let graph = SchemaGraph::read(&schema);
            assert!(!graph.stopped, "{shape}");
            assert_eq!(graph.has_endless_schema(), endless, "{shape}");
        }
    }

    /// Each position of this array has every `items` of the branches, so
    /// reading them together takes 3,000 * 3,000 steps for 12,000 values.
    #[test]
    fn a_walk_that_outgrows_its_parameters_stops_and_serves_them() {
        const MANY: usize = 3_000;
        let schema = json!({
            "type": "array", "minItems": MANY, "prefixItems": vec![json!({}); MANY],
            "allOf": vec![json!({"items": {}}); MANY]
        });
        let graph = SchemaGraph::read(&schema);
        assert!(graph.stopped);
        assert!(!graph.has_endless_schema());
        let mut prefix = vec![json!({}); MANY];
        prefix[0] = json!({"$ref": "#"});
        let cycle = json!({
            "type": "array", "minItems": 1, "prefixItems": prefix,
            "allOf": vec![json!({"items": {}}); MANY]
        });
        let graph = SchemaGraph::read(&cycle);
        assert!(graph.stopped);
        assert!(graph.has_endless_schema());
        let chain = |at: usize| json!({"$ref": format!("#/$defs/Link{at}")});
        const LINKS: usize = 10_000;
        let mut links: Map<String, Value> = (0..LINKS - 1)
            .map(|at| (format!("Link{at}"), chain(at + 1)))
            .collect();
        links.insert(format!("Link{}", LINKS - 1), json!({"type": "object"}));
        let aliases = json!({"type": "object", "$defs": links, "allOf": (0..LINKS)
            .map(|at| json!({"properties": {"x": chain(at)}})).collect::<Vec<_>>()});
        assert!(SchemaGraph::read(&aliases).stopped);
        let plain = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        assert!(!SchemaGraph::read(&plain).stopped);
    }

    /// A definition that many properties point at stands for them all, however
    /// each reference is annotated.
    #[test]
    fn a_definition_many_properties_point_at_is_read_once() {
        const MANY: usize = 1_000;
        let big: Map<String, Value> = (0..50)
            .map(|at| (format!("field{at}"), json!({"type": "string"})))
            .collect();
        let to_big: Map<String, Value> = (0..MANY)
            .map(|at| {
                (
                    format!("p{at}"),
                    json!({"$ref": "#/$defs/Big", "description": "d"}),
                )
            })
            .collect();
        let schema = json!({"type": "object", "properties": to_big,
                            "$defs": {"Big": {"type": "object", "properties": big}}});
        let graph = SchemaGraph::read(&schema);
        assert!(!graph.stopped);
        assert!(graph.nodes.len() < 200, "{} nodes", graph.nodes.len());
    }

    /// Reading the definition again for each branch that points at it would
    /// take 100,000 * 100,000 steps here.
    #[test]
    fn a_definition_many_branches_point_at_is_read_once() {
        const MANY: usize = 100_000;
        let branch = json!({"properties": {"x": {"$ref": "#/$defs/Shared", "type": "object"}}});
        let schema = json!({"type": "object", "allOf": vec![branch; MANY],
                            "$defs": {"Shared": {"allOf": vec![json!({}); MANY]}}});
        assert!(!SchemaGraph::read(&schema).stopped);
    }
}
