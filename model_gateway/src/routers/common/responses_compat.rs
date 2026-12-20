//! Adapt hosted Responses API and Codex inputs for local backends such as SGLang `/v1/responses`
//! and the gRPC chat pipeline. External OpenAI-compatible cloud providers bypass lowering and
//! receive the original items.

use std::collections::{HashMap, HashSet};

use axum::response::Response;
use openai_protocol::{
    common::ToolReference,
    profile::ProviderProfile,
    responses::{
        generate_id, validate_response_tools_at, AgentMessageContentPart, NamespaceTool,
        ReasoningEffort, ResponseContentPart, ResponseInput, ResponseInputOutputItem, ResponseTool,
        ResponsesRequest, ResponsesToolChoice, StringOrContentParts,
    },
};

use crate::routers::{common::snapshot::WorkerRegistry, error};

/// Codex Responses Lite groups top-level functions and custom tools here in `additional_tools`.
const DEFAULT_FUNCTION_NAMESPACE: &str = "functions";

/// Direct comparisons beat set lookups for up to this many allowed names.
const SEARCHED_ALLOWED_NAMES: usize = 16;

pub(crate) fn format_call_id_less_tool_output_header(
    name: Option<&str>,
    namespace: Option<&str>,
) -> String {
    let ns = namespace.filter(|s| !s.is_empty());
    let tool = name.filter(|s| !s.is_empty());
    match (ns, tool) {
        (Some(ns), Some(tool)) => format!("[tool_output {ns}.{tool}]"),
        (None, Some(tool)) => format!("[tool_output {tool}]"),
        (Some(ns), None) => format!("[tool_output {ns}]"),
        (None, None) => "[tool_output]".to_string(),
    }
}

pub(crate) fn lower_call_id_less_tool_output_parts(
    name: Option<&str>,
    namespace: Option<&str>,
    output: StringOrContentParts,
) -> Vec<ResponseContentPart> {
    let header = format_call_id_less_tool_output_header(name, namespace);
    match output {
        StringOrContentParts::String(text) => {
            let combined = if text.is_empty() {
                header
            } else {
                format!("{header}\n{text}")
            };
            vec![ResponseContentPart::InputText { text: combined }]
        }
        StringOrContentParts::Array(mut parts) => {
            if let Some(ResponseContentPart::InputText { text }) = parts.first_mut() {
                if text.is_empty() {
                    *text = header;
                } else {
                    *text = format!("{header}\n{text}");
                }
            } else {
                parts.insert(0, ResponseContentPart::InputText { text: header });
            }
            parts
        }
    }
}

pub(crate) fn format_agent_message_text(
    author: &str,
    recipient: &str,
    content: &[AgentMessageContentPart],
) -> Result<String, &'static str> {
    let mut text_parts = Vec::with_capacity(content.len());
    for part in content {
        match part {
            AgentMessageContentPart::InputText { text } => text_parts.push(text.as_str()),
            AgentMessageContentPart::EncryptedContent { .. } => {
                return Err(part.type_name());
            }
        }
    }
    let body = text_parts.join("\n");
    let mut out = String::new();
    if !author.is_empty() || !recipient.is_empty() {
        if !author.is_empty() {
            out.push_str("Sender: ");
            out.push_str(author);
            out.push('\n');
        }
        if !recipient.is_empty() {
            out.push_str("Recipient: ");
            out.push_str(recipient);
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str(&body);
    Ok(out)
}

pub(crate) fn active_canonical_model(workers: &WorkerRegistry, model_id: &str) -> Option<String> {
    workers
        .resolve_model_alias(model_id)
        .map(|id| id.to_string())
        .or_else(|| {
            workers
                .contains_canonical_model(model_id)
                .then(|| model_id.to_string())
        })
}

pub(crate) fn prepare_responses_effort(
    workers: &WorkerRegistry,
    model_id: &str,
    req: &mut ResponsesRequest,
    rewrite: bool,
) -> Result<Option<ReasoningEffort>, Response> {
    let Some(effort) = req.reasoning.as_mut().and_then(|r| r.effort.as_mut()) else {
        return Ok(None);
    };
    let canonical = active_canonical_model(workers, model_id);
    let resolved =
        ProviderProfile::resolve_responses_effort(model_id, canonical.as_deref(), *effort)
            .map_err(|e| {
                let param = e
                    .params
                    .get("field")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned);
                error::bad_request_with_param(e.code, e.message.unwrap_or_default(), param)
            })?;
    if rewrite {
        *effort = resolved;
    }
    Ok(Some(resolved))
}

pub(crate) fn lower_responses_request_for_local_backend(
    request: &mut ResponsesRequest,
) -> Result<(), Response> {
    lower_responses_request_for_local_backend_mapped(request).map(|_| ())
}

pub(crate) fn lower_responses_request_for_local_backend_mapped(
    request: &mut ResponsesRequest,
) -> Result<Option<Vec<usize>>, Response> {
    let ResponseInput::Items(items) = &mut request.input else {
        return Ok(None);
    };

    let needs_lowering = items.iter().any(|item| match item {
        ResponseInputOutputItem::AdditionalTools { .. }
        | ResponseInputOutputItem::AgentMessage { .. }
        | ResponseInputOutputItem::ToolSearchCall { .. }
        | ResponseInputOutputItem::ToolSearchOutput { .. }
        | ResponseInputOutputItem::WebSearchCall { .. } => true,
        ResponseInputOutputItem::Reasoning { id, .. } => id.as_deref().is_none_or(str::is_empty),
        ResponseInputOutputItem::FunctionCallOutput { call_id, .. } => {
            call_id.as_deref().is_none_or(str::is_empty)
        }
        _ => false,
    });
    if !needs_lowering {
        return Ok(None);
    }

    let original_items = std::mem::take(items);
    let original_len = original_items.len();

    // Flatten only the default `functions` namespace. If top-level tools declare it,
    // merge into it instead so `tool_choice` and historical calls keep their target.
    let has_explicit_functions_namespace = request.tools.as_deref().is_some_and(|tools| {
        tools.iter().any(|tool| {
            matches!(tool, ResponseTool::Namespace(ns) if ns.name == DEFAULT_FUNCTION_NAMESPACE)
        })
    });

    let custom_choice_name = match &request.tool_choice {
        Some(ResponsesToolChoice::Custom { name, .. }) => Some(name.as_str()),
        _ => None,
    };
    let mut has_literal_custom_choice = custom_choice_name.is_some_and(|choice_name| {
        request.tools.as_deref().is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| callable_tool_name(tool) == Some(choice_name))
        })
    });

    let mut lowered_items = Vec::with_capacity(original_len);
    let mut kept_indices = Vec::with_capacity(original_len);
    let mut lifted_tools: Vec<ResponseTool> = Vec::new();
    let mut lifted_positions = ToolPositions::default();
    let mut unwrapped_default_namespace = false;
    let mut unwrapped_custom_names: Vec<String> = Vec::new();

    let mut lift_tools = |tools: Vec<ResponseTool>| {
        for tool in tools {
            match tool {
                ResponseTool::Namespace(namespace)
                    if !has_explicit_functions_namespace
                        && namespace.name == DEFAULT_FUNCTION_NAMESPACE =>
                {
                    unwrapped_default_namespace = true;
                    for member in namespace.tools {
                        let lifted = match member {
                            NamespaceTool::Function(ft) => ResponseTool::Function(ft),
                            NamespaceTool::Custom(ct) => {
                                unwrapped_custom_names.push(ct.name.clone());
                                ResponseTool::Custom(ct)
                            }
                        };
                        push_or_replace_tool(&mut lifted_tools, &mut lifted_positions, lifted);
                    }
                }
                other => {
                    if custom_choice_name
                        .is_some_and(|choice_name| callable_tool_name(&other) == Some(choice_name))
                    {
                        has_literal_custom_choice = true;
                    }
                    push_or_replace_tool(&mut lifted_tools, &mut lifted_positions, other);
                }
            }
        }
    };

    for (item_idx, item) in original_items.into_iter().enumerate() {
        match item {
            ResponseInputOutputItem::AdditionalTools { tools, .. } => {
                lift_tools(tools);
            }
            ResponseInputOutputItem::ToolSearchOutput { tools, .. } => {
                let prefix = format!("input[{item_idx}].tools");
                let parsed: Vec<ResponseTool> = tools
                    .into_iter()
                    .enumerate()
                    .map(|(tool_idx, value)| {
                        serde_json::from_value(value).map_err(|err| {
                            error::bad_request(
                                "invalid_tool",
                                format!("Invalid '{prefix}[{tool_idx}]': {err}"),
                            )
                        })
                    })
                    .collect::<Result<_, _>>()?;
                validate_response_tools_at(&parsed, &prefix).map_err(|err| {
                    error::bad_request(
                        err.code,
                        err.message
                            .unwrap_or_else(|| format!("Invalid '{prefix}'").into()),
                    )
                })?;
                lift_tools(parsed);
            }
            ResponseInputOutputItem::ToolSearchCall { .. }
            | ResponseInputOutputItem::WebSearchCall { .. } => {}
            ResponseInputOutputItem::AgentMessage {
                id,
                author,
                recipient,
                content,
                ..
            } => {
                let text = format_agent_message_text(&author, &recipient, &content).map_err(
                    |part_kind| {
                        error::bad_request(
                            "unsupported_content_part",
                            format!(
                                "Unsupported content part type {part_kind:?} in an agent_message for local backends: only plaintext \"input_text\" parts are supported"
                            ),
                        )
                    },
                )?;
                // User role: another agent's message must not gain system or developer authority.
                lowered_items.push(ResponseInputOutputItem::Message {
                    id: id.unwrap_or_else(|| generate_id("msg")),
                    role: "user".to_string(),
                    content: vec![ResponseContentPart::InputText { text }],
                    status: Some("completed".to_string()),
                    phase: None,
                });
                kept_indices.push(item_idx);
            }
            ResponseInputOutputItem::FunctionCallOutput {
                id,
                call_id,
                name,
                namespace,
                output,
                ..
            } if call_id.as_deref().is_none_or(str::is_empty) => {
                let content = lower_call_id_less_tool_output_parts(
                    name.as_deref(),
                    namespace.as_deref(),
                    output,
                );
                lowered_items.push(ResponseInputOutputItem::Message {
                    id: id.unwrap_or_else(|| generate_id("msg")),
                    role: "user".to_string(),
                    content,
                    status: Some("completed".to_string()),
                    phase: None,
                });
                kept_indices.push(item_idx);
            }
            mut other => {
                if let ResponseInputOutputItem::Reasoning { id, .. } = &mut other {
                    if id.as_deref().is_none_or(str::is_empty) {
                        *id = Some(generate_id("rs"));
                    }
                }
                lowered_items.push(other);
                kept_indices.push(item_idx);
            }
        }
    }

    if lowered_items.is_empty() {
        return Err(error::bad_request(
            "input_items_empty",
            "Input must contain at least one item beyond tool declarations and hosted search records",
        ));
    }

    if !lifted_tools.is_empty() {
        let target = request.tools.get_or_insert_with(Vec::new);
        let mut positions = ToolPositions::of(target);
        for tool in lifted_tools {
            push_or_replace_tool(target, &mut positions, tool);
        }
        if has_explicit_functions_namespace {
            // Codex permits bare names for inline functions. For a bare choice,
            // a top-level callable takes precedence over a `functions` member.
            let standing: &[ResponseTool] = target;
            let needs_namespace = |name: &str| {
                !positions.callable.contains_key(name)
                    && standing.iter().any(|tool| {
                        matches!(tool, ResponseTool::Namespace(ns)
                            if ns.name == DEFAULT_FUNCTION_NAMESPACE
                                && ns.tools.iter().any(|member| namespace_member_name(member) == name))
                    })
            };
            match &mut request.tool_choice {
                Some(ResponsesToolChoice::Function(choice))
                    if choice.namespace.is_none() && needs_namespace(&choice.name) =>
                {
                    choice.namespace = Some(DEFAULT_FUNCTION_NAMESPACE.to_owned());
                }
                Some(ResponsesToolChoice::AllowedTools { tools, .. })
                    if tools.len() > SEARCHED_ALLOWED_NAMES =>
                {
                    let members = default_namespace_members_among(
                        standing,
                        tools.iter().filter_map(|tool| match tool {
                            ToolReference::Function { name }
                                if !positions.callable.contains_key(name.as_str()) =>
                            {
                                Some(name.as_str())
                            }
                            _ => None,
                        }),
                    );
                    for tool in tools {
                        if let ToolReference::Function { name } = tool {
                            if members.contains(name.as_str()) {
                                *name = format!("{DEFAULT_FUNCTION_NAMESPACE}.{name}");
                            }
                        }
                    }
                }
                Some(ResponsesToolChoice::AllowedTools { tools, .. }) => {
                    for tool in tools {
                        if let ToolReference::Function { name } = tool {
                            if needs_namespace(name) {
                                *name = format!("{DEFAULT_FUNCTION_NAMESPACE}.{name}");
                            }
                        }
                    }
                }
                Some(ResponsesToolChoice::Custom { name, .. }) if needs_namespace(name) => {
                    *name = format!("{DEFAULT_FUNCTION_NAMESPACE}.{name}");
                }
                _ => {}
            }
        }
    }

    if unwrapped_default_namespace {
        for item in &mut lowered_items {
            match item {
                ResponseInputOutputItem::FunctionToolCall { namespace, .. }
                | ResponseInputOutputItem::CustomToolCall { namespace, .. }
                    if namespace.as_deref() == Some(DEFAULT_FUNCTION_NAMESPACE) =>
                {
                    *namespace = None;
                }
                _ => {}
            }
        }
        match &mut request.tool_choice {
            Some(ResponsesToolChoice::Function(choice))
                if choice.namespace.as_deref() == Some(DEFAULT_FUNCTION_NAMESPACE) =>
            {
                choice.namespace = None;
            }
            Some(ResponsesToolChoice::Custom { name, .. }) => {
                if let Some(bare) = name
                    .strip_prefix(DEFAULT_FUNCTION_NAMESPACE)
                    .and_then(|rest| rest.strip_prefix('.'))
                {
                    if !has_literal_custom_choice
                        && unwrapped_custom_names
                            .iter()
                            .any(|unwrapped| unwrapped == bare)
                    {
                        *name = bare.to_owned();
                    }
                }
            }
            _ => {}
        }
    }

    request.input = ResponseInput::Items(lowered_items);
    Ok((kept_indices.len() < original_len).then_some(kept_indices))
}

fn callable_tool_name(tool: &ResponseTool) -> Option<&str> {
    #[cfg(test)]
    count_tool_read();
    match tool {
        ResponseTool::Function(ft) => Some(ft.function.name.as_str()),
        ResponseTool::Custom(ct) => Some(ct.name.as_str()),
        _ => None,
    }
}

fn namespace_member_name(member: &NamespaceTool) -> &str {
    #[cfg(test)]
    count_tool_read();
    match member {
        NamespaceTool::Function(ft) => ft.function.name.as_str(),
        NamespaceTool::Custom(ct) => ct.name.as_str(),
    }
}

fn default_namespace_member_names(tools: &[ResponseTool]) -> impl Iterator<Item = &str> + '_ {
    tools
        .iter()
        .filter_map(|tool| match tool {
            ResponseTool::Namespace(namespace) if namespace.name == DEFAULT_FUNCTION_NAMESPACE => {
                Some(namespace)
            }
            _ => None,
        })
        .flat_map(|namespace| namespace.tools.iter().map(namespace_member_name))
}

fn default_namespace_members_among<'a, 't>(
    tools: &'t [ResponseTool],
    asked: impl Iterator<Item = &'a str>,
) -> HashSet<&'t str> {
    let mut wanted: HashSet<&str> = asked.collect();
    let mut found = HashSet::new();
    let mut members = default_namespace_member_names(tools);
    while wanted.len() > SEARCHED_ALLOWED_NAMES {
        let Some(member) = members.next() else {
            return found;
        };
        if wanted.remove(member) {
            found.insert(member);
        }
    }
    let mut last: Vec<&str> = wanted.into_iter().collect();
    while !last.is_empty() {
        let Some(member) = members.next() else {
            break;
        };
        if let Some(at) = last.iter().position(|name| *name == member) {
            last.swap_remove(at);
            found.insert(member);
        }
    }
    found
}

/// Keep `positions` paired with `dest`. Merge same-named namespaces and let the
/// latest inline declaration replace a duplicate callable in place.
fn push_or_replace_tool(
    dest: &mut Vec<ResponseTool>,
    positions: &mut ToolPositions,
    tool: ResponseTool,
) {
    match tool {
        ResponseTool::Namespace(incoming) => {
            let known = positions.namespaces.get(incoming.name.as_str()).copied();
            let standing = known.and_then(|at| dest.get_mut(at).map(|tool| (at, tool)));
            let (at, existing) = match standing {
                Some((at, ResponseTool::Namespace(existing))) => (at, existing),
                _ => {
                    positions
                        .namespaces
                        .insert(incoming.name.clone(), dest.len());
                    dest.push(ResponseTool::Namespace(incoming));
                    return;
                }
            };
            if existing.description.is_empty() && !incoming.description.is_empty() {
                existing.description = incoming.description;
            }
            if incoming.defer_loading.is_some() {
                existing.defer_loading = incoming.defer_loading;
            }
            let members = positions.members.entry(at).or_insert_with(|| {
                let mut first = HashMap::with_capacity(existing.tools.len());
                for (at, member) in existing.tools.iter().enumerate() {
                    first
                        .entry(namespace_member_name(member).to_owned())
                        .or_insert(at);
                }
                first
            });
            for member in incoming.tools {
                let known = members.get(namespace_member_name(&member)).copied();
                match known.and_then(|at| existing.tools.get_mut(at)) {
                    Some(slot) => *slot = member,
                    None => {
                        members.insert(
                            namespace_member_name(&member).to_owned(),
                            existing.tools.len(),
                        );
                        existing.tools.push(member);
                    }
                }
            }
        }
        incoming => {
            if let Some(name) = callable_tool_name(&incoming) {
                let known = positions.callable.get(name).copied();
                if let Some(slot) = known.and_then(|at| dest.get_mut(at)) {
                    *slot = incoming;
                    return;
                }
                positions.callable.insert(name.to_owned(), dest.len());
            }
            dest.push(incoming);
        }
    }
}

#[derive(Default)]
struct ToolPositions {
    callable: HashMap<String, usize>,
    namespaces: HashMap<String, usize>,
    members: HashMap<usize, HashMap<String, usize>>,
}

impl ToolPositions {
    fn of(tools: &[ResponseTool]) -> Self {
        let mut positions = Self::default();
        for (at, tool) in tools.iter().enumerate() {
            match tool {
                ResponseTool::Namespace(namespace) => {
                    positions
                        .namespaces
                        .entry(namespace.name.clone())
                        .or_insert(at);
                }
                other => {
                    if let Some(name) = callable_tool_name(other) {
                        positions.callable.entry(name.to_owned()).or_insert(at);
                    }
                }
            }
        }
        positions
    }
}

#[cfg(test)]
thread_local! {
    /// Unit tests count this per thread, relying on the harness running each test on its own
    /// thread.
    static TOOLS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_tool_read() {
    TOOLS_READ.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
fn tools_read() -> u64 {
    TOOLS_READ.with(std::cell::Cell::get)
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/responses_compat/tests.rs"]
mod tests;
