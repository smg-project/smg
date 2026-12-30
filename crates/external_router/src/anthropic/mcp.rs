use std::collections::{hash_map::Entry, HashMap};

use openai_protocol::messages::{
    ContentBlock, CreateMessageRequest, CustomTool, InputContent, InputContentBlock, InputMessage,
    InputSchema, Message, RedactedThinkingBlock, Role, ServerToolUseBlock, StopReason, TextBlock,
    ThinkingBlock, Tool, ToolChoice, ToolReferenceBlock, ToolResultBlock, ToolResultContent,
    ToolResultContentBlock, ToolSearchToolResultBlock, ToolUseBlock, WebSearchToolResultBlock,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use smg_mcp::{McpToolSession, ToolEntry, ToolExecutionInput};
use tracing::{debug, info, warn};

use crate::{
    error,
    mcp_utils::DEFAULT_MAX_ITERATIONS,
    metrics::{metrics_labels, Metrics},
};

/// The model reads this as that call's result and answers again; the loop goes on.
const NOT_EXECUTED_AT_TOOL_CALL_LIMIT: &str =
    "Not executed - the tool call limit of this request was reached";

pub(crate) struct IterationResult {
    pub content_blocks: Vec<ContentBlock>,
    pub tool_use_blocks: Vec<ToolUseBlock>,
    pub stop_reason: Option<StopReason>,
}

impl IterationResult {
    pub(crate) fn take_from(message: &mut Message) -> Self {
        let content_blocks = std::mem::take(&mut message.content);
        let tool_use_blocks = extract_tool_calls(&content_blocks);
        Self {
            content_blocks,
            tool_use_blocks,
            stop_reason: message.stop_reason.clone(),
        }
    }
}

pub(crate) struct ToolLoopContinuation {
    pub mcp_calls: Vec<McpToolCall>,
    pub assistant_blocks: Vec<InputContentBlock>,
    pub tool_result_blocks: Vec<InputContentBlock>,
}

pub(crate) enum ToolLoopAction {
    Done,
    Continue(ToolLoopContinuation),
    Error(String),
}

pub(crate) struct McpToolCall {
    pub original_id: String,
    pub mcp_id: String,
    pub name: String,
    pub server_name: String,
    pub input: Value,
    pub result_content: String,
    pub is_error: bool,
}

/// `calls_run` counts calls run over the request's turns; a call past [`DEFAULT_MAX_ITERATIONS`] is
/// not run and comes back as not executed.
pub(crate) async fn process_iteration(
    result: &IterationResult,
    session: &McpToolSession<'_>,
    model_id: &str,
    calls_run: &mut usize,
) -> ToolLoopAction {
    if result.tool_use_blocks.is_empty() {
        return ToolLoopAction::Done;
    }

    if result.stop_reason != Some(StopReason::ToolUse) {
        let msg = format!(
            "Model returned {} tool_use block(s) but stop_reason is {:?}; tool calls will not be executed",
            result.tool_use_blocks.len(),
            result.stop_reason
        );
        warn!(
            tool_count = result.tool_use_blocks.len(),
            stop_reason = ?result.stop_reason,
            "{}", &msg
        );
        return ToolLoopAction::Error(msg);
    }

    info!(
        tool_count = result.tool_use_blocks.len(),
        "Executing MCP tool calls"
    );

    let (mcp_calls, assistant_blocks, tool_result_blocks) = match execute_mcp_tool_calls(
        &result.content_blocks,
        &result.tool_use_blocks,
        session,
        model_id,
        calls_run,
    )
    .await
    {
        Ok(executed) => executed,
        Err(msg) => return ToolLoopAction::Error(msg),
    };

    ToolLoopAction::Continue(ToolLoopContinuation {
        mcp_calls,
        assistant_blocks,
        tool_result_blocks,
    })
}

pub(crate) fn extract_tool_calls(content: &[ContentBlock]) -> Vec<ToolUseBlock> {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some(ToolUseBlock {
                caller: None,
                toolset_name: None,
                id: id.clone(),
                name: name.clone(),
                input: input.clone(),
                cache_control: None,
            }),
            _ => None,
        })
        .collect()
}

/// Does not filter: `McpServerBinding.allowed_tools` is applied at session creation.
pub(crate) fn inject_mcp_tools_into_request(
    request: &mut CreateMessageRequest,
    session: &McpToolSession<'_>,
) {
    let defer_configs = collect_defer_loading_per_server(request.tools.as_ref());

    request.mcp_servers = None;
    plain_tool_pairs(&mut request.messages);

    let mut tools: Vec<Tool> = request
        .tools
        .take()
        .unwrap_or_default()
        .into_iter()
        .filter(|t| !matches!(t, Tool::McpToolset(_)))
        .collect();

    for entry in session.mcp_tools() {
        let server_label = session.resolve_tool_server_label(entry.tool.name.as_ref());
        let defer_loading = defer_configs
            .get(&server_label)
            .map(|cfg| {
                cfg.per_tool_overrides
                    .get(entry.tool.name.as_ref())
                    .copied()
                    .unwrap_or(cfg.default_defer)
            })
            .unwrap_or(false);

        tools.push(Tool::Custom(convert_tool_entry_to_anthropic_tool(
            entry,
            defer_loading,
        )));
    }

    if !tools.is_empty() {
        request.tools = Some(tools);
        if request.tool_choice.is_none() {
            request.tool_choice = Some(ToolChoice::Auto {
                disable_parallel_tool_use: None,
            });
        }
    }
}

pub(crate) fn has_foreign_toolsets(request: &CreateMessageRequest) -> bool {
    request
        .tools
        .iter()
        .flatten()
        .any(|tool| matches!(tool, Tool::BuiltinToolset(_)))
        || request.messages.iter().any(|message| {
            let InputContent::Blocks(blocks) = &message.content else {
                return false;
            };
            blocks.iter().any(|block| {
                matches!(
                    block,
                    InputContentBlock::ToolAddition(_) | InputContentBlock::ToolRemoval(_)
                )
            })
        })
}

/// Rewrites replayed mcp_tool_use/mcp_tool_result blocks into plain tool_use/tool_result pairs: the
/// upstream runs no MCP and refuses a result inside an assistant turn.
fn plain_tool_pairs(messages: &mut Vec<InputMessage>) {
    if !messages.iter().any(carries_mcp_block) {
        return;
    }
    let mut plain = Vec::with_capacity(messages.len() + 2);
    for message in messages.drain(..) {
        match message.content {
            InputContent::Blocks(blocks) if blocks.iter().any(is_mcp_block) => {
                let mut blocks = blocks;
                blocks.retain(|block| !matches!(block, InputContentBlock::McpToolListing(_)));
                if blocks.is_empty()
                    && message
                        .output_config
                        .as_ref()
                        .is_none_or(|cfg| cfg.effort.is_none())
                {
                    continue;
                }
                if matches!(message.role, Role::Assistant) {
                    split_assistant_turn(blocks, &mut plain);
                } else {
                    plain.push(InputMessage {
                        output_config: message.output_config,
                        clear_at: message.clear_at,
                        role: message.role,
                        content: InputContent::Blocks(
                            blocks.into_iter().map(plain_block).collect(),
                        ),
                    });
                }
            }
            content => plain.push(InputMessage {
                output_config: message.output_config,
                clear_at: message.clear_at,
                role: message.role,
                content,
            }),
        }
    }
    *messages = plain;
}

fn is_mcp_block(block: &InputContentBlock) -> bool {
    matches!(
        block,
        InputContentBlock::McpToolUse(_)
            | InputContentBlock::McpToolResult(_)
            | InputContentBlock::McpToolListing(_)
    )
}

fn carries_mcp_block(message: &InputMessage) -> bool {
    match &message.content {
        InputContent::Blocks(blocks) => blocks.iter().any(is_mcp_block),
        InputContent::String(_) => false,
    }
}

fn plain_block(block: InputContentBlock) -> InputContentBlock {
    match block {
        InputContentBlock::McpToolUse(mcp) => InputContentBlock::ToolUse(ToolUseBlock {
            caller: None,
            toolset_name: None,
            id: mcp.id,
            name: mcp.name,
            input: mcp.input,
            cache_control: mcp.cache_control,
        }),
        InputContentBlock::McpToolResult(mcp) => InputContentBlock::ToolResult(ToolResultBlock {
            status: None,
            toolset_name: None,
            tool_use_id: mcp.tool_use_id,
            content: mcp.content,
            is_error: mcp.is_error,
            cache_control: mcp.cache_control,
        }),
        block => block,
    }
}

fn split_assistant_turn(blocks: Vec<InputContentBlock>, out: &mut Vec<InputMessage>) {
    let turn = |role: Role, blocks: Vec<InputContentBlock>| InputMessage {
        output_config: None,
        clear_at: None,
        role,
        content: InputContent::Blocks(blocks),
    };
    let mut assistant = Vec::new();
    let mut results = Vec::new();
    for block in blocks.into_iter().map(plain_block) {
        match block {
            InputContentBlock::ToolResult(_) => results.push(block),
            InputContentBlock::ToolUse(_) => assistant.push(block),
            _ => {
                if !results.is_empty() {
                    if !assistant.is_empty() {
                        out.push(turn(Role::Assistant, std::mem::take(&mut assistant)));
                    }
                    out.push(turn(Role::User, std::mem::take(&mut results)));
                }
                assistant.push(block);
            }
        }
    }
    if !assistant.is_empty() {
        out.push(turn(Role::Assistant, assistant));
    }
    if !results.is_empty() {
        out.push(turn(Role::User, results));
    }
}

async fn execute_mcp_tool_calls(
    content: &[ContentBlock],
    tool_calls: &[ToolUseBlock],
    session: &McpToolSession<'_>,
    model_id: &str,
    calls_run: &mut usize,
) -> Result<
    (
        Vec<McpToolCall>,
        Vec<InputContentBlock>,
        Vec<InputContentBlock>,
    ),
    String,
> {
    // Built first: an answer the next round cannot carry stops the loop before any tool runs.
    let assistant_content_blocks = build_assistant_content_blocks(content)?;

    let mut mcp_calls = Vec::new();
    let mut tool_result_blocks: Vec<InputContentBlock> = Vec::new();

    for tool_call in tool_calls {
        let server_name = session.resolve_tool_server_label(&tool_call.name);

        let (result_content, is_error) = if *calls_run < DEFAULT_MAX_ITERATIONS {
            *calls_run += 1;
            debug!(
                tool = %tool_call.name,
                server = %server_name,
                "Executing MCP tool call"
            );

            let input = ToolExecutionInput {
                call_id: tool_call.id.clone(),
                tool_name: tool_call.name.clone(),
                arguments: tool_call.input.clone(),
            };

            let output = session.execute_tool(input).await;

            Metrics::record_mcp_tool_duration(model_id, &output.tool_name, output.duration);
            Metrics::record_mcp_tool_call(
                model_id,
                &output.tool_name,
                if output.is_error {
                    metrics_labels::RESULT_ERROR
                } else {
                    metrics_labels::RESULT_SUCCESS
                },
            );

            if output.is_error {
                warn!(
                    tool = error::shown(&tool_call.name),
                    error_bytes = output.error_message.as_ref().map(String::len),
                    "MCP tool execution failed"
                );
                debug!(
                    tool = %tool_call.name,
                    error = output.error_message.as_deref(),
                    "MCP tool error text"
                );
            }
            (extract_output_from_value(&output.output), output.is_error)
        } else {
            debug!(tool = %tool_call.name, "MCP tool call past the call limit not executed");
            (NOT_EXECUTED_AT_TOOL_CALL_LIMIT.to_string(), true)
        };

        let mcp_id = format!("mcptoolu_{}", tool_call.id.trim_start_matches("toolu_"));

        mcp_calls.push(McpToolCall {
            original_id: tool_call.id.clone(),
            mcp_id: mcp_id.clone(),
            name: tool_call.name.clone(),
            server_name,
            input: tool_call.input.clone(),
            result_content: result_content.clone(),
            is_error,
        });

        tool_result_blocks.push(InputContentBlock::ToolResult(ToolResultBlock {
            status: None,
            toolset_name: None,
            tool_use_id: tool_call.id.clone(),
            content: Some(ToolResultContent::String(result_content)),
            is_error: is_error.then_some(true),
            cache_control: None,
        }));
    }

    Ok((mcp_calls, assistant_content_blocks, tool_result_blocks))
}

/// Order: prior iteration blocks with ToolUse replaced by its MCP pair, then MCP pairs for
/// uncovered calls, then the final message's blocks with covered ToolUse skipped.
pub(crate) fn rebuild_response_with_mcp_blocks(
    mut message: Message,
    mcp_calls: &[McpToolCall],
    prior_content_blocks: &[ContentBlock],
) -> Message {
    let call_lookup: HashMap<&str, &McpToolCall> = mcp_calls
        .iter()
        .map(|c| (c.original_id.as_str(), c))
        .collect();

    let mut new_content: Vec<ContentBlock> = Vec::new();

    for block in prior_content_blocks {
        match block {
            ContentBlock::ToolUse { id, .. } if call_lookup.contains_key(id.as_str()) => {
                let call = call_lookup[id.as_str()];
                push_mcp_blocks(&mut new_content, call);
            }
            _ => new_content.push(block.clone()),
        }
    }

    for call in mcp_calls {
        if !prior_content_blocks
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolUse { id, .. } if id == &call.original_id))
        {
            push_mcp_blocks(&mut new_content, call);
        }
    }

    for block in std::mem::take(&mut message.content) {
        match &block {
            ContentBlock::ToolUse { id, .. } if call_lookup.contains_key(id.as_str()) => {
                continue;
            }
            _ => new_content.push(block),
        }
    }

    message.content = new_content;
    message
}

/// `None` means all tools are allowed for that server.
pub(crate) fn collect_allowed_tools_per_server(
    tools: Option<&Vec<Tool>>,
) -> HashMap<String, Option<Vec<String>>> {
    let Some(tools) = tools else {
        return HashMap::new();
    };

    let mut result: HashMap<String, Option<Vec<String>>> = HashMap::new();

    for tool in tools {
        let Tool::McpToolset(toolset) = tool else {
            continue;
        };

        let default_enabled = toolset
            .default_config
            .as_ref()
            .and_then(|c| c.enabled)
            .unwrap_or(true);

        let allowed = match &toolset.configs {
            Some(configs) => {
                let names: Vec<String> = configs
                    .iter()
                    .filter(|(_, config)| config.enabled.unwrap_or(default_enabled))
                    .map(|(name, _)| name.clone())
                    .collect();
                Some(names)
            }
            None if default_enabled => None,
            None => Some(Vec::new()),
        };

        if result.contains_key(&toolset.mcp_server_name) {
            warn!(
                server_name = %toolset.mcp_server_name,
                "Duplicate mcp_toolset for the same server; keeping first entry"
            );
            continue;
        }
        result.insert(toolset.mcp_server_name.clone(), allowed);
    }

    result
}

pub(crate) struct DeferConfig {
    pub default_defer: bool,
    pub per_tool_overrides: HashMap<String, bool>,
}

pub(crate) fn collect_defer_loading_per_server(
    tools: Option<&Vec<Tool>>,
) -> HashMap<String, DeferConfig> {
    let Some(tools) = tools else {
        return HashMap::new();
    };

    let mut result: HashMap<String, DeferConfig> = HashMap::new();

    for tool in tools {
        let Tool::McpToolset(toolset) = tool else {
            continue;
        };

        let default_defer = toolset
            .default_config
            .as_ref()
            .and_then(|c| c.defer_loading)
            .unwrap_or(false);

        let per_tool_overrides = toolset
            .configs
            .as_ref()
            .map(|configs| {
                configs
                    .iter()
                    .filter_map(|(name, config)| config.defer_loading.map(|dl| (name.clone(), dl)))
                    .collect()
            })
            .unwrap_or_default();

        // First entry wins (same as collect_allowed_tools_per_server)
        if let Entry::Vacant(entry) = result.entry(toolset.mcp_server_name.clone()) {
            entry.insert(DeferConfig {
                default_defer,
                per_tool_overrides,
            });
        }
    }

    result
}

fn convert_tool_entry_to_anthropic_tool(entry: &ToolEntry, defer_loading: bool) -> CustomTool {
    let schema_map = (*entry.tool.input_schema).clone();
    let schema_type = schema_map
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("object")
        .to_string();

    let properties = schema_map
        .get("properties")
        .and_then(|v| v.as_object())
        .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect());

    let required = schema_map
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        });

    let additional: Map<String, Value> = schema_map
        .into_iter()
        .filter(|(k, _)| k != "type" && k != "properties" && k != "required")
        .collect();

    let input_schema = InputSchema {
        schema_type,
        properties,
        required,
        additional,
    };

    CustomTool {
        name: entry.tool.name.to_string(),
        tool_type: None,
        description: entry.tool.description.as_ref().map(|d| d.to_string()),
        input_schema,
        defer_loading: defer_loading.then_some(true),
        cache_control: None,
        extra: Default::default(),
    }
}

/// A block the request cannot carry is an error, so the loop stops before running a tool rather
/// than send the upstream an incomplete history.
fn build_assistant_content_blocks(
    content: &[ContentBlock],
) -> Result<Vec<InputContentBlock>, String> {
    let mut blocks = Vec::new();
    for block in content {
        match block {
            ContentBlock::Text { text, citations } => {
                blocks.push(InputContentBlock::Text(TextBlock {
                    text: text.clone(),
                    cache_control: None,
                    citations: citations.clone(),
                }));
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                blocks.push(InputContentBlock::ToolUse(ToolUseBlock {
                    caller: None,
                    toolset_name: None,
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    cache_control: None,
                }));
            }
            ContentBlock::Thinking {
                thinking,
                signature,
            } => {
                blocks.push(InputContentBlock::Thinking(ThinkingBlock {
                    thinking: thinking.clone(),
                    signature: signature.clone(),
                }));
            }
            ContentBlock::RedactedThinking { data } => {
                blocks.push(InputContentBlock::RedactedThinking(RedactedThinkingBlock {
                    data: data.clone(),
                }));
            }
            ContentBlock::ServerToolUse { id, name, input } => {
                blocks.push(InputContentBlock::ServerToolUse(ServerToolUseBlock {
                    caller: None,
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    cache_control: None,
                }));
            }
            ContentBlock::WebSearchToolResult {
                tool_use_id,
                content,
            } => {
                blocks.push(InputContentBlock::WebSearchToolResult(
                    WebSearchToolResultBlock {
                        caller: None,
                        tool_use_id: tool_use_id.clone(),
                        content: content.clone(),
                        cache_control: None,
                    },
                ));
            }
            ContentBlock::ToolSearchToolResult {
                tool_use_id,
                content,
            } => {
                blocks.push(InputContentBlock::ToolSearchToolResult(
                    ToolSearchToolResultBlock {
                        tool_use_id: tool_use_id.clone(),
                        content: content.clone(),
                        cache_control: None,
                    },
                ));
            }
            ContentBlock::ToolReference {
                tool_name,
                description,
            } => {
                blocks.push(InputContentBlock::ToolReference(ToolReferenceBlock {
                    block_type: "tool_reference".to_string(),
                    tool_name: tool_name.clone(),
                    description: description.clone(),
                    cache_control: None,
                }));
            }
            // MCP blocks are handled separately by rebuild_response_with_mcp_blocks
            ContentBlock::McpToolUse { .. } | ContentBlock::McpToolResult { .. } => {}
            ContentBlock::Other(block) => match InputContentBlock::deserialize(block) {
                Ok(block) => blocks.push(block),
                Err(e) => {
                    let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                    debug!(error = %e, "Deserialization error text");
                    warn!(
                        block_type = error::shown(block_type),
                        "an answer block the next round cannot carry"
                    );
                    return Err(format!(
                        "The answer holds a '{block_type}' block, which the MCP loop cannot carry into its next round; tool calls will not be executed"
                    ));
                }
            },
        }
    }
    Ok(blocks)
}

fn push_mcp_blocks(content: &mut Vec<ContentBlock>, call: &McpToolCall) {
    content.push(ContentBlock::McpToolUse {
        id: call.mcp_id.clone(),
        name: call.name.clone(),
        server_name: call.server_name.clone(),
        input: call.input.clone(),
    });
    content.push(ContentBlock::McpToolResult {
        tool_use_id: call.mcp_id.clone(),
        content: Some(ToolResultContent::Blocks(vec![
            ToolResultContentBlock::Text(TextBlock {
                text: call.result_content.clone(),
                cache_control: None,
                citations: None,
            }),
        ])),
        is_error: Some(call.is_error),
    });
}

fn extract_output_from_value(output: &Value) -> String {
    if let Some(text) = output.as_str() {
        text.to_string()
    } else if let Some(arr) = output.as_array() {
        arr.iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        output.to_string()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/anthropic/mcp/tests.rs"]
mod tests;
