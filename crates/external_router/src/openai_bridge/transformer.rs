//! Response transformer for MCP to OpenAI format conversion.

use openai_protocol::responses::{
    CodeInterpreterCallStatus, CodeInterpreterOutput, FileSearchCallStatus, FileSearchResult,
    ImageGenerationCallStatus, McpToolCallError, ResponseOutputItem, WebSearchAction,
    WebSearchCallStatus, WebSearchSource,
};
use tracing::warn;

use super::ResponseFormat;

/// Transform a `ToolExecutionOutput` into a `ResponseOutputItem` for `response_format`.
///
/// `response_format` must be resolved via the session's exposed-name map (e.g.
/// [`super::lookup_tool_format`]): `output.tool_name` is the invoked/exposed name after
/// session-side rewriting, so a registry lookup on `(output.server_key, output.tool_name)` misses
/// disambiguated names like `mcp_<server>_<tool>`.
///
/// On `is_error` only `mcp_call` surfaces the failure (`status: "failed"`, `error: Some(msg)`).
/// The four hosted-builtin variants always emit `status: "completed"`, as OpenAI's native tools
/// do for soft failures such as empty results or rate limits, which many MCP servers report as
/// `isError: true`. The error context stays in the item's content, not in `status`.
pub fn transform_tool_output(
    output: &smg_mcp::ToolExecutionOutput,
    response_format: ResponseFormat,
) -> ResponseOutputItem {
    if output.is_error && response_format == ResponseFormat::Passthrough {
        return failed_mcp_call(output);
    }
    ResponseTransformer::transform(
        &output.output,
        response_format,
        &output.call_id,
        &output.server_label,
        &output.tool_name,
        &output.arguments_str,
    )
}

fn failed_mcp_call(output: &smg_mcp::ToolExecutionOutput) -> ResponseOutputItem {
    // An `is_error` MCP result can leave `error_message` unset with the failure text in
    // `output.output`; fall back to that text before the generic placeholder.
    let err_msg = output
        .error_message
        .clone()
        .filter(|msg| !msg.is_empty())
        .or_else(|| {
            let text = ResponseTransformer::flatten_mcp_output(&output.output);
            (!text.is_empty()).then_some(text)
        })
        .unwrap_or_else(|| "Tool execution failed".to_string());
    ResponseOutputItem::McpCall {
        id: mcp_response_item_id(&output.call_id),
        status: "failed".to_string(),
        approval_request_id: None,
        arguments: output.arguments_str.clone(),
        error: Some(McpToolCallError::execution(err_msg)),
        name: output.tool_name.clone(),
        output: String::new(),
        server_label: output.server_label.clone(),
    }
}

/// Normalize an MCP response item id source into an external `mcp_call.id`.
///
/// The input may be an upstream output item id (`fc_*`), an internal call id
/// (`call_*`), or an already-normalized MCP id (`mcp_*`).
pub fn mcp_response_item_id(source_id: &str) -> String {
    if source_id.starts_with("mcp_") {
        return source_id.to_string();
    }

    if let Some(stripped) = source_id
        .strip_prefix("call_")
        .or_else(|| source_id.strip_prefix("fc_"))
    {
        return format!("mcp_{stripped}");
    }

    format!("mcp_{source_id}")
}

/// Extract non-null `openai_response` objects from embedded MCP text-block payloads.
pub fn extract_embedded_openai_responses(result: &serde_json::Value) -> Vec<serde_json::Value> {
    let text_blocks = result
        .as_array()
        .map(|items| items.as_slice())
        .unwrap_or(&[]);

    let mut openai_responses = Vec::new();

    for item in text_blocks {
        let Some(payload) = parse_text_block_payload(item) else {
            continue;
        };

        let Some(openai_response) = payload.get("openai_response") else {
            continue;
        };

        if !openai_response.is_null() {
            openai_responses.push(openai_response.clone());
        }
    }

    openai_responses
}

/// Fields pulled out of an MCP `image_generation` result for the `image_generation_call` item.
///
/// All fields are `Option<String>` so they serialize as absent (not `null`) when the MCP server
/// did not surface them.
#[derive(Default)]
struct ImageGenerationFields {
    image_b64: Option<String>,
    revised_prompt: Option<String>,
    action: Option<String>,
    background: Option<String>,
    output_format: Option<String>,
    quality: Option<String>,
    size: Option<String>,
}

/// Transforms MCP CallToolResult to OpenAI Responses API output items.
pub struct ResponseTransformer;

impl ResponseTransformer {
    /// Transform an MCP result based on the configured response format.
    pub fn transform(
        result: &serde_json::Value,
        format: ResponseFormat,
        tool_call_id: &str,
        server_label: &str,
        tool_name: &str,
        arguments: &str,
    ) -> ResponseOutputItem {
        match format {
            ResponseFormat::Passthrough => {
                Self::to_mcp_call(result, tool_call_id, server_label, tool_name, arguments)
            }
            ResponseFormat::WebSearchCall => {
                Self::to_web_search_call(result, tool_call_id, arguments)
            }
            ResponseFormat::CodeInterpreterCall => {
                Self::to_code_interpreter_call(result, tool_call_id)
            }
            ResponseFormat::FileSearchCall => Self::to_file_search_call(result, tool_call_id),
            ResponseFormat::ImageGenerationCall => {
                Self::to_image_generation_call(result, tool_call_id)
            }
        }
    }

    fn to_mcp_call(
        result: &serde_json::Value,
        tool_call_id: &str,
        server_label: &str,
        tool_name: &str,
        arguments: &str,
    ) -> ResponseOutputItem {
        ResponseOutputItem::McpCall {
            id: mcp_response_item_id(tool_call_id),
            status: "completed".to_string(),
            approval_request_id: None,
            arguments: arguments.to_string(),
            error: None,
            name: tool_name.to_string(),
            output: Self::flatten_mcp_output(result),
            server_label: server_label.to_string(),
        }
    }

    /// Flatten passthrough MCP results into the plain-string output shape used by OpenAI.
    fn flatten_mcp_output(result: &serde_json::Value) -> String {
        match result {
            serde_json::Value::String(text) => text.clone(),
            _ => {
                let mut text_parts = Vec::new();
                Self::collect_text_parts(result, &mut text_parts);
                if text_parts.is_empty() {
                    result.to_string()
                } else {
                    text_parts.join("\n")
                }
            }
        }
    }

    fn collect_text_parts(value: &serde_json::Value, text_parts: &mut Vec<String>) {
        match value {
            serde_json::Value::Array(items) => {
                for item in items {
                    Self::collect_text_parts(item, text_parts);
                }
            }
            serde_json::Value::Object(obj) => {
                if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                        text_parts.push(text.to_string());
                    }
                    return;
                }

                if obj.get("type").is_none() {
                    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
                        text_parts.push(text.to_string());
                        return;
                    }
                }

                if let Some(message) = obj.get("message").and_then(|v| v.as_str()) {
                    text_parts.push(message.to_string());
                    return;
                }

                if let Some(error) = obj.get("error") {
                    let before = text_parts.len();
                    Self::collect_text_parts(error, text_parts);
                    if text_parts.len() > before {
                        return;
                    }
                }

                if let Some(content) = obj.get("content") {
                    Self::collect_text_parts(content, text_parts);
                }
            }
            _ => {}
        }
    }

    fn to_web_search_call(
        result: &serde_json::Value,
        tool_call_id: &str,
        arguments: &str,
    ) -> ResponseOutputItem {
        let sources = Self::extract_web_sources(result);
        let queries = Self::extract_queries(result);
        let query = Self::extract_query_from_arguments(arguments);

        ResponseOutputItem::WebSearchCall {
            id: format!("ws_{tool_call_id}"),
            status: WebSearchCallStatus::Completed,
            action: WebSearchAction::Search {
                query,
                queries,
                sources,
            },
            // Populated only when the caller asks for `web_search_call.results`
            // via include[]; transformer leaves it unset so default omits the field.
            results: None,
        }
    }

    fn to_code_interpreter_call(
        result: &serde_json::Value,
        tool_call_id: &str,
    ) -> ResponseOutputItem {
        let obj = result.as_object();

        let container_id = obj
            .and_then(|o| o.get("container_id"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        let code = obj
            .and_then(|o| o.get("code"))
            .and_then(|v| v.as_str())
            .map(String::from);

        let outputs = Self::extract_code_outputs(result);

        ResponseOutputItem::CodeInterpreterCall {
            id: format!("ci_{tool_call_id}"),
            status: CodeInterpreterCallStatus::Completed,
            container_id,
            code,
            outputs: (!outputs.is_empty()).then_some(outputs),
        }
    }

    fn to_file_search_call(result: &serde_json::Value, tool_call_id: &str) -> ResponseOutputItem {
        let obj = result.as_object();

        let queries = Self::extract_queries(result);
        let results = Self::extract_file_results(result);

        ResponseOutputItem::FileSearchCall {
            id: format!("fs_{tool_call_id}"),
            status: FileSearchCallStatus::Completed,
            queries: if queries.is_empty() {
                obj.and_then(|o| o.get("query"))
                    .and_then(|v| v.as_str())
                    .map(|q| vec![q.to_string()])
                    .unwrap_or_default()
            } else {
                queries
            },
            results: (!results.is_empty()).then_some(results),
        }
    }

    /// Extracts the image bytes (`result` / `image_base64` / `b64_json`), `revised_prompt` and the
    /// metadata fields (`action`, `background`, `output_format`, `quality`, `size`), also from
    /// embedded `{"openai_response": {...}}` text blocks. Metadata is forwarded verbatim when the
    /// MCP server surfaces it, so cloud passthrough does not drop it.
    fn to_image_generation_call(
        result: &serde_json::Value,
        tool_call_id: &str,
    ) -> ResponseOutputItem {
        let fields = Self::extract_image_generation_fields(result);

        ResponseOutputItem::ImageGenerationCall {
            id: format!("ig_{tool_call_id}"),
            action: fields.action,
            background: fields.background,
            output_format: fields.output_format,
            quality: fields.quality,
            // `result` is non-optional in the spec: an empty string when the MCP server returns no
            // image data. Router wiring is responsible for surfacing an error status when
            // `image_b64` is missing.
            result: fields.image_b64.unwrap_or_default(),
            revised_prompt: fields.revised_prompt,
            size: fields.size,
            status: ImageGenerationCallStatus::Completed,
        }
    }

    fn extract_image_generation_fields(result: &serde_json::Value) -> ImageGenerationFields {
        let mut fields = ImageGenerationFields::default();

        // Fills each still-unset slot from `obj`. Accumulating (instead of returning on the first
        // match) keeps fields an MCP server spreads over several text blocks; the first occurrence
        // wins per slot.
        let mut update_fields = |obj: &serde_json::Map<String, serde_json::Value>| {
            if fields.image_b64.is_none() {
                fields.image_b64 = obj
                    .get("result")
                    .and_then(|v| v.as_str())
                    .or_else(|| obj.get("image_base64").and_then(|v| v.as_str()))
                    .or_else(|| obj.get("b64_json").and_then(|v| v.as_str()))
                    .map(String::from);
            }
            if fields.revised_prompt.is_none() {
                fields.revised_prompt = obj
                    .get("revised_prompt")
                    .and_then(|v| v.as_str())
                    .map(String::from);
            }
            // The five OpenAI-documented `image_generation_call` metadata fields; each is optional
            // and extracted on its own, so a server that surfaces only some (e.g. `size`) is kept.
            if fields.action.is_none() {
                fields.action = obj.get("action").and_then(|v| v.as_str()).map(String::from);
            }
            if fields.background.is_none() {
                fields.background = obj
                    .get("background")
                    .and_then(|v| v.as_str())
                    .map(String::from);
            }
            if fields.output_format.is_none() {
                fields.output_format = obj
                    .get("output_format")
                    .and_then(|v| v.as_str())
                    .map(String::from);
            }
            if fields.quality.is_none() {
                fields.quality = obj
                    .get("quality")
                    .and_then(|v| v.as_str())
                    .map(String::from);
            }
            if fields.size.is_none() {
                fields.size = obj.get("size").and_then(|v| v.as_str()).map(String::from);
            }
        };

        // 1) Direct object fields: { result | image_base64 | b64_json, revised_prompt }
        if let Some(obj) = result.as_object() {
            update_fields(obj);
        }

        // Array of MCP text blocks: `call_result_to_json` serializes a JSON-shaped tool result as
        // `[{"type":"text","text":"{...}"}, ...]`. Two payload shapes are accepted:
        // - `{"openai_response": {"result": ..., "revised_prompt": ...}}`, the convention of
        //   web_search_call and other SMG-authored MCP servers;
        // - top-level `{"result": ..., "revised_prompt": ...}`, as returned by a plain `dict` tool
        //   handler (e.g. FastMCP, see `e2e_test/infra/mock_mcp_server.py`) or by any server that
        //   emits the OpenAI Images API shape.
        // The first occurrence wins per slot, as in `update_fields`.
        if let Some(text_blocks) = result.as_array() {
            for item in text_blocks {
                let Some(payload) = parse_text_block_payload(item) else {
                    continue;
                };
                // First occurrence wins, so the `openai_response` shape keeps priority over the
                // top-level shape when one block carries both.
                if let Some(inner) = payload
                    .get("openai_response")
                    .filter(|value| !value.is_null())
                    .and_then(|value| value.as_object())
                {
                    update_fields(inner);
                }
                if let Some(obj) = payload.as_object() {
                    update_fields(obj);
                }
            }
        }

        fields
    }

    fn extract_web_sources(result: &serde_json::Value) -> Vec<WebSearchSource> {
        let mut sources = Vec::new();

        if result.is_array() {
            for openai_response in extract_embedded_openai_responses(result) {
                let Some(raw_sources) = openai_response.get("sources") else {
                    continue;
                };

                let source_items = raw_sources
                    .as_array()
                    .map(|items| items.as_slice())
                    .unwrap_or_else(|| {
                        warn!("Expected openai_response.sources to be an array");
                        &[]
                    });

                for source_item in source_items {
                    match Self::parse_web_source(source_item) {
                        Some(source) => sources.push(source),
                        None => warn!("Skipping malformed web source item"),
                    }
                }
            }

            if !sources.is_empty() {
                return sources;
            }
        }

        let fallback_items = result
            .as_array()
            .or_else(|| result.as_object()?.get("results")?.as_array())
            .map(|items| items.as_slice())
            .unwrap_or_default();

        for source_item in fallback_items {
            match Self::parse_web_source(source_item) {
                Some(source) => sources.push(source),
                None => warn!("Skipping malformed web source item"),
            }
        }

        sources
    }

    fn parse_web_source(item: &serde_json::Value) -> Option<WebSearchSource> {
        let obj = item.as_object()?;
        let url = obj.get("url").and_then(|v| v.as_str())?;
        let source_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("url");
        Some(WebSearchSource {
            source_type: source_type.to_string(),
            url: url.to_string(),
        })
    }

    fn extract_queries(result: &serde_json::Value) -> Vec<String> {
        let mut queries = Vec::new();

        if let Some(text_blocks) = result.as_array() {
            for item in text_blocks {
                let Some(payload) = parse_text_block_payload(item) else {
                    continue;
                };

                let Some(raw_queries) = payload.get("queries") else {
                    continue;
                };

                let query_items = raw_queries
                    .as_array()
                    .map(|items| items.as_slice())
                    .unwrap_or_else(|| {
                        warn!("Expected queries to be an array");
                        &[]
                    });

                queries.extend(
                    query_items
                        .iter()
                        .filter_map(|query| query.as_str().map(String::from)),
                );
            }

            if !queries.is_empty() {
                return queries;
            }
        }

        result
            .as_object()
            .and_then(|obj| obj.get("queries"))
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|query| query.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or(queries)
    }

    fn extract_query_from_arguments(arguments: &str) -> Option<String> {
        let args_json = serde_json::from_str::<serde_json::Value>(arguments).ok()?;
        args_json
            .as_object()
            .and_then(|obj| obj.get("query"))
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
    }

    fn extract_code_outputs(result: &serde_json::Value) -> Vec<CodeInterpreterOutput> {
        let mut outputs = Vec::new();

        if let Some(obj) = result.as_object() {
            if let Some(logs) = obj.get("logs").and_then(|v| v.as_str()) {
                outputs.push(CodeInterpreterOutput::Logs {
                    logs: logs.to_string(),
                });
            }
            if let Some(stdout) = obj.get("stdout").and_then(|v| v.as_str()) {
                outputs.push(CodeInterpreterOutput::Logs {
                    logs: stdout.to_string(),
                });
            }

            if let Some(image_url) = obj.get("image_url").and_then(|v| v.as_str()) {
                outputs.push(CodeInterpreterOutput::Image {
                    url: image_url.to_string(),
                });
            }

            if let Some(out_array) = obj.get("outputs").and_then(|v| v.as_array()) {
                outputs.extend(out_array.iter().filter_map(|item| {
                    let item_obj = item.as_object()?;
                    match item_obj.get("type").and_then(|v| v.as_str())? {
                        "logs" => item_obj.get("logs").and_then(|v| v.as_str()).map(|logs| {
                            CodeInterpreterOutput::Logs {
                                logs: logs.to_string(),
                            }
                        }),
                        "image" => item_obj.get("url").and_then(|v| v.as_str()).map(|url| {
                            CodeInterpreterOutput::Image {
                                url: url.to_string(),
                            }
                        }),
                        _ => None,
                    }
                }));
            }
        }

        outputs
    }

    fn extract_file_results(result: &serde_json::Value) -> Vec<FileSearchResult> {
        result
            .as_object()
            .and_then(|obj| obj.get("results"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(Self::parse_file_result).collect())
            .unwrap_or_default()
    }

    fn parse_file_result(item: &serde_json::Value) -> Option<FileSearchResult> {
        let obj = item.as_object()?;
        let file_id = obj.get("file_id").and_then(|v| v.as_str())?.to_string();
        let filename = obj.get("filename").and_then(|v| v.as_str())?.to_string();
        let text = obj.get("text").and_then(|v| v.as_str()).map(String::from);
        let score = obj.get("score").and_then(|v| v.as_f64()).map(|f| f as f32);

        Some(FileSearchResult {
            file_id,
            filename,
            text,
            score,
            attributes: None,
        })
    }
}

/// Strip the base64 `result` from an `ImageGenerationCall` item so stored multi-turn context
/// does not balloon with image bytes.
///
/// `result` is required on the wire when the item is freshly emitted, but multi-turn replay
/// references the image by `id` only (`ResponseInputOutputItem::ImageGenerationCall` has
/// `result: Option<String>`). Keeps `id`, `revised_prompt` and `status`; other items are no-ops.
pub fn compact_image_generation_output(item: &mut ResponseOutputItem) {
    if let ResponseOutputItem::ImageGenerationCall { result, .. } = item {
        // Drop the heap buffer; `clear()` would retain (multi-MB) capacity.
        *result = String::new();
    }
}

/// JSON counterpart of [`compact_image_generation_output`] for the storage layer, which holds
/// `serde_json::Value` arrays: compacts every `image_generation_call` item in place and leaves
/// other items untouched.
pub fn compact_image_generation_outputs_json(outputs: &mut [serde_json::Value]) {
    for item in outputs {
        let Some(obj) = item.as_object_mut() else {
            continue;
        };
        if obj.get("type").and_then(|v| v.as_str()) != Some("image_generation_call") {
            continue;
        }
        // Remove, not blank: replay models `result` as `Option<String>` with
        // `skip_serializing_if`, so the id-only reference form needs the field absent; an empty
        // string would still appear on the wire and diverge from the documented replay payload.
        obj.remove("result");
    }
}

fn parse_text_block_payload(item: &serde_json::Value) -> Option<serde_json::Value> {
    let Some(obj) = item.as_object() else {
        warn!("Expected MCP result item to be an object");
        return None;
    };

    if obj.get("type").and_then(|v| v.as_str()) != Some("text") {
        return None;
    }

    let Some(text) = obj.get("text").and_then(|v| v.as_str()) else {
        warn!("MCP text block is missing a text field");
        return None;
    };

    match serde_json::from_str::<serde_json::Value>(text) {
        Ok(payload) => Some(payload),
        Err(error) => {
            warn!("Failed to parse embedded MCP text block payload: {error}");
            None
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/openai_bridge/transformer/tests.rs"]
mod tests;
