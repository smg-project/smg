//! Parse a complete model response into its declared function calls or reasoning.

use std::sync::Arc;

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::{
    chat::ChatCompletionMessage,
    parser::{ParseFunctionCallRequest, SeparateReasoningRequest},
};
use symphony::{
    adapt, Declared, Engine, EngineFinish, Event, Events, Format, Input, ParseError, Parser,
};
use tracing::error;

use crate::routers::grpc::{
    regular::symphony::{asked, handing_on},
    utils::answering_to,
};

const WHOLE_TEXT_LIMIT: usize = 4 * 1024 * 1024;

fn table_for(name: &str, text: &str, function_calls: bool) -> Result<Arc<Format>, String> {
    let (kind, failed) = if function_calls {
        ("tool", "Failed to parse function calls")
    } else {
        ("reasoning", "Failed to separate reasoning")
    };
    let table = (if function_calls {
        answering_to(name)
    } else {
        symphony::formats::reasoning_table(name)
    })
    .ok_or_else(|| format!("Unknown {kind} parser: {name}"))?;
    if text.len() > WHOLE_TEXT_LIMIT {
        return Err(format!(
            "{failed}: text of {} bytes exceeds the maximum of {WHOLE_TEXT_LIMIT}",
            text.len()
        ));
    }
    Ok(table.shared())
}

/// The table without its thought, as the function-call route reads by it: the thought is left
/// in the remaining text for the reasoning route to read, with the markers
/// `Format::without_reasoning` keeps.
fn thought_left(table: Arc<Format>) -> Arc<Format> {
    asked(table, false, true)
}

/// What a table read of a whole text ([`read_whole`]).
struct Whole {
    /// The thought, the answer and the calls the table read.
    message: ChatCompletionMessage,
    /// Whether the text is a thought and an answer alone: the read told no call and gave no
    /// region up as malformed.
    plain: bool,
}

/// What `format` reads of `text` whole. A route carries no prompt, and a table learns from the
/// prompt where a text begins, so the table names the prompt to replay for the text
/// ([`Format::unprompted`]).
fn read_whole(format: Arc<Format>, declared: Declared, text: &str) -> Result<Whole, ParseError> {
    let prompt = format.unprompted(text);
    let mut engine = Engine::shared(format, declared);
    let mut events = Events::new();
    if !prompt.is_empty() {
        let replay = Input::Prompt {
            token_ids: &[],
            text: &prompt,
        };
        engine.feed(replay, &mut events)?;
    }
    let mut remaining = text;
    while !remaining.is_empty() {
        let (part, tail) = remaining.split_at(remaining.floor_char_boundary(65536));
        engine.feed(
            Input::Delta {
                token_ids: &[],
                text: part,
                spans: &[],
            },
            &mut events,
        )?;
        remaining = tail;
    }
    let end = Input::End {
        finish: EngineFinish::Stop,
    };
    engine.feed(end, &mut events)?;
    let plain = !events
        .iter()
        .any(|event| matches!(event, Event::ToolCallStart { .. } | Event::Malformed { .. }));
    Ok(Whole {
        message: adapt::chat::parsed_message(&events),
        plain,
    })
}

/// Helper to create error responses
fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": message,
            "success": false
        })),
    )
        .into_response()
}

/// Parse function calls from model output text
pub fn parse_function_call(req: &ParseFunctionCallRequest) -> Response {
    let table = match table_for(&req.tool_call_parser, &req.text, true) {
        Ok(table) => table,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let declared = Declared::of(&req.tools);
    match read_whole(thought_left(table), declared, &req.text) {
        Ok(Whole { message, .. }) => {
            let tool_calls: Vec<serde_json::Value> = message
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|call| {
                    serde_json::json!({
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments.unwrap_or_default(),
                        }
                    })
                })
                .collect();
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "remaining_text": message.content.unwrap_or_default(),
                    "tool_calls": tool_calls,
                    "success": true
                })),
            )
                .into_response()
        }
        Err(e) => {
            error!("Failed to parse function calls: {}", e);
            error_response(
                StatusCode::BAD_REQUEST,
                &format!("Failed to parse function calls: {e}"),
            )
        }
    }
}

/// Parse and separate reasoning from normal text
pub fn parse_reasoning(req: &SeparateReasoningRequest) -> Response {
    let table = match table_for(&req.reasoning_parser, &req.text, false) {
        Ok(table) => table,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // The whole table reads the text first, with nothing declared. Where it tells no call
    // and gives no region up as malformed, the text is a thought and an answer, and the
    // route answers both as the table reads them. Where it tells either, the text is read
    // again by the table without its calls (`handing_on`): the call is left in the normal
    // text for the function-call route to read next, and where the table frames its
    // messages the frame of each stays as the model wrote it, so that route tells the
    // answer from each call.
    let whole = read_whole(Arc::clone(&table), Declared::default(), &req.text);
    let read = whole.and_then(|read| {
        if read.plain {
            Ok(read)
        } else {
            read_whole(handing_on(table), Declared::default(), &req.text)
        }
    });
    match read {
        Ok(Whole { message, .. }) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "normal_text": message.content.unwrap_or_default(),
                "reasoning_text": message.reasoning_content.unwrap_or_default(),
                "success": true
            })),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to separate reasoning: {}", e);
            error_response(
                StatusCode::BAD_REQUEST,
                &format!("Failed to separate reasoning: {e}"),
            )
        }
    }
}
