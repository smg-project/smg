//! Parser handlers for function calls and reasoning extraction. Both routes follow the gateway's
//! `--parser` choice alone: a request's `X-SMG-Parser` header is not read here. So a route
//! answers as a chat completion without that header does under the same name: where the
//! gateway reads with the Symphony tables (the default), a parser name that a table answers to is
//! read by that table and any other name by the older parser of that name; where it reads with
//! the older parsers (`--parser legacy`), every name is read by its older parser. A text over
//! 4 MiB is left to the older parser of its name, and refused with its size under a name that
//! only a table answers to. Of a text with a call the reasoning route takes the thought alone
//! and hands the rest on for the function-call route to read next: the call as the model wrote
//! it, but for a marker that also opens the thought, which is not shown, and, under a table
//! that frames its messages, the frame of each message.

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

use crate::{
    app_context::AppContext,
    config::ParserChoice,
    routers::grpc::{
        regular::symphony::{asked, handing_on},
        utils::answering_to,
    },
};

/// The size past which the older reasoning parsers, and one older tool-call parser, refuse a
/// whole text: a longer text is left to the older parser of its name.
const WHOLE_TEXT_LIMIT: usize = 4 * 1024 * 1024;

/// The table that reads `text` under the parser name `name`: the one that answers to the name
/// (its own name, or an older parser's whose format it reads), whole; a route cuts it to what
/// it asks of it: without its thought ([`thought_left`]) or without its calls ([`handing_on`]).
/// `None` where the gateway's parser `choice` is the older parsers, for a name no table answers
/// to, and for a text over [`WHOLE_TEXT_LIMIT`]: the route then answers as it did before, by the
/// older parser of that name or with a refusal where that parser's registry does not hold the
/// name ([`refusal_of`]).
fn table_for(choice: ParserChoice, name: &str, text: &str) -> Option<Arc<Format>> {
    if choice != ParserChoice::Symphony || text.len() > WHOLE_TEXT_LIMIT {
        return None;
    }
    answering_to(name).map(|table| table.shared())
}

/// The table without its thought, as the function-call route reads by it: the thought is left
/// in the remaining text for the reasoning route to read, with the markers
/// `Format::without_reasoning` keeps.
fn thought_left(table: Arc<Format>) -> Arc<Format> {
    asked(table, false, true)
}

/// The refusal of `name`, which the older registry of a route does not hold: the size of `text`
/// where only the size kept a table from reading it ([`table_for`]), as `failed`, the size in
/// bytes and the limit, so that a text one byte over the limit is not told its parser's name
/// is unknown; else `unknown` and the name.
fn refusal_of(choice: ParserChoice, name: &str, text: &str, failed: &str, unknown: &str) -> String {
    let sized = choice == ParserChoice::Symphony
        && text.len() > WHOLE_TEXT_LIMIT
        && answering_to(name).is_some();
    if sized {
        let size = text.len();
        format!("{failed}: text of {size} bytes exceeds the maximum of {WHOLE_TEXT_LIMIT}")
    } else {
        format!("{unknown}: {name}")
    }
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
    let delta = Input::Delta {
        token_ids: &[],
        text,
        spans: &[],
    };
    engine.feed(delta, &mut events)?;
    let end = Input::End {
        finish: EngineFinish::Stop,
    };
    engine.feed(end, &mut events)?;
    let plain = !events
        .iter()
        .any(|event| matches!(event, Event::ToolCallStart { .. } | Event::Malformed { .. }));
    Ok(Whole {
        message: adapt::chat::message(0, &events).message,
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
pub async fn parse_function_call(
    ctx: &Arc<AppContext>,
    req: &ParseFunctionCallRequest,
) -> Response {
    let choice = ctx.router_config.parser;
    if let Some(table) = table_for(choice, &req.tool_call_parser, &req.text) {
        let declared = Declared::of(&req.tools);
        return match read_whole(thought_left(table), declared, &req.text) {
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
        };
    }

    let Some(factory) = &ctx.tool_parser_factory else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Tool parser factory not initialized",
        );
    };

    let Some(pooled_parser) = factory.registry().get_pooled_parser(&req.tool_call_parser) else {
        let refusal = refusal_of(
            choice,
            &req.tool_call_parser,
            &req.text,
            "Failed to parse function calls",
            "Unknown tool parser",
        );
        return error_response(StatusCode::BAD_REQUEST, &refusal);
    };

    let parser = pooled_parser.lock().await;
    match parser
        .parse_complete_with_tools(&req.text, &req.tools)
        .await
    {
        Ok((remaining_text, tool_calls)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "remaining_text": remaining_text,
                "tool_calls": tool_calls,
                "success": true
            })),
        )
            .into_response(),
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
pub async fn parse_reasoning(ctx: &Arc<AppContext>, req: &SeparateReasoningRequest) -> Response {
    let choice = ctx.router_config.parser;
    if let Some(table) = table_for(choice, &req.reasoning_parser, &req.text) {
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
        return match read {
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
        };
    }

    let Some(factory) = &ctx.reasoning_parser_factory else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Reasoning parser factory not initialized",
        );
    };

    // Fresh parser per request: non-streaming extraction keeps no state across
    // requests, so avoid serializing on the shared pooled mutex.
    let Some(mut parser) = factory.registry().create_parser(&req.reasoning_parser) else {
        let refusal = refusal_of(
            choice,
            &req.reasoning_parser,
            &req.text,
            "Failed to separate reasoning",
            "Unknown reasoning parser",
        );
        return error_response(StatusCode::BAD_REQUEST, &refusal);
    };

    match parser.detect_and_parse_reasoning(&req.text) {
        Ok(result) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "normal_text": result.normal_text,
                "reasoning_text": result.reasoning_text,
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
