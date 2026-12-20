//! The mock's Responses API: its routes, and the response ids it keeps per
//! port between calls.

use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    sync::{Arc, Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{Json, Path, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
};
use futures_util::stream::{self, StreamExt};
use serde_json::json;
use tokio::sync::RwLock;
use uuid::Uuid;

use super::{should_fail, MockWorkerConfig};

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn ask for two tools, each call streamed whole before the
/// next opens, the way the public API streams a turn of parallel calls.
const TWO_CALL_TURN: &str = "ask for two tools in one turn";

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn close its call with no argument delta and no done
/// event: the closing item alone carries the arguments.
const NO_DELTA_TURN: &str = "close the call with no argument delta";

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn interleave two calls: the second call's item opens and
/// its arguments begin before the first call closes, and the second call
/// closes behind the first.
const INTERLEAVED_TURN: &str = "interleave two calls in one turn";

/// A Responses request whose `instructions` hold this text gets the
/// interleaved turn with its second call left as it began: the turn ends in
/// order, and no event ends that call's arguments or closes its item.
const UNCLOSED_CALL_TURN: &str = "never close the second call";

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn close its two calls in the reverse of the order it
/// opened them: the second call is streamed whole behind the first call's
/// opened item, and the first call's arguments follow.
const REVERSED_TURN: &str = "close the second call first";

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn open a second call behind its first call's closing
/// item and never close it: the turn ends in order.
const LATE_UNCLOSED_CALL_TURN: &str = "open a second call late and leave it open";

/// A Responses request whose `instructions` hold this text makes the mock's
/// streamed tool turn call `lookup_order`, a function no mock MCP server
/// exposes: a request that declares that function itself is the one to run
/// the call. The turn's terminal event lists the call's closed item, as the
/// public API lists a turn's items.
const REQUEST_FUNCTION_TURN: &str = "call the function the request declares";

fn instructions_hold(payload: &serde_json::Value, text: &str) -> bool {
    payload
        .get("instructions")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|held| held.contains(text))
}

/// The second call of a two-call turn: its item opened at output index 1,
/// its arguments in two deltas, its item closed. The two events that open
/// the call stand first: an interleaved turn closes its first call between
/// them and the rest.
fn second_function_call_events() -> Vec<Result<Event, Infallible>> {
    let call_id = format!("call_{}", &Uuid::now_v7().simple().to_string()[..24]);
    let item_id = format!("fc_{}", Uuid::now_v7().simple());
    let arguments = "{\"query\":\"a second search\"}";
    let (begun, rest) = arguments.split_at(arguments.len() / 2);
    let event = |name: &str, data: serde_json::Value| {
        Ok(Event::default().event(name).data(data.to_string()))
    };
    let delta = |part: &str| {
        event(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": item_id,
                "delta": part
            }),
        )
    };
    vec![
        event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "brave_web_search",
                    "arguments": "",
                    "status": "in_progress"
                }
            }),
        ),
        delta(begun),
        delta(rest),
        event(
            "response.function_call_arguments.done",
            json!({
                "type": "response.function_call_arguments.done",
                "output_index": 1,
                "item_id": item_id
            }),
        ),
        event(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": 1,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "brave_web_search",
                    "arguments": arguments,
                    "status": "completed"
                }
            }),
        ),
    ]
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub(super) async fn responses_handler(
    State(config): State<Arc<RwLock<MockWorkerConfig>>>,
    Json(payload): Json<serde_json::Value>,
) -> Response {
    let config = config.read().await;

    if should_fail(&config) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": "Random failure for testing",
                    "type": "internal_error",
                    "code": "internal_error"
                }
            })),
        )
            .into_response();
    }

    if config.response_delay_ms > 0 {
        tokio::time::sleep(tokio::time::Duration::from_millis(config.response_delay_ms)).await;
    }

    let is_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;

    let background_id = store_background_response(config.port, &payload);

    if is_stream {
        let request_id = background_id.unwrap_or_else(|| format!("resp-{}", Uuid::now_v7()));

        // Check if this is an MCP tool call scenario
        let has_tools = payload
            .get("tools")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter().any(|tool| {
                    tool.get("type")
                        .and_then(|t| t.as_str())
                        .map(|t| t == "function")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        let has_function_output = payload
            .get("input")
            .and_then(|v| v.as_array())
            .map(|items| {
                items.iter().any(|item| {
                    item.get("type")
                        .and_then(|t| t.as_str())
                        .map(|t| t == "function_call_output")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        let has_prior_tool_context = has_function_output;

        if has_tools && !has_prior_tool_context {
            // First turn: emit streaming tool call events using OpenAI-style function_call ids
            let call_id = format!("call_{}", &Uuid::now_v7().simple().to_string()[..24]);
            let item_id = format!("fc_{}", Uuid::now_v7().simple());
            let rid = request_id.clone();
            let call_name = if instructions_hold(&payload, REQUEST_FUNCTION_TURN) {
                "lookup_order"
            } else {
                "brave_web_search"
            };

            let mut events = vec![
                // response.created
                Ok::<_, Infallible>(
                    Event::default().event("response.created").data(
                        json!({
                            "type": "response.created",
                            "response": {
                                "id": rid.clone(),
                                "object": "response",
                                "created_at": timestamp,
                                "model": "mock-model",
                                "status": "in_progress"
                            }
                        })
                        .to_string(),
                    ),
                ),
                // response.in_progress
                Ok(Event::default().event("response.in_progress").data(
                    json!({
                        "type": "response.in_progress",
                        "response": {
                            "id": rid.clone(),
                            "object": "response",
                            "created_at": timestamp,
                            "model": "mock-model",
                            "status": "in_progress"
                        }
                    })
                    .to_string(),
                )),
                // response.output_item.added with function_call
                Ok(Event::default().event("response.output_item.added").data(
                    json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "id": item_id.clone(),
                            "type": "function_call",
                            "call_id": call_id.clone(),
                            "name": call_name,
                            "arguments": "",
                            "status": "in_progress"
                        }
                    })
                    .to_string(),
                )),
                // response.function_call_arguments.delta events
                Ok(Event::default()
                    .event("response.function_call_arguments.delta")
                    .data(
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "output_index": 0,
                            "item_id": item_id.clone(),
                            "delta": "{\"query\""
                        })
                        .to_string(),
                    )),
                Ok(Event::default()
                    .event("response.function_call_arguments.delta")
                    .data(
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "output_index": 0,
                            "item_id": item_id.clone(),
                            "delta": ":\"SGLang"
                        })
                        .to_string(),
                    )),
                Ok(Event::default()
                    .event("response.function_call_arguments.delta")
                    .data(
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "output_index": 0,
                            "item_id": item_id.clone(),
                            "delta": " router MCP"
                        })
                        .to_string(),
                    )),
                Ok(Event::default()
                    .event("response.function_call_arguments.delta")
                    .data(
                        json!({
                            "type": "response.function_call_arguments.delta",
                            "output_index": 0,
                            "item_id": item_id.clone(),
                            "delta": " integration\"}"
                        })
                        .to_string(),
                    )),
                // response.function_call_arguments.done
                Ok(Event::default()
                    .event("response.function_call_arguments.done")
                    .data(
                        json!({
                            "type": "response.function_call_arguments.done",
                            "output_index": 0,
                            "item_id": item_id.clone()
                        })
                        .to_string(),
                    )),
                // response.output_item.done
                Ok(Event::default().event("response.output_item.done").data(
                    json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "id": item_id.clone(),
                            "type": "function_call",
                            "call_id": call_id.clone(),
                            "name": call_name,
                            "arguments": "{\"query\":\"SGLang router MCP integration\"}",
                            "status": "completed"
                        }
                    })
                    .to_string(),
                )),
                // response.completed
                Ok(Event::default().event("response.completed").data(
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": rid,
                            "object": "response",
                            "created_at": timestamp,
                            "model": "mock-model",
                            "status": "completed"
                        }
                    })
                    .to_string(),
                )),
                // [DONE]
                Ok(Event::default().data("[DONE]")),
            ];
            if instructions_hold(&payload, REQUEST_FUNCTION_TURN) {
                // In place of the bare `response.completed` event.
                let at = events.len() - 2;
                events[at] = Ok(Event::default().event("response.completed").data(
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": rid,
                            "object": "response",
                            "created_at": timestamp,
                            "model": "mock-model",
                            "status": "completed",
                            "output": [{
                                "id": item_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": call_name,
                                "arguments": "{\"query\":\"SGLang router MCP integration\"}",
                                "status": "completed"
                            }]
                        }
                    })
                    .to_string(),
                ));
            }
            if instructions_hold(&payload, NO_DELTA_TURN) {
                // The four argument deltas and their done event stand
                // behind the three events that open the response and the
                // call's item.
                events.drain(3..8);
            }
            if instructions_hold(&payload, TWO_CALL_TURN) {
                // Before `response.completed` and `[DONE]`.
                let at = events.len() - 2;
                events.splice(at..at, second_function_call_events());
            }
            let unclosed = instructions_hold(&payload, UNCLOSED_CALL_TURN);
            if unclosed || instructions_hold(&payload, INTERLEAVED_TURN) {
                let mut opening = second_function_call_events();
                let closing = opening.split_off(2);
                if !unclosed {
                    // Before `response.completed` and `[DONE]`.
                    let at = events.len() - 2;
                    events.splice(at..at, closing);
                }
                // Behind the three events that open the response and the
                // first call's item.
                events.splice(3..3, opening);
            }
            if instructions_hold(&payload, REVERSED_TURN) {
                // At the same place: the second call whole.
                events.splice(3..3, second_function_call_events());
            }
            if instructions_hold(&payload, LATE_UNCLOSED_CALL_TURN) {
                // Before `response.completed` and `[DONE]`: the two events
                // that open the second call, and none that closes it.
                let mut opening = second_function_call_events();
                opening.truncate(2);
                let at = events.len() - 2;
                events.splice(at..at, opening);
            }

            let stream = stream::iter(events);
            Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response()
        } else if has_tools && has_prior_tool_context {
            // Resume turn: emit streaming text response
            let rid = request_id.clone();
            let msg_id = format!("msg_{}", &Uuid::now_v7().simple().to_string()[..24]);

            let events = vec![
                // response.created
                Ok::<_, Infallible>(
                    Event::default().event("response.created").data(
                        json!({
                            "type": "response.created",
                            "response": {
                                "id": rid.clone(),
                                "object": "response",
                                "created_at": timestamp,
                                "model": "mock-model",
                                "status": "in_progress"
                            }
                        })
                        .to_string(),
                    ),
                ),
                // response.in_progress
                Ok(Event::default().event("response.in_progress").data(
                    json!({
                        "type": "response.in_progress",
                        "response": {
                            "id": rid.clone(),
                            "object": "response",
                            "created_at": timestamp,
                            "model": "mock-model",
                            "status": "in_progress"
                        }
                    })
                    .to_string(),
                )),
                // response.output_item.added with message
                Ok(Event::default().event("response.output_item.added").data(
                    json!({
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {
                            "id": msg_id.clone(),
                            "type": "message",
                            "role": "assistant",
                            "content": []
                        }
                    })
                    .to_string(),
                )),
                // response.content_part.added
                Ok(Event::default().event("response.content_part.added").data(
                    json!({
                        "type": "response.content_part.added",
                        "output_index": 0,
                        "item_id": msg_id.clone(),
                        "part": {
                            "type": "output_text",
                            "text": ""
                        }
                    })
                    .to_string(),
                )),
                // response.output_text.delta events
                Ok(Event::default().event("response.output_text.delta").data(
                    json!({
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Tool result"
                    })
                    .to_string(),
                )),
                Ok(Event::default().event("response.output_text.delta").data(
                    json!({
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": " consumed;"
                    })
                    .to_string(),
                )),
                Ok(Event::default().event("response.output_text.delta").data(
                    json!({
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": " here is the final answer."
                    })
                    .to_string(),
                )),
                // response.output_text.done
                Ok(Event::default().event("response.output_text.done").data(
                    json!({
                        "type": "response.output_text.done",
                        "output_index": 0,
                        "content_index": 0,
                        "text": "Tool result consumed; here is the final answer."
                    })
                    .to_string(),
                )),
                // response.output_item.done
                Ok(Event::default().event("response.output_item.done").data(
                    json!({
                        "type": "response.output_item.done",
                        "output_index": 0,
                        "item": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [{
                                "type": "output_text",
                                "text": "Tool result consumed; here is the final answer."
                            }]
                        }
                    })
                    .to_string(),
                )),
                // response.completed
                Ok(Event::default().event("response.completed").data(
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": rid,
                            "object": "response",
                            "created_at": timestamp,
                            "model": "mock-model",
                            "status": "completed",
                            "usage": {
                                "input_tokens": 12,
                                "output_tokens": 7,
                                "total_tokens": 19
                            }
                        }
                    })
                    .to_string(),
                )),
                // [DONE]
                Ok(Event::default().data("[DONE]")),
            ];

            let stream = stream::iter(events);
            Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response()
        } else {
            // Default streaming response
            let stream = stream::once(async move {
                let chunk = json!({
                    "id": request_id,
                    "object": "response",
                    "created_at": timestamp,
                    "model": "mock-model",
                    "status": "in_progress",
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": "This is a mock responses streamed output."
                        }]
                    }]
                });
                Ok::<_, Infallible>(Event::default().data(chunk.to_string()))
            })
            .chain(stream::once(async { Ok(Event::default().data("[DONE]")) }));

            Sse::new(stream)
                .keep_alive(KeepAlive::default())
                .into_response()
        }
    } else if let Some(rid) = background_id {
        Json(json!({
            "id": rid,
            "object": "response",
            "created_at": timestamp,
            "model": "mock-model",
            "output": [],
            "status": "queued",
            "usage": null
        }))
        .into_response()
    } else {
        // If tools are provided and this is the first call (no previous_response_id),
        // emit a single function_call to trigger the router's MCP flow.
        let has_tools = payload
            .get("tools")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter().any(|tool| {
                    tool.get("type")
                        .and_then(|t| t.as_str())
                        .map(|t| t == "function")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        let has_function_output = payload
            .get("input")
            .and_then(|v| v.as_array())
            .map(|items| {
                items.iter().any(|item| {
                    item.get("type")
                        .and_then(|t| t.as_str())
                        .map(|t| t == "function_call_output")
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        let has_prior_tool_context = has_function_output;

        if has_tools && !has_prior_tool_context {
            let rid = format!("resp-{}", Uuid::now_v7());
            let call_id = format!("call_{}", &Uuid::now_v7().simple().to_string()[..24]);
            let item_id = format!("fc_{}", Uuid::now_v7().simple());
            Json(json!({
                "id": rid,
                "object": "response",
                "created_at": timestamp,
                "model": "mock-model",
                "output": [{
                    "type": "function_call",
                    "id": item_id,
                    "call_id": call_id,
                    "name": "brave_web_search",
                    "arguments": "{\"query\":\"SGLang router MCP integration\"}",
                    "status": "in_progress"
                }],
                "status": "in_progress",
                "usage": null
            }))
            .into_response()
        } else if has_tools && has_prior_tool_context {
            Json(json!({
                "id": format!("resp-{}", Uuid::now_v7()),
                "object": "response",
                "created_at": timestamp,
                "model": "mock-model",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "Tool result consumed; here is the final answer."
                    }]
                }],
                "status": "completed",
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 7,
                    "total_tokens": 19
                }
            }))
            .into_response()
        } else {
            Json(json!({
                "id": format!("resp-{}", Uuid::now_v7()),
                "object": "response",
                "created_at": timestamp,
                "model": "mock-model",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "This is a mock responses output."
                    }]
                }],
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15
                }
            }))
            .into_response()
        }
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub(super) async fn responses_get_handler(
    State(config): State<Arc<RwLock<MockWorkerConfig>>>,
    Path(response_id): Path<String>,
) -> Response {
    let config = config.read().await;
    if should_fail(&config) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "Random failure for testing" })),
        )
            .into_response();
    }
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    // Only return 200 if this worker "stores" the response id
    if response_exists_for_port(config.port, &response_id) {
        Json(json!({
            "id": response_id,
            "object": "response",
            "created_at": timestamp,
            "model": "mock-model",
            "output": [],
            "status": "completed",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }
        }))
        .into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub(super) async fn responses_cancel_handler(
    State(config): State<Arc<RwLock<MockWorkerConfig>>>,
    Path(response_id): Path<String>,
) -> Response {
    let config = config.read().await;
    if should_fail(&config) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": "Random failure for testing" })),
        )
            .into_response();
    }
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    if response_exists_for_port(config.port, &response_id) {
        Json(json!({
            "id": response_id,
            "object": "response",
            "created_at": timestamp,
            "model": "mock-model",
            "output": [],
            "status": "cancelled",
            "usage": null
        }))
        .into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

// --- Simple in-memory response store per worker port (for tests) ---
static RESP_STORE: OnceLock<Mutex<HashMap<u16, HashSet<String>>>> = OnceLock::new();

fn get_store() -> &'static Mutex<HashMap<u16, HashSet<String>>> {
    RESP_STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn store_response_for_port(port: u16, response_id: &str) {
    let mut map = get_store().lock().unwrap();
    map.entry(port).or_default().insert(response_id.to_string());
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn response_exists_for_port(port: u16, response_id: &str) -> bool {
    let map = get_store().lock().unwrap();
    map.get(&port)
        .map(|set| set.contains(response_id))
        .unwrap_or(false)
}

/// Stores a background request's response id (its `request_id`, or a new
/// one) under `port` and returns it; `None` for any other request.
fn store_background_response(port: u16, payload: &serde_json::Value) -> Option<String> {
    if payload.get("background").and_then(|v| v.as_bool()) != Some(true) {
        return None;
    }
    let response_id = payload
        .get("request_id")
        .and_then(|v| v.as_str())
        .map_or_else(|| format!("resp-{}", Uuid::now_v7()), str::to_string);
    store_response_for_port(port, &response_id);
    Some(response_id)
}

/// Runs from `Drop`, so a poisoned mutex is skipped rather than unwrapped.
pub(super) fn clear_stored_responses(port: u16) {
    if let Ok(mut map) = get_store().lock() {
        map.remove(&port);
    }
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;

    use super::*;
    use crate::mock_worker::MockWorker;

    /// The id an answer names; a stream names it in its first event.
    async fn answered_id(answer: Response) -> String {
        let body = to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("the answer's body");
        let text = String::from_utf8(body.to_vec()).expect("a text body");
        let first = text
            .lines()
            .find_map(|line| line.strip_prefix("data:"))
            .unwrap_or(&text);
        let answer: serde_json::Value = serde_json::from_str(first.trim()).expect("a JSON answer");
        answer["id"].as_str().expect("the answer's id").to_string()
    }

    #[tokio::test]
    async fn every_background_answer_names_its_request_id_or_a_new_one_its_worker_finds() {
        let mut worker = MockWorker::new(MockWorkerConfig::default());
        worker.start().await.expect("the worker starts");
        let config = worker.config.clone();
        for request in [
            json!({"background": true}),
            json!({"background": true, "request_id": "resp-chosen"}),
            json!({"background": true, "stream": true}),
            json!({"background": true, "stream": true, "request_id": "resp-chosen-streamed"}),
        ] {
            let answer = responses_handler(State(config.clone()), Json(request.clone())).await;
            let id = answered_id(answer).await;
            if let Some(chosen) = request["request_id"].as_str() {
                assert_eq!(id, chosen, "the id of the answer to {request}");
            }
            let found = responses_get_handler(State(config.clone()), Path(id.clone())).await;
            assert_eq!(
                found.status(),
                StatusCode::OK,
                "GET {id}, the answer to {request}"
            );
            let cancelled = responses_cancel_handler(State(config.clone()), Path(id.clone())).await;
            assert_eq!(
                cancelled.status(),
                StatusCode::OK,
                "cancel {id}, the answer to {request}"
            );
        }
    }

    #[tokio::test]
    async fn a_later_worker_under_the_same_name_finds_no_id_of_the_one_before() {
        let named = || MockWorkerConfig {
            port: 18_991,
            ..MockWorkerConfig::default()
        };
        let mut before = MockWorker::new(named());
        before.start().await.expect("the first worker starts");
        let request = json!({"background": true, "request_id": "resp-of-the-worker-before"});
        let answer = responses_handler(State(before.config.clone()), Json(request)).await;
        let id = answered_id(answer).await;
        drop(before);
        let mut later = MockWorker::new(named());
        later
            .start()
            .await
            .expect("the name is free once the first worker dropped");
        let found = responses_get_handler(State(later.config.clone()), Path(id)).await;
        assert_eq!(found.status(), StatusCode::NOT_FOUND);
    }
}
