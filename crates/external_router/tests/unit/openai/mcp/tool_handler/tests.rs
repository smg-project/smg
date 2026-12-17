//! Regression tests for streaming event ordering on image-generation-style built-in tool calls.
//!
//! `response.output_item.done` must be the last event emitted for an item (see
//! `.claude/_audit/openai-responses-api-spec.md`, heading "streaming" and its events). When the
//! upstream signals tool completion with a direct `response.output_item.done` (no preceding
//! `response.function_call_arguments.done`), that event must not be forwarded: the tool loop emits
//! its own umbrella `output_item.done` after `<tool>.completed`, and a forwarded one would
//! duplicate it ahead of `response.<tool>.generating`.

use openai_protocol::event_types::ItemType;
use serde_json::json;

use super::*;
use crate::test_support::counting_alloc;

/// Feeds an `output_item.added` for a function_call item, so the handler has a complete pending
/// call registered.
fn bootstrap_function_call_added(handler: &mut StreamingToolHandler) {
    let data = r#"{
          "type": "response.output_item.added",
          "output_index": 0,
          "item": {
            "type": "function_call",
            "id": "fc_test",
            "call_id": "call_test",
            "name": "image_generation"
          }
        }"#;
    let _ = handler.process_event(Some("response.output_item.added"), data);
}

#[test]
fn output_item_done_triggers_execute_tools_without_forwarding() {
    // An upstream `output_item.done` for a function_call item with no preceding
    // `function_call_arguments.done` must not be forwarded: the tool loop emits its own umbrella
    // `output_item.done` after `response.<tool>.completed`.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 0,
          "item": {
            "type": "function_call",
            "id": "fc_test",
            "call_id": "call_test",
            "name": "image_generation",
            "arguments": "{}",
            "status": "completed"
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.done"), done_event);

    match action {
        StreamAction::ExecuteTools {
            forward_triggering_event,
        } => assert!(
            !forward_triggering_event,
            "output_item.done must be suppressed to avoid a duplicate umbrella event"
        ),
        other => panic!("expected ExecuteTools, got {other:?}"),
    }
}

/// Asserts that an `output_item.done` for `item_type` is suppressed (the gate returns `ExecuteTools
/// { forward_triggering_event: false }`) while a tool call is pending. The gate must match every
/// hosted tool-call item type: an OpenAI cloud passthrough of a native hosted tool emits that type
/// directly, and an unmatched one would send a duplicate umbrella event.
fn assert_output_item_done_suppressed_for_hosted_tool(item_type: &str) {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let done_event = format!(
        r#"{{
              "type": "response.output_item.done",
              "output_index": 0,
              "item": {{
                "type": "{item_type}",
                "id": "hosted_test",
                "status": "completed"
              }}
            }}"#
    );

    let action = handler.process_event(Some("response.output_item.done"), &done_event);

    match action {
        StreamAction::ExecuteTools {
            forward_triggering_event,
        } => assert!(
            !forward_triggering_event,
            "output_item.done for {item_type} must be suppressed to avoid a duplicate umbrella event"
        ),
        other => panic!("expected ExecuteTools for {item_type}, got {other:?}"),
    }
}

#[test]
fn output_item_done_suppressed_for_image_generation_call() {
    // Cloud passthrough emits `image_generation_call` directly: the `output_item.done` it sends
    // before `response.image_generation_call.completed` must be suppressed.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::IMAGE_GENERATION_CALL);
}

#[test]
fn output_item_done_suppressed_for_web_search_call() {
    // Hosted `web_search_call` items emitted directly by upstream are suppressed too.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::WEB_SEARCH_CALL);
}

#[test]
fn output_item_done_suppressed_for_code_interpreter_call() {
    // Hosted `code_interpreter_call` items follow the same ordering contract.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::CODE_INTERPRETER_CALL);
}

#[test]
fn output_item_done_suppressed_for_file_search_call() {
    // Hosted `file_search_call` items follow the same ordering contract.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::FILE_SEARCH_CALL);
}

#[test]
fn output_item_done_for_unobserved_hosted_tool_output_index_forwards() {
    // With neither a function_call_added (MCP dispatch) nor an `output_item.added` for a hosted
    // tool-call type (native passthrough) at the done event's output_index, the gate must forward:
    // dropping it would swallow an `output_item.done` that nothing else re-emits.
    // This models a spurious `output_item.done` whose `output_item.added` never arrived.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    // Pending function_call at output_index 0 (MCP dispatch).
    bootstrap_function_call_added(&mut handler);

    // `output_item.done` at output_index 1 with no preceding `output_item.added`: neither
    // MCP-dispatch nor native-passthrough tracking recorded this index.
    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 1,
          "item": {
            "type": "web_search_call",
            "id": "ws_passthrough",
            "status": "completed",
            "action": {"type": "search"}
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.done"), done_event);

    assert!(
        matches!(action, StreamAction::Forward),
        "output_item.done for an index the handler never observed via output_item.added \
             must forward — suppressing here would drop the umbrella permanently; got {action:?}"
    );
}

#[test]
fn arguments_done_triggers_execute_tools_with_forwarding() {
    // Forwarding is safe for `function_call_arguments.done`: it becomes `mcp_call_arguments.done`,
    // a sub-event that belongs before `response.<tool>.completed`.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let args_done = r#"{
          "type": "response.function_call_arguments.done",
          "output_index": 0,
          "item_id": "fc_test",
          "arguments": "{}"
        }"#;

    let action = handler.process_event(Some("response.function_call_arguments.done"), args_done);

    match action {
        StreamAction::ExecuteTools {
            forward_triggering_event,
        } => assert!(
            forward_triggering_event,
            "function_call_arguments.done forwards as mcp_call_arguments.done"
        ),
        other => panic!("expected ExecuteTools, got {other:?}"),
    }
}

/// The whole arguments a closing event carries.
const CLOSING_ARGUMENTS: &str = r#"{"query":"weather"}"#;

#[test]
fn a_call_closed_with_no_argument_delta_takes_its_closing_items_arguments() {
    // An upstream may close a function call without streaming its
    // arguments: they stand on the closing item alone.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let done = json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_test",
            "call_id": "call_test",
            "name": "image_generation",
            "arguments": CLOSING_ARGUMENTS,
            "status": "completed"
        }
    })
    .to_string();
    let action = handler.process_event(Some("response.output_item.done"), &done);

    assert!(
        matches!(
            action,
            StreamAction::ExecuteTools {
                forward_triggering_event: false
            }
        ),
        "got {action:?}"
    );
    let calls = handler.take_pending_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_buffer, CLOSING_ARGUMENTS);
}

#[test]
fn arguments_done_with_no_delta_before_it_fills_the_calls_arguments() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let args_done = json!({
        "type": "response.function_call_arguments.done",
        "output_index": 0,
        "item_id": "fc_test",
        "arguments": CLOSING_ARGUMENTS
    })
    .to_string();
    let action = handler.process_event(Some("response.function_call_arguments.done"), &args_done);

    assert!(
        matches!(
            action,
            StreamAction::ExecuteTools {
                forward_triggering_event: true
            }
        ),
        "got {action:?}"
    );
    let calls = handler.take_pending_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_buffer, CLOSING_ARGUMENTS);
}

#[test]
fn a_call_whose_deltas_were_read_keeps_them_at_its_closing_event() {
    // A closing event fills an empty buffer alone: a call is handed over
    // with what its deltas wrote.
    const STREAMED: &str = r#"{"query":"rain"}"#;
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let delta = json!({
        "type": "response.function_call_arguments.delta",
        "output_index": 0,
        "item_id": "fc_test",
        "delta": STREAMED
    })
    .to_string();
    let _ = handler.process_event(Some("response.function_call_arguments.delta"), &delta);
    let args_done = json!({
        "type": "response.function_call_arguments.done",
        "output_index": 0,
        "item_id": "fc_test",
        "arguments": CLOSING_ARGUMENTS
    })
    .to_string();
    let _ = handler.process_event(Some("response.function_call_arguments.done"), &args_done);

    let calls = handler.take_pending_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments_buffer, STREAMED);
}

/// The three events of a streamed function call that the interleaved-call cases feed the handler:
/// its item opened, an arguments delta, and the event that ends them.
fn added(index: usize, id: &str, call_id: &str) -> Value {
    json!({
        "type": "response.output_item.added", "output_index": index,
        "item": {
            "type": "function_call", "id": id, "call_id": call_id, "name": "lookup",
            "arguments": ""
        }
    })
}
fn delta(index: usize, id: &str, text: &str) -> Value {
    json!({
        "type": "response.function_call_arguments.delta", "output_index": index,
        "item_id": id, "delta": text
    })
}
fn done(index: usize, id: &str, arguments: &str) -> Value {
    json!({
        "type": "response.function_call_arguments.done", "output_index": index,
        "item_id": id, "arguments": arguments
    })
}

/// A second call may open and stream arguments before the first closes: the first's closing event
/// hands over that call alone, and the second stays pending until its own closing event.
#[test]
fn a_call_still_streaming_stays_pending_at_another_calls_closing_event() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    handler.process_parsed(None, &added(0, "fc_1", "call_1"));
    handler.process_parsed(None, &delta(0, "fc_1", r#"{"q":1}"#));
    handler.process_parsed(None, &added(1, "fc_2", "call_2"));
    handler.process_parsed(None, &delta(1, "fc_2", r#"{"q":"#));

    let action = handler.process_parsed(None, &done(0, "fc_1", r#"{"q":1}"#));
    assert!(
        matches!(action, StreamAction::ExecuteTools { .. }),
        "{action:?}"
    );
    let calls = handler.take_pending_calls();
    assert_eq!(
        calls.len(),
        1,
        "the call still streaming is not handed over"
    );
    assert_eq!(calls[0].call_id, "call_1");
    assert_eq!(calls[0].arguments_buffer, r#"{"q":1}"#);
    assert_eq!(handler.pending_calls.len(), 1);
    assert_eq!(handler.pending_calls[0].arguments_buffer, r#"{"q":"#);

    handler.process_parsed(None, &delta(1, "fc_2", "2}"));
    let action = handler.process_parsed(None, &done(1, "fc_2", r#"{"q":2}"#));
    assert!(
        matches!(action, StreamAction::ExecuteTools { .. }),
        "{action:?}"
    );
    let calls = handler.take_pending_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].call_id, "call_2");
    assert_eq!(calls[0].arguments_buffer, r#"{"q":2}"#);
}

/// An event that ends arguments and names no call cannot tell which call it closes: it ends every
/// pending call.
#[test]
fn an_arguments_done_event_with_no_index_hands_over_every_pending_call() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    handler.process_parsed(None, &added(0, "fc_1", "call_1"));
    handler.process_parsed(None, &delta(0, "fc_1", r#"{"q":1}"#));
    handler.process_parsed(None, &added(1, "fc_2", "call_2"));
    handler.process_parsed(None, &delta(1, "fc_2", r#"{"q":2}"#));

    let unnamed = json!({"type": "response.function_call_arguments.done"});
    let action = handler.process_parsed(None, &unnamed);
    assert!(
        matches!(action, StreamAction::ExecuteTools { .. }),
        "{action:?}"
    );
    assert_eq!(handler.take_pending_calls().len(), 2);
}

/// A second closing event of a call the loop already took is not that unnamed event: it closes no
/// other call, and a call still streaming stays pending.
#[test]
fn a_repeated_closing_event_of_a_taken_call_hands_over_no_call_still_streaming() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    handler.process_parsed(None, &added(0, "fc_1", "call_1"));
    handler.process_parsed(None, &added(1, "fc_2", "call_2"));
    handler.process_parsed(None, &delta(1, "fc_2", r#"{"q":"#));
    handler.process_parsed(None, &done(0, "fc_1", r#"{"q":1}"#));
    assert_eq!(handler.take_pending_calls().len(), 1);

    let action = handler.process_parsed(None, &done(0, "fc_1", r#"{"q":1}"#));
    assert!(matches!(action, StreamAction::Forward), "{action:?}");
    assert!(handler.take_pending_calls().is_empty());
    assert_eq!(handler.pending_calls[0].arguments_buffer, r#"{"q":"#);
}

/// A turn cut or stopped behind a hand-over closes every call it left half-open, streaming ones
/// included: the hand-over leaves such a call pending and the take of a cut returns it.
#[test]
fn the_take_of_a_cut_turn_returns_a_call_still_streaming() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);
    assert!(handler.take_pending_calls().is_empty());
    let half_open = handler.take_half_open_calls();
    assert_eq!(half_open.len(), 1);
    assert_eq!(half_open[0].call_id, "call_test");
}

/// After the loop took a call, the relay drops the upstream's own `output_item.done` of it (the
/// loop writes the umbrella itself) and does not kick the loop again.
#[test]
fn the_upstreams_done_of_a_call_the_loop_took_is_dropped() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);
    let args_done = r#"{
      "type": "response.function_call_arguments.done",
      "output_index": 0,
      "item_id": "fc_test",
      "arguments": "{}"
    }"#;
    let action = handler.process_event(Some("response.function_call_arguments.done"), args_done);
    assert!(
        matches!(action, StreamAction::ExecuteTools { .. }),
        "{action:?}"
    );
    assert_eq!(handler.take_pending_calls().len(), 1);

    let item_done = r#"{
      "type": "response.output_item.done",
      "output_index": 0,
      "item": {
        "type": "function_call",
        "id": "fc_test",
        "call_id": "call_test",
        "name": "image_generation",
        "arguments": "{}",
        "status": "completed"
      }
    }"#;
    let action = handler.process_event(Some("response.output_item.done"), item_done);
    assert!(
        matches!(action, StreamAction::Drop),
        "expected Drop for the umbrella of a call the loop took, got {action:?}"
    );
    assert!(handler.take_pending_calls().is_empty());
}

/// Behind a hand-over the handler keeps an item other than a function call, from its
/// `output_item.added` until the upstream closes it, with the text streamed for it laid into its
/// parts, so a cut turn can close it. A message or reasoning item is taken `incomplete` under the
/// output index the client reads; a hosted tool call, `failed`. An item the upstream closed is not
/// taken, and before the hand-over nothing is kept.
#[test]
fn the_items_a_cut_would_leave_open_are_kept_with_their_text_behind_a_hand_over() {
    fn added(index: usize, item: Value) -> Value {
        json!({"type": "response.output_item.added", "output_index": index, "item": item})
    }
    fn delta(kind: &str, index: usize, part: (&str, usize), text: &str) -> Value {
        let mut event = json!({"type": kind, "output_index": index, "delta": text});
        event[part.0] = json!(part.1);
        event
    }
    let mut handler = StreamingToolHandler::with_starting_index(3);

    let preamble = json!({"type": "message", "id": "msg_0", "role": "assistant", "content": []});
    handler.process_parsed(None, &added(0, preamble));
    assert!(
        handler.take_open_items().is_empty(),
        "nothing is kept before a hand-over"
    );

    let call = json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup",
        "arguments": ""
    });
    handler.process_parsed(None, &added(1, call));
    let action = handler.process_parsed(
        None,
        &json!({
            "type": "response.function_call_arguments.done", "output_index": 1,
            "item_id": "fc_1", "arguments": "{}"
        }),
    );
    assert!(
        matches!(action, StreamAction::ExecuteTools { .. }),
        "{action:?}"
    );
    assert_eq!(handler.take_pending_calls().len(), 1);

    let message = json!({
        "type": "message", "id": "msg_2", "status": "in_progress", "role": "assistant",
        "content": []
    });
    handler.process_parsed(None, &added(2, message));
    let text = "response.output_text.delta";
    handler.process_parsed(None, &delta(text, 2, ("content_index", 0), "so "));
    handler.process_parsed(None, &delta(text, 2, ("content_index", 0), "far"));
    let refusal = "response.refusal.delta";
    handler.process_parsed(None, &delta(refusal, 2, ("content_index", 1), "no"));
    let reasoning = json!({"type": "reasoning", "id": "rs_3", "summary": []});
    handler.process_parsed(None, &added(3, reasoning));
    let summary = "response.reasoning_summary_text.delta";
    handler.process_parsed(None, &delta(summary, 3, ("summary_index", 0), "why"));
    let raw = "response.reasoning_text.delta";
    handler.process_parsed(None, &delta(raw, 3, ("content_index", 0), "raw"));
    let search = json!({"type": "web_search_call", "id": "ws_4", "status": "in_progress"});
    handler.process_parsed(None, &added(4, search));
    let closed = json!({"type": "message", "id": "msg_5", "role": "assistant", "content": []});
    handler.process_parsed(None, &added(5, closed.clone()));
    handler.process_parsed(
        None,
        &json!({"type": "response.output_item.done", "output_index": 5, "item": closed}),
    );

    assert_eq!(
        handler.take_open_items(),
        [
            (
                5,
                json!({
                    "type": "message", "id": "msg_2", "status": "incomplete",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "so far", "annotations": []},
                        {"type": "refusal", "refusal": "no"}
                    ]
                })
            ),
            (
                6,
                json!({
                    "type": "reasoning", "id": "rs_3", "status": "incomplete",
                    "summary": [{"type": "summary_text", "text": "why"}],
                    "content": [{"type": "reasoning_text", "text": "raw"}]
                })
            ),
            (
                7,
                json!({"type": "web_search_call", "id": "ws_4", "status": "failed"})
            ),
        ]
    );
    assert!(handler.take_open_items().is_empty(), "taken once");
}

/// Behind a hand-over the first `output_item.done` of a hosted tool call is dropped, so a cut turn
/// closes the item as the upstream did. Once the upstream's second `output_item.done` is forwarded,
/// a cut has nothing to close for it and the loop keeps it once.
#[test]
fn a_hosted_call_stays_open_behind_a_hand_over_until_its_closing_is_forwarded() {
    fn behind_the_dropped_closing() -> (StreamingToolHandler, Value, Value) {
        let mut handler = StreamingToolHandler::with_starting_index(3);
        bootstrap_function_call_added(&mut handler);
        let action = handler.process_parsed(
            None,
            &json!({
                "type": "response.function_call_arguments.done", "output_index": 0,
                "item_id": "fc_test", "arguments": "{}"
            }),
        );
        assert!(
            matches!(action, StreamAction::ExecuteTools { .. }),
            "{action:?}"
        );
        assert_eq!(handler.take_pending_calls().len(), 1);

        let search = json!({"type": "web_search_call", "id": "ws_1", "status": "in_progress"});
        handler.process_parsed(
            None,
            &json!({"type": "response.output_item.added", "output_index": 1, "item": search}),
        );
        let closed = json!({
            "type": "web_search_call", "id": "ws_1", "status": "completed",
            "action": {"type": "search", "query": "q"}
        });
        let done = json!({"type": "response.output_item.done", "output_index": 1, "item": closed});
        let action = handler.process_parsed(None, &done);
        assert!(matches!(action, StreamAction::Drop), "{action:?}");
        (handler, done, closed)
    }

    let (mut cut, _, closed) = behind_the_dropped_closing();
    assert_eq!(cut.take_open_items(), [(4, closed)]);
    assert!(cut.take_closed_items().is_empty());

    let (mut relayed, done, closed) = behind_the_dropped_closing();
    let action = relayed.process_parsed(None, &done);
    assert!(matches!(action, StreamAction::Forward), "{action:?}");
    assert!(relayed.take_open_items().is_empty());
    assert_eq!(relayed.take_closed_items(), [(4, closed)]);
}

#[test]
fn output_item_done_for_unrelated_item_forwards_even_with_pending_call() {
    // A function_call is queued and an unrelated `output_item.done` (message / reasoning /
    // mcp_list_tools block) arrives: that sibling's umbrella must pass through untouched so the
    // client sees its completion. Only the function_call's own `output_item.done` is suppressed.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 1,
          "item": {
            "type": "message",
            "id": "msg_sibling",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello"}]
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.done"), done_event);

    assert!(
        matches!(action, StreamAction::Forward),
        "sibling output_item.done must forward even while a function_call is pending; got {action:?}"
    );
}

#[test]
fn output_item_done_without_pending_calls_forwards() {
    // Non-function-call umbrella `output_item.done` events (messages, mcp_list_tools items) pass
    // through unchanged, including the plain text message after tool execution completes.
    let mut handler = StreamingToolHandler::with_starting_index(0);

    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 0,
          "item": {
            "type": "message",
            "id": "msg_test",
            "status": "completed",
            "role": "assistant",
            "content": []
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.done"), done_event);

    assert!(
        matches!(action, StreamAction::Forward),
        "expected Forward for an umbrella output_item.done on a non-tool item, got {action:?}"
    );
}

// R6.7c: native passthrough suppression.
//
// Cloud passthrough may stream a hosted tool-call item directly (e.g. `image_generation_call`).
// `handle_output_item_added` registers only `function_call` / `function_tool_call` types in
// `pending_calls`, so R6.7b's `belongs_to_pending_call` guard does not catch it. R6.7c records the
// output_index of an `output_item.added` for a hosted tool-call type in
// `native_passthrough_tool_call_indices`; the matching `output_item.done` returns
// `StreamAction::Drop`. The R6.7b MCP-dispatch branch is untouched.

/// Feeds an `output_item.added` for a hosted tool-call type, so the handler records the index in
/// `native_passthrough_tool_call_indices`.
fn bootstrap_native_hosted_tool_added(
    handler: &mut StreamingToolHandler,
    item_type: &str,
    output_index: usize,
    item_id: &str,
) {
    let added_event = format!(
        r#"{{
              "type": "response.output_item.added",
              "output_index": {output_index},
              "item": {{
                "type": "{item_type}",
                "id": "{item_id}",
                "status": "in_progress"
              }}
            }}"#
    );
    let _ = handler.process_event(Some("response.output_item.added"), &added_event);
}

/// Asserts that an `output_item.done` for a hosted tool-call item at `output_index` is dropped
/// (`StreamAction::Drop`) after its upstream `output_item.added` was observed: no MCP dispatch, no
/// pending call.
fn assert_native_passthrough_done_drops(item_type: &str) {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    // Only upstream's `output_item.added` — no MCP-dispatched function
    // call is pending.
    bootstrap_native_hosted_tool_added(&mut handler, item_type, 0, "native_test");

    let done_event = format!(
        r#"{{
              "type": "response.output_item.done",
              "output_index": 0,
              "item": {{
                "type": "{item_type}",
                "id": "native_test",
                "status": "completed"
              }}
            }}"#
    );

    let action = handler.process_event(Some("response.output_item.done"), &done_event);

    assert!(
        matches!(action, StreamAction::Drop),
        "output_item.done for native-passthrough {item_type} must be dropped — \
             upstream emits a duplicate/mis-ordered umbrella, dropping preserves wire \
             ordering; got {action:?}"
    );
}

#[test]
fn output_item_done_dropped_for_native_passthrough_image_generation_call() {
    // Cloud passthrough emits `image_generation_call` directly. R6.7b alone leaked the mis-ordered
    // umbrella, as the item is not in `pending_calls`; R6.7c drops it on the observed
    // `output_item.added`.
    assert_native_passthrough_done_drops(ItemType::IMAGE_GENERATION_CALL);
}

#[test]
fn output_item_done_dropped_for_native_passthrough_web_search_call() {
    assert_native_passthrough_done_drops(ItemType::WEB_SEARCH_CALL);
}

#[test]
fn output_item_done_dropped_for_native_passthrough_code_interpreter_call() {
    assert_native_passthrough_done_drops(ItemType::CODE_INTERPRETER_CALL);
}

#[test]
fn output_item_done_dropped_for_native_passthrough_file_search_call() {
    assert_native_passthrough_done_drops(ItemType::FILE_SEARCH_CALL);
}

#[test]
fn native_passthrough_gate_coexists_with_mcp_dispatch_gate() {
    // Both gate branches must fire in one stream: an MCP-dispatched function_call at one
    // output_index takes `ExecuteTools` (R6.7b) and a native-passthrough hosted tool call at
    // another takes `Drop` (R6.7c). Neither re-narrows the other.
    let mut handler = StreamingToolHandler::with_starting_index(0);

    // MCP-dispatch path: function_call at output_index 0.
    bootstrap_function_call_added(&mut handler);

    // Native passthrough path: image_generation_call at output_index 1.
    bootstrap_native_hosted_tool_added(
        &mut handler,
        ItemType::IMAGE_GENERATION_CALL,
        1,
        "ig_native",
    );

    // First done — the hosted tool at output_index 1 drops.
    let passthrough_done = r#"{
          "type": "response.output_item.done",
          "output_index": 1,
          "item": {
            "type": "image_generation_call",
            "id": "ig_native",
            "status": "completed"
          }
        }"#;
    let action = handler.process_event(Some("response.output_item.done"), passthrough_done);
    assert!(
        matches!(action, StreamAction::Drop),
        "native passthrough hosted-tool done must Drop; got {action:?}"
    );

    // Second done — the function_call at output_index 0 takes `ExecuteTools`: R6.7c did not
    // divert it.
    let function_call_done = r#"{
          "type": "response.output_item.done",
          "output_index": 0,
          "item": {
            "type": "function_call",
            "id": "fc_test",
            "call_id": "call_test",
            "name": "image_generation",
            "arguments": "{}",
            "status": "completed"
          }
        }"#;
    let action = handler.process_event(Some("response.output_item.done"), function_call_done);
    match action {
        StreamAction::ExecuteTools {
            forward_triggering_event,
        } => assert!(
            !forward_triggering_event,
            "MCP-dispatch branch must still suppress the upstream umbrella"
        ),
        other => panic!(
            "function_call done must go through the MCP-dispatch branch (ExecuteTools), got {other:?}"
        ),
    }
}

#[test]
fn native_passthrough_done_drops_even_when_pending_function_call_complete() {
    // R6.7c must not depend on `pending_calls` being empty: with an MCP function_call in flight
    // (`has_complete_calls()` is true), a passthrough done at another output_index still drops,
    // because `belongs_to_pending_call` is false for its own index.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler); // complete pending call @ idx 0
    bootstrap_native_hosted_tool_added(&mut handler, ItemType::WEB_SEARCH_CALL, 2, "ws_native");

    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 2,
          "item": {
            "type": "web_search_call",
            "id": "ws_native",
            "status": "completed",
            "action": {"type": "search"}
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.done"), done_event);
    assert!(
        matches!(action, StreamAction::Drop),
        "native passthrough done at a non-pending-call index must Drop even when a \
             function_call is pending elsewhere; got {action:?}"
    );
}

#[test]
fn output_item_added_for_native_passthrough_still_forwards() {
    // R6.7c records the index but still forwards the `output_item.added` itself; only the
    // mis-ordered `output_item.done` is dropped.
    let mut handler = StreamingToolHandler::with_starting_index(0);

    let added_event = r#"{
          "type": "response.output_item.added",
          "output_index": 0,
          "item": {
            "type": "image_generation_call",
            "id": "ig_native",
            "status": "in_progress"
          }
        }"#;

    let action = handler.process_event(Some("response.output_item.added"), added_event);
    assert!(
        matches!(action, StreamAction::Forward),
        "native passthrough output_item.added must still forward; got {action:?}"
    );
}

#[test]
fn native_passthrough_second_output_item_done_forwards_after_first_dropped() {
    // One-shot: the first (mis-ordered) upstream `output_item.done` of a native passthrough item is
    // dropped, but the correctly ordered one after `response.<type>.completed` must be forwarded,
    // or the client never sees the terminal umbrella. The first drop removes the index from
    // `native_passthrough_tool_call_indices`, so the second falls through to `Forward`.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_native_hosted_tool_added(
        &mut handler,
        ItemType::IMAGE_GENERATION_CALL,
        0,
        "ig_native",
    );

    let done_event = r#"{
          "type": "response.output_item.done",
          "output_index": 0,
          "item": {
            "type": "image_generation_call",
            "id": "ig_native",
            "status": "completed"
          }
        }"#;

    // First done (before `<type>.completed`) — dropped.
    let first_action = handler.process_event(Some("response.output_item.done"), done_event);
    assert!(
        matches!(first_action, StreamAction::Drop),
        "first output_item.done for native passthrough must Drop; got {first_action:?}"
    );

    // Second done (after `<type>.completed`) — forwarded.
    let second_action = handler.process_event(Some("response.output_item.done"), done_event);
    assert!(
        matches!(second_action, StreamAction::Forward),
        "second output_item.done for native passthrough must Forward after the first \
             dropped envelope consumed the passthrough-index entry; got {second_action:?}"
    );
}

#[test]
fn is_tool_call_item_type_covers_function_call_and_hosted_builtins() {
    // Pins the suppression-gate set: function_call variants and hosted builtins, not `mcp_call`
    // (the tool loop emits those umbrellas). A new hosted format joins through
    // `openai_bridge::is_hosted_tool_call_item_type`.
    for ty in [
        ItemType::FUNCTION_CALL,
        ItemType::FUNCTION_TOOL_CALL,
        ItemType::WEB_SEARCH_CALL,
        ItemType::CODE_INTERPRETER_CALL,
        ItemType::FILE_SEARCH_CALL,
        ItemType::IMAGE_GENERATION_CALL,
    ] {
        assert!(
            is_tool_call_item_type(ty),
            "{ty} must be classified as a tool-call item type"
        );
    }
    for ty in [
        ItemType::MCP_CALL,
        ItemType::MCP_LIST_TOOLS,
        ItemType::FUNCTION_CALL_OUTPUT,
        "message",
        "reasoning",
    ] {
        assert!(
            !is_tool_call_item_type(ty),
            "{ty} must NOT be classified as a tool-call item type"
        );
    }
}

/// A relayed event whose data payload spans lines (the SSE reader joins `data:` lines) reaches the
/// stored record whole: built from the value the relay parsed, not from a rebuilt block.
#[test]
fn an_event_whose_data_spans_lines_reaches_the_record_whole() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let created = "{\n  \"type\": \"response.created\",\n  \"response\": {\"id\": \"resp_lines\", \"output\": []}\n}";

    let action = handler.process_event(Some("response.created"), created);

    assert!(matches!(action, StreamAction::Forward), "{action:?}");
    assert_eq!(handler.original_response_id(), Some("resp_lines"));
    let record = handler
        .accumulator
        .into_final_response()
        .expect("the created event is on record");
    assert_eq!(record["id"], json!("resp_lines"));
}

/// The relay hands the accumulator the event it parsed: a relayed text delta and a four-item
/// `response.completed` each cost one parse. The counts are printed for the Numbers table.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
fn a_relayed_event_is_parsed_once() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let delta = serde_json::to_string(&json!({
        "type": "response.output_text.delta",
        "sequence_number": 7,
        "item_id": "msg_0123456789abcdef0123456789abcdef",
        "output_index": 0,
        "content_index": 0,
        "delta": "a dozen words of answer text that a model streams per step ",
    }))
    .expect("a delta event");
    let items: Vec<Value> = (0..4)
        .map(|i| {
            json!({"type": "message", "id": format!("msg_{i}"), "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": format!("paragraph {i}: a few sentences of answer text, long enough to live on the heap"), "annotations": []}]})
        })
        .collect();
    let completed = serde_json::to_string(&json!({
        "type": "response.completed",
        "sequence_number": 8,
        "response": {"id": "resp_pinned", "object": "response", "status": "completed", "model": "m",
            "output": items, "usage": {"input_tokens": 120, "output_tokens": 480, "total_tokens": 600}},
    }))
    .expect("a completed event");

    let before = counting_alloc::calls();
    let delta_action = handler.process_event(Some("response.output_text.delta"), &delta);
    let delta_calls = counting_alloc::calls() - before;
    let before = counting_alloc::calls();
    let completed_action = handler.process_event(Some("response.completed"), &completed);
    let completed_calls = counting_alloc::calls() - before;

    eprintln!(
        "a relayed text delta: {delta_calls} allocation calls; a relayed response.completed of four output items: {completed_calls} allocation calls"
    );
    assert!(
        matches!(delta_action, StreamAction::Forward),
        "{delta_action:?}"
    );
    assert!(
        matches!(completed_action, StreamAction::Forward),
        "{completed_action:?}"
    );
    assert_eq!(
        handler
            .accumulator
            .into_final_response()
            .map(|r| r["id"].clone()),
        Some(json!("resp_pinned"))
    );
    assert_eq!(
        delta_calls, PINNED_DELTA_CALLS,
        "the relayed delta's allocation calls changed"
    );
    assert_eq!(
        completed_calls, PINNED_COMPLETED_CALLS,
        "the relayed response.completed's allocation calls changed"
    );
}
/// A handler of a request that declares the function `app_fn` itself, with
/// a session that does not expose it: the client runs that function.
fn handler_with_a_client_function() -> StreamingToolHandler {
    StreamingToolHandler::with_starting_index(0)
        .with_client_functions(Some(Arc::new(HashSet::from(["app_fn".to_string()]))))
}

fn client_call_event(kind: &str, index: usize) -> (String, String) {
    let event = format!("response.{kind}");
    let data = match kind {
        "function_call_arguments.done" => json!({
            "type": event, "output_index": index, "item_id": "fc_app", "arguments": "{}"
        }),
        _ => json!({
            "type": event,
            "output_index": index,
            "item": {
                "type": "function_call", "id": "fc_app", "call_id": "call_app",
                "name": "app_fn", "arguments": "{}"
            }
        }),
    };
    (event, data.to_string())
}

/// A call for a function the client runs is no pending call: its events are forwarded, none hands
/// the turn to the tool loop, and the turn says it holds such a call.
#[test]
fn a_call_for_a_function_the_client_runs_is_never_handed_to_the_tool_loop() {
    let mut handler = handler_with_a_client_function();
    for kind in [
        "output_item.added",
        "function_call_arguments.done",
        "output_item.done",
    ] {
        let (event, data) = client_call_event(kind, 0);
        let action = handler.process_event(Some(&event), &data);
        assert!(
            matches!(action, StreamAction::Forward),
            "{kind} is forwarded: {action:?}"
        );
        assert!(
            handler.pending_calls.is_empty(),
            "no pending call at {kind}"
        );
    }
    assert!(handler.holds_client_call());
    assert!(handler.take_pending_calls().is_empty());

    let mut plain = StreamingToolHandler::with_starting_index(0);
    let (event, data) = client_call_event("output_item.added", 0);
    let _ = plain.process_event(Some(&event), &data);
    assert!(!plain.holds_client_call());
    assert_eq!(
        plain.pending_calls.len(),
        1,
        "a request with no function of its own keeps the call pending"
    );
}

/// The closing events of a call the client runs close no call of the
/// session that still streams its arguments.
#[test]
fn the_closing_events_of_a_client_call_end_no_call_still_streaming() {
    let mut handler = handler_with_a_client_function();
    for value in [added(0, "fc_a", "call_a"), delta(0, "fc_a", "{\"q\":")] {
        let _ = handler.process_parsed(None, &value);
    }
    for kind in [
        "output_item.added",
        "function_call_arguments.done",
        "output_item.done",
    ] {
        let (event, data) = client_call_event(kind, 1);
        let action = handler.process_event(Some(&event), &data);
        assert!(
            matches!(action, StreamAction::Forward),
            "{kind} is forwarded: {action:?}"
        );
    }
    assert!(
        handler.take_pending_calls().is_empty(),
        "the session's call still streams"
    );
    assert_eq!(handler.pending_calls.len(), 1);
}

fn empty_arguments_done() -> String {
    json!({
        "type": "response.function_call_arguments.done",
        "output_index": 0,
        "item_id": "fc_test"
    })
    .to_string()
}

/// A `function_call_arguments.done` that carries no arguments may be followed by a closing item
/// that has them: the call is handed over once, at that item, with its arguments.
#[test]
fn an_arguments_done_event_with_no_arguments_waits_for_the_closing_item() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);

    let at_arguments = handler.process_event(
        Some("response.function_call_arguments.done"),
        &empty_arguments_done(),
    );
    assert!(
        matches!(at_arguments, StreamAction::Drop),
        "nothing is handed over yet: {at_arguments:?}"
    );
    assert!(handler.take_pending_calls().is_empty());

    let done = json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_test",
            "call_id": "call_test",
            "name": "image_generation",
            "arguments": CLOSING_ARGUMENTS,
            "status": "completed"
        }
    })
    .to_string();
    let at_item = handler.process_event(Some("response.output_item.done"), &done);
    assert!(
        matches!(
            at_item,
            StreamAction::ExecuteTools {
                forward_triggering_event: false
            }
        ),
        "{at_item:?}"
    );
    let handed: Vec<String> = handler
        .take_pending_calls()
        .into_iter()
        .map(|call| call.arguments_buffer)
        .collect();
    assert_eq!(handed, [CLOSING_ARGUMENTS]);
    assert!(
        !handler.has_waiting_calls(),
        "a call handed over waits for no closing item"
    );
}

/// Where no closing item follows, the end of the turn hands the call over with no arguments.
#[test]
fn a_call_left_waiting_for_its_closing_item_is_handed_over_at_the_end_of_the_turn() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);
    assert!(!handler.end_waiting_calls(), "a call still streaming waits");

    let _ = handler.process_event(
        Some("response.function_call_arguments.done"),
        &empty_arguments_done(),
    );
    assert!(handler.end_waiting_calls());
    let handed: Vec<String> = handler
        .take_pending_calls()
        .into_iter()
        .map(|call| call.arguments_buffer)
        .collect();
    assert_eq!(handed, [""]);
}

/// Allocation calls of the relayed text delta above.
const PINNED_DELTA_CALLS: usize = 13;
/// Allocation calls of the relayed `response.completed` above.
const PINNED_COMPLETED_CALLS: usize = 204;

/// An item delta of the old shape at the index of a call the client runs is
/// the client's event too: it is forwarded and makes no pending call.
#[test]
fn the_old_item_delta_of_a_client_call_makes_no_pending_call() {
    let mut handler = handler_with_a_client_function();
    let (event, data) = client_call_event("output_item.added", 0);
    let _ = handler.process_event(Some(&event), &data);
    let delta = json!({
        "type": "response.output_item.delta", "output_index": 0,
        "delta": { "type": "function_call", "arguments": "{}" }
    })
    .to_string();
    let action = handler.process_event(Some("response.output_item.delta"), &delta);
    assert!(matches!(action, StreamAction::Forward), "{action:?}");
    assert!(handler.pending_calls.is_empty());
}

/// A call announced only by old-shape item deltas stays a pending call whatever its name: its name
/// may come in parts, so the client-function rule reads `output_item.added`.
#[test]
fn a_call_the_old_item_delta_alone_announces_stays_a_pending_call() {
    let mut handler = handler_with_a_client_function();
    let delta = json!({
        "type": "response.output_item.delta", "output_index": 0,
        "delta": {
            "type": "function_call", "call_id": "call_app", "name": "app_fn",
            "arguments": "{}"
        }
    })
    .to_string();
    let action = handler.process_event(Some("response.output_item.delta"), &delta);
    assert!(matches!(action, StreamAction::Buffer), "{action:?}");
    assert_eq!(handler.pending_calls.len(), 1);
    assert!(!handler.holds_client_call());
}

/// Open calls are found by output index: a closing event closes every entry at its index (one
/// announced twice too); a cut takes the rest in opening order, each with its streamed arguments.
#[test]
fn a_closing_event_closes_its_index_and_a_cut_takes_the_rest_in_order() {
    let mut handler = handler_with_a_client_function();
    for index in [0, 1, 2, 1, 3] {
        let (event, data) = client_call_event("output_item.added", index);
        handler.process_event(Some(&event), &data);
    }
    let delta = json!({
        "type": "response.function_call_arguments.delta", "output_index": 3, "delta": "{\"a\":1}"
    });
    handler.process_event(
        Some("response.function_call_arguments.delta"),
        &delta.to_string(),
    );
    let (event, data) = client_call_event("output_item.done", 1);
    handler.process_event(Some(&event), &data);

    let open = handler.take_open_items();
    let indices: Vec<usize> = open.iter().map(|(index, _)| *index).collect();
    assert_eq!(indices, [0, 2, 3]);
    assert!(
        open[2].1["arguments"]
            .as_str()
            .is_some_and(|arguments| arguments.ends_with("{\"a\":1}")),
        "{:?}",
        open[2]
    );
}

/// The steps a turn spends on its open items grow in step with the items it
/// opens and closes: twice the items take less than three times the steps.
#[test]
fn the_steps_of_a_turn_grow_with_its_items() {
    let steps = |calls: usize| {
        let mut handler = handler_with_a_client_function();
        for index in [0, 0].into_iter().chain(1..=calls) {
            let (event, data) = client_call_event("output_item.added", index);
            handler.process_event(Some(&event), &data);
        }
        for index in (1..=calls).rev() {
            let (event, data) = client_call_event("output_item.done", index);
            handler.process_event(Some(&event), &data);
        }
        handler.open_items.steps
    };
    let (one, two, four) = (steps(250), steps(500), steps(1000));
    assert!(two < 3 * one && four < 3 * two, "{one} {two} {four}");
}

/// Steps stay in step with items when a turn opens many at once, closes all but one, then streams
/// short-lived ones: compacting the few left open walks no map sized for the peak.
#[test]
fn the_steps_after_a_peak_grow_with_its_items() {
    let steps = |calls: usize| {
        let mut handler = handler_with_a_client_function();
        let peak = (0..=calls).map(|index| ("output_item.added", index));
        let closes = (1..=calls).rev().map(|index| ("output_item.done", index));
        let short = (calls + 1..=2 * calls)
            .flat_map(|index| [("output_item.added", index), ("output_item.done", index)]);
        for (kind, index) in peak.chain(closes).chain(short) {
            let (event, data) = client_call_event(kind, index);
            handler.process_event(Some(&event), &data);
        }
        handler.open_items.steps
    };
    let (one, two, four) = (steps(250), steps(500), steps(1000));
    assert!(two < 3 * one && four < 3 * two, "{one} {two} {four}");
}

/// A delta allocates neither the list's key nor a string for the obfuscation text it carries
/// (written into its buffer): a run of deltas allocates only the growth of its buffers.
mod kept_copies {
    use serde_json::{json, Value};

    use crate::{openai::mcp::StreamingToolHandler, test_support::counting_alloc};

    const RUNS: usize = 64;

    fn added(index: usize, item: Value) -> Value {
        json!({"type": "response.output_item.added", "output_index": index, "item": item})
    }

    fn call() -> Value {
        json!({
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup",
            "arguments": ""
        })
    }

    fn args_delta() -> Value {
        json!({
            "type": "response.function_call_arguments.delta", "item_id": "fc_1",
            "output_index": 1, "delta": "abcd", "obfuscation": "Xy12AbCd"
        })
    }

    fn item_delta() -> Value {
        json!({
            "type": "response.output_item.delta", "output_index": 1,
            "delta": {"type": "function_call", "arguments": "abcd", "obfuscation": "Xy12AbCd"}
        })
    }

    /// Allocation calls of `RUNS` deltas, behind one delta that is not counted.
    fn calls_of_runs(handler: &mut StreamingToolHandler, event: &Value) -> usize {
        let _ = handler.process_parsed(None, event);
        let before = counting_alloc::calls();
        for _ in 0..RUNS {
            let _ = handler.process_parsed(None, event);
        }
        counting_alloc::calls() - before
    }

    #[test]
    fn a_text_delta_behind_a_hand_over_copies_no_key() {
        let mut handler = StreamingToolHandler::with_starting_index(3);
        handler.process_parsed(None, &added(1, call()));
        handler.process_parsed(
            None,
            &json!({
                "type": "response.function_call_arguments.done", "output_index": 1,
                "item_id": "fc_1", "arguments": "{}"
            }),
        );
        assert_eq!(handler.take_pending_calls().len(), 1);
        let message = json!({
            "type": "message", "id": "msg_2", "status": "in_progress", "role": "assistant",
            "content": []
        });
        handler.process_parsed(None, &added(2, message));
        let delta = json!({
            "type": "response.output_text.delta", "item_id": "msg_2", "output_index": 2,
            "content_index": 0, "delta": "abcd"
        });

        let calls = calls_of_runs(&mut handler, &delta);

        assert!(calls < RUNS / 4, "{calls} calls for {RUNS} deltas");
    }

    #[test]
    fn a_loop_call_delta_writes_its_obfuscation_in_place() {
        for event in [args_delta(), item_delta()] {
            let mut handler = StreamingToolHandler::with_starting_index(0);
            handler.process_parsed(None, &added(1, call()));

            let calls = calls_of_runs(&mut handler, &event);

            assert!(calls < RUNS / 4, "{calls} calls for {RUNS} deltas: {event}");

            // Behind the count: a delta with another text, then the closing event, hands over a
            // call that holds the newer text.
            let at = if event["type"] == "response.output_item.delta" {
                "/delta/obfuscation"
            } else {
                "/obfuscation"
            };
            let mut newer = event.clone();
            *newer.pointer_mut(at).expect("an obfuscation text") = json!("Zz98YxWv");
            handler.process_parsed(None, &newer);
            handler.process_parsed(
                None,
                &json!({
                    "type": "response.function_call_arguments.done", "item_id": "fc_1",
                    "output_index": 1, "arguments": "{}"
                }),
            );
            let handed = handler.take_pending_calls();
            assert_eq!(handed.len(), 1, "{event}");
            assert_eq!(
                handed[0].last_obfuscation.as_deref(),
                Some("Zz98YxWv"),
                "{event}"
            );
        }
    }
}
