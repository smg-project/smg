//! Regression tests for streaming event ordering on image-generation-
//! style built-in tool calls.
//!
//! The bug: when the upstream signalled tool completion with a direct
//! `response.output_item.done` event (no preceding
//! `response.function_call_arguments.done`), the streaming layer used
//! to forward that upstream event to the client. The tool loop then
//! emitted its own umbrella `output_item.done` AFTER emitting the
//! `<tool>.completed` sub-event — producing the wire sequence
//!
//!     response.output_item.added
//!     response.<tool>.in_progress
//!     response.output_item.done       ← duplicate (upstream-forwarded)
//!     response.<tool>.generating
//!     response.<tool>.completed
//!     response.output_item.done       ← tool-loop synthesized
//!
//! which violates the spec invariant that `response.output_item.done`
//! is the LAST event emitted for a given item (see
//! `.claude/_audit/openai-responses-api-spec.md` §streaming, events
//! L1054-L1072).

use openai_protocol::event_types::ItemType;
use serde_json::json;

use super::*;
use crate::test_support::counting_alloc;

/// Feed an `output_item.added` for a function_call item so the handler
/// has a complete pending call registered.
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
    // When the upstream signals tool-call completion via
    // `output_item.done` for a function_call item (no preceding
    // `function_call_arguments.done`), the handler must ask the
    // caller NOT to forward the triggering event — the tool loop
    // will emit its own umbrella `output_item.done` at the correct
    // position after `response.<tool>.completed`.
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

/// Assert that an `output_item.done` for `item_type` is suppressed (the
/// gate returns `ExecuteTools { forward_triggering_event: false }`) when
/// a tool call is already pending. The gate must match every hosted
/// tool-call item type — OpenAI cloud passthrough of native hosted
/// tools (which emits the item directly with its hosted-tool type) would
/// otherwise slip through and send a duplicate umbrella event to the
/// wire.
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
    // OpenAI cloud passthrough emits the `image_generation_call` item
    // directly — the umbrella `output_item.done` that upstream sends
    // before `response.image_generation_call.completed` must be
    // suppressed so the tool loop's umbrella lands at the right spot.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::IMAGE_GENERATION_CALL);
}

#[test]
fn output_item_done_suppressed_for_web_search_call() {
    // Hosted `web_search_call` items emitted directly by upstream
    // must also trigger suppression — the tool loop emits
    // `response.web_search_call.completed` followed by its own
    // `output_item.done` at the correct position.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::WEB_SEARCH_CALL);
}

#[test]
fn output_item_done_suppressed_for_code_interpreter_call() {
    // Hosted `code_interpreter_call` items share the ordering
    // contract with the other tool-call item types.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::CODE_INTERPRETER_CALL);
}

#[test]
fn output_item_done_suppressed_for_file_search_call() {
    // Hosted `file_search_call` items share the ordering contract
    // with the other tool-call item types.
    assert_output_item_done_suppressed_for_hosted_tool(ItemType::FILE_SEARCH_CALL);
}

#[test]
fn output_item_done_for_unobserved_hosted_tool_output_index_forwards() {
    // When the handler has seen NEITHER a function_call_added (MCP
    // dispatch path) NOR an output_item.added for a hosted tool-call
    // type (native passthrough path) at the done event's
    // output_index, the gate must forward. Dropping the umbrella
    // without having observed the item's start would silently
    // swallow an `output_item.done` that no one else is going to
    // re-emit.
    //
    // This scenario models a truly spurious/unexpected
    // `output_item.done` whose matching `output_item.added` never
    // arrived — the safe action is to forward it rather than drop.
    let mut handler = StreamingToolHandler::with_starting_index(0);
    // Pending function_call at output_index 0 (MCP dispatch).
    bootstrap_function_call_added(&mut handler);

    // `output_item.done` at output_index 1 with NO preceding
    // `output_item.added` — neither MCP-dispatch nor native
    // passthrough tracking recorded this index.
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
    // Forwarding is safe for `function_call_arguments.done` because it
    // becomes `mcp_call_arguments.done` — a sub-event that belongs
    // BEFORE `response.<tool>.completed` per spec sub-event ordering.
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

/// The three events of a streamed function call the cases of interleaved
/// calls feed the handler: its item opened, a delta of its arguments, the
/// event that ends them.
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

/// An upstream may announce a second call and stream a part of its
/// arguments before it closes the first. The first call's closing event
/// hands over that call alone: the second stays pending with what was
/// read, and its own closing event hands it over whole.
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

/// An event that ends arguments and names no call cannot tell which call
/// it closes: it ends every pending call, as each closing event did before
/// one call was told from another.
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

/// A second closing event of a call the loop took already is not that
/// unnamed event: it closes no other call. A call still streaming there
/// stays pending until its own closing event.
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

/// A turn cut or stopped behind a hand-over closes every call it left
/// half-open, a call whose arguments still stream too: the hand-over
/// leaves such a call pending and the take of a cut returns it.
#[test]
fn the_take_of_a_cut_turn_returns_a_call_still_streaming() {
    let mut handler = StreamingToolHandler::with_starting_index(0);
    bootstrap_function_call_added(&mut handler);
    assert!(handler.take_pending_calls().is_empty());
    let half_open = handler.take_half_open_calls();
    assert_eq!(half_open.len(), 1);
    assert_eq!(half_open[0].call_id, "call_test");
}

/// The relay reads a turn on after the loop took a call: the upstream's
/// own `output_item.done` of that call is dropped (the loop writes the
/// call's umbrella itself) and does not kick the loop again.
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

/// Behind a hand-over the handler keeps an item other than a function call
/// from its `output_item.added` until the upstream closes it, the text
/// streamed for it laid into its parts, so a cut turn can close it: a
/// message and a reasoning item are taken `incomplete` under the output
/// index the client reads, a hosted tool call `failed`; an item the
/// upstream closed is not taken, and before the hand-over nothing is kept.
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

/// Behind a hand-over the first `output_item.done` of a hosted tool call
/// is dropped, so the client has not read the item closed: a turn cut
/// there closes it, as the upstream closed it. Once the upstream's second
/// `output_item.done` is forwarded a cut has nothing to close for the item
/// and the loop keeps it once.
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
    // Regression for PR #1369 review (chatgpt-codex-connector P1):
    // suppression must be gated on the done event's item type. When a
    // function_call is queued AND an unrelated `output_item.done` for a
    // message / reasoning / mcp_list_tools block arrives, the umbrella
    // event for that sibling item must pass through untouched so the
    // client sees its completion. Only the function_call's own
    // `output_item.done` should be suppressed (the tool loop will emit
    // the correct umbrella at its proper position).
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
    // Non-function-call umbrella `output_item.done` events (messages,
    // mcp_list_tools items, etc.) must pass through unchanged. This
    // prevents regressing the path where the assistant emits a plain
    // text message after tool execution completes.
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

// ========================================================================
// R6.7c — native passthrough suppression.
//
// When OpenAI cloud passthrough streams a hosted tool-call item
// directly (e.g. `image_generation_call` emitted end-to-end rather
// than wrapped as a `function_call` we intercept), R6.7b's
// `belongs_to_pending_call` guard short-circuits the gate because
// `handle_output_item_added` only registers `function_call` /
// `function_tool_call` types in `pending_calls`. The duplicate
// umbrella then reached the wire mis-ordered before
// `response.<type>.completed` and broke the spec invariant.
//
// R6.7c extends the gate with an OR-branch: an `output_item.added`
// for a hosted tool-call type records the output_index in
// `native_passthrough_tool_call_indices`, and the matching
// `output_item.done` returns `StreamAction::Drop` so the caller
// drops the upstream envelope without kicking the tool loop. The
// R6.7b MCP-dispatch branch is untouched — both paths coexist.
// ========================================================================

/// Feed an `output_item.added` for a hosted tool-call type so the
/// handler records the index in `native_passthrough_tool_call_indices`.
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

/// Assert that an `output_item.done` for a hosted tool-call item at
/// `output_index` is dropped (the gate returns `StreamAction::Drop`)
/// after the corresponding upstream `output_item.added` was observed.
/// This is the R6.7c native-passthrough case: no MCP dispatch, no
/// pending call — just upstream emitting the item directly and the
/// gate needing to drop the mis-ordered umbrella.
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
    // R6.7c: OpenAI cloud passthrough emits `image_generation_call`
    // directly. With R6.7b alone the mis-ordered umbrella leaked to
    // the wire because the item was not tracked in `pending_calls`.
    // The R6.7c branch drops it based on the observed `output_item.added`.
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
    // R6.7c invariant: both branches of the gate must fire correctly when
    // a single stream carries an MCP-dispatched function_call at one
    // output_index AND a native-passthrough hosted tool-call at
    // another. The function_call's done goes through the
    // `ExecuteTools` branch (R6.7b); the hosted tool-call's done goes
    // through the `Drop` branch (R6.7c). Neither re-narrows the other.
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

    // First done — hosted-tool at output_index 1 should Drop.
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

    // Second done — function_call at output_index 0 should
    // ExecuteTools (the MCP-dispatch branch). This confirms R6.7c did
    // not accidentally funnel the function_call into the new branch.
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
    // R6.7c must not depend on `pending_calls` being empty. When an
    // MCP-dispatched function_call is in-flight (has_complete_calls()
    // is true) AND a native passthrough hosted-tool done arrives at
    // a different output_index, the passthrough path must still
    // Drop — `belongs_to_pending_call` for the done's own index is
    // false, so the R6.7b branch cleanly declines and the R6.7c branch
    // fires.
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
    // R6.7c records the output_index for later drop-gating but must
    // still forward the `output_item.added` itself so the client
    // sees the item come into existence. Only the mis-ordered
    // `output_item.done` is dropped.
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
    // R6.7c one-shot invariant (CodeRabbit P1 fix): the first
    // (mis-ordered) upstream `output_item.done` for a native
    // passthrough item is dropped, but upstream then re-emits a
    // correctly-ordered `output_item.done` after
    // `response.<type>.completed`. That second envelope MUST be
    // forwarded so the client sees the terminal umbrella for the
    // item — otherwise the spec's "output_item.done is the LAST
    // event" invariant fails on the client side.
    //
    // The implementation removes the passthrough index from
    // `native_passthrough_tool_call_indices` on the first drop, so
    // the second done falls through to the `Forward` branch.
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

    // First done (mis-ordered, arrives BEFORE `<type>.completed`) —
    // must be dropped.
    let first_action = handler.process_event(Some("response.output_item.done"), done_event);
    assert!(
        matches!(first_action, StreamAction::Drop),
        "first output_item.done for native passthrough must Drop; got {first_action:?}"
    );

    // Second done (correctly-ordered, arrives AFTER
    // `<type>.completed`) — must be forwarded so the client sees
    // the terminal umbrella.
    let second_action = handler.process_event(Some("response.output_item.done"), done_event);
    assert!(
        matches!(second_action, StreamAction::Forward),
        "second output_item.done for native passthrough must Forward after the first \
             dropped envelope consumed the passthrough-index entry; got {second_action:?}"
    );
}

#[test]
fn is_tool_call_item_type_covers_function_call_and_hosted_builtins() {
    // Pin the suppression-gate set: function_call variants + hosted
    // builtins. `mcp_call` is NOT included — those umbrellas are
    // emitted by the tool loop, not forwarded from upstream.
    // Adding a new hosted format must flip this set automatically via
    // openai_bridge::is_hosted_tool_call_item_type — no edit here.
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

/// A relayed event whose data payload spans lines (an upstream that
/// indents or splits its JSON over `data:` lines, which the SSE reader
/// joins) reaches the stored record whole: the record is built from the
/// value the relay parsed, not from a block rebuilt around the payload.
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

/// The relay hands the accumulator the event it parsed: a relayed text
/// delta and a relayed `response.completed` of four output items each
/// cost the one parse, with no block rebuilt and no second parse behind
/// it. The counts are printed for the Numbers table.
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

/// A call for a function the client runs is no pending call: each of its
/// events is forwarded, none hands the turn to the tool loop, and the turn
/// says it holds such a call.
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

/// An upstream may close the arguments of a call by a
/// `function_call_arguments.done` event that carries none and write them on
/// the closing item alone: the call is handed over once, at its closing
/// item, with that item's arguments.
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

/// Where no closing item follows such an event, the end of the turn hands
/// the call over with no arguments, as that event did.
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

/// Allocation calls of the relayed text delta above, today.
const PINNED_DELTA_CALLS: usize = 13;
/// Allocation calls of the relayed `response.completed` above, today.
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

/// A call that item deltas of the old shape alone announce stays a pending
/// call whatever its name, as before: its name may come in parts, so the
/// rule for the client's functions reads the `output_item.added` event.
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

/// The open calls of a turn are found by output index: a closing event
/// closes every entry of its index, one the upstream announced twice too,
/// and a cut takes the rest in the order they opened, each with the
/// arguments streamed for it.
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

/// The steps stay in step with the items when a turn opens many at once,
/// closes all but one and then streams short-lived ones: a compaction of
/// the few left open walks no map sized for the peak.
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

/// A delta allocates neither the key of the list it extends nor a string for
/// the obfuscation text it carries, which is written into the buffer kept for
/// it: a run of deltas allocates the growth of its buffers alone.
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

            // Behind the count: a delta with another text, then the closing
            // event, hands over a call that holds the newer text.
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
