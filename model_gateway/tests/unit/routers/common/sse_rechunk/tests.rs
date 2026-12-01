use std::{
    io,
    sync::{Arc, Mutex},
};

use futures::stream;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::*;
use crate::routers::grpc::wire::Wire;

/// The one policy in the tree: MiniMax's.
fn policy() -> RechunkPolicy {
    Wire::Minimax
        .rechunk_policy()
        .expect("MiniMax's streams are re-sliced")
}

/// The silence after which MiniMax's held text leaves.
fn idle() -> Duration {
    match policy().flush {
        FlushTiming::Idle(silence) => silence,
        deadline @ FlushTiming::Deadline { .. } => {
            panic!("MiniMax's held text leaves on silence: {deadline:?}")
        }
    }
}

/// The deadlines of [`deadline_policy`].
const AFTER: Duration = Duration::from_millis(250);
const TINY_AFTER: Duration = Duration::from_millis(600);

/// The contract's slice sizes under deadlines: held text leaves `AFTER`
/// from when it began to wait, a remainder under the tail `TINY_AFTER`.
fn deadline_policy() -> RechunkPolicy {
    RechunkPolicy {
        flush: FlushTiming::Deadline {
            after: AFTER,
            tiny_after: TINY_AFTER,
        },
        ..policy()
    }
}

/// A frontend's pacing by time: slices of 20 characters cut once 25 are
/// held, never a tail under 5, held text leaving 200 ms after it began to
/// wait and a remainder under the tail 600 ms after.
fn paced_by_time() -> RechunkPolicy {
    RechunkPolicy {
        slice_chars: 20,
        emit_threshold: 25,
        min_tail_chars: 5,
        flush: FlushTiming::Deadline {
            after: Duration::from_millis(200),
            tiny_after: Duration::from_millis(600),
        },
    }
}

fn bytes(data: impl AsRef<[u8]>) -> Bytes {
    Bytes::copy_from_slice(data.as_ref())
}

fn events(bytes: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(bytes)
        .split("\n\n")
        .filter(|f| !f.is_empty())
        .filter_map(|f| f.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}

fn content_event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}}}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

fn run(frames: &[&str]) -> Vec<u8> {
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    for frame in frames {
        all.extend_from_slice(r.feed(bytes(frame)).as_ref());
    }
    all.extend_from_slice(r.finish().as_ref());
    all
}

fn content_sizes(evs: &[Value]) -> Vec<usize> {
    evs.iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .map(|s| s.chars().count())
        .collect()
}

#[test]
fn tiny_deltas_merge() {
    let frames: Vec<String> = (0..100).map(|_| content_event("ab")).collect();
    let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
    let sizes = content_sizes(&events(&run(&refs)));
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 200);
}

#[test]
fn large_delta_splits() {
    let big = "x".repeat(1000);
    let sizes = content_sizes(&events(&run(&[&content_event(&big)])));
    assert!(sizes.iter().all(|&s| s <= 200), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 1000);
}

#[test]
fn tail_slices_never_fall_into_the_tiny_band() {
    let sizes = content_sizes(&events(&run(&[&content_event(&"x".repeat(161))])));
    assert_eq!(sizes, vec![156, 5]);
}

#[test]
fn multibyte_payload_is_sliced_by_chars() {
    let all = run(&[&content_event(&"中".repeat(500))]);
    let evs = events(&all);
    for e in &evs {
        let s = e["choices"][0]["delta"]["content"].as_str().unwrap();
        assert!(s.chars().count() <= 200, "chars: {}", s.chars().count());
    }
    assert!(evs
        .iter()
        .any(|e| { e["choices"][0]["delta"]["content"].as_str().unwrap().len() > 200 }));
    assert_eq!(content_sizes(&evs).iter().sum::<usize>(), 500);
}

#[test]
fn escaped_text_is_rebuilt_exactly() {
    let text = "line one\n\t\"quoted\" \\ 中文 \u{1F600}";
    let evs = events(&run(&[&content_event(text)]));
    let joined: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(joined, text);
}

#[test]
fn frames_split_across_chunks_are_reassembled() {
    let frame = content_event(&"y".repeat(100));
    let frame = frame.as_bytes();
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    for k in [7usize, 40, 90] {
        all.extend_from_slice(r.feed(bytes(&frame[..k])).as_ref());
        assert!(all.is_empty(), "nothing before the frame is complete");
        all.extend_from_slice(r.feed(bytes(&frame[k..])).as_ref());
        all.extend_from_slice(r.finish().as_ref());
        let sizes = content_sizes(&events(&all));
        assert_eq!(sizes, vec![100], "split at {k}");
        r = SseRechunker::new(policy());
        all.clear();
    }
}

#[test]
fn crlf_frames_are_recognised() {
    let frame =
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"}}]}\r\n\r\n";
    let frames = [frame; 50];
    let sizes = content_sizes(&events(&run(&frames)));
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 100);
}

#[test]
fn bare_cr_frames_are_recognised() {
    let frame =
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"}}]}\r\r";
    let frames = [frame; 50];
    let sizes = content_sizes(&events(&run(&frames)));
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 100);
}

#[test]
fn a_delimiter_split_across_feeds_is_found() {
    let frame = content_event(&"z".repeat(100));
    let frame = frame.as_bytes();
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    all.extend_from_slice(r.feed(bytes(&frame[..frame.len() - 1])).as_ref());
    assert!(all.is_empty());
    all.extend_from_slice(r.feed(bytes(&frame[frame.len() - 1..])).as_ref());
    assert_eq!(content_sizes(&events(&all)), vec![100]);
}

#[test]
fn oversized_unterminated_frames_switch_to_passthrough() {
    let mut r = SseRechunker::new(policy());
    assert!(r.feed(bytes(content_event("ab"))).is_empty());
    let fragment = vec![b'q'; 64 * 1024];
    let mut forwarded = Vec::new();
    for _ in 0..17 {
        forwarded.extend_from_slice(r.feed(bytes(&fragment)).as_ref());
    }
    // The pending payload came out first, then every raw byte.
    let text = String::from_utf8_lossy(&forwarded);
    assert!(text.starts_with("data: "), "pending payload flushed first");
    assert!(text.ends_with(&"q".repeat(64 * 1024)));
    assert_eq!(text.matches('q').count(), 17 * 64 * 1024);
    assert_eq!(r.feed(bytes(b"more")).as_ref(), b"more");
}

#[test]
fn passthrough_returns_the_chunk_it_was_given() {
    let mut r = SseRechunker::new(policy());
    r.feed(bytes(b"data: [DONE]\n\n"));
    let chunk = Bytes::from_static(b"trailing bytes");
    let returned = r.feed(chunk.clone());
    assert_eq!(returned.as_ptr(), chunk.as_ptr(), "no copy in passthrough");
}

#[test]
fn choice_level_metadata_is_forwarded_once() {
    let with_logprobs = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"logprobs\":{\"content\":[{\"token\":\"Hi\",\"logprob\":-0.1}]},\"finish_reason\":null}]}\n\n";
    let evs = events(&run(&[
        &content_event("ab"),
        with_logprobs,
        &content_event("cd"),
    ]));
    let logprob_events: Vec<&Value> = evs
        .iter()
        .filter(|e| e["choices"][0]["logprobs"].is_object())
        .collect();
    assert_eq!(logprob_events.len(), 1);
    assert_eq!(
        logprob_events[0]["choices"][0]["delta"]["content"],
        Value::from("Hi")
    );
    // The logprobs stay attached to the content they describe.
    let texts: Vec<&str> = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(texts, vec!["ab", "Hi", "cd"]);
    // A null logprobs field, the common shape when none were requested, still merges.
    let null_logprobs = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"},\"logprobs\":null}]}\n\n";
    let frames = [null_logprobs; 50];
    let sizes = content_sizes(&events(&run(&frames)));
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
}

/// A stream under `include_usage` writes `usage: null` on every chunk
/// before the usage-only one: the slices synthesized from such chunks
/// carry the placeholder after their choices, an opening keeps it, and
/// no slice invents one for a stream without it.
#[test]
fn the_usage_placeholder_rides_every_synthesized_slice() {
    let text = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"abcdefghij\"},\"finish_reason\":null}],\"usage\":null}\n\n";
    let last = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"end\"},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n";
    let mut frames = vec![text; 30];
    frames.push(last);
    let bytes = run(&frames);
    let evs = events(&bytes);
    assert!(evs.len() > 2, "{evs:?}");
    assert!(
        evs.iter().all(|e| e.get("usage") == Some(&Value::Null)),
        "{evs:?}"
    );
    assert_eq!(
        evs.last().unwrap()["choices"][0]["finish_reason"],
        Value::from("stop")
    );
    let text_bytes = std::str::from_utf8(&bytes).unwrap();
    assert!(
        text_bytes.contains("}],\"usage\":null}\n\n"),
        "{text_bytes}"
    );
    assert!(
        !text_bytes.contains("\"usage\":null,\"choices\""),
        "{text_bytes}"
    );

    let plain = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"abcdefghij\"},\"finish_reason\":null}]}\n\n";
    let evs = events(&run(&[plain; 30]));
    assert!(evs.len() > 1, "{evs:?}");
    assert!(evs.iter().all(|e| e.get("usage").is_none()), "{evs:?}");

    // A closing event with a usage object: the text buffered before it
    // keeps its placeholder, the closing event keeps its object.
    let closing = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"end\"},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":5}}\n\n";
    let mut frames = vec![text; 30];
    frames.push(closing);
    let evs = events(&run(&frames));
    let (last, earlier) = evs.split_last().expect("events");
    assert!(earlier.len() > 1, "{evs:?}");
    assert!(
        earlier.iter().all(|e| e.get("usage") == Some(&Value::Null)),
        "{evs:?}"
    );
    assert_eq!(last["usage"]["total_tokens"], Value::from(5), "{last}");
    assert_eq!(last["choices"][0]["finish_reason"], Value::from("stop"));
}

#[test]
fn choice_level_usage_is_forwarded() {
    let with_usage = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"usage\":{\"total_tokens\":3}}]}\n\n";
    let evs = events(&run(&[with_usage]));
    assert!(evs
        .iter()
        .any(|e| e["choices"][0]["usage"]["total_tokens"] == 3));
}

#[test]
fn finish_and_usage_flush_in_order() {
    let fin = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":5}}\n\n";
    let evs = events(&run(&[&content_event("hello"), fin]));
    assert_eq!(
        evs.last().unwrap()["choices"][0]["finish_reason"],
        Value::from("stop")
    );
    let content_pos = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["content"].is_string())
        .unwrap();
    assert!(content_pos < evs.len() - 1);
}

#[test]
fn content_and_finish_in_one_event_keep_their_order() {
    let last = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"end\"},\"finish_reason\":\"stop\"}]}\n\n";
    let evs = events(&run(&[&content_event("hello "), last]));
    let text: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "hello end");
    let fin = evs.last().unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], Value::from("stop"));
    assert!(fin["choices"][0]["delta"]["content"].is_null());
}

#[test]
fn a_closing_event_does_not_split_its_own_payload() {
    // 79 pending chars plus a final "!" with finish_reason must leave as
    // one 80-char event, not 79 + 1.
    let last = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}\n\n";
    let sizes = content_sizes(&events(&run(&[&content_event(&"y".repeat(79)), last])));
    assert_eq!(sizes, vec![80]);
}

#[test]
fn residual_tool_call_fields_are_forwarded_in_order() {
    let frag = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ab\",\"parsed\":true}}]}}]}\n\n";
    let evs = events(&run(&[frag]));
    let args: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(args, "ab");
    assert!(evs.iter().any(|e| {
        e["choices"][0]["delta"]["tool_calls"][0]["function"]["parsed"] == Value::Bool(true)
    }));
}

#[test]
fn role_and_content_in_one_event_put_the_role_first() {
    let first = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"}}]}\n\n";
    let evs = events(&run(&[first, &content_event(" there")]));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["role"],
        Value::from("assistant")
    );
    assert!(evs[0]["choices"][0]["delta"]["content"].is_null());
    let text: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "Hi there");
}

#[test]
fn prompt_text_goes_out_once_with_its_events_own_keys() {
    // The first event carries the rendered prompt the request asked
    // back, a role, text and a usage snapshot (the event does not finish):
    // it leaves as an opening event and its text under the envelope, the
    // snapshot riding the text, and the prompt rides the opening alone.
    let first = "data: {\"id\":\"x\",\"prompt_text\":\"user: hi\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi there\"}}],\"usage\":{\"total_tokens\":5}}\n\n";
    let evs = events(&run(&[first]));
    assert_eq!(evs.len(), 2, "{evs:?}");
    assert_eq!(evs[0]["prompt_text"], Value::from("user: hi"));
    assert!(
        evs[1..].iter().all(|e| e.get("prompt_text").is_none()),
        "{evs:?}"
    );
    assert_eq!(
        evs[1]["choices"][0]["delta"]["content"],
        Value::from("Hi there")
    );
    assert_eq!(evs[1]["usage"]["total_tokens"], Value::from(5), "{evs:?}");

    // The same event finishing as well opens and closes: it leaves as an
    // opening event, its text under the envelope and a closing event, and
    // the prompt rides the opening alone.
    let finishing = "data: {\"id\":\"x\",\"prompt_text\":\"user: hi\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi there\"},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":5}}\n\n";
    let evs = events(&run(&[finishing]));
    assert_eq!(evs.len(), 3, "{evs:?}");
    assert_eq!(evs[0]["prompt_text"], Value::from("user: hi"));
    assert!(
        evs[1..].iter().all(|e| e.get("prompt_text").is_none()),
        "{evs:?}"
    );
    assert_eq!(evs[2]["choices"][0]["finish_reason"], Value::from("stop"));
    assert_eq!(evs[2]["usage"]["total_tokens"], Value::from(5), "{evs:?}");

    // A content event that brings the prompt behind the role, with no
    // finish and no usage, would leave as synthesized text alone: an
    // event of its own carries the key once, and the text is whole.
    let role =
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n";
    let content = "data: {\"id\":\"x\",\"prompt_text\":\"user: hi\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n";
    let evs = events(&run(&[role, content]));
    let prompts: Vec<&Value> = evs.iter().filter_map(|e| e.get("prompt_text")).collect();
    assert_eq!(prompts, [&Value::from("user: hi")], "{evs:?}");
    // The key's event leaves ahead of the event's text.
    let key_at = evs.iter().position(|e| e.get("prompt_text").is_some());
    let text_at = evs.iter().position(|e| {
        e["choices"][0]["delta"]["content"]
            .as_str()
            .is_some_and(|text| !text.is_empty())
    });
    assert!(key_at < text_at, "{evs:?}");
    let text: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "hello");

    // A content event that brings the prompt behind the role and closes
    // the choice goes out after its own text: the closing event carries
    // the key once, behind the event's text, and the text is whole.
    let closing = "data: {\"id\":\"x\",\"prompt_text\":\"user: hi\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":\"stop\"}]}\n\n";
    let evs = events(&run(&[role, closing]));
    assert_eq!(evs.len(), 3, "{evs:?}");
    assert!(
        evs[..2].iter().all(|e| e.get("prompt_text").is_none()),
        "{evs:?}"
    );
    assert_eq!(
        evs[1]["choices"][0]["delta"]["content"],
        Value::from("hello")
    );
    assert_eq!(evs[2]["prompt_text"], Value::from("user: hi"));
    assert_eq!(evs[2]["choices"][0]["finish_reason"], Value::from("stop"));
    assert!(
        evs[2]["choices"][0]["delta"]["content"].is_null(),
        "{evs:?}"
    );
}

#[test]
fn repeated_roles_do_not_break_merging() {
    let frame = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ab\"},\"logprobs\":null,\"finish_reason\":null}]}\n\n";
    let frames = [frame; 50];
    let evs = events(&run(&frames));
    let roles = evs
        .iter()
        .filter(|e| e["choices"][0]["delta"]["role"].is_string())
        .count();
    assert_eq!(roles, 1, "only the first role is forwarded");
    let sizes = content_sizes(&evs);
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 100);
}

#[test]
fn tool_call_identity_precedes_arguments() {
    let start = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"\"}}]}}]}\n\n";
    let args = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"k\\\":1}\"}}]}}]}\n\n";
    let evs = events(&run(&[start, args]));
    let name_pos = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["name"].is_string())
        .unwrap();
    let args_pos = evs
        .iter()
        .position(|e| {
            e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        })
        .unwrap();
    assert!(name_pos < args_pos);
}

#[test]
fn identity_and_arguments_in_one_event_stay_ordered() {
    let start = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":\"}}]}}]}\n\n";
    let rest = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"1}\"}}]}}]}\n\n";
    let evs = events(&run(&[start, rest]));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["tool_calls"][0]["id"],
        Value::from("c1")
    );
    assert!(evs[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].is_null());
    let args: String = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(args, "{\"a\":1}");
}

#[test]
fn omitted_tool_index_is_not_invented() {
    let start = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}}]}\n\n";
    let frag = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{}\"}}]}}]}\n\n";
    let evs = events(&run(&[start, frag]));
    let args_event = evs
        .iter()
        .find(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].is_string())
        .unwrap();
    assert!(args_event["choices"][0]["delta"]["tool_calls"][0]["index"].is_null());
}

#[test]
fn null_valued_fields_are_not_structural() {
    let frag = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":null,\"refusal\":null,\"tool_calls\":[{\"index\":0,\"function\":{\"name\":null,\"arguments\":\"ab\"}}]}}]}\n\n";
    let frames = [frag; 50];
    let evs = events(&run(&frames));
    let sizes: Vec<usize> = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .map(str::len)
        .collect();
    assert!(sizes.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 100);
    assert_eq!(
        evs.len(),
        sizes.len(),
        "no event was forwarded structurally"
    );
}

#[test]
fn reasoning_is_flushed_before_content_starts() {
    let reasoning = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n";
    let evs = events(&run(&[reasoning, &content_event(&"c".repeat(100))]));
    let think_pos = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["reasoning_content"].is_string())
        .unwrap();
    let content_pos = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["content"].is_string())
        .unwrap();
    assert!(think_pos < content_pos);
}

#[test]
fn keepalive_comments_do_not_flush() {
    let all = run(&[&content_event("ab"), ": ping\n\n", &content_event("cd")]);
    let text = String::from_utf8_lossy(&all);
    assert!(text.contains(": ping\n\n"));
    let sizes = content_sizes(&events(&all));
    assert_eq!(
        sizes,
        vec![4],
        "the two fragments were merged across the comment"
    );
}

#[test]
fn multi_choice_streams_pass_through_verbatim() {
    let two = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}},{\"index\":1,\"delta\":{\"content\":\"b\"}}]}\n\n";
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    all.extend_from_slice(r.feed(bytes(two)).as_ref());
    all.extend_from_slice(r.feed(bytes(two)).as_ref());
    all.extend_from_slice(r.finish().as_ref());
    assert_eq!(all, [two.as_bytes(), two.as_bytes()].concat());
}

#[test]
fn legacy_completion_chunks_pass_through() {
    let text = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"text\":\"hi\",\"finish_reason\":null}]}\n\n";
    let all = run(&[text, text]);
    assert_eq!(all, [text.as_bytes(), text.as_bytes()].concat());
}

#[test]
fn empty_choices_events_pass_through() {
    let opener = "data: {\"id\":\"x\",\"choices\":[],\"prompt_filter_results\":[1]}\n\n";
    let all = run(&[opener, &content_event(&"z".repeat(100))]);
    let evs = events(&all);
    assert_eq!(evs[0]["prompt_filter_results"], serde_json::json!([1]));
    assert!(evs[1]["prompt_filter_results"].is_null());
}

#[test]
fn envelope_follows_the_latest_chunk() {
    let first = "data: {\"id\":\"x\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";
    let second = "data: {\"id\":\"x\",\"created\":2,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}\n\n";
    let evs = events(&run(&[first, second]));
    assert_eq!(evs.last().unwrap()["created"], Value::from(2));
}

#[test]
fn error_frames_do_not_become_the_envelope() {
    let error = "data: {\"error\":{\"message\":\"boom\"}}\n\n";
    let evs = events(&run(&[error, &content_event("hello")]));
    assert_eq!(evs[0]["error"]["message"], Value::from("boom"));
    assert!(evs[1]["error"].is_null());
}

#[test]
fn unknown_delta_keys_are_forwarded_in_order() {
    let audio =
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"id\":\"a\"}}}]}\n\n";
    let evs = events(&run(&[&content_event("ab"), audio, &content_event("cd")]));
    let audio_pos = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["audio"].is_object())
        .unwrap();
    let texts: Vec<&str> = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(texts, vec!["ab", "cd"]);
    assert_eq!(audio_pos, 1);
}

#[test]
fn flush_pending_emits_what_is_buffered() {
    let mut r = SseRechunker::new(policy());
    assert!(r.feed(bytes(content_event("hello"))).is_empty());
    assert!(r.has_pending());
    let evs = events(&r.flush_pending());
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hello")
    );
    assert!(!r.has_pending());
}

#[test]
fn flush_pending_holds_a_remainder_shorter_than_the_tiny_band() {
    let mut r = SseRechunker::new(policy());
    assert!(r.feed(bytes(content_event("hi"))).is_empty());
    assert!(!r.has_pending(), "two characters are not worth an event");
    assert!(r.flush_pending().is_empty());
    assert!(r.feed(bytes(content_event(" there"))).is_empty());
    assert!(r.has_pending());
    let evs = events(&r.flush_pending());
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hi there")
    );
    assert!(!r.has_pending());
    // The end of the stream still releases a tiny remainder.
    assert!(r.feed(bytes(content_event("ok"))).is_empty());
    let evs = events(&r.finish());
    assert_eq!(evs[0]["choices"][0]["delta"]["content"], Value::from("ok"));
}

/// The frames of a forced function call: the call's identity, then one
/// `arguments` delta per decoded token.
fn tool_identity_event() -> String {
    "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"functions.write_file:0\",\"type\":\"function\",\"function\":{\"name\":\"write_file\"}}]},\"logprobs\":null,\"finish_reason\":null}]}\n\n".to_string()
}

fn arguments_event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":{}}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

/// An upstream that repeats null identity fields on every piece.
fn arguments_event_with_nulls(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":null,\"content\":null,\"tool_calls\":[{{\"id\":null,\"index\":0,\"type\":\"function\",\"function\":{{\"name\":null,\"arguments\":{}}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

/// An upstream that sends the identity together with the first piece.
fn identity_with_arguments_event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{{\"name\":\"write_file\",\"arguments\":{}}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

const FINISH_EVENT: &str = "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"tool_calls\"}]}\n\n";

fn argument_pieces(evs: &[Value]) -> Vec<String> {
    evs.iter()
        .filter_map(|e| {
            e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

/// The tokens of `{"path":"a.txt","content":"<hex>"}` as a byte-level
/// tokenizer cuts them: the JSON punctuation is one to three characters.
fn forced_call_tokens() -> Vec<String> {
    let mut tokens: Vec<String> = [
        "{\"", "path", "\":\"", "a", ".txt", "\",\"", "content", "\":\"",
    ]
    .iter()
    .map(|t| (*t).to_string())
    .collect();
    tokens.extend((0..40).map(|i| format!("{i:04x}")));
    tokens.push("\"}".to_string());
    tokens
}

/// Streams `frames` with the idle timer firing after every one of them,
/// as it does when the engine pauses between tokens.
fn run_with_pauses(frames: &[String]) -> Vec<u8> {
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    for frame in frames {
        all.extend_from_slice(r.feed(bytes(frame)).as_ref());
        all.extend_from_slice(r.flush_pending().as_ref());
    }
    all.extend_from_slice(r.feed(bytes(FINISH_EVENT)).as_ref());
    all.extend_from_slice(r.finish().as_ref());
    all
}

fn assert_no_tiny_pieces_before_the_tail(all: &[u8], tokens: &[String]) {
    let pieces = argument_pieces(&events(all));
    let sizes: Vec<usize> = pieces.iter().map(|p| p.chars().count()).collect();
    let (tail, body) = sizes.split_last().expect("some argument piece");
    assert!(body.iter().all(|&s| s >= 5), "sizes: {sizes:?}");
    assert!(*tail >= 1);
    assert_eq!(pieces.concat(), tokens.concat());
}

#[test]
fn an_engine_pausing_between_tokens_does_not_make_tiny_argument_events() {
    let tokens = forced_call_tokens();
    let mut frames = vec![tool_identity_event()];
    frames.extend(tokens.iter().map(|t| arguments_event(t)));
    assert_no_tiny_pieces_before_the_tail(&run_with_pauses(&frames), &tokens);
}

#[test]
fn null_identity_fields_on_every_piece_still_merge_across_pauses() {
    let tokens = forced_call_tokens();
    let mut frames = vec![tool_identity_event()];
    frames.extend(tokens.iter().map(|t| arguments_event_with_nulls(t)));
    assert_no_tiny_pieces_before_the_tail(&run_with_pauses(&frames), &tokens);
}

#[test]
fn identity_sent_with_the_first_piece_still_merges_across_pauses() {
    let tokens = forced_call_tokens();
    let mut frames = vec![identity_with_arguments_event(&tokens[0])];
    frames.extend(tokens[1..].iter().map(|t| arguments_event(t)));
    let all = run_with_pauses(&frames);
    let evs = events(&all);
    assert_eq!(
        evs[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        Value::from("write_file")
    );
    assert_no_tiny_pieces_before_the_tail(&all, &tokens);
}

/// The identity of tool call `index`: the engine opening one of
/// several parallel calls.
fn tool_identity_event_for(index: u64) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\"call_{index}\",\"type\":\"function\",\"function\":{{\"name\":\"write_file\"}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}\n\n"
    )
}

fn arguments_event_for(index: u64, text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":{}}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

/// The argument pieces of tool call `index`, in order.
fn argument_pieces_of(evs: &[Value], index: u64) -> Vec<String> {
    evs.iter()
        .filter_map(|e| {
            let call = &e["choices"][0]["delta"]["tool_calls"][0];
            if call["index"].as_u64() != Some(index) {
                return None;
            }
            call["function"]["arguments"].as_str().map(str::to_owned)
        })
        .collect()
}

/// Where the identity of tool call `index` is written.
fn identity_position(evs: &[Value], index: u64) -> usize {
    evs.iter()
        .position(|e| {
            let call = &e["choices"][0]["delta"]["tool_calls"][0];
            call["index"].as_u64() == Some(index) && call["function"]["name"].is_string()
        })
        .expect("the call's identity")
}

/// A parallel tool-call stream: a call's value text in engine-sized
/// deltas, a pause, its closer on a delta of its own, then the next call
/// opens. The closer must ride with text of its own call, not leave
/// alone when the next call's identity flushes the buffers.
#[test]
fn a_closer_arriving_alone_rides_with_its_call_when_the_next_call_opens() {
    let call_0 = format!("{{\"path\":\"{}\"}}", "v".repeat(231));
    let (text, closer) = call_0.split_at(240);
    assert_eq!(closer, "\"}");
    let call_1 = "{\"path\":\"b.txt\"}";
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    all.extend_from_slice(r.feed(bytes(tool_identity_event_for(0))).as_ref());
    for piece in [&text[..80], &text[80..160], &text[160..]] {
        all.extend_from_slice(r.feed(bytes(arguments_event_for(0, piece))).as_ref());
    }
    // The engine pauses before the closer: the idle timer fires.
    all.extend_from_slice(r.flush_pending().as_ref());
    all.extend_from_slice(r.feed(bytes(arguments_event_for(0, closer))).as_ref());
    all.extend_from_slice(r.feed(bytes(tool_identity_event_for(1))).as_ref());
    all.extend_from_slice(r.feed(bytes(arguments_event_for(1, call_1))).as_ref());
    all.extend_from_slice(r.feed(bytes(FINISH_EVENT)).as_ref());
    all.extend_from_slice(r.finish().as_ref());
    let evs = events(&all);
    let pieces = argument_pieces_of(&evs, 0);
    let sizes: Vec<usize> = pieces.iter().map(|p| p.chars().count()).collect();
    assert!(
        sizes.iter().all(|&s| s >= policy().min_tail_chars),
        "call 0 pieces: {sizes:?}"
    );
    assert_eq!(pieces.concat(), call_0);
    assert_eq!(argument_pieces_of(&evs, 1).concat(), call_1);
    // Call 0 is complete before call 1 opens.
    let last_of_0 = evs
        .iter()
        .rposition(|e| {
            let call = &e["choices"][0]["delta"]["tool_calls"][0];
            call["index"].as_u64() == Some(0) && call["function"]["arguments"].is_string()
        })
        .unwrap();
    assert!(last_of_0 < identity_position(&evs, 1));
}

/// An idle flush of a call's arguments keeps a tail for the closer, and
/// the tail alone is not worth an idle flush; the end of the stream
/// releases it with whatever followed.
#[test]
fn an_idle_flush_keeps_a_tail_of_a_calls_arguments_for_its_closer() {
    let mut r = SseRechunker::new(policy());
    assert!(!r.feed(bytes(tool_identity_event())).is_empty());
    let text = format!("{{\"path\":\"{}", "p".repeat(59));
    assert!(r.feed(bytes(arguments_event(&text))).is_empty());
    assert!(r.has_pending());
    let evs = events(&r.flush_pending());
    assert_eq!(argument_pieces(&evs), vec![text[..63].to_owned()]);
    assert!(!r.has_pending(), "the held tail waits for the closer");
    assert!(r.flush_pending().is_empty());
    assert!(r.feed(bytes(arguments_event("\"}"))).is_empty());
    assert!(!r.has_pending());
    let mut all = r.feed(bytes(FINISH_EVENT)).to_vec();
    all.extend_from_slice(r.finish().as_ref());
    let tail = format!("{}\"}}", &text[63..]);
    assert_eq!(argument_pieces(&events(&all)), vec![tail]);
}

/// Content is not held back: a reader is waiting for it. Its slices are
/// what they were before tool-call arguments kept a tail, the same shape
/// included.
#[test]
fn content_before_a_tool_call_is_not_held_back() {
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    for _ in 0..3 {
        all.extend_from_slice(r.feed(bytes(content_event(&"c".repeat(80)))).as_ref());
    }
    all.extend_from_slice(r.flush_pending().as_ref());
    all.extend_from_slice(r.feed(bytes(content_event("ok"))).as_ref());
    all.extend_from_slice(r.feed(bytes(tool_identity_event())).as_ref());
    all.extend_from_slice(
        r.feed(bytes(arguments_event("{\"path\":\"a.txt\"}")))
            .as_ref(),
    );
    all.extend_from_slice(r.feed(bytes(FINISH_EVENT)).as_ref());
    all.extend_from_slice(r.finish().as_ref());
    let evs = events(&all);
    assert_eq!(content_sizes(&evs), vec![80, 80, 80, 2]);
    assert_eq!(argument_pieces(&evs), vec!["{\"path\":\"a.txt\"}"]);
}

/// A call whose whole arguments are tiny still goes out, before the
/// next call opens: only a delta that is tiny in total is a tiny event.
#[test]
fn a_call_whose_whole_arguments_are_tiny_still_precedes_the_next_call() {
    let frames = [
        tool_identity_event_for(0),
        arguments_event_for(0, "{}"),
        tool_identity_event_for(1),
        arguments_event_for(1, "{\"k\":1}"),
        FINISH_EVENT.to_string(),
    ];
    let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
    let evs = events(&run(&refs));
    assert_eq!(argument_pieces_of(&evs, 0), vec!["{}"]);
    let piece_0 = evs
        .iter()
        .position(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == "{}")
        .unwrap();
    assert!(piece_0 < identity_position(&evs, 1));
    assert_eq!(argument_pieces_of(&evs, 1), vec!["{\"k\":1}"]);
}

#[test]
fn done_passthrough_after_flush() {
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    all.extend_from_slice(r.feed(bytes(content_event("hi"))).as_ref());
    all.extend_from_slice(r.feed(bytes(b"data: [DONE]\n\n")).as_ref());
    let text = String::from_utf8_lossy(&all).to_string();
    assert!(text.find("\"hi\"").unwrap() < text.find("[DONE]").unwrap());
    assert_eq!(r.feed(bytes(b"trailing")).as_ref(), b"trailing");
}

/// Under idle timing a timed flush waits for silence while something worth
/// an event is held and never releases a remainder under the tail, which
/// waits for more text or the end.
#[test]
fn an_idle_flush_waits_on_silence_and_never_releases_a_tiny_remainder() {
    let mut r = SseRechunker::new(policy());
    assert_eq!(r.flush_wait(), None, "nothing is held");
    assert!(r.feed(bytes(content_event("ab"))).is_empty());
    assert_eq!(
        r.flush_wait(),
        None,
        "a remainder under the tail waits for text"
    );
    assert!(r.flush_due().is_empty());
    assert!(r.feed(bytes(content_event("cdef"))).is_empty());
    assert_eq!(r.flush_wait(), Some(idle()));
    assert_eq!(contents(&[r.flush_due()]), vec!["abcdef"]);
    assert_eq!(r.flush_wait(), None);
}

/// A deadline flush of a call's arguments keeps a tail for the closer,
/// and the tail alone waits for no deadline, nor does less than a tail
/// beyond it; the end of the stream releases it with whatever followed.
#[test]
fn a_deadline_flush_keeps_a_tail_of_a_calls_arguments_for_its_closer() {
    let mut r = SseRechunker::new(deadline_policy());
    assert!(!r.feed(bytes(tool_identity_event())).is_empty());
    let text = format!("{{\"path\":\"{}", "p".repeat(59));
    assert!(r.feed(bytes(arguments_event(&text))).is_empty());
    assert!(r.has_pending());
    assert_eq!(r.flush_wait(), Some(AFTER));
    let evs = events(&r.flush_due());
    assert_eq!(argument_pieces(&evs), vec![text[..63].to_owned()]);
    assert!(!r.has_pending(), "the held tail waits for the closer");
    assert_eq!(r.flush_wait(), None, "and for no deadline");
    assert!(r.flush_due().is_empty());
    assert!(r.feed(bytes(arguments_event("\"}"))).is_empty());
    assert!(!r.has_pending());
    assert_eq!(
        r.flush_wait(),
        None,
        "seven characters are less than a tail beyond the kept one"
    );
    let mut all = r.feed(bytes(FINISH_EVENT)).to_vec();
    all.extend_from_slice(r.finish().as_ref());
    let tail = format!("{}\"}}", &text[63..]);
    assert_eq!(argument_pieces(&events(&all)), vec![tail]);
}

/// Under deadline timing a remainder of a text field under the tail waits
/// for its own later deadline and then leaves alone.
#[test]
fn a_deadline_releases_a_tiny_remainder_alone_at_its_later_deadline() {
    let mut r = SseRechunker::new(deadline_policy());
    assert!(r.feed(bytes(content_event("ab"))).is_empty());
    assert!(!r.has_pending());
    assert_eq!(r.flush_wait(), Some(TINY_AFTER));
    assert_eq!(contents(&[r.flush_due()]), vec!["ab"]);
    assert_eq!(r.flush_wait(), None);
}

fn chunk(text: &str) -> Bytes {
    Bytes::from(content_event(text))
}

fn contents(frames: &[Bytes]) -> Vec<String> {
    let mut all = Vec::new();
    for frame in frames {
        all.extend_from_slice(frame);
    }
    events(&all)
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .map(str::to_string)
        .collect()
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_merges_tiny_deltas_and_flushes_the_tail() {
    let upstream = stream::iter((0..100).map(|_| Ok::<_, io::Error>(chunk("ab"))));
    let frames: Vec<Bytes> = rechunk_stream(policy(), upstream, NoopObserver)
        .map(|frame| frame.unwrap())
        .collect()
        .await;
    let sizes: Vec<usize> = contents(&frames)
        .iter()
        .map(|c| c.chars().count())
        .collect();
    assert!(
        sizes.iter().all(|&s| s >= policy().min_tail_chars),
        "sizes: {sizes:?}"
    );
    assert_eq!(sizes.iter().sum::<usize>(), 200);
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_flushes_pending_payload_when_upstream_idles() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    for _ in 0..3 {
        tx.send(Ok(chunk("ab"))).await.unwrap();
    }
    // Below the emit threshold: only the idle timer releases it.
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["ababab"]);
    drop(tx);
    assert!(out.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_holds_a_tiny_remainder_across_an_upstream_pause() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    tx.send(Ok(chunk("ab"))).await.unwrap();
    // Quiet for far longer than the idle flush: nothing worth an event yet.
    assert!(tokio::time::timeout(idle() * 4, out.next()).await.is_err());
    tx.send(Ok(chunk("cde"))).await.unwrap();
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["abcde"]);
    // The end of the stream releases what the idle flush held.
    tx.send(Ok(chunk("f"))).await.unwrap();
    drop(tx);
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["f"]);
    assert!(out.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_measures_the_idle_flush_from_the_last_chunk() {
    let window = idle();
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    // Under the emit threshold and inside the window: held.
    tx.send(Ok(chunk("abcde"))).await.unwrap();
    assert!(tokio::time::timeout(window / 5, out.next()).await.is_err());
    // A second delta late in the window starts a new one: nothing leaves
    // until a whole window has passed since that delta, not since the
    // stream began.
    tokio::time::sleep(window * 3 / 5).await;
    tx.send(Ok(chunk("fghij"))).await.unwrap();
    assert!(
        tokio::time::timeout(window * 4 / 5, out.next())
            .await
            .is_err(),
        "held text left before a window had passed since the last delta"
    );
    // And it leaves once that window has passed: bounded from above too,
    // so a window that grew would be noticed.
    let frame = tokio::time::timeout(window / 2, out.next())
        .await
        .expect("the held text leaves once a window has passed since the last delta")
        .unwrap()
        .unwrap();
    assert_eq!(contents(&[frame]), vec!["abcdefghij"]);
    drop(tx);
    assert!(out.next().await.is_none());
}

/// Sends each frame, then pauses for the duration beside it, from a
/// task of its own, so the adapter is polled while they arrive; the
/// sender drops after the last pause.
#[expect(
    clippy::disallowed_methods,
    reason = "a test's feeder; the task ends with its chunks"
)]
fn feed_paced(
    tx: mpsc::Sender<Result<Bytes, io::Error>>,
    frames: Vec<(Bytes, Duration)>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        for (frame, pause) in frames {
            tx.send(Ok(frame)).await.unwrap();
            tokio::time::sleep(pause).await;
        }
    })
}

/// Sends `texts` as content chunks, one every `every`.
fn feed_every(
    tx: mpsc::Sender<Result<Bytes, io::Error>>,
    texts: Vec<&'static str>,
    every: Duration,
) -> tokio::task::JoinHandle<()> {
    feed_paced(
        tx,
        texts.into_iter().map(|text| (chunk(text), every)).collect(),
    )
}

fn reasoning_event(text: &str) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}}}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    )
}

/// Text under the emit threshold leaves when its deadline passes, `after`
/// from the moment the first of it was held, not from the last chunk: a
/// steady trickle of tokens does not keep it waiting.
#[tokio::test(start_paused = true)]
async fn stream_adapter_flushes_held_text_at_its_deadline_whatever_arrives_meanwhile() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        deadline_policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    let start = tokio::time::Instant::now();
    for _ in 0..3 {
        tx.send(Ok(chunk("ab"))).await.unwrap();
    }
    // Below the emit threshold: only the deadline releases it.
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["ababab"]);
    assert_eq!(start.elapsed(), AFTER);

    // A chunk every 100 ms resets nothing: the text held since the first
    // leaves at the same deadline, with what arrived in the meantime.
    let start = tokio::time::Instant::now();
    let feeder = feed_every(
        tx,
        vec!["ghijk", "lmnop", "qrstu"],
        Duration::from_millis(100),
    );
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["ghijklmnopqrstu"]);
    assert_eq!(start.elapsed(), AFTER);
    feeder.await.unwrap();
    assert!(out.next().await.is_none());
}

/// A remainder shorter than the tail waits past the first deadline for
/// text to join it, and leaves alone at the second; text that joins it
/// once the first has passed leaves with it at once.
#[tokio::test(start_paused = true)]
async fn stream_adapter_releases_a_tiny_remainder_at_its_own_later_deadline() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        deadline_policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    let start = tokio::time::Instant::now();
    tx.send(Ok(chunk("ab"))).await.unwrap();
    // Quiet past the first deadline: nothing worth an event yet.
    assert!(tokio::time::timeout(AFTER * 2, out.next()).await.is_err());
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["ab"]);
    assert_eq!(start.elapsed(), TINY_AFTER);

    // "cd" waits as a remainder; "efg" joins it 50 ms after the first
    // deadline and the five leave at once; "h" is left to the end.
    let start = tokio::time::Instant::now();
    let pause = AFTER + Duration::from_millis(50);
    let feeder = feed_every(tx, vec!["cd", "efg", "h"], pause);
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["cdefg"]);
    assert_eq!(start.elapsed(), pause);
    // The end of the stream releases what a deadline has not.
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["h"]);
    assert_eq!(start.elapsed(), pause * 3);
    feeder.await.unwrap();
    assert!(out.next().await.is_none());
}

/// Pacing by time: a token stream is cut into slices of the target once a
/// tail beyond it is held, and what is held when the deadline passes
/// leaves then. Four characters every 30 ms: the seventh chunk (180 ms)
/// crosses the threshold and the slice of twenty leaves at once, the eight
/// left wait and leave at 200 ms from the first chunk, and the chunk after
/// starts a buffer of its own. Every slice of the stream is between the
/// tail and the target; the end releases the last buffer in two, never a
/// tail under five.
#[tokio::test(start_paused = true)]
async fn stream_adapter_cuts_at_the_target_and_flushes_the_rest_at_the_deadline() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(64);
    let mut out = Box::pin(rechunk_stream(
        paced_by_time(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    let start = tokio::time::Instant::now();
    let feeder = feed_every(tx, vec!["abcd"; 20], Duration::from_millis(30));
    let first = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[first]).concat().chars().count(), 20);
    assert_eq!(start.elapsed(), Duration::from_millis(6 * 30));
    let second = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[second]).concat().chars().count(), 8);
    assert_eq!(start.elapsed(), Duration::from_millis(200));
    let mut rest = Vec::new();
    while let Some(frame) = out.next().await {
        rest.push(frame.unwrap());
    }
    feeder.await.unwrap();
    let sizes: Vec<usize> = contents(&rest).iter().map(|c| c.chars().count()).collect();
    assert_eq!(sizes, vec![20, 8, 19, 5], "the rest of the stream");
}

/// Re-slices `frames`, sent behind a tool call's identity, by `policy`:
/// the characters of the call's arguments each output frame carries, and
/// when it left, in milliseconds from the first of `frames`.
async fn argument_timeline(
    policy: RechunkPolicy,
    frames: Vec<(Bytes, Duration)>,
) -> Vec<(usize, u128)> {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(64);
    let mut out = Box::pin(rechunk_stream(
        policy,
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    tx.send(Ok(Bytes::from(tool_identity_event())))
        .await
        .unwrap();
    let identity = out.next().await.unwrap().unwrap();
    assert!(argument_pieces(&events(&identity)).is_empty());
    let start = tokio::time::Instant::now();
    let feeder = feed_paced(tx, frames);
    let mut timed = Vec::new();
    while let Some(frame) = out.next().await {
        let pieces = argument_pieces(&events(&frame.unwrap()));
        let chars: usize = pieces.iter().map(|piece| piece.chars().count()).sum();
        timed.push((chars, start.elapsed().as_millis()));
    }
    feeder.await.unwrap();
    timed
}

/// A tool call's arguments paced by time, four characters every 30 ms
/// behind the call's identity: a slice of the target leaves at the cut;
/// what is held beyond the kept tail leaves 200 ms after the arguments
/// first held a tail beyond it; the tail then waits for no deadline, and
/// the arguments after it wait from their own start, so the stream keeps
/// its cadence instead of a packet per chunk from a deadline long past;
/// the end releases the tail with what joined it. Every slice is between
/// the tail and the target.
#[tokio::test(start_paused = true)]
async fn stream_adapter_times_a_calls_arguments_from_the_tail_beyond_the_kept_one() {
    let every = Duration::from_millis(30);
    let frames = (0..20)
        .map(|_| (Bytes::from(arguments_event("abcd")), every))
        .collect();
    // The cut once 32 are held (210 ms); 200 ms after the third chunk
    // made 12 (60 ms), 11 of the 16 held leave; the cut once 33 are held
    // (450 ms); 200 ms after the chunk that made 13 (300 ms), 12 of the
    // 17 held leave; the end releases the 17 held.
    assert_eq!(
        argument_timeline(paced_by_time(), frames).await,
        vec![(20, 210), (11, 260), (20, 450), (12, 500), (17, 600)]
    );
}

/// A cut that leaves a call's arguments only the tail they keep ends their
/// wait, in the chunk that brought the cut as in the next: the arguments
/// beyond it wait from their own start whether they arrive in the cut's
/// chunk or one of their own at the same moment. Under MiniMax's sizes a
/// cut emits all but the kept tail.
#[tokio::test(start_paused = true)]
async fn stream_adapter_times_a_calls_arguments_the_same_however_chunks_group_them() {
    let first = arguments_event(&"a".repeat(10));
    let cut = arguments_event(&"b".repeat(80));
    let beyond = arguments_event(&"c".repeat(10));
    let pause = Duration::from_millis(100);
    let end = Duration::from_millis(1000);
    let joined = vec![
        (Bytes::from(first.clone()), pause),
        (Bytes::from(format!("{cut}{beyond}")), end),
    ];
    let split = vec![
        (Bytes::from(first), pause),
        (Bytes::from(cut), Duration::ZERO),
        (Bytes::from(beyond), end),
    ];
    // The cut at 100 ms emits 85 of the 90 held; the 10 beyond the kept 5
    // leave `AFTER` from 100 ms, not from the first arguments at 0 ms; the
    // end releases the kept 5.
    let expected = vec![(85, 100), (10, 100 + AFTER.as_millis()), (5, 1100)];
    assert_eq!(
        argument_timeline(deadline_policy(), joined).await,
        expected,
        "the cut and the arguments beyond it in one chunk"
    );
    assert_eq!(
        argument_timeline(deadline_policy(), split).await,
        expected,
        "the arguments beyond the cut in a chunk of their own"
    );
}

/// Text held in the chunk that flushed another field's waits from its
/// own start: a reasoning remainder held 400 ms leaves when content
/// arrives, and the content leaves `after` once its own hold began (once a
/// tail of it is held), not `after` from the reasoning's, long past.
#[tokio::test(start_paused = true)]
async fn stream_adapter_times_text_held_after_a_flush_from_its_own_start() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        deadline_policy(),
        ReceiverStream::new(rx),
        NoopObserver,
    ));
    let start = tokio::time::Instant::now();
    let feeder = feed_paced(
        tx,
        vec![
            (
                Bytes::from(reasoning_event("ab")),
                Duration::from_millis(400),
            ),
            (chunk("cd"), Duration::from_millis(100)),
            (chunk("efg"), Duration::from_millis(400)),
        ],
    );
    let frame = out.next().await.unwrap().unwrap();
    let evs = events(&frame);
    assert_eq!(evs.len(), 1);
    assert_eq!(
        evs[0]["choices"][0]["delta"]["reasoning_content"].as_str(),
        Some("ab")
    );
    assert_eq!(start.elapsed(), Duration::from_millis(400));
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[frame]), vec!["cdefg"]);
    assert_eq!(start.elapsed(), Duration::from_millis(400) + AFTER);
    feeder.await.unwrap();
    assert!(out.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_delivers_the_tail_before_an_upstream_error() {
    let upstream = stream::iter(vec![Ok(chunk("ab")), Err(io::Error::other("boom"))]);
    let mut out = Box::pin(rechunk_stream(policy(), upstream, NoopObserver));
    let tail = out.next().await.unwrap().unwrap();
    assert_eq!(contents(&[tail]), vec!["ab"]);
    assert!(out.next().await.unwrap().is_err());
    assert!(out.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_ends_cleanly_when_the_veto_lands_on_the_tail() {
    // The upstream errors with text still held; the observer vetoes the
    // tail's slice, so the policy's error frame is the last thing the
    // client sees and the upstream's error is not yielded after it.
    let upstream = stream::iter(vec![Ok(chunk("ab")), Err(io::Error::other("boom"))]);
    let mut out = Box::pin(rechunk_stream(
        policy(),
        upstream,
        Watcher::vetoing_after(0),
    ));
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(frame.as_ref(), POLICY_ERROR_FRAME.as_bytes());
    assert!(out.next().await.is_none());
}

/// What an observer was shown, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Seen {
    Open,
    Slice(DeltaField, String),
    End,
}

/// Records what it is shown, and lets `allow` slices out before it ends
/// the stream on the next one.
#[derive(Clone)]
struct Watcher {
    seen: Arc<Mutex<Vec<Seen>>>,
    allow: usize,
}

impl Watcher {
    fn recording() -> Self {
        Self::vetoing_after(usize::MAX)
    }

    fn vetoing_after(allow: usize) -> Self {
        Self {
            seen: Arc::default(),
            allow,
        }
    }

    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

impl DeltaObserver for Watcher {
    fn open(&mut self) {
        self.seen.lock().unwrap().push(Seen::Open);
    }

    fn on_slice(&mut self, slice: DeltaSlice<'_>) -> Verdict {
        self.seen
            .lock()
            .unwrap()
            .push(Seen::Slice(slice.field, slice.text.to_owned()));
        if self.allow == 0 {
            return Verdict::Terminate(policy_stop());
        }
        self.allow -= 1;
        Verdict::Continue
    }

    fn end(&mut self) {
        self.seen.lock().unwrap().push(Seen::End);
    }
}

fn policy_stop() -> StreamStop {
    StreamStop {
        message: "the response was ended by a policy".to_owned(),
        error_type: "policy_violation".to_owned(),
    }
}

const POLICY_ERROR_FRAME: &str = "data: {\"error\":{\"message\":\"the response was ended by a policy\",\"type\":\"policy_violation\"}}\n\n";

/// The slices of the emitted events, in order: what the client sees.
fn emitted_slices(all: &[u8]) -> Vec<Seen> {
    events(all)
        .iter()
        .filter_map(|event| {
            let delta = &event["choices"][0]["delta"];
            for field in PAYLOAD_FIELDS {
                if let Some(text) = delta[field].as_str() {
                    return Some(Seen::Slice(DeltaField::Text(field), text.to_owned()));
                }
            }
            let call = &delta["tool_calls"][0];
            call["function"]["arguments"]
                .as_str()
                .filter(|text| !text.is_empty())
                .map(|text| {
                    Seen::Slice(
                        DeltaField::ToolArguments(call["index"].as_u64()),
                        text.to_owned(),
                    )
                })
        })
        .collect()
}

/// A stream with every kind of slice: a role, reasoning in tokens, one
/// large content delta, a tool call's identity and its arguments in
/// pieces, then the finish.
fn mixed_stream() -> Vec<String> {
    let mut frames = vec![
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n"
            .to_string(),
    ];
    frames.extend((0..60).map(|_| {
        "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"th\"}}]}\n\n"
            .to_string()
    }));
    frames.push(content_event(&"c".repeat(400)));
    frames.push(tool_identity_event());
    frames.extend((0..30).map(|i| arguments_event(&format!("{{\"k{i}\":1}}"))));
    frames.push(FINISH_EVENT.to_string());
    frames
}

fn run_watched(frames: &[String], watcher: Watcher) -> Vec<u8> {
    let mut r = SseRechunker::with_observer(policy(), watcher);
    let mut all = Vec::new();
    for frame in frames {
        all.extend_from_slice(r.feed(bytes(frame)).as_ref());
    }
    all.extend_from_slice(r.finish().as_ref());
    all
}

#[test]
fn the_observer_sees_every_slice_in_the_order_the_client_does() {
    let watcher = Watcher::recording();
    let all = run_watched(&mixed_stream(), watcher.clone());
    let mut expected = vec![Seen::Open];
    expected.extend(emitted_slices(&all));
    expected.push(Seen::End);
    let seen = watcher.seen();
    assert_eq!(seen, expected);
    // Every kind of slice was in it, more than one of each, and the text
    // of a field came through whole.
    let of = |field: DeltaField| -> Vec<&str> {
        seen.iter()
            .filter_map(|s| match s {
                Seen::Slice(f, text) if *f == field => Some(text.as_str()),
                _ => None,
            })
            .collect()
    };
    let reasoning = of(DeltaField::Text("reasoning_content"));
    let content = of(DeltaField::Text("content"));
    let arguments = of(DeltaField::ToolArguments(Some(0)));
    assert!(reasoning.len() > 1 && content.len() > 1 && arguments.len() > 1);
    assert_eq!(reasoning.concat(), "th".repeat(60));
    assert_eq!(content.concat(), "c".repeat(400));
    let pieces: String = (0..30).map(|i| format!("{{\"k{i}\":1}}")).collect();
    assert_eq!(arguments.concat(), pieces);
}

#[test]
fn an_observer_that_never_objects_leaves_the_bytes_as_they_are() {
    let frames = mixed_stream();
    let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
    assert_eq!(run_watched(&frames, Watcher::recording()), run(&refs));
}

#[test]
fn a_vetoing_observer_ends_the_stream_with_the_error_event_and_nothing_after_it() {
    let watcher = Watcher::vetoing_after(2);
    let mut r = SseRechunker::with_observer(policy(), watcher.clone());
    // 500 characters: three slices are ready at once, the third is vetoed.
    let all = r.feed(bytes(content_event(&"a".repeat(500))));
    let text = String::from_utf8(all.to_vec()).unwrap();
    let evs = events(&all);
    assert_eq!(content_sizes(&evs), vec![160, 160]);
    assert_eq!(evs.len(), 3, "{text}");
    assert_eq!(
        evs[2],
        serde_json::json!({"error": {
            "message": "the response was ended by a policy",
            "type": "policy_violation",
        }})
    );
    assert!(text.ends_with(POLICY_ERROR_FRAME), "{text}");
    assert_eq!(r.stopped(), Some(&policy_stop()));
    // The vetoed slice and the remainder never leave, and neither does
    // anything the upstream sends afterwards: no finish, no [DONE].
    assert!(!r.has_pending());
    assert!(r.flush_pending().is_empty());
    assert!(r.feed(bytes(content_event("more"))).is_empty());
    assert!(r.feed(bytes(FINISH_EVENT)).is_empty());
    assert!(r.feed(bytes(b"data: [DONE]\n\n")).is_empty());
    assert!(r.finish().is_empty());
    // The observer saw the slice it vetoed and nothing after it; the
    // stream was its to end, so there is no end call.
    let seen = watcher.seen();
    assert_eq!(seen.len(), 4, "{seen:?}");
    assert_eq!(seen[0], Seen::Open);
    assert!(matches!(&seen[3], Seen::Slice(DeltaField::Text("content"), t) if t.len() == 160));
}

#[test]
fn a_veto_on_the_tail_replaces_it_with_the_error_event() {
    let watcher = Watcher::vetoing_after(0);
    let mut r = SseRechunker::with_observer(policy(), watcher.clone());
    // Held back: too short for a slice until the stream ends.
    assert!(r.feed(bytes(content_event("hi"))).is_empty());
    assert_eq!(r.finish().as_ref(), POLICY_ERROR_FRAME.as_bytes());
    assert_eq!(
        watcher.seen(),
        vec![
            Seen::Open,
            Seen::Slice(DeltaField::Text("content"), "hi".to_owned())
        ]
    );
}

#[test]
fn a_veto_on_arguments_ends_the_stream_too() {
    let mut r = SseRechunker::with_observer(policy(), Watcher::vetoing_after(0));
    let mut all = Vec::new();
    all.extend_from_slice(r.feed(bytes(tool_identity_event())).as_ref());
    all.extend_from_slice(r.feed(bytes(arguments_event(&"x".repeat(100)))).as_ref());
    let evs = events(&all);
    assert_eq!(evs.len(), 2, "{}", String::from_utf8_lossy(&all));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        Value::from("write_file")
    );
    assert_eq!(evs[1]["error"]["type"], Value::from("policy_violation"));
    assert!(r.feed(bytes(FINISH_EVENT)).is_empty());
}

#[tokio::test(start_paused = true)]
async fn stream_adapter_ends_on_the_observers_stop_and_lets_the_upstream_go() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(8);
    let mut out = Box::pin(rechunk_stream(
        policy(),
        ReceiverStream::new(rx),
        Watcher::vetoing_after(0),
    ));
    tx.send(Ok(chunk(&"a".repeat(100)))).await.unwrap();
    let frame = out.next().await.unwrap().unwrap();
    assert_eq!(frame.as_ref(), POLICY_ERROR_FRAME.as_bytes());
    // The stream ends while the upstream is still sending, and ending it
    // lets the upstream go: the sender finds its reader gone, and what it
    // sends next has nowhere to go.
    assert!(out.next().await.is_none());
    assert!(tx.is_closed());
    assert!(tx.send(Ok(chunk("more"))).await.is_err());
}

/// A cumulative usage snapshot of `tokens` completion tokens, as the
/// engine writes it on every delta under continuous usage.
fn usage_json(tokens: u64) -> String {
    format!(
        "{{\"prompt_tokens\":3,\"completion_tokens\":{tokens},\"total_tokens\":{}}}",
        tokens + 3
    )
}

/// A content delta carrying the snapshot of `tokens` completion tokens
/// after its choices, where the engine's events carry it.
fn content_with_usage(text: &str, tokens: u64) -> String {
    format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}],\"usage\":{}}}\n\n",
        serde_json::to_string(text).unwrap(),
        usage_json(tokens)
    )
}

/// `frame`, one of this module's fixtures, with the snapshot of `tokens`
/// completion tokens after its choices.
fn with_usage(frame: &str, tokens: u64) -> String {
    let body = frame
        .strip_suffix("]}\n\n")
        .expect("a fixture ending with its choices");
    format!("{body}],\"usage\":{}}}\n\n", usage_json(tokens))
}

/// The `completion_tokens` of the events carrying a snapshot, in order.
fn snapshots(evs: &[Value]) -> Vec<u64> {
    evs.iter()
        .filter_map(|e| e["usage"]["completion_tokens"].as_u64())
        .collect()
}

/// Under continuous usage (`stream_options.continuous_usage_stats`) every
/// token delta carries a cumulative usage snapshot. It rides the slices:
/// 100 two-character deltas leave as the three slices the policy cuts,
/// each carrying the latest snapshot after its choices. Read as a
/// barrier, every such delta left as a two-character event and an
/// empty-delta usage event: 200 events, every slice the tiny delta the
/// contract forbids. The observer sees the slices as it does without
/// usage: their text, nothing of the usage.
#[test]
fn a_usage_snapshot_on_every_token_makes_no_event_per_token() {
    let frames: Vec<String> = (1..=100).map(|i| content_with_usage("ab", i)).collect();
    let watcher = Watcher::recording();
    let all = run_watched(&frames, watcher.clone());
    let evs = events(&all);
    assert_eq!(evs.len(), 3, "{}", String::from_utf8_lossy(&all));
    assert_eq!(content_sizes(&evs), vec![80, 80, 40]);
    assert_eq!(snapshots(&evs), vec![40, 80, 100]);
    let first = format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}],\"usage\":{}}}\n\n",
        "ab".repeat(40),
        usage_json(40)
    );
    let text = String::from_utf8(all.clone()).unwrap();
    assert!(text.starts_with(&first), "{text}");
    let mut expected = vec![Seen::Open];
    expected.extend(emitted_slices(&all));
    expected.push(Seen::End);
    assert_eq!(watcher.seen(), expected);
}

/// A cut carries the latest snapshot, and the snapshot rides whole (the
/// prompt tokens and their details with it); nothing is summed or
/// derived: 90 characters in three deltas with snapshots of 11, 25 and
/// 45 tokens leave as one slice (the policy cuts up to 160 once 80 are
/// held) carrying 45, and a fourth delta of 10 with 49 leaves at the end
/// carrying 49.
#[test]
fn a_slice_carries_the_latest_cumulative_snapshot_whole() {
    let mut r = SseRechunker::new(policy());
    let mut all = Vec::new();
    for (width, tokens) in [(30, 11), (30, 25), (30, 45), (10, 49)] {
        let frame = format!(
            "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}],\"usage\":{{\"prompt_tokens\":3,\"completion_tokens\":{tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":2}}}}}}\n\n",
            "中".repeat(width),
            tokens + 3
        );
        all.extend_from_slice(r.feed(bytes(frame)).as_ref());
    }
    all.extend_from_slice(r.finish().as_ref());
    let evs = events(&all);
    assert_eq!(content_sizes(&evs), vec![90, 10]);
    assert_eq!(snapshots(&evs), vec![45, 49]);
    for e in &evs {
        assert_eq!(e["usage"]["prompt_tokens"], 3);
        assert_eq!(e["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
        assert_eq!(
            e["usage"]["total_tokens"].as_u64().unwrap(),
            e["usage"]["completion_tokens"].as_u64().unwrap() + 3
        );
    }
}

/// A delta the policy splits repeats its snapshot on every slice: 200
/// characters with one snapshot of 50 leave as a slice of 160 and one of
/// 40, both carrying 50. The snapshot is the engine's count for the
/// whole delta; a slice's share of it is not derived.
#[test]
fn a_split_delta_repeats_its_snapshot_on_every_slice() {
    let all = run(&[&content_with_usage(&"x".repeat(200), 50)]);
    let evs = events(&all);
    assert_eq!(content_sizes(&evs), vec![160, 40]);
    assert_eq!(snapshots(&evs), vec![50, 50]);
}

/// Text held with one snapshot that leaves because of a later event
/// carrying text and a finish (the one arm where the event's snapshot
/// is remembered before the held text leaves, so the merged text is not
/// split) carries that later snapshot, and so does the finish frame.
/// Where the finish opens something too (a role with it), the opener,
/// its text and the closing frame all carry it: a snapshot ends nothing,
/// so no chunk of a stream under continuous usage goes without one.
#[test]
fn text_merged_with_a_finishing_delta_carries_the_finishing_snapshot() {
    let last = format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"!\"}},\"finish_reason\":\"stop\"}}],\"usage\":{}}}\n\n",
        usage_json(8)
    );
    let all = run(&[&content_with_usage("hello", 7), &last]);
    let evs = events(&all);
    assert_eq!(evs.len(), 2, "{}", String::from_utf8_lossy(&all));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hello!")
    );
    assert_eq!(evs[0]["choices"][0]["finish_reason"], Value::Null);
    assert_eq!(evs[1]["choices"][0]["finish_reason"], Value::from("stop"));
    assert!(evs[1]["choices"][0]["delta"]["content"].is_null());
    assert_eq!(snapshots(&evs), vec![8, 8]);

    let opening_finish = format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"!\"}},\"finish_reason\":\"stop\"}}],\"usage\":{}}}\n\n",
        usage_json(9)
    );
    let all = run(&[&content_with_usage("hello", 7), &opening_finish]);
    let evs = events(&all);
    assert_eq!(evs.len(), 4, "{}", String::from_utf8_lossy(&all));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hello")
    );
    assert_eq!(
        evs[1]["choices"][0]["delta"]["role"],
        Value::from("assistant")
    );
    assert_eq!(
        evs[1]["usage"]["completion_tokens"], 9,
        "the opener carries the snapshot"
    );
    assert_eq!(evs[1]["choices"][0]["finish_reason"], Value::Null);
    assert_eq!(evs[2]["choices"][0]["delta"]["content"], Value::from("!"));
    assert_eq!(evs[3]["choices"][0]["finish_reason"], Value::from("stop"));
    assert_eq!(snapshots(&evs), vec![7, 9, 9, 9]);
}

/// A snapshot on an empty delta (a token that decoded to no text, a
/// consumed parser marker) updates what the held text will carry and
/// neither flushes it nor makes an event; the role that opens the stream
/// goes out as it came, its own snapshot with it.
#[test]
fn an_intermediate_snapshot_on_an_empty_delta_updates_it_without_flushing() {
    for field in ["content", "reasoning_content"] {
        let frame = |text: &str, tokens: u64| {
            format!(
                "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"{field}\":\"{text}\"}}}}],\"usage\":{}}}\n\n",
                usage_json(tokens)
            )
        };
        let mut r = SseRechunker::new(policy());
        let opener = events(&r.feed(bytes(frame("abc", 3))));
        assert_eq!(opener.len(), 1, "{field}");
        assert_eq!(
            opener[0]["choices"][0]["delta"]["role"],
            Value::from("assistant")
        );
        assert!(opener[0]["choices"][0]["delta"][field].is_null());
        assert_eq!(opener[0]["usage"]["completion_tokens"], 3);
        for (text, tokens) in [("", 4), ("def", 7), ("", 8), ("ghi", 11), ("", 12)] {
            assert!(
                r.feed(bytes(frame(text, tokens))).is_empty(),
                "{field} at {tokens}"
            );
        }
        let evs = events(&r.finish());
        assert_eq!(evs.len(), 1, "{field}");
        assert_eq!(evs[0]["choices"][0]["delta"][field], "abcdefghi");
        assert_eq!(evs[0]["usage"]["completion_tokens"], 12);
    }
}

/// A snapshot with nothing to ride on is forwarded whole, and the final
/// usage frame (`choices: []`) stays a barrier: the held text leaves
/// first with the snapshot it was held with, then the frame as it came.
#[test]
fn a_snapshot_with_nothing_to_ride_on_is_forwarded_and_the_final_frame_stays_a_barrier() {
    let empty = |tokens: u64| {
        format!(
            "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{}}}}],\"usage\":{}}}\n\n",
            usage_json(tokens)
        )
    };
    assert_eq!(run(&[&empty(4)]), empty(4).as_bytes());
    let terminal = format!(
        "data: {{\"id\":\"x\",\"choices\":[],\"usage\":{}}}\n\n",
        usage_json(8)
    );
    let mut r = SseRechunker::new(policy());
    assert!(r.feed(bytes(content_event("hello"))).is_empty());
    assert!(
        r.feed(bytes(empty(7))).is_empty(),
        "the held text carries the snapshot instead"
    );
    let all = r.feed(bytes(&terminal));
    assert!(r.finish().is_empty());
    let evs = events(&all);
    assert_eq!(evs.len(), 2, "{}", String::from_utf8_lossy(&all));
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hello")
    );
    assert_eq!(evs[0]["usage"]["completion_tokens"], 7);
    assert_eq!(evs[1]["choices"], serde_json::json!([]));
    assert_eq!(evs[1]["usage"]["completion_tokens"], 8);
    assert!(String::from_utf8_lossy(&all).ends_with(&terminal));
}

/// `usage: null` is not a snapshot: a stream of such deltas is sliced
/// as one without usage, its slices keep the placeholder and carry no
/// usage object, and a null after a snapshot leaves the snapshot
/// standing.
#[test]
fn a_null_usage_is_not_a_snapshot() {
    let with_null = |text: &str| {
        format!(
            "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}}}}],\"usage\":null}}\n\n",
            serde_json::to_string(text).unwrap()
        )
    };
    let frames: Vec<String> = (0..50)
        .flat_map(|_| [with_null("ab"), with_null("")])
        .collect();
    let refs: Vec<&str> = frames.iter().map(String::as_str).collect();
    let all = run(&refs);
    let evs = events(&all);
    assert_eq!(evs.len(), 2, "{}", String::from_utf8_lossy(&all));
    assert_eq!(content_sizes(&evs), vec![80, 20]);
    assert!(
        evs.iter().all(|e| e.get("usage") == Some(&Value::Null)),
        "{evs:?}"
    );
    let mut r = SseRechunker::new(policy());
    assert!(r.feed(bytes(content_with_usage("abc", 3))).is_empty());
    assert!(r.feed(bytes(with_null("de"))).is_empty());
    let evs = events(&r.finish());
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("abcde")
    );
    assert_eq!(snapshots(&evs), vec![3]);
}

/// A stream without any snapshot keeps its bytes: the slices carry no
/// usage member.
#[test]
fn a_stream_without_usage_keeps_its_bytes() {
    let content = "c".repeat(100);
    let arguments = "{\"path\":\"a.txt\"}";
    let all = run(&[
        &content_event(&content),
        &tool_identity_event(),
        &arguments_event(arguments),
        FINISH_EVENT,
    ]);
    let expected = format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{content}\"}},\"finish_reason\":null}}]}}\n\n\
         {identity}\
         data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":{args}}}}}]}},\"finish_reason\":null}}]}}\n\n\
         {FINISH_EVENT}",
        identity = tool_identity_event(),
        args = serde_json::to_string(arguments).unwrap(),
    );
    assert_eq!(String::from_utf8(all).unwrap(), expected);
}

/// Tool-call argument slices carry the snapshot too, and a structural
/// frame (the call's identity, the finish) carries its own: text held
/// ahead of it leaves with the snapshot it was held with.
#[test]
fn tool_argument_slices_and_structural_frames_carry_their_snapshots() {
    let arguments = "{\"path\":\"a.txt\"}";
    let all = run(&[
        &content_with_usage("hi there", 1),
        &with_usage(&tool_identity_event(), 2),
        &with_usage(&arguments_event(arguments), 3),
        &with_usage(FINISH_EVENT, 4),
    ]);
    let evs = events(&all);
    assert_eq!(evs.len(), 4, "{}", String::from_utf8_lossy(&all));
    assert_eq!(snapshots(&evs), vec![1, 2, 3, 4]);
    assert_eq!(
        evs[0]["choices"][0]["delta"]["content"],
        Value::from("hi there")
    );
    assert_eq!(
        evs[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
        Value::from(arguments)
    );
    assert_eq!(
        evs[3]["choices"][0]["finish_reason"],
        Value::from("tool_calls")
    );
}

/// An event forwarded whole for its choice metadata (logprobs) brings a
/// snapshot the slices after it carry: the text held before it leaves
/// with the snapshot it was held with, and a later `usage: null` chunk
/// keeps the newer one standing, so the usage the client reads never
/// goes back (1, 2, 2, not 1, 2, 1).
#[test]
fn a_snapshot_on_a_forwarded_metadata_event_is_carried_on() {
    let with_logprobs = format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"cd\"}},\"logprobs\":{{\"content\":[{{\"token\":\"cd\",\"logprob\":-0.1}}]}},\"finish_reason\":null}}],\"usage\":{}}}\n\n",
        usage_json(2)
    );
    let with_null = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ef\"}}],\"usage\":null}\n\n";
    let evs = events(&run(&[
        &content_with_usage("ab", 1),
        &with_logprobs,
        with_null,
    ]));
    assert_eq!(evs.len(), 3, "{evs:?}");
    assert_eq!(evs[0]["choices"][0]["delta"]["content"], "ab");
    assert!(evs[1]["choices"][0]["logprobs"].is_object(), "{evs:?}");
    assert_eq!(evs[2]["choices"][0]["delta"]["content"], "ef");
    assert_eq!(snapshots(&evs), vec![1, 2, 2]);
}

/// A stream that states its usage once keeps the usage object on its
/// closing event alone: where that event opens something too, neither
/// the opener nor the text carries it (the text keeps the `usage: null`
/// placeholder).
#[test]
fn a_once_only_usage_stays_on_the_closing_half() {
    let with_null = "data: {\"id\":\"x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}],\"usage\":null}\n\n";
    let closing = format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"!\"}},\"finish_reason\":\"stop\"}}],\"usage\":{}}}\n\n",
        usage_json(6)
    );
    let evs = events(&run(&[with_null, &closing]));
    let last = evs.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop", "{evs:?}");
    assert_eq!(snapshots(&evs), vec![6], "{evs:?}");
    assert!(
        evs[..evs.len() - 1].iter().all(|e| !e["usage"].is_object()),
        "{evs:?}"
    );
    let texts: Vec<&Value> = evs
        .iter()
        .filter(|e| e["choices"][0]["delta"]["content"].is_string())
        .collect();
    assert_eq!(texts.len(), 2, "{evs:?}");
    assert!(texts.iter().all(|e| e.get("usage") == Some(&Value::Null)));
}

/// Only the event that ends the stream holds a once-only usage object
/// back. An event that closes earlier text for a field this module does
/// not merge (`refusal`) ends nothing: its usage object is a snapshot
/// even after `usage: null` chunks, and the slices from it on carry it.
#[test]
fn an_unmerged_field_does_not_make_a_snapshot_once_only() {
    let with_null = |text: &str| {
        format!(
            "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}}}}],\"usage\":null}}\n\n"
        )
    };
    let unmerged = format!(
        "data: {{\"id\":\"x\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"cd\",\"refusal\":\"note\"}},\"finish_reason\":null}}],\"usage\":{}}}\n\n",
        usage_json(2)
    );
    let evs = events(&run(&[&with_null("ab"), &unmerged, &with_null("ef")]));
    let texts: Vec<&str> = evs
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(texts, ["abcd", "ef"], "{evs:?}");
    assert_eq!(snapshots(&evs), vec![2, 2, 2], "{evs:?}");
}

/// Where each slice an observer is shown lies in memory: its address and
/// its length in bytes.
#[derive(Clone, Default)]
struct Places(Arc<Mutex<Vec<(usize, usize)>>>);

impl DeltaObserver for Places {
    fn on_slice(&mut self, slice: DeltaSlice<'_>) -> Verdict {
        let place = (slice.text.as_ptr().addr(), slice.text.len());
        self.0.lock().unwrap().push(place);
        Verdict::Continue
    }
}

/// Feeds one frame and asserts that each of its slices was read from the
/// place right behind the slice before it: no cut moved the text that was
/// still waiting.
fn assert_one_frame_is_cut_in_place(frame: &str) {
    let places = Places::default();
    let mut r = SseRechunker::with_observer(policy(), places.clone());
    let _ = r.feed(bytes(frame));
    let places = places.0.lock().unwrap();
    assert!(places.len() >= 50, "slices: {}", places.len());
    for (n, pair) in places.windows(2).enumerate() {
        let (at, len) = pair[0];
        assert_eq!(
            pair[1].0,
            at + len,
            "slice {} was moved before it was read",
            n + 1
        );
    }
}

/// One large delta is cut where it lies. A cut that moves the waiting tail
/// to the front of the buffer costs one delta of N bytes about
/// N * N / (2 * slice) moved bytes inside a single feed, which never yields
/// to the runtime. The text is two bytes a character, so the places step by
/// bytes.
#[test]
fn the_slices_of_one_large_delta_are_cut_in_place() {
    assert_one_frame_is_cut_in_place(&content_event(&"é".repeat(16_000)));
}

/// The arguments of a tool call wait in the same kind of buffer: one large
/// piece of them is cut where it lies too.
#[test]
fn the_slices_of_one_large_argument_piece_are_cut_in_place() {
    assert_one_frame_is_cut_in_place(&arguments_event(&"é".repeat(16_000)));
}

/// The slices that left are dropped from the front of the buffer when the
/// next delta arrives, so the buffer of a long stream holds the waiting
/// tail and the newest delta, never the stream so far.
#[test]
fn the_emitted_front_leaves_the_buffer_when_more_text_arrives() {
    let delta = "é".repeat(1_000);
    let frame = content_event(&delta);
    let mut r = SseRechunker::new(policy());
    let mut longest = 0;
    for _ in 0..200 {
        let _ = r.feed(bytes(&frame));
        let held = r.fields.iter().map(|pending| pending.text.len()).max();
        longest = longest.max(held.unwrap_or(0));
    }
    assert!(
        longest <= 2 * delta.len(),
        "the buffer reached {longest} bytes for deltas of {}",
        delta.len()
    );
}

/// The buffer by itself: a cut takes bytes and characters off the front of
/// what waits, a push appends behind it, and a cleared buffer waits with
/// nothing and takes text again.
#[test]
fn a_pending_buffer_reads_what_waits_behind_its_cuts() {
    let mut pending = Pending::default();
    pending.push("héllo wörld");
    pending.cut(3, 2);
    assert_eq!((pending.rest(), pending.chars), ("llo wörld", 9));
    pending.push("!");
    assert_eq!((pending.rest(), pending.chars), ("llo wörld!", 10));
    assert_eq!(pending.text, "llo wörld!");
    pending.cut(4, 4);
    pending.clear();
    assert_eq!((pending.rest(), pending.chars), ("", 0));
    pending.push("again");
    assert_eq!((pending.rest(), pending.chars), ("again", 5));
}
