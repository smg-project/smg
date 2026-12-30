//! Streamed SSE response inspection and expectations for non-open sends.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::{
    cell::StreamRead,
    script::{
        open::{fails, Events, Last, DONE, LAST_EVENTS},
        Answer,
    },
};

/// Observed properties of one completed event-stream answer.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct StreamSummary {
    events: u64,
    done: bool,
    usage: bool,
    error: bool,
}

fn ok(cond: bool, msg: &str) -> Result<(), String> {
    cond.then_some(()).ok_or_else(|| msg.into())
}

pub(crate) fn strip_route(path: &str) -> &str {
    path.split(['?', '#']).next().unwrap_or(path)
}

/// Parses one completed SSE answer and validates framing, JSON payloads, and frame order.
fn inspect(body: &str, ct: Option<&str>, path: &str) -> Result<StreamSummary, String> {
    let media = ct
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim();
    ok(
        media.eq_ignore_ascii_case("text/event-stream"),
        "is no event stream",
    )?;
    let path = strip_route(path);
    let last = LAST_EVENTS
        .iter()
        .find_map(|&(r, l)| (r == path).then_some(l));
    let (mut parser, mut finished, mut out) =
        (Events::default(), BTreeSet::new(), StreamSummary::default());
    let (mut u_only, mut stage, mut in_block, mut top_err) = (false, 0_u8, false, false);
    for &byte in body.as_bytes() {
        let Some(data) = parser.read(byte).map_err(str::to_string)? else {
            continue;
        };
        ok(!out.done, "carries an event after its terminal event")?;
        if data == DONE.as_bytes() {
            ok(
                last == Some(Last::Done),
                "unexpected `[DONE]` on this route",
            )?;
            out.done = true;
            continue;
        }
        let ev: Value = serde_json::from_slice(&data).map_err(|_| "carries a non-JSON event")?;
        if matches!(last, Some(Last::OfType(k)) if ev["type"] == k) {
            ok(
                out.error || stage == 2,
                "`message_stop` before `message_delta`",
            )?;
            out.done = true;
            continue;
        }
        ok(!top_err, "carries an event after error event")?;
        out.events += 1;
        out.error |= fails(&ev);
        if ev["type"] == "error" || !ev["error"].is_null() {
            top_err = true;
            continue;
        }
        let has_u = ev["usage"].is_object();
        if path == "/v1/messages" {
            match ev["type"].as_str().unwrap_or_default() {
                "message_start" => {
                    ok(stage == 0, "second `message_start`")?;
                    stage = 1;
                }
                k @ ("content_block_start" | "content_block_delta" | "content_block_stop") => {
                    ok(stage > 0, "block before `message_start`")?;
                    ok(stage < 2, "block after `message_delta`")?;
                    let start = k == "content_block_start";
                    let why = if start {
                        "nested `content_block_start`"
                    } else {
                        "block without `content_block_start`"
                    };
                    ok(in_block != start, why)?;
                    in_block = k != "content_block_stop";
                }
                "message_delta" => {
                    ok(stage > 0, "`message_delta` before `message_start`")?;
                    ok(!in_block, "`message_delta` before `content_block_stop`")?;
                    stage = 2;
                    out.usage |= has_u;
                }
                _ => {}
            }
        } else if path == "/generate" {
            let meta = &ev["meta_info"];
            out.usage |= !meta["finish_reason"].is_null()
                && meta["prompt_tokens"].is_u64()
                && meta["completion_tokens"].is_u64();
        } else {
            let choices = ev["choices"].as_array();
            let any = choices.is_some_and(|c| !c.is_empty());
            ok(!(u_only && any), "choice frame after usage frame")?;
            for c in choices.into_iter().flatten() {
                if let Some(i) = c["index"].as_u64() {
                    ok(!finished.contains(&i), "choice frame after finish frame")?;
                    if c["finish_reason"].is_string() {
                        finished.insert(i);
                    }
                }
            }
            out.usage |= has_u;
            u_only |= has_u && !any;
        }
    }
    ok(!parser.begun(), "is cut mid-event")?;
    Ok(out)
}

pub(super) fn check(of: &str, want: StreamRead, got: &[Answer], path: &str, out: &mut Vec<String>) {
    let mut bad = Vec::new();
    for (i, a) in got.iter().enumerate().filter(|(_, a)| a.came()) {
        let ct = a.headers.get("content-type").map(String::as_str);
        let res = inspect(&a.body, ct, path).and_then(|s| {
            if let Some(b) = want.events.filter(|b| !b.holds(s.events)) {
                return Err(format!("carried {} event(s), expected {b}", s.events));
            }
            let flags = [
                (want.done, s.done, "terminal event"),
                (want.usage, s.usage, "usage frame"),
                (want.error, s.error, "error event"),
            ];
            for (w, g, name) in flags {
                if let Some(e) = w.filter(|&e| g != e) {
                    return Err(format!(
                        "carried {} {name}",
                        if e { "no" } else { "an unexpected" }
                    ));
                }
            }
            Ok(())
        });
        if let Err(why) = res {
            bad.push((i, why));
        }
    }
    if let Some((first, why)) = bad.first() {
        let (n, total, at) = (bad.len(), got.len(), first + 1);
        out.push(format!(
            "`{of}`: {n} of {total} answers break `answers.stream`; answer {at}: {why}"
        ));
    }
}

#[cfg(test)]
#[path = "../../tests/unit/expect/stream/tests.rs"]
mod tests;
