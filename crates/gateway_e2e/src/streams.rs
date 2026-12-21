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
pub struct StreamSummary {
    pub events: u64,
    pub done: bool,
    pub usage: bool,
    pub error: bool,
}

fn ok(cond: bool, msg: &str) -> Result<(), String> {
    cond.then_some(()).ok_or_else(|| msg.into())
}

/// Parses one completed SSE answer and validates framing, JSON payloads, and frame order.
pub fn inspect(body: &str, ct: Option<&str>, path: &str) -> Result<StreamSummary, String> {
    let head = ct.unwrap_or_default().trim_start();
    let is_sse = head
        .get(..17)
        .is_some_and(|h| h.eq_ignore_ascii_case("text/event-stream"));
    ok(is_sse, "is no event stream")?;
    let last = LAST_EVENTS
        .iter()
        .find_map(|&(r, l)| (r == path).then_some(l));
    let (mut parser, mut finished, mut out) =
        (Events::default(), BTreeSet::new(), StreamSummary::default());
    let (mut u_only, mut stage) = (false, 0_u8);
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
        let is_err = fails(&ev);
        out.error |= is_err;
        if matches!(last, Some(Last::OfType(k)) if ev["type"] == k) {
            out.done = true;
            continue;
        }
        out.events += 1;
        if is_err {
            continue;
        }
        let has_u = ev["usage"].is_object();
        if path == "/v1/messages" {
            match ev["type"].as_str().unwrap_or_default() {
                "message_start" => {
                    ok(stage == 0, "second `message_start`")?;
                    stage = 1;
                }
                k if k.starts_with("content_block_") => {
                    ok(stage > 0, "block before `message_start`")?;
                    ok(stage < 2, "block after `message_delta`")?;
                }
                "message_delta" => {
                    ok(stage > 0, "`message_delta` before `message_start`")?;
                    stage = 2;
                    out.usage |= has_u;
                }
                _ => {}
            }
        } else if path == "/generate" {
            out.usage |= has_u || ev.pointer("/meta_info/completion_tokens").is_some();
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

pub(crate) fn check(of: &str, want: StreamRead, got: &[Answer], path: &str, out: &mut Vec<String>) {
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
#[path = "../tests/unit/streams/tests.rs"]
mod tests;
