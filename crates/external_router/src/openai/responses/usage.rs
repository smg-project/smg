//! The usage that a provider states in a Responses answer, for the host's [`UsageSink`].

use std::{
    pin::Pin,
    task::{ready, Context, Poll},
    time::Duration,
};

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use openai_protocol::event_types::ResponseEvent;
use serde_json::Value;
use tokio::time::timeout;
use tracing::warn;

use crate::{
    sse::{SseDecodeError, SseDecoder, SseFrame},
    usage::{CallUsage, UsageSink},
};

/// Bytes in which an event has to end, its blank line included: past them the call's usage is
/// unknown.
const EVENT_BOUND: usize = 8 * 1024 * 1024;

/// `None` unless both counts are stated, in the layout of Responses or in that of chat.
fn usage_of(response: &Value) -> Option<CallUsage> {
    let usage = response.get("usage")?;
    let count = |value: &Value| Some(u32::try_from(value.as_u64()?).unwrap_or(u32::MAX));
    let read = |input: &str, output| {
        Some(CallUsage {
            input: count(&usage[input])?,
            output: count(&usage[output])?,
            cached: count(&usage[format!("{input}_details")]["cached_tokens"]).unwrap_or(0),
        })
    };
    read("input_tokens", "output_tokens").or_else(|| read("prompt_tokens", "completion_tokens"))
}

/// A failed answer states no usage, whole or streamed.
pub(crate) fn state_usage(sink: Option<&UsageSink>, response: &Value) {
    if let Some(sink) = sink {
        let usage = usage_of(response).filter(|_| response["status"] != "failed");
        (sink.0)(usage.unwrap_or_default());
    }
}

/// The usage in `frame` where that is an event that ends a call. As on a worker's stream, the type
/// in the data says so, and a `response.failed` is no such end.
fn usage_at_end(frame: &SseFrame<'_>) -> Option<CallUsage> {
    let ends = [ResponseEvent::COMPLETED, ResponseEvent::INCOMPLETE];
    let name = frame.event_type.as_deref();
    ends.iter()
        .find(|kind| name == Some(**kind) || frame.data.contains(**kind))?;
    let event: Value = frame.decode_data().ok()?;
    let kind = event["type"].as_str().or(name)?;
    usage_of(&event["response"]).filter(|_| ends.contains(&kind))
}

/// The usage at the first end that `chunk` completes. The bound holds for each event alone, however
/// the chunks part it.
fn read_call(
    events: &mut SseDecoder,
    mut chunk: &[u8],
) -> Result<Option<CallUsage>, SseDecodeError> {
    while !chunk.is_empty() {
        events.push_part(&mut chunk)?;
        while let Some(frame) = events.next_frame() {
            if let Some(call) = frame.ok().as_ref().and_then(usage_at_end) {
                return Ok(Some(call));
            }
        }
        events.compact();
    }
    Ok(None)
}

/// The answer of one streamed call. It states the call's usage once: as soon as it reads the end,
/// whatever then becomes of the events, or all zero where the answer is over or left without one.
pub(super) struct CountedStream<S> {
    upstream: S,
    sink: Option<UsageSink>,
    events: SseDecoder,
}

impl<S: Stream<Item = reqwest::Result<Bytes>> + Unpin + Send + 'static> CountedStream<S> {
    pub(super) fn new(upstream: S, sink: Option<UsageSink>) -> Self {
        Self {
            upstream,
            sink,
            events: SseDecoder::with_max_size(EVENT_BOUND),
        }
    }

    /// Reads the rest for its usage alone, for `bound` at most.
    pub(super) async fn read_on(mut self, bound: Duration) {
        let rest = async { while self.sink.is_some() && self.next().await.is_some() {} };
        if timeout(bound, rest).await.is_err() {
            warn!(
                ?bound,
                "A provider call that the tool call limit ended was still open at the bound: its usage is not counted"
            );
        }
    }
}

impl<S: Stream<Item = reqwest::Result<Bytes>> + Unpin> Stream for CountedStream<S> {
    type Item = reqwest::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let read = ready!(self.upstream.poll_next_unpin(cx));
        if self.sink.is_some() {
            let (chunk, over) = match &read {
                Some(Ok(chunk)) => (&chunk[..], false),
                Some(Err(_)) => (&b""[..], true),
                // Closes a last event that has no blank line behind it.
                None => (&b"\n\n"[..], true),
            };
            let call = read_call(&mut self.events, chunk).unwrap_or_else(|_| {
                warn!(
                    bound_bytes = EVENT_BOUND,
                    "An event of a provider call is over the bound: the call's usage is not counted"
                );
                Some(CallUsage::default())
            });
            if let Some(sink) = self.sink.take_if(|_| over || call.is_some()) {
                self.events = SseDecoder::new();
                (sink.0)(call.unwrap_or_default());
            }
        }
        Poll::Ready(read)
    }
}

impl<S> Drop for CountedStream<S> {
    fn drop(&mut self) {
        if let Some(sink) = self.sink.take() {
            (sink.0)(CallUsage::default());
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/responses/usage/tests.rs"]
mod tests;
