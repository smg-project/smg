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
    sse::{parse_block, SseDecodeError, SseDecoder},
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

/// The usage in `block` where that is an event that ends a call. As on a worker's stream, the type
/// in the data says so, and a `response.failed` is no such end. Any other event is not copied.
fn usage_at_end(block: &[u8]) -> Option<CallUsage> {
    let ends = [ResponseEvent::COMPLETED, ResponseEvent::INCOMPLETE];
    ends.iter()
        .find(|kind| memchr::memmem::find(block, kind.as_bytes()).is_some())?;
    // Invalid bytes read as U+FFFD, as in the relay.
    let block = String::from_utf8_lossy(block);
    let frame = parse_block(&block)?;
    let event: Value = frame.decode_data().ok()?;
    let name = frame.event_type.as_deref().map(str::trim);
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
        while let Some(block) = events.next_block() {
            if let Some(call) = usage_at_end(block) {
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
        let bound = if sink.is_some() { EVENT_BOUND } else { 0 };
        Self {
            upstream,
            sink,
            events: SseDecoder::with_max_size(bound),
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
            let call = match &read {
                Some(Ok(chunk)) => read_call(&mut self.events, chunk).unwrap_or_else(|_| {
                    warn!(
                        bound_bytes = EVENT_BOUND,
                        "An event of a provider call is over the bound: the call's usage is not counted"
                    );
                    Some(CallUsage::default())
                }),
                Some(Err(_)) => None,
                // The last event may have no blank line behind it.
                None => usage_at_end(self.events.rest()),
            };
            let over = !matches!(read, Some(Ok(_)));
            if let Some(sink) = self.sink.take_if(|_| over || call.is_some()) {
                self.events = SseDecoder::with_max_size(0);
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
