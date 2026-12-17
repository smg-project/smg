//! Shared SSE (Server-Sent Events) codec.
//!
//! - [`SseEncoder`] writes SSE-framed bytes for clients. It serializes JSON straight into a
//!   `BytesMut` block via `serde_json::to_writer` (no intermediate `String`) and hands out each
//!   frame as the block's filled part, split off and frozen (no copy).
//! - [`SseDecoder`] consumes upstream SSE bytes, tracking a cursor to avoid a per-frame memmove.
//!   `next_frame` / `flush` return owned `SseFrame<'static>`, so callers can hold frames across
//!   later decode calls. [`parse_block`] returns a frame borrowing the caller's string: no
//!   allocation for single-line data.

use std::{borrow::Cow, io};

use axum::body::Body;
use bytes::{Bytes, BytesMut};
use http::{
    header::{HeaderValue, CACHE_CONTROL, CONNECTION, CONTENT_TYPE},
    StatusCode,
};
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// The first block an encoder writes its frames into; a later block is at
/// least as large (`BytesMut` keeps the original capacity as its floor).
const FRAME_BLOCK: usize = 4096;

/// The block as serde's sink: every write is one `extend_from_slice`, as with a `Vec<u8>`. The
/// `bytes` crate's `Writer` has no `write_all` of its own, so each JSON token goes through std's
/// default `write_all` loop around a `remaining_mut` clamp (measured: it cost more than the copy
/// it was to save, on a stream of a hundred frames).
struct BlockWriter<'a>(&'a mut BytesMut);

impl io::Write for BlockWriter<'_> {
    #[inline]
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(src);
        Ok(src.len())
    }

    #[inline]
    fn write_all(&mut self, src: &[u8]) -> io::Result<()> {
        self.0.extend_from_slice(src);
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Reusable SSE encoder. A frame is written into a `BytesMut` block and leaves as the block's
/// filled part, split off and frozen: the bytes sent are the bytes written, not a copy. The
/// block's spare capacity serves the next frames; when it runs out, a fresh block is taken, or
/// the old one reclaimed once every frame cut from it has been dropped. After a frame larger
/// than a block, the next frame starts in a block of that size plus one block (see `begin`): the
/// frames of a terminal run each wrap the one before and are a little longer, so a run of large
/// frames takes one block each, with no growth copies while each grows by less than a block over
/// the last.
pub struct SseEncoder {
    buf: BytesMut,
    /// Last frame's length, reserved by `begin` above a block. Not the largest: that mark never
    /// came down, so each delta after a large frame took a fresh block while the last one lived.
    last_len: usize,
}

impl SseEncoder {
    pub fn new() -> Self {
        Self {
            buf: BytesMut::with_capacity(FRAME_BLOCK),
            last_len: 0,
        }
    }

    /// Encode `data: {json}\n\n`.
    pub fn encode_data<T: Serialize>(&mut self, value: &T) -> Result<Bytes, SseEncodeError> {
        self.begin();
        self.buf.extend_from_slice(b"data: ");
        serde_json::to_writer(BlockWriter(&mut self.buf), value)?;
        self.buf.extend_from_slice(b"\n\n");
        Ok(self.frame())
    }

    /// Encode `event: {type}\ndata: {json}\n\n` (Anthropic/Responses format).
    ///
    /// Returns `Err(SseEncodeError::InvalidEventType)` if `event_type` contains
    /// newline characters, which would break SSE framing.
    pub fn encode_event<T: Serialize>(
        &mut self,
        event_type: &str,
        value: &T,
    ) -> Result<Bytes, SseEncodeError> {
        if event_type.contains(['\r', '\n']) {
            return Err(SseEncodeError::InvalidEventType);
        }
        self.begin();
        self.buf.extend_from_slice(b"event: ");
        self.buf.extend_from_slice(event_type.as_bytes());
        self.buf.extend_from_slice(b"\ndata: ");
        serde_json::to_writer(BlockWriter(&mut self.buf), value)?;
        self.buf.extend_from_slice(b"\n\n");
        Ok(self.frame())
    }

    /// Starts a frame: clears what a frame whose serialization failed midway left (a split runs
    /// only on success) and, when the last frame was larger than a block, makes room for the next
    /// before its first byte. A block nothing else holds (every frame cut from it dropped) is
    /// taken back whole. Otherwise the reservation is the last frame's size plus one block: free
    /// while the block's tail is that long, else one block of that size, so a large frame after a
    /// large one is written once, not grown by doublings, and the small frames after it share
    /// that block. The extra block covers growth from one large frame to the next: a fresh block
    /// has exactly the capacity asked for, so a frame one byte longer would double it and copy
    /// the frame so far.
    fn begin(&mut self) {
        self.buf.clear();
        if self.last_len <= FRAME_BLOCK {
            return;
        }
        // A block nothing else holds is taken back whole: it held the last frame, so it is at
        // least that long, and a frame grown past it grows once, as a stream's first large frame
        // does. The headroom below is for a block that has to be fresh (the last frame still
        // holds this one) or a tail long enough for the last frame but not its growth. Asked
        // here with the headroom, a dead block short of it by that growth was reallocated
        // instead of taken back.
        if self.buf.capacity() < self.last_len && self.buf.try_reclaim(self.last_len) {
            return;
        }
        self.buf.reserve(self.last_len + FRAME_BLOCK);
    }

    /// The frame written so far, split off the block and frozen; the block
    /// keeps what capacity it has left for the next frame.
    fn frame(&mut self) -> Bytes {
        let frame = self.buf.split().freeze();
        self.last_len = frame.len();
        frame
    }

    /// `data: [DONE]\n\n` — static bytes, zero allocation.
    pub fn done() -> Bytes {
        Bytes::from_static(b"data: [DONE]\n\n")
    }

    /// The `error` event that ends a failed Responses stream: the API's own event (`type`, `code`,
    /// `message`, `param`, `sequence_number`) on a `data:` line alone. The one frame every router
    /// writes for a failure of its own, so a client reads the same event whichever router served
    /// the stream. The frame names no event, as the gateway's error frames never have: the SDKs
    /// parse the typed event the same way with or without the name, and the older ones only
    /// without it.
    ///
    /// `code` is the failure's class (`stream_error`, `max_tool_calls_exceeded`, the upstream's
    /// own code, ...); `sequence_number` is the event's place in the stream, from the stream's own
    /// counter.
    pub fn encode_responses_error(
        &mut self,
        code: &str,
        message: &str,
        sequence_number: u64,
    ) -> Bytes {
        let event = ResponsesErrorEvent {
            r#type: "error",
            code,
            message,
            param: None,
            sequence_number,
        };
        // Unreachable in practice (two strings and an integer always serialize); the fallback
        // keeps the frame well-formed should that change.
        self.encode_data(&event)
            .unwrap_or_else(|_| Bytes::from_static(RESPONSES_ERROR_FALLBACK))
    }
}

impl Default for SseEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// The `error` event of a Responses stream, the fields in the order the API
/// writes them.
#[derive(Serialize)]
struct ResponsesErrorEvent<'a> {
    r#type: &'static str,
    code: &'a str,
    message: &'a str,
    param: Option<&'a str>,
    sequence_number: u64,
}

/// The error frame written when the event itself cannot be serialized.
const RESPONSES_ERROR_FALLBACK: &[u8] = b"data: {\"type\":\"error\",\"code\":\"internal_error\",\"message\":\"serialization failed\",\"param\":null}\n\n";

#[derive(Debug, thiserror::Error)]
pub enum SseEncodeError {
    /// The event type contains newline characters, which would break SSE framing.
    #[error("event_type must not contain newline characters")]
    InvalidEventType,
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Maximum buffer size before rejecting (DoS protection).
const DEFAULT_MAX_BUFFER_SIZE: usize = 1024 * 1024; // 1 MB

/// Buffers incoming bytes and yields complete SSE frames.
///
/// - UTF-8 is validated per complete frame, so a multi-byte character split across pushes is fine
/// - a cursor avoids a per-frame memmove
/// - an unfinished frame's end is searched for once: the next search starts where the last
///   stopped, not at the head of the frame
/// - `next_frame` / `flush` return `SseFrame<'static>`, which callers can hold across later
///   `next_frame()` / `compact()` calls
pub struct SseDecoder {
    buf: Vec<u8>,
    consumed: usize,
    /// How far past `consumed` the last search found no frame boundary.
    searched: usize,
    max_size: usize,
}

/// A parsed SSE frame. Fields are `Cow` so the same type can represent both
/// a zero-copy view into borrowed input ([`parse_block`]) and fully-owned
/// data released from the decoder buffer ([`SseDecoder::next_frame`]).
#[derive(Debug)]
pub struct SseFrame<'a> {
    /// The `event:` field value, if present.
    pub event_type: Option<Cow<'a, str>>,
    pub data: Cow<'a, str>,
}

impl<'a> SseFrame<'a> {
    /// Deserialize the data as JSON, on demand.
    pub fn decode_data<T: serde::de::DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        serde_json::from_str(&self.data)
    }

    pub fn is_done(&self) -> bool {
        self.data.as_ref() == "[DONE]"
    }

    pub fn into_owned(self) -> SseFrame<'static> {
        SseFrame {
            event_type: self.event_type.map(|c| Cow::Owned(c.into_owned())),
            data: Cow::Owned(self.data.into_owned()),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SseDecodeError {
    /// Buffer exceeded the configured maximum size.
    #[error("SSE buffer overflow")]
    BufferOverflow,
    /// A complete frame contained invalid UTF-8.
    #[error("invalid UTF-8 in SSE frame: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
    /// `flush()` called while complete frames remain in the buffer.
    /// Drain `next_frame()` to `None` before calling `flush()`.
    #[error("flush() called with complete frames still in the buffer")]
    IncompleteFlush,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::with_max_size(DEFAULT_MAX_BUFFER_SIZE)
    }

    pub fn with_max_size(max_size: usize) -> Self {
        Self {
            buf: Vec::with_capacity(max_size.min(4096)),
            consumed: 0,
            searched: 0,
            max_size,
        }
    }

    /// Append bytes. Returns an error if the buffer would exceed `max_size`.
    ///
    /// Auto-compacts when the total allocation would exceed `max_size` but the unconsumed data
    /// alone would fit, so callers that drain frames but forget `compact()` do not grow it
    /// without bound.
    pub fn push(&mut self, chunk: &[u8]) -> Result<(), SseDecodeError> {
        if self.buf.len() + chunk.len() > self.max_size {
            self.compact();
            if self.buf.len() + chunk.len() > self.max_size {
                return Err(SseDecodeError::BufferOverflow);
            }
        }
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    /// Yield the next complete SSE frame, owned. Call in a loop until `None`, then `compact()`.
    pub fn next_frame(&mut self) -> Option<Result<SseFrame<'static>, SseDecodeError>> {
        loop {
            let remaining = &self.buf[self.consumed..];
            let (pos, delim_len) = match find_frame_boundary_from(remaining, self.searched) {
                Ok(found) => found,
                Err(resume) => {
                    self.searched = resume;
                    return None;
                }
            };
            self.searched = 0;
            let frame_bytes = &remaining[..pos];

            let frame_str = match std::str::from_utf8(frame_bytes) {
                Ok(s) => s,
                Err(e) => {
                    self.consumed += pos + delim_len;
                    return Some(Err(SseDecodeError::InvalidUtf8(e)));
                }
            };

            let owned = parse_frame(frame_str).map(SseFrame::into_owned);
            self.consumed += pos + delim_len;
            if let Some(frame) = owned {
                return Some(Ok(frame));
            }
            // Control-only block (comment, event-only, id/retry) — skip it
        }
    }

    /// Shift unconsumed bytes to the front: one O(n) memmove per batch, not per frame. Call after
    /// draining frames.
    pub fn compact(&mut self) {
        if self.consumed > 0 {
            self.buf.drain(..self.consumed);
            self.consumed = 0;
        }
    }

    /// Flush remaining data at end of stream.
    ///
    /// Returns `Err(SseDecodeError::IncompleteFlush)` if complete frames remain
    /// in the buffer. Callers must drain `next_frame()` to `None` before calling
    /// this method.
    pub fn flush(&mut self) -> Option<Result<SseFrame<'static>, SseDecodeError>> {
        if find_frame_boundary(&self.buf[self.consumed..]).is_some() {
            return Some(Err(SseDecodeError::IncompleteFlush));
        }

        // Every path below leaves nothing unconsumed.
        self.searched = 0;
        let remaining = &self.buf[self.consumed..];
        if remaining.is_empty() {
            return None;
        }
        let frame_str = match std::str::from_utf8(remaining) {
            Ok(s) => s,
            Err(e) => {
                self.consumed = self.buf.len();
                return Some(Err(SseDecodeError::InvalidUtf8(e)));
            }
        };
        // Only trim trailing newlines/CR to detect empty frames, not payload whitespace
        if frame_str.trim_end_matches(['\r', '\n']).is_empty() {
            self.consumed = self.buf.len();
            return None;
        }
        let owned = parse_frame(frame_str.trim_end_matches(['\r', '\n'])).map(SseFrame::into_owned);
        self.consumed = self.buf.len();
        owned.map(Ok)
    }

    /// Unconsumed byte count (for DoS monitoring).
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.consumed
    }
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse one SSE block already extracted from the stream (e.g. by an accumulator or rewrite
/// path) into an [`SseFrame`], without the [`SseDecoder`] machinery.
///
/// The frame borrows from the input: no allocation for single-line `data:`. Multi-line `data:`
/// joins into an owned `String` per spec.
pub fn parse_block(block: &str) -> Option<SseFrame<'_>> {
    parse_frame(block.trim_end_matches(['\r', '\n']))
}

/// Find a frame boundary (two consecutive end-of-line sequences) in `buf`.
///
/// The SSE spec recognizes `\r\n`, `\r` and `\n` as EOL, so any mix counts, e.g. `\n\r\n`.
/// Returns `(position, delimiter_length)`: the start of the first EOL, and the length of both.
#[inline]
fn find_frame_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    find_frame_boundary_from(buf, 0).ok()
}

/// [`find_frame_boundary`] for bytes that arrive in pieces. The search starts at `from`, where
/// an earlier search of the same bytes stopped; `Err` holds where the next one may start. An EOL
/// sequence that reaches the end of `buf` is read again by the next search (the bytes behind it
/// decide `\r` vs `\r\n` and whether a second EOL follows); no other byte is read twice.
#[inline]
fn find_frame_boundary_from(buf: &[u8], from: usize) -> Result<(usize, usize), usize> {
    let mut i = from;
    while i < buf.len() {
        let Some(offset) = memchr::memchr2(b'\r', b'\n', &buf[i..]) else {
            return Err(buf.len());
        };
        i += offset;

        let eol1_len = eol_len_at(buf, i);
        debug_assert!(eol1_len > 0);

        let eol2_start = i + eol1_len;
        let eol2_len = eol_len_at(buf, eol2_start);
        if eol2_len > 0 {
            return Ok((i, eol1_len + eol2_len));
        }

        i = eol2_start;
    }
    Err(buf.len() - trailing_eol_len(buf))
}

/// Length of the EOL sequence that ends `buf`: 2 for `\r\n`, 1 for `\r` or `\n`, 0 if none.
#[inline]
fn trailing_eol_len(buf: &[u8]) -> usize {
    match buf {
        [.., b'\r', b'\n'] => 2,
        [.., b'\r' | b'\n'] => 1,
        _ => 0,
    }
}

/// Length of the EOL sequence at `buf[pos..]`: 2 for `\r\n`, 1 for `\r` or `\n`, 0 if none.
#[inline]
fn eol_len_at(buf: &[u8], pos: usize) -> usize {
    match buf.get(pos) {
        Some(b'\r') => {
            if buf.get(pos + 1) == Some(&b'\n') {
                2
            } else {
                1
            }
        }
        Some(b'\n') => 1,
        _ => 0,
    }
}

/// Split a string into lines on `\r\n`, `\r` and `\n`, as the SSE spec requires: `str::lines()`
/// does not treat a bare `\r` as a terminator.
fn split_sse_lines(s: &str) -> impl Iterator<Item = &str> {
    let mut remaining = s;
    std::iter::from_fn(move || {
        if remaining.is_empty() {
            return None;
        }
        let pos = memchr::memchr2(b'\r', b'\n', remaining.as_bytes());
        match pos {
            None => {
                let line = remaining;
                remaining = "";
                Some(line)
            }
            Some(i) => {
                let line = &remaining[..i];
                if remaining.as_bytes().get(i) == Some(&b'\r')
                    && remaining.as_bytes().get(i + 1) == Some(&b'\n')
                {
                    remaining = &remaining[i + 2..];
                } else {
                    remaining = &remaining[i + 1..];
                }
                Some(line)
            }
        }
    })
}

/// Parse a complete SSE frame into event type and data.
///
/// Borrows from `frame`: single-line `data:` stays `Cow::Borrowed`, multi-line `data:` joins into
/// `Cow::Owned` per spec. Each line splits at the first colon into field name and value; a single
/// leading space after the colon is stripped. Returns `None` for a block without `data:` lines
/// (comments, event-only, id/retry): such a block is not surfaced as an empty frame.
fn parse_frame(frame: &str) -> Option<SseFrame<'_>> {
    let mut event_type: Option<&str> = None;
    let mut data: Option<Cow<'_, str>> = None;

    for line in split_sse_lines(frame) {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }

        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""), // field with no colon = field name, empty value
        };

        match field {
            "data" => match data.take() {
                None => data = Some(Cow::Borrowed(value)),
                Some(Cow::Borrowed(first)) => {
                    let mut joined = String::with_capacity(frame.len());
                    joined.push_str(first);
                    joined.push('\n');
                    joined.push_str(value);
                    data = Some(Cow::Owned(joined));
                }
                Some(Cow::Owned(mut joined)) => {
                    joined.push('\n');
                    joined.push_str(value);
                    data = Some(Cow::Owned(joined));
                }
            },
            "event" => {
                event_type = Some(value);
            }
            _ => {} // id, retry, etc. — silently ignored
        }
    }

    Some(SseFrame {
        event_type: event_type.map(Cow::Borrowed),
        data: data?,
    })
}

/// Capacity of SSE and streaming HTTP response-body channels. Deliberately bounded: a slow client
/// makes `send` await (backpressure to the backend read loop) instead of letting the gateway
/// buffer the whole response and run out of memory. Mirrors `STREAM_RELAY_BUFFER` in the
/// gateway's HTTP router.
pub const SSE_CHANNEL_BUFFER: usize = 32;

/// Sender half of the bounded SSE body channel (see [`SSE_CHANNEL_BUFFER`]); `send` awaits when
/// the buffer is full.
pub type SseSender = mpsc::Sender<Result<Bytes, io::Error>>;

/// Receiver half of a bounded SSE body channel, consumed by [`build_sse_response`].
pub type SseReceiver = mpsc::Receiver<Result<Bytes, io::Error>>;

/// Create a bounded SSE body channel (see [`SSE_CHANNEL_BUFFER`]).
pub fn sse_channel() -> (SseSender, SseReceiver) {
    mpsc::channel(SSE_CHANNEL_BUFFER)
}

/// Build an HTTP response with SSE headers and streaming body from a bounded receiver.
#[expect(
    clippy::expect_used,
    reason = "Response::builder with static headers and valid status code is infallible"
)]
pub fn build_sse_response(rx: SseReceiver) -> axum::response::Response {
    let stream = ReceiverStream::new(rx);
    axum::response::Response::builder()
        .status(StatusCode::OK)
        .header(
            CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        )
        .header(CACHE_CONTROL, HeaderValue::from_static("no-cache"))
        .header(CONNECTION, HeaderValue::from_static("keep-alive"))
        .body(Body::from_stream(stream))
        .expect("infallible: static headers and valid status code")
}

#[cfg(test)]
#[path = "../tests/unit/sse/tests.rs"]
mod tests;
