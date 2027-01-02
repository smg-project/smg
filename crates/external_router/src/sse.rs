use std::{
    borrow::Cow,
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use axum::body::Body;
use bytes::{Bytes, BytesMut};
use http::{
    header::{HeaderValue, CACHE_CONTROL, CONNECTION, CONTENT_TYPE},
    StatusCode,
};
use serde::Serialize;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

const FRAME_BLOCK: usize = 4096;

/// `bytes`' `Writer` has no `write_all` of its own, so each JSON token would go through std's
/// default loop around a `remaining_mut` clamp.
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

pub struct SseEncoder {
    buf: BytesMut,
    /// Last frame's length, reserved by `begin` above a block. Not the largest: that mark never
    /// comes down, so each delta after a large frame would take a fresh block while the last lives.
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

    /// Clears what a failed serialization left, since a split runs only on success; after a frame
    /// larger than a block, takes back a free block of its size or reserves its size plus a block.
    fn begin(&mut self) {
        self.buf.clear();
        if self.last_len <= FRAME_BLOCK {
            return;
        }
        // Reclaimed without the headroom: a block nothing else holds held the last frame, so it is
        // at least that long.
        if self.buf.capacity() < self.last_len && self.buf.try_reclaim(self.last_len) {
            return;
        }
        self.buf.reserve(self.last_len + FRAME_BLOCK);
    }

    fn frame(&mut self) -> Bytes {
        let frame = self.buf.split().freeze();
        self.last_len = frame.len();
        frame
    }

    /// `data: [DONE]\n\n` — static bytes, zero allocation.
    pub fn done() -> Bytes {
        Bytes::from_static(b"data: [DONE]\n\n")
    }

    /// The frame names no event: the SDKs parse the typed event the same way with or without the
    /// name, and the older ones only without it.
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
        self.encode_data(&event)
            .unwrap_or_else(|_| Bytes::from_static(RESPONSES_ERROR_FALLBACK))
    }
}

impl Default for SseEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// The `error` event of a Responses stream, the fields in the order the API writes them.
#[derive(Serialize)]
struct ResponsesErrorEvent<'a> {
    r#type: &'static str,
    code: &'a str,
    message: &'a str,
    param: Option<&'a str>,
    sequence_number: u64,
}

const RESPONSES_ERROR_FALLBACK: &[u8] = b"data: {\"type\":\"error\",\"code\":\"internal_error\",\"message\":\"serialization failed\",\"param\":null}\n\n";

#[derive(Debug, thiserror::Error)]
pub enum SseEncodeError {
    #[error("event_type must not contain newline characters")]
    InvalidEventType,
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

const DEFAULT_MAX_BUFFER_SIZE: usize = 1024 * 1024; // 1 MB

/// Buffers incoming bytes and yields complete SSE frames.
pub struct SseDecoder {
    buf: Vec<u8>,
    consumed: usize,
    searched: usize,
    max_size: usize,
}

#[derive(Debug)]
pub struct SseFrame<'a> {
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
    #[error("SSE buffer overflow")]
    BufferOverflow,
    #[error("invalid UTF-8 in SSE frame: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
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

    /// Append bytes; `Err(BufferOverflow)` when the unconsumed bytes would pass the size limit.
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), SseDecodeError> {
        if self.buffered_len() == 0 {
            chunk = &chunk[blank_lines(chunk)..];
        }
        if self.buf.len() + chunk.len() > self.max_size {
            self.compact();
            if self.buf.len() + chunk.len() > self.max_size {
                return Err(SseDecodeError::BufferOverflow);
            }
        }
        self.buf.extend_from_slice(chunk);
        Ok(())
    }

    /// Append what fits of `chunk` and leave the rest in it; drain `next_frame` between two calls.
    pub fn push_part(&mut self, chunk: &mut &[u8]) -> Result<(), SseDecodeError> {
        let room = self.max_size - self.buffered_len();
        let (part, rest) = chunk.split_at(chunk.len().min(room.max(1)));
        self.push(part)?;
        *chunk = rest;
        Ok(())
    }

    /// Yield the next complete SSE frame, owned. Call in a loop until `None`, then `compact()`.
    pub fn next_frame(&mut self) -> Option<Result<SseFrame<'static>, SseDecodeError>> {
        loop {
            let frame_str = match std::str::from_utf8(self.next_block()?) {
                Ok(s) => s,
                Err(e) => return Some(Err(SseDecodeError::InvalidUtf8(e))),
            };
            if let Some(frame) = parse_frame(frame_str) {
                return Some(Ok(frame.into_owned()));
            }
        }
    }

    /// The bytes of the next complete frame, unread; for the rest as [`Self::next_frame`].
    pub(crate) fn next_block(&mut self) -> Option<&[u8]> {
        let start = self.consumed;
        match find_frame_boundary_from(&self.buf[start..], self.searched) {
            Ok((len, delim_len)) => {
                self.searched = 0;
                self.consumed += len + delim_len;
                self.consumed += blank_lines(&self.buf[self.consumed..]);
                Some(&self.buf[start..start + len])
            }
            Err(resume) => {
                self.searched = resume;
                None
            }
        }
    }

    /// The bytes behind the last complete frame.
    pub(crate) fn rest(&self) -> &[u8] {
        &self.buf[self.consumed..]
    }

    /// Drop the consumed bytes from the buffer; call it once after `next_frame` returns `None`.
    pub fn compact(&mut self) {
        if self.consumed > 0 {
            self.buf.drain(..self.consumed);
            self.consumed = 0;
        }
    }

    /// Callers must drain `next_frame()` to `None` first, or this returns
    /// `Err(SseDecodeError::IncompleteFlush)`.
    pub fn flush(&mut self) -> Option<Result<SseFrame<'static>, SseDecodeError>> {
        if find_frame_boundary(self.rest()).is_some() {
            return Some(Err(SseDecodeError::IncompleteFlush));
        }

        self.searched = 0;
        let remaining = self.rest();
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
        if frame_str.trim_end_matches(['\r', '\n']).is_empty() {
            self.consumed = self.buf.len();
            return None;
        }
        let owned = parse_frame(frame_str.trim_end_matches(['\r', '\n'])).map(SseFrame::into_owned);
        self.consumed = self.buf.len();
        owned.map(Ok)
    }

    /// The number of bytes received and not yet consumed.
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.consumed
    }
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Parse one SSE block already extracted from the stream into an [`SseFrame`], without the
/// [`SseDecoder`] machinery.
pub fn parse_block(block: &str) -> Option<SseFrame<'_>> {
    parse_frame(block.trim_end_matches(['\r', '\n']))
}

#[inline]
fn find_frame_boundary(buf: &[u8]) -> Option<(usize, usize)> {
    find_frame_boundary_from(buf, 0).ok()
}

/// The line ends at the head of `bytes`. Ahead of a frame, they say nothing and would take its room:
/// each is a blank line or the rest of a CRLF that a cut parted.
pub fn blank_lines(bytes: &[u8]) -> usize {
    let blank = |byte: &&u8| matches!(byte, b'\r' | b'\n');
    bytes.iter().take_while(blank).count()
}

/// Finds the two EOLs that end the first frame in `buf`, searching from `from`: the first one's
/// start and the length of both. The SSE spec recognizes `\r\n`, `\r` and `\n` as EOL, so any mix
/// counts. An EOL sequence that reaches the end of `buf` is read again by the next search; `Err`
/// holds where the next search may start.
#[inline]
pub fn find_frame_boundary_from(buf: &[u8], from: usize) -> Result<(usize, usize), usize> {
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

#[inline]
fn trailing_eol_len(buf: &[u8]) -> usize {
    match buf {
        [.., b'\r', b'\n'] => 2,
        [.., b'\r' | b'\n'] => 1,
        _ => 0,
    }
}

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

/// `str::lines()` does not treat a bare `\r` as a terminator, which the SSE spec requires.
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

/// Returns `None` for a block without `data:` lines (comments, event-only, id/retry); a single
/// leading space after the colon is stripped.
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

/// Capacity of SSE and streaming HTTP body channels; bounded so a slow client makes `send` await
/// rather than the gateway buffer it.
pub const SSE_CHANNEL_BUFFER: usize = 32;

/// Sender half of the bounded SSE body channel (see [`SSE_CHANNEL_BUFFER`]).
pub type SseSender = mpsc::Sender<Result<Bytes, io::Error>>;

/// Receiver half of a bounded SSE body channel, consumed by [`build_sse_response`].
pub type SseReceiver = mpsc::Receiver<Result<Bytes, io::Error>>;

pub fn sse_channel() -> (SseSender, SseReceiver) {
    mpsc::channel(SSE_CHANNEL_BUFFER)
}

/// Whether `tail` is empty or ends on an SSE blank-line boundary (`\n\n` or `\r\n\r\n`).
pub fn on_frame_boundary(tail: &[u8]) -> bool {
    tail.is_empty() || tail.ends_with(b"\n\n") || tail.ends_with(b"\r\n\r\n")
}

/// Last four relayed bytes, enough to spot `\n\n` or `\r\n\r\n` across chunks.
#[derive(Clone, Copy, Debug, Default)]
pub struct SentTail {
    bytes: [u8; 4],
    len: usize,
}

impl SentTail {
    pub fn note(&mut self, bytes: &[u8]) {
        let fresh = &bytes[bytes.len().saturating_sub(4)..];
        let keep = (4 - fresh.len()).min(self.len);
        let kept_from = self.len - keep;
        self.bytes.copy_within(kept_from..self.len, 0);
        self.bytes[keep..keep + fresh.len()].copy_from_slice(fresh);
        self.len = keep + fresh.len();
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    pub fn on_frame_boundary(&self) -> bool {
        on_frame_boundary(self.as_slice())
    }
}

/// Shared signal carried in response extensions when a relay converts a mid-stream failure into an
/// SSE error event rather than aborting the body.
#[derive(Clone, Debug, Default)]
pub struct StreamFailureSignal(Arc<AtomicBool>);

impl StreamFailureSignal {
    pub fn carry(&self, response: &mut axum::response::Response) {
        response.extensions_mut().insert(self.clone());
    }

    pub fn tell(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn told(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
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
