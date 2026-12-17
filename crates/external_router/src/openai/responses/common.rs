//! Shared SSE parsing for response streaming and persistence.

use std::borrow::Cow;

use serde_json::Value;

use crate::sse::parse_block;

#[inline]
pub(crate) fn extract_output_index(value: &Value) -> Option<usize> {
    value.get("output_index")?.as_u64().map(|v| v as usize)
}

/// Prefer the SSE event name to JSON `type`. Default to an empty string.
#[inline]
pub(crate) fn get_event_type<'a>(event_name: Option<&'a str>, parsed: &'a Value) -> &'a str {
    event_name
        .or_else(|| parsed.get("type").and_then(|v| v.as_str()))
        .unwrap_or("")
}

/// A chunk may split a UTF-8 character or CRLF pair. Carry incomplete UTF-8 across chunks
/// to avoid corrupting relayed and stored text. Replace invalid bytes with U+FFFD.
/// Hold a trailing `\r` until the next character or EOF to normalize CRLF to LF.
pub(super) struct ChunkProcessor {
    pending: String,
    carry: Vec<u8>,
    pending_cr: bool,
    /// Start of the next unread block in `pending`.
    read: usize,
    /// No block delimiter starts in `read..searched`. Resume here to avoid rescanning
    /// a large block on each chunk.
    searched: usize,
    /// Bytes handed to the search for the end of a block: read by the tests alone.
    #[cfg(test)]
    searched_bytes: usize,
}

impl ChunkProcessor {
    pub fn new() -> Self {
        Self {
            pending: String::new(),
            carry: Vec::new(),
            pending_cr: false,
            read: 0,
            searched: 0,
            #[cfg(test)]
            searched_bytes: 0,
        }
    }

    /// Compact on new text so the unread tail moves at most once per chunk.
    fn compact(&mut self) {
        if self.read > 0 {
            self.pending.drain(..self.read);
            self.searched = self.searched.saturating_sub(self.read);
            self.read = 0;
        }
    }

    pub fn push_chunk(&mut self, chunk: &[u8]) {
        let joined;
        let mut rest: &[u8] = if self.carry.is_empty() {
            chunk
        } else {
            let mut buf = std::mem::take(&mut self.carry);
            buf.extend_from_slice(chunk);
            joined = buf;
            &joined
        };
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    self.push_text(s);
                    break;
                }
                Err(e) => {
                    let (valid, after) = rest.split_at(e.valid_up_to());
                    // `valid_up_to` guarantees this prefix is valid UTF-8.
                    self.push_text(std::str::from_utf8(valid).unwrap_or_default());
                    match e.error_len() {
                        None => {
                            self.carry = after.to_vec();
                            break;
                        }
                        Some(n) => {
                            self.push_text("\u{FFFD}");
                            rest = &after[n..];
                        }
                    }
                }
            }
        }
    }

    fn push_text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.compact();
        let mut s = Cow::Borrowed(s);
        if std::mem::take(&mut self.pending_cr) {
            if s.starts_with('\n') {
                // `\r` + `\n` split across chunks: the `\r` is dropped.
            } else {
                self.pending.push('\r');
            }
        }
        if s.ends_with('\r') {
            self.pending_cr = true;
            s = Cow::Owned(s[..s.len() - 1].to_string());
        }
        if s.contains('\r') {
            self.pending.push_str(&s.replace("\r\n", "\n"));
        } else {
            self.pending.push_str(&s);
        }
    }

    /// At EOF replace incomplete UTF-8 but keep a lone `\r`.
    fn flush_held(&mut self) {
        if !self.carry.is_empty() {
            let tail = String::from_utf8_lossy(&std::mem::take(&mut self.carry)).into_owned();
            self.push_text(&tail);
        }
        if std::mem::take(&mut self.pending_cr) {
            self.pending.push('\r');
        }
    }

    /// Borrow the next complete nonempty block without moving the tail. Release the borrow
    /// before the next call. Consumed blocks are discarded on compaction.
    pub fn next_block(&mut self) -> Option<&str> {
        loop {
            let from = self.searched.max(self.read);
            #[cfg(test)]
            {
                self.searched_bytes += self.pending.len() - from;
            }
            let Some(pos) = memchr::memmem::find(&self.pending.as_bytes()[from..], b"\n\n") else {
                // Recheck the last byte in case the delimiter spans chunks.
                self.searched = self.pending.len().saturating_sub(1).max(from);
                return None;
            };
            let start = self.read;
            let end = from + pos;
            self.read = end + 2;
            self.searched = self.read;
            let block = &self.pending[start..end];
            if !block.trim().is_empty() {
                return Some(block);
            }
        }
    }

    pub fn has_remaining(&self) -> bool {
        !self.pending[self.read..].trim().is_empty() || !self.carry.is_empty()
    }

    pub fn take_remaining(&mut self) -> String {
        self.flush_held();
        self.compact();
        self.searched = 0;
        std::mem::take(&mut self.pending)
    }
}

/// [`parse_block`] borrows single-line data and joins multiple data lines into an owned
/// string. Callers skip empty data, including the empty result for a control block
/// without data.
pub(super) fn parse_sse_block(block: &str) -> (Option<&str>, Cow<'_, str>) {
    match parse_block(block) {
        Some(frame) => {
            let event_name = frame.event_type.and_then(|e| match e {
                Cow::Borrowed(s) => Some(s.trim()),
                Cow::Owned(_) => {
                    debug_assert!(false, "parse_block returned Cow::Owned for event_type");
                    None
                }
            });
            (event_name, frame.data)
        }
        None => (None, Cow::Borrowed("")),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/responses/common/tests.rs"]
mod tests;
