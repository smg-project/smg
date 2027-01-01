use std::borrow::Cow;

use serde_json::Value;

use crate::sse::parse_block;

#[inline]
pub(crate) fn extract_output_index(value: &Value) -> Option<usize> {
    value.get("output_index")?.as_u64().map(|v| v as usize)
}

#[inline]
pub(crate) fn get_event_type<'a>(event_name: Option<&'a str>, parsed: &'a Value) -> &'a str {
    event_name
        .or_else(|| parsed.get("type").and_then(|v| v.as_str()))
        .unwrap_or("")
}

/// A chunk may split a UTF-8 character or CRLF pair: incomplete UTF-8 carries across chunks,
/// invalid bytes become U+FFFD, and a trailing `\r` waits for the next character or EOF.
pub(super) struct ChunkProcessor {
    pending: String,
    carry: Vec<u8>,
    pending_cr: bool,
    read: usize,
    /// No block delimiter starts in `read..searched`. Resume here to avoid rescanning
    /// a large block on each chunk.
    searched: usize,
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

    fn push_text(&mut self, mut s: &str) {
        if s.is_empty() {
            return;
        }
        self.compact();
        if std::mem::take(&mut self.pending_cr) && !s.starts_with('\n') {
            self.pending.push('\r');
        }
        if let Some(stripped) = s.strip_suffix('\r') {
            self.pending_cr = true;
            s = stripped;
        }
        self.pending.reserve(s.len());
        let bytes = s.as_bytes();
        let mut start = 0;
        for pos in memchr::memchr_iter(b'\r', bytes) {
            if bytes.get(pos + 1) == Some(&b'\n') {
                self.pending.push_str(&s[start..pos]);
                self.pending.push('\n');
                start = pos + 2;
            }
        }
        self.pending.push_str(&s[start..]);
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

    /// The next complete, nonempty event block in the buffer; `None` until a blank line ends one.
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

/// Callers skip empty data, including the empty result for a control block without data.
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
