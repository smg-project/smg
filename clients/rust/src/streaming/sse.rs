use std::pin::Pin;

use bytes::Bytes;
use futures::stream::Stream;
use tokio_stream::StreamExt;

#[derive(Debug, Clone)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

pub(crate) fn sse_stream(
    byte_stream: impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + Unpin + 'static,
) -> Pin<Box<dyn Stream<Item = Result<SseEvent, crate::SmgError>> + Send>> {
    let state = SseParserState::default();
    // Holds trailing bytes from an incomplete UTF-8 sequence split across chunks.
    let incomplete: Vec<u8> = Vec::new();
    Box::pin(futures::stream::unfold(
        (byte_stream, state, String::new(), incomplete),
        |(mut stream, mut state, mut buffer, mut incomplete)| async move {
            loop {
                if let Some(event) = state.try_parse(&mut buffer) {
                    return Some((Ok(event), (stream, state, buffer, incomplete)));
                }

                if state.done {
                    return None;
                }

                match stream.next().await {
                    Some(Ok(chunk)) => {
                        let bytes = if incomplete.is_empty() {
                            chunk.to_vec()
                        } else {
                            let mut combined = std::mem::take(&mut incomplete);
                            combined.extend_from_slice(&chunk);
                            combined
                        };
                        match String::from_utf8(bytes) {
                            Ok(s) => buffer.push_str(&s),
                            Err(e) => {
                                let valid_up_to = e.utf8_error().valid_up_to();
                                let raw = e.into_bytes();
                                // SAFETY: valid_up_to is guaranteed valid UTF-8.
                                buffer.push_str(
                                    std::str::from_utf8(&raw[..valid_up_to]).unwrap_or_default(),
                                );
                                incomplete = raw[valid_up_to..].to_vec();
                            }
                        }
                    }
                    Some(Err(e)) => {
                        return Some((
                            Err(crate::SmgError::Connection(e)),
                            (stream, state, buffer, incomplete),
                        ));
                    }
                    None => {
                        if let Some(event) = state.flush(&mut buffer) {
                            return Some((Ok(event), (stream, state, buffer, incomplete)));
                        }
                        return None;
                    }
                }
            }
        },
    ))
}

#[derive(Default)]
struct SseParserState {
    current_event: Option<String>,
    current_data: Vec<String>,
    done: bool,
}

impl SseParserState {
    fn try_parse(&mut self, buffer: &mut String) -> Option<SseEvent> {
        loop {
            let newline_pos = buffer.find('\n')?;
            let line = buffer[..newline_pos].trim_end_matches('\r').to_string();
            buffer.drain(..=newline_pos);

            if line.is_empty() {
                if !self.current_data.is_empty() {
                    let data = self.current_data.join("\n");
                    let event_type = self.current_event.take();
                    self.current_data.clear();

                    // `[DONE]` signals the end of the stream (OpenAI/Responses API).
                    if data == "[DONE]" {
                        self.done = true;
                        return None;
                    }

                    return Some(SseEvent {
                        event: event_type,
                        data,
                    });
                }
                // Empty line with no data — discard any stale event type
                // so it doesn't leak into the next event.
                self.current_event = None;
                continue;
            }

            if let Some(value) = line
                .strip_prefix("data: ")
                .or_else(|| line.strip_prefix("data:"))
            {
                self.current_data.push(value.to_string());
            } else if let Some(value) = line
                .strip_prefix("event: ")
                .or_else(|| line.strip_prefix("event:"))
            {
                self.current_event = Some(value.to_string());
            }
        }
    }

    fn flush(&mut self, buffer: &mut String) -> Option<SseEvent> {
        if !buffer.is_empty() {
            let line = buffer.trim_end_matches(['\r', '\n']);
            if let Some(value) = line
                .strip_prefix("data: ")
                .or_else(|| line.strip_prefix("data:"))
            {
                self.current_data.push(value.to_string());
            } else if let Some(value) = line
                .strip_prefix("event: ")
                .or_else(|| line.strip_prefix("event:"))
            {
                self.current_event = Some(value.to_string());
            }
            buffer.clear();
        }

        if !self.current_data.is_empty() {
            let data = self.current_data.join("\n");
            let event_type = self.current_event.take();
            self.current_data.clear();

            if data == "[DONE]" {
                return None;
            }

            return Some(SseEvent {
                event: event_type,
                data,
            });
        }
        None
    }
}

#[cfg(test)]
#[path = "../../tests/unit/streaming/sse/tests.rs"]
mod tests;
