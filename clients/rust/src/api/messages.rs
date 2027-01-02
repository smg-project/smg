use openai_protocol::messages::{CreateMessageRequest, Message, MessageStreamEvent};

use crate::{
    streaming::{sse_stream, SseEvent, TypedStream},
    transport::Transport,
    SmgError,
};

/// Anthropic Messages API (`/v1/messages`).
pub struct Messages {
    transport: Transport,
}

impl Messages {
    pub(crate) fn new(transport: Transport) -> Self {
        Self { transport }
    }

    /// Create a non-streaming message; fails with `SmgError::Stream` when
    /// `request.stream` is `Some(true)`.
    pub async fn create(&self, request: &CreateMessageRequest) -> Result<Message, SmgError> {
        if request.stream == Some(true) {
            return Err(SmgError::Stream(
                "Messages::create requires stream = false; use create_stream for streaming".into(),
            ));
        }
        let resp = self.transport.post("/v1/messages", request).await?;
        let body = resp.text().await.map_err(SmgError::Connection)?;
        serde_json::from_str(&body).map_err(SmgError::from)
    }

    pub async fn create_stream(
        &self,
        request: &CreateMessageRequest,
    ) -> Result<TypedStream<MessageStreamEvent>, SmgError> {
        if request.stream != Some(true) {
            return Err(SmgError::Stream(
                "Messages::create_stream requires stream = true".into(),
            ));
        }
        let resp = self.transport.post_stream("/v1/messages", request).await?;
        let byte_stream = resp.bytes_stream();
        let raw_events = sse_stream(byte_stream);

        let typed_events = futures::stream::StreamExt::map(raw_events, inject_event_type);
        Ok(TypedStream::new(typed_events))
    }
}

#[derive(serde::Deserialize)]
struct EventTypeProbe<'a> {
    #[serde(rename = "type", default, borrow)]
    kind: Option<&'a str>,
}

/// Ensures the Anthropic SSE `event:` type is present as `"type"` in the JSON data.
fn inject_event_type(result: Result<SseEvent, SmgError>) -> Result<SseEvent, SmgError> {
    let mut event = result?;
    if let Some(ref event_type) = event.event {
        if serde_json::from_str::<EventTypeProbe>(&event.data)
            .is_ok_and(|probe| probe.kind == Some(event_type.as_str()))
        {
            return Ok(event);
        }
        // The SSE `event:` field is authoritative for Anthropic — always override
        // the JSON body's `type` to ensure serde tagged enum deserialization works.
        if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(&event.data) {
            if let Some(obj) = value.as_object_mut() {
                obj.insert("type".to_string(), serde_json::json!(event_type));
                event.data = value.to_string();
            }
        }
    }
    Ok(event)
}

#[cfg(test)]
#[path = "../../tests/unit/api/messages/tests.rs"]
mod tests;
