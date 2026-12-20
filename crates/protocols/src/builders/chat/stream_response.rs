use super::response::now_unix_seconds;
use crate::{
    chat::*,
    common::{ChatLogProbs, FunctionCallDelta, ToolCallDelta, Usage},
};

#[must_use = "Builder does nothing until .build() is called"]
#[derive(Clone, Debug)]
pub struct ChatCompletionStreamResponseBuilder {
    id: String,
    object: String,
    created: Option<u64>,
    model: String,
    choices: Vec<ChatStreamChoice>,
    usage: Option<Usage>,
    system_fingerprint: Option<String>,
}

impl ChatCompletionStreamResponseBuilder {
    pub fn new(id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            object: "chat.completion.chunk".to_string(),
            created: None,
            model: model.into(),
            choices: Vec::new(),
            usage: None,
            system_fingerprint: None,
        }
    }

    pub fn copy_from_request(mut self, request: &ChatCompletionRequest) -> Self {
        self.model.clone_from(&request.model);
        self
    }

    pub fn object(mut self, object: impl Into<String>) -> Self {
        self.object = object.into();
        self
    }

    pub fn created(mut self, timestamp: u64) -> Self {
        self.created = Some(timestamp);
        self
    }

    pub fn choices(mut self, choices: Vec<ChatStreamChoice>) -> Self {
        self.choices = choices;
        self
    }

    pub fn add_choice(mut self, choice: ChatStreamChoice) -> Self {
        self.choices.push(choice);
        self
    }

    pub fn usage(mut self, usage: Usage) -> Self {
        self.usage = Some(usage);
        self
    }

    pub fn maybe_system_fingerprint(mut self, fingerprint: Option<impl Into<String>>) -> Self {
        if let Some(fp) = fingerprint {
            self.system_fingerprint = Some(fp.into());
        }
        self
    }

    pub fn maybe_usage(mut self, usage: Option<Usage>) -> Self {
        if let Some(u) = usage {
            self.usage = Some(u);
        }
        self
    }

    /// For a stream's first chunk only, since the role is sent once; later content chunks go
    /// through `add_choice_content_with_logprobs`, which sets no role.
    pub fn add_choice_content(
        mut self,
        index: u32,
        role: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: Some(role.into()),
                content: Some(content.into()),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        });
        self
    }

    pub fn add_choice_content_with_logprobs(
        mut self,
        index: u32,
        content: impl Into<String>,
        logprobs: Option<ChatLogProbs>,
    ) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: None,
                content: Some(content.into()),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs,
            finish_reason: None,
            matched_stop: None,
        });
        self
    }

    pub fn add_choice_role(mut self, index: u32, role: impl Into<String>) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: Some(role.into()),
                content: None,
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        });
        self
    }

    pub fn add_choice_tool_name(
        mut self,
        index: u32,
        tool_call_id: impl Into<String>,
        function_name: impl Into<String>,
    ) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: None,
                content: None,
                tool_calls: Some(vec![ToolCallDelta {
                    index: 0,
                    id: Some(tool_call_id.into()),
                    tool_type: Some("function".to_string()),
                    function: Some(FunctionCallDelta {
                        name: Some(function_name.into()),
                        arguments: None,
                    }),
                }]),
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        });
        self
    }

    pub fn add_choice_tool_call_delta(
        mut self,
        index: u32,
        tool_call_delta: ToolCallDelta,
    ) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: None,
                content: None,
                tool_calls: Some(vec![tool_call_delta]),
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        });
        self
    }

    pub fn add_choice_finish_reason(
        mut self,
        index: u32,
        finish_reason: impl Into<String>,
        matched_stop: Option<serde_json::Value>,
    ) -> Self {
        self.choices.push(ChatStreamChoice {
            index,
            delta: ChatMessageDelta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: Some(finish_reason.into()),
            matched_stop,
        });
        self
    }

    pub fn build(self) -> ChatCompletionStreamResponse {
        ChatCompletionStreamResponse {
            id: self.id,
            object: self.object,
            created: self.created.unwrap_or_else(now_unix_seconds),
            model: self.model,
            system_fingerprint: self.system_fingerprint,
            prompt_text: None,
            choices: self.choices,
            usage: self.usage,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_minimal() {
        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_123", "gpt-4").build();

        assert_eq!(chunk.id, "chatcmpl_123");
        assert_eq!(chunk.model, "gpt-4");
        assert_eq!(chunk.object, "chat.completion.chunk");
        assert!(chunk.choices.is_empty());
        assert!(chunk.usage.is_none());
    }

    #[test]
    fn test_with_content_delta() {
        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_456", "gpt-4")
            .add_choice_content(0, "assistant", "Hello")
            .build();

        assert_eq!(chunk.choices.len(), 1);
        assert_eq!(chunk.choices[0].index, 0);
        assert_eq!(chunk.choices[0].delta.content.as_ref().unwrap(), "Hello");
        assert_eq!(chunk.choices[0].delta.role.as_ref().unwrap(), "assistant");
        assert!(chunk.choices[0].finish_reason.is_none());
    }

    #[test]
    fn test_with_role_delta() {
        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_789", "gpt-4")
            .add_choice_role(0, "assistant")
            .build();

        assert_eq!(chunk.choices.len(), 1);
        assert_eq!(chunk.choices[0].delta.role.as_ref().unwrap(), "assistant");
        assert!(chunk.choices[0].delta.content.is_none());
    }

    #[test]
    fn test_with_finish_reason() {
        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_101", "gpt-4")
            .add_choice_finish_reason(0, "stop", None)
            .build();

        assert_eq!(chunk.choices.len(), 1);
        assert_eq!(chunk.choices[0].finish_reason.as_ref().unwrap(), "stop");
        assert!(chunk.choices[0].delta.content.is_none());
        assert!(chunk.choices[0].delta.role.is_none());
    }

    #[test]
    fn test_multiple_deltas() {
        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_202", "gpt-4")
            .add_choice_role(0, "assistant")
            .add_choice_content(0, "assistant", "Hello")
            .add_choice_content(0, "assistant", " world")
            .add_choice_finish_reason(0, "stop", None)
            .build();

        assert_eq!(chunk.choices.len(), 4); // role + 2 content + finish
    }

    #[test]
    fn created_is_the_build_time_unless_set() {
        let before = now_unix_seconds();
        let built = ChatCompletionStreamResponseBuilder::new("chatcmpl_1", "m").build();
        assert!((before..=now_unix_seconds()).contains(&built.created));
        let set = ChatCompletionStreamResponseBuilder::new("chatcmpl_1", "m")
            .created(1_700_000_000)
            .build();
        assert_eq!(set.created, 1_700_000_000);
    }

    #[test]
    fn test_with_usage() {
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };

        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_303", "gpt-4")
            .add_choice_finish_reason(0, "stop", None)
            .usage(usage)
            .build();

        assert!(chunk.usage.is_some());
        assert_eq!(chunk.usage.as_ref().unwrap().total_tokens, 30);
    }

    #[test]
    fn test_copy_from_request() {
        let request = ChatCompletionRequest {
            messages: vec![],
            model: "gpt-3.5-turbo".to_string(),
            ..Default::default()
        };

        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_404", "gpt-4")
            .copy_from_request(&request)
            .add_choice_content(0, "assistant", "test")
            .build();

        assert_eq!(chunk.model, "gpt-3.5-turbo"); // Copied from request
    }

    #[test]
    fn test_add_choice_explicit() {
        let choice = ChatStreamChoice {
            index: 0,
            delta: ChatMessageDelta {
                role: Some("assistant".to_string()),
                content: Some("Hello".to_string()),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        };

        let chunk = ChatCompletionStreamResponseBuilder::new("chatcmpl_505", "gpt-4")
            .add_choice(choice)
            .build();

        assert_eq!(chunk.choices.len(), 1);
        assert_eq!(chunk.choices[0].delta.role.as_ref().unwrap(), "assistant");
        assert_eq!(chunk.choices[0].delta.content.as_ref().unwrap(), "Hello");
    }
}
