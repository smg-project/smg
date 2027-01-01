//! Request building is the last reader of the parsed request; the spec it hands on is the only
//! request-derived input to response processing and streaming tasks.

use std::sync::Arc;

use llm_multimodal::registry::transcription::TranscriptionFamily;
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{ResponseFormat, StreamOptions, StringOrArray, Tool, ToolChoice},
    completion::CompletionRequest,
    generate::GenerateRequest,
    messages::{self, CreateMessageRequest},
    profile::ProviderProfile,
};

use crate::routers::grpc::{
    regular::{
        stages::decisions::scoring::DecisionScoring,
        symphony::{Assignment, StopRest},
    },
    wire::Wire,
};

#[derive(Clone)]
pub(crate) enum ResponseSpec {
    Chat(Box<ChatResponseSpec>),
    Generate(GenerateResponseSpec),
    Completion(CompletionResponseSpec),
    Messages(Box<MessagesResponseSpec>),
    Embedding(EmbeddingResponseSpec),
    Classify,
    Decisions(DecisionsResponseSpec),
    Transcription(TranscriptionResponseSpec),
}

/// Whether vectors leave as base64 of their little-endian f32 bytes (`encoding_format: "base64"`)
/// or as float arrays.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbeddingResponseSpec {
    pub base64: bool,
}

#[derive(Clone)]
pub(crate) struct DecisionsResponseSpec {
    pub scoring: DecisionScoring,
    pub questions: Vec<DecisionQuestionSpec>,
    pub max_input_tokens: usize,
}

#[derive(Clone)]
pub(crate) struct DecisionQuestionSpec {
    pub label_ids: Vec<u32>,
    pub input_tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TranscriptionResponseFormat {
    Json,
    Text,
}

#[derive(Clone)]
pub(crate) struct TranscriptionResponseSpec {
    pub format: TranscriptionResponseFormat,
    pub family: &'static dyn TranscriptionFamily,
}

#[derive(Clone)]
pub(crate) struct ChatResponseSpec {
    pub from_responses: bool,
    /// The selected profile and requested model determine the stream shape and timing.
    pub wire: Wire,
    pub tool_choice: Option<ToolChoice>,
    pub tools: Option<Arc<[Tool]>>,
    pub stream_options: Option<StreamOptions>,
    pub first_tool_call_only: bool,
    pub expected_choices: u32,
    pub logprobs: bool,
    pub top_logprobs: Option<u32>,
    pub stop: Option<StringOrArray>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub min_tokens: u32,
    pub no_stop_trim: bool,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    /// Moved in by response processing from `ResponseState::prompt_text` for the answering attempt,
    /// so no attempt's clone of the spec copies the text.
    pub prompt_text: Option<String>,
    pub unbilled_prompt_tokens: u32,
    pub image_tokens: Option<u32>,
    pub symphony: Assignment,
    pub stop_rest: Option<Arc<StopRest>>,
    /// Stop token IDs the table sends the engine beyond the request's own
    /// (`helpers::table_stop_ids`); the decoder does not stop on them.
    pub engine_stop_ids: Vec<u32>,
}

/// A `tool_choice` of `none` is the drivers' to check.
pub(crate) fn scans_for_tool_calls_for(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    table_reads: bool,
) -> bool {
    request.declares_tools_for(provider)
        || provider.parses_tool_calls_without_tools()
        || table_reads
}

impl From<&ChatCompletionRequest> for ChatResponseSpec {
    fn from(request: &ChatCompletionRequest) -> Self {
        Self::for_request(
            request,
            ProviderProfile::for_model(&request.model),
            Assignment::plain(),
        )
    }
}

impl ChatResponseSpec {
    pub(crate) fn json_mode_of(request: &ChatCompletionRequest) -> bool {
        matches!(
            request.response_format,
            Some(ResponseFormat::JsonObject | ResponseFormat::JsonSchema { .. })
        )
    }

    pub(crate) fn for_request(
        request: &ChatCompletionRequest,
        provider: ProviderProfile,
        assignment: Assignment,
    ) -> Self {
        Self::for_dispatch(request, provider, assignment, None)
    }

    /// Preserve the alias's batching rule within the selected provider.
    pub(crate) fn for_dispatch(
        request: &ChatCompletionRequest,
        provider: ProviderProfile,
        assignment: Assignment,
        alias_wire: Option<Wire>,
    ) -> Self {
        let table_reads = assignment.format.reads_calls_without_tools();
        Self {
            from_responses: false,
            wire: alias_wire
                .filter(|_| provider == ProviderProfile::Minimax)
                .unwrap_or_else(|| Wire::of(provider, &request.model)),
            tool_choice: request.tool_choice.clone(),
            tools: scans_for_tool_calls_for(request, provider, table_reads)
                .then(|| request.shared_tool_list_for(provider)),
            stream_options: request.stream_options.clone(),
            first_tool_call_only: request.disables_parallel_tool_calls(),
            expected_choices: request.choices(),
            logprobs: request.logprobs,
            top_logprobs: request.top_logprobs,
            stop: request.stop.clone(),
            stop_token_ids: request.stop_token_ids.clone(),
            min_tokens: request.min_tokens.unwrap_or_default(),
            no_stop_trim: request.no_stop_trim,
            ignore_eos: request.ignore_eos,
            skip_special_tokens: request.skip_special_tokens,
            prompt_text: None,
            unbilled_prompt_tokens: 0,
            image_tokens: None,
            symphony: assignment,
            stop_rest: None,
            engine_stop_ids: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct GenerateResponseSpec {
    pub return_logprob: bool,
    pub return_prompt_token_ids: bool,
    pub token_ids_logprob_rows: Option<Arc<[Vec<u32>]>>,
    pub logprob_start_len: i32,
    /// Resolved prompt shared across attempts for echo or checking prompt logprobs.
    pub input_ids: Option<Arc<[u32]>>,
    /// `sampling_params.n`, normalized.
    pub expected_choices: u32,
}

impl From<&GenerateRequest> for GenerateResponseSpec {
    fn from(request: &GenerateRequest) -> Self {
        Self {
            return_logprob: request.return_logprob.unwrap_or(false),
            return_prompt_token_ids: request.return_prompt_token_ids,
            token_ids_logprob_rows: request.token_ids_logprob_rows.clone(),
            logprob_start_len: request.logprob_start_len.unwrap_or(-1),
            input_ids: None,
            expected_choices: request.choices(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct MessagesResponseSpec {
    /// The `thinking` block asks for thinking (`enabled` or `adaptive`).
    pub thinking_requested: bool,
    /// The thinking blocks carry their text: a `thinking.display` other than
    /// `omitted`, or none (see `ThinkingDisplay::returns_text`).
    pub thinking_text_returned: bool,
    /// The rendered prompt's token count, reported in `message_start` before the engine speaks; it
    /// includes the `cache_read_input_tokens` of the final `message_delta`.
    pub prompt_tokens: u32,
    pub max_tokens: u32,
    /// `None` when the worker advertises none; reset when a retry selects another worker.
    pub context_window: Option<u32>,
    pub has_tools: bool,
    pub chat_tools: Arc<[Tool]>,
    pub stop_sequences: Option<StringOrArray>,
    pub symphony: Assignment,
    pub stop_rest: Option<Arc<StopRest>>,
    pub first_tool_call_only: bool,
}

#[derive(Clone)]
pub(crate) struct MessagesTools {
    pub declared: bool,
    pub chat_tools: Arc<[Tool]>,
}

impl MessagesTools {
    /// `request.tools` reads `None` from here on; `declared` remembers that it was set.
    pub(crate) fn take_from(request: &mut CreateMessageRequest) -> Self {
        let tools = request.tools.take();
        Self {
            declared: tools.is_some(),
            chat_tools: tools
                .map(messages::into_chat_tools)
                .unwrap_or_default()
                .into(),
        }
    }
}

impl From<&CreateMessageRequest> for MessagesTools {
    fn from(request: &CreateMessageRequest) -> Self {
        Self {
            declared: request.tools.is_some(),
            chat_tools: request.chat_tools().into(),
        }
    }
}

impl From<&CreateMessageRequest> for MessagesResponseSpec {
    fn from(request: &CreateMessageRequest) -> Self {
        Self::with_tools(request, None)
    }
}

impl MessagesResponseSpec {
    pub(crate) fn with_tools(request: &CreateMessageRequest, tools: Option<MessagesTools>) -> Self {
        let tools = tools.unwrap_or_else(|| MessagesTools::from(request));
        Self {
            thinking_requested: request.thinking_toggle().unwrap_or(false),
            thinking_text_returned: request
                .thinking_display()
                .is_none_or(messages::ThinkingDisplay::returns_text),
            prompt_tokens: 0,
            max_tokens: request.max_tokens,
            context_window: None,
            has_tools: tools.declared,
            chat_tools: tools.chat_tools,
            stop_sequences: request.stop_sequences.clone().map(StringOrArray::Array),
            symphony: Assignment::plain(),
            stop_rest: None,
            first_tool_call_only: request.disables_parallel_tool_use(),
        }
    }
}

impl MessagesResponseSpec {
    /// An engine `length` finish means `max_tokens` only when the whole budget was used and the
    /// window was not filled, else `model_context_window_exceeded`. `prompt_tokens` is the engine's
    /// count, which media expanded on the worker makes larger than `self.prompt_tokens`.
    pub fn length_stop_reason(
        &self,
        prompt_tokens: u32,
        output_tokens: u32,
    ) -> messages::StopReason {
        let short_of_budget = output_tokens < self.max_tokens;
        let window_filled = self
            .context_window
            .is_some_and(|window| prompt_tokens.saturating_add(output_tokens) >= window);
        if short_of_budget || window_filled {
            messages::StopReason::ModelContextWindowExceeded
        } else {
            messages::StopReason::MaxTokens
        }
    }
}

#[derive(Clone)]
pub(crate) struct CompletionResponseSpec {
    pub choices_per_prompt: u32,
    pub echo: bool,
    pub suffix: Option<String>,
    pub logprobs: Option<u32>,
    pub include_usage: bool,
    pub prompt_texts: Vec<String>,
    pub stop: Option<StringOrArray>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    pub ignore_eos: bool,
}

impl CompletionResponseSpec {
    pub(crate) fn new(request: &CompletionRequest, prompt_texts: Vec<String>) -> Self {
        Self {
            choices_per_prompt: request.choices(),
            echo: request.echo,
            suffix: request.suffix.clone(),
            logprobs: request.logprobs,
            include_usage: request
                .stream_options
                .as_ref()
                .and_then(|opts| opts.include_usage)
                .unwrap_or(false),
            prompt_texts,
            stop: request.stop.clone(),
            stop_token_ids: request.stop_token_ids.clone(),
            skip_special_tokens: request.skip_special_tokens,
            no_stop_trim: request.no_stop_trim,
            ignore_eos: request.ignore_eos,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/spec/tests.rs"]
mod tests;
