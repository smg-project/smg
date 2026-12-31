use openai_protocol::{common::Usage, generate::GenerateResponse};

use crate::{
    rate_limit::UsageSettlement,
    routers::grpc::proto_wrapper::{ProtoGenerateComplete, ProtoGenerateStreamChunk},
};

/// The `n>1` choices share one prompt, so `prompt` and `cached` take the max over choices (summing
/// would charge the prompt once per choice); the rest sum, `spec_drafted` only while every
/// choice's is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenCounts {
    pub prompt: u32,
    pub completion: u32,
    pub cached: u32,
    pub reasoning: u32,
    pub spec_accepted: u32,
    pub spec_drafted: Option<u32>,
}

impl Default for TokenCounts {
    fn default() -> Self {
        Self {
            prompt: 0,
            completion: 0,
            cached: 0,
            reasoning: 0,
            spec_accepted: 0,
            spec_drafted: Some(0),
        }
    }
}

/// Scalar proto zeros have no presence: all-zero legacy usage keeps schema defaults, but a zero
/// mixed with measured speculation makes rejections unknown.
pub(crate) fn known_spec_drafted(counts: impl Iterator<Item = (u32, u32)>) -> Option<u32> {
    let mut total = 0u32;
    let mut has_unknown = false;
    for (accepted, drafted) in counts {
        if drafted < accepted {
            return None;
        }
        has_unknown |= drafted == 0;
        total = total.saturating_add(drafted);
    }
    if has_unknown && total > 0 {
        None
    } else {
        Some(total)
    }
}

/// Arrival count cannot tell a missing choice from a repeated index; some legacy workers send only
/// index zero for n>1.
pub(crate) fn all_choices_completed(
    responses: &[ProtoGenerateComplete],
    expected_choices: u32,
) -> bool {
    responses.len() >= expected_choices as usize
        && (0..expected_choices).all(|index| responses.iter().any(|r| r.index() == index))
}

impl TokenCounts {
    pub(crate) fn of_collected(responses: &[ProtoGenerateComplete], expected_choices: u32) -> Self {
        let mut counts = Self::of(responses);
        if !all_choices_completed(responses, expected_choices) {
            counts.spec_drafted = None;
        }
        counts
    }

    pub(crate) fn of(responses: &[ProtoGenerateComplete]) -> Self {
        Self {
            prompt: responses
                .iter()
                .map(|r| r.prompt_tokens())
                .max()
                .unwrap_or(0),
            completion: responses.iter().map(|r| r.completion_tokens()).sum(),
            cached: responses
                .iter()
                .map(|r| r.cached_tokens())
                .max()
                .unwrap_or(0),
            reasoning: responses.iter().map(|r| r.reasoning_tokens()).sum(),
            spec_accepted: responses.iter().map(|r| r.spec_accepted_tokens()).sum(),
            spec_drafted: known_spec_drafted(
                responses
                    .iter()
                    .map(|r| (r.spec_accepted_tokens(), r.spec_draft_tokens())),
            ),
        }
    }

    pub(crate) fn of_generated(responses: &[GenerateResponse]) -> Self {
        Self {
            prompt: responses
                .iter()
                .map(|r| r.meta_info.prompt_tokens)
                .max()
                .unwrap_or(0),
            completion: responses
                .iter()
                .map(|r| r.meta_info.completion_tokens)
                .sum(),
            cached: responses
                .iter()
                .map(|r| r.meta_info.cached_tokens)
                .max()
                .unwrap_or(0),
            reasoning: responses
                .iter()
                .map(|r| r.meta_info.reasoning_tokens.unwrap_or(0))
                .sum(),
            spec_accepted: 0,
            spec_drafted: Some(0),
        }
    }

    /// A speculative step past the token limit can be counted whole as reasoning while the
    /// completion count stops at the limit.
    fn reasoning_within_completion(self) -> u32 {
        self.reasoning.min(self.completion)
    }

    pub(crate) fn usage(self) -> Usage {
        let mut usage = Usage::from_counts(self.prompt, self.completion)
            .with_cached_tokens(self.cached)
            .with_reasoning_tokens(self.reasoning_within_completion())
            .with_speculative_tokens(self.spec_accepted, self.spec_drafted.unwrap_or(0));
        if self.spec_drafted.is_none() {
            let details = usage.completion_tokens_details.get_or_insert_default();
            details.accepted_prediction_tokens = Some(self.spec_accepted);
            details.rejected_prediction_tokens = None;
        }
        usage
    }

    pub(crate) fn settlement(self) -> UsageSettlement {
        UsageSettlement {
            actual_input_tokens: self.prompt,
            completion_tokens: self.completion,
            cached_input_tokens: self.cached,
            reasoning_tokens: self.reasoning_within_completion(),
        }
    }
}

pub(crate) fn chat_usage(
    engine_usage: Usage,
    parsed_reasoning: Option<u32>,
    unbilled_prompt_tokens: u32,
    image_tokens: Option<u32>,
) -> Usage {
    with_parsed_reasoning_tokens(
        engine_usage.with_unbilled_prompt_tokens(unbilled_prompt_tokens),
        parsed_reasoning,
    )
    .with_image_tokens(image_tokens)
    .with_complete_details()
}

pub(crate) fn with_parsed_reasoning_tokens(mut usage: Usage, parsed: Option<u32>) -> Usage {
    if let Some(parsed) = parsed {
        let whole = usage.completion_tokens;
        let details = usage.completion_tokens_details.get_or_insert_default();
        details
            .reasoning_tokens
            .get_or_insert_with(|| parsed.min(whole));
    }
    usage
}

/// The engine-stamped version beats the dispatch-time label, which beats `"default"`; the proto
/// accessors already treat empty and `"default"` as unset.
pub(crate) fn effective_weight_version<'a>(
    reported: Option<&'a str>,
    dispatch: Option<&'a str>,
) -> &'a str {
    reported
        .or(dispatch)
        .filter(|v| !v.is_empty())
        .unwrap_or("default")
}

/// Delta streams send per-chunk token counts; cumulative streams send the running count in every
/// chunk and the final count in Complete.
pub(crate) struct CompletionTokenTracker {
    choices: Vec<TrackedChoice>,
}

#[derive(Clone, Copy, Default)]
struct TrackedChoice {
    tokens: u32,
    reported: u32,
}

const MAX_TRACKED_CHOICES: usize = 4096;

impl CompletionTokenTracker {
    pub fn new() -> Self {
        Self {
            choices: Vec::new(),
        }
    }

    fn choice(&mut self, index: u32) -> Option<&mut TrackedChoice> {
        let index = index as usize;
        if index >= MAX_TRACKED_CHOICES {
            return None;
        }
        if self.choices.len() <= index {
            self.choices.resize(index + 1, TrackedChoice::default());
        }
        self.choices.get_mut(index)
    }

    /// Records a streaming chunk's tokens and gives its choice's count through that chunk.
    pub fn record_chunk(&mut self, chunk: &ProtoGenerateStreamChunk) -> u32 {
        let Some(choice) = self.choice(chunk.index()) else {
            return 0;
        };
        if chunk.chunk_semantics().is_delta() {
            choice.tokens += chunk.token_ids().len() as u32;
        } else {
            choice.reported = chunk.completion_tokens();
        }
        choice.tokens.max(choice.reported)
    }

    /// Record the final count from a Complete message: delta streams keep what their chunks
    /// accumulated; cumulative streams take the value from Complete.
    pub fn record_complete(&mut self, complete: &ProtoGenerateComplete) {
        let Some(choice) = self.choice(complete.index()) else {
            return;
        };
        if !complete.chunk_semantics().is_delta() {
            choice.tokens = complete.completion_tokens();
        }
    }

    /// A stop only the gateway matched settles at `through`, the count through the chunk that held
    /// it, leaving out later chunks and a Complete that counts them.
    pub fn record_local_stop(&mut self, index: u32, through: Option<u32>) {
        if let Some(choice) = self.choice(index) {
            choice.tokens = through.unwrap_or_else(|| choice.tokens.max(choice.reported));
            choice.reported = choice.tokens;
        }
    }

    /// Get total completion tokens across all indices.
    pub fn total(&self) -> u32 {
        self.choices.iter().map(|choice| choice.tokens).sum()
    }

    /// Completion tokens delivered so far across all indices, each choice counting the larger of
    /// its tallied tokens and the running count it last reported.
    pub fn delivered(&self) -> u32 {
        self.choices
            .iter()
            .map(|choice| choice.tokens.max(choice.reported))
            .sum()
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/common/response_formatting/tests.rs"]
mod tests;
