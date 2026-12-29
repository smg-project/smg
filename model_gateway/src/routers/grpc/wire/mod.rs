//! The chat wire selects stream shape and batching once per request. Errors keep their own format.

use openai_protocol::{common::StreamOptions, profile::ProviderProfile};

use crate::routers::common::sse_rechunk::{RechunkPolicy, SseRechunker};

pub(crate) mod deepseek;
pub(crate) mod minimax;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAi,
    DeepSeek,
    Minimax,
    MinimaxM31Flash,
}

impl Wire {
    /// Keep the selected profile authoritative when a model name refines its stream contract.
    pub(crate) fn of(profile: ProviderProfile, model: &str) -> Self {
        match profile {
            ProviderProfile::DeepSeek => Self::DeepSeek,
            ProviderProfile::Minimax if profile.allows_small_initial_deltas(model) => {
                Self::MinimaxM31Flash
            }
            ProviderProfile::Minimax => Self::Minimax,
            ProviderProfile::Generic
            | ProviderProfile::OpenAi
            | ProviderProfile::Kimi
            | ProviderProfile::Zai => Self::OpenAi,
        }
    }

    /// `model` is the name as requested, and `canonical` what the route found, whose name tells
    /// the batching while the parser does not know an alias as one of the vendor's.
    pub(crate) fn for_model(model: &str, canonical: Option<&str>) -> Self {
        let provider = ProviderProfile::for_resolved_model(model, canonical);
        if ProviderProfile::for_model(model) == provider {
            return Self::of(provider, model);
        }
        Self::of(provider, canonical.unwrap_or(model))
    }

    pub(crate) fn stream(self, options: Option<&StreamOptions>) -> StreamShape {
        match self {
            Self::OpenAi | Self::Minimax | Self::MinimaxM31Flash => StreamShape::openai(options),
            Self::DeepSeek => deepseek::stream(options),
        }
    }

    /// Both relays apply the same first-delta rule before normal batching.
    pub(crate) fn rechunker(self) -> Option<SseRechunker> {
        let mut rechunker = SseRechunker::new(self.rechunk_policy()?);
        if self == Self::MinimaxM31Flash {
            rechunker.start_text_early();
        }
        Some(rechunker)
    }

    /// `None` preserves the engine's chunk boundaries.
    pub(crate) fn rechunk_policy(self) -> Option<RechunkPolicy> {
        match self {
            Self::Minimax | Self::MinimaxM31Flash => Some(minimax::RECHUNK),
            Self::OpenAi | Self::DeepSeek => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StreamShape {
    pub reports_usage: bool,
    pub usage_null_placeholder: bool,
    pub continuous_usage: bool,
    pub final_usage_on: FinalUsageOn,
}

impl StreamShape {
    pub(crate) fn openai(options: Option<&StreamOptions>) -> Self {
        let reports_usage = client_asked_for_usage(options);
        Self {
            reports_usage,
            usage_null_placeholder: reports_usage,
            continuous_usage: reports_usage
                && options.is_some_and(|opts| opts.continuous_usage_stats.unwrap_or(false)),
            final_usage_on: FinalUsageOn::UsageChunk,
        }
    }
}

pub(crate) fn client_asked_for_usage(options: Option<&StreamOptions>) -> bool {
    options.is_some_and(|opts| opts.include_usage.unwrap_or(false))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FinalUsageOn {
    UsageChunk,
    LastFinish,
}

impl FinalUsageOn {
    /// Finish chunk positions start at one.
    pub(crate) fn carries(self, position: usize, count: usize) -> bool {
        match self {
            Self::UsageChunk => false,
            Self::LastFinish => position == count,
        }
    }

    pub(crate) fn sends_usage_chunk(self) -> bool {
        match self {
            Self::UsageChunk => true,
            Self::LastFinish => false,
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/wire/tests.rs"]
mod tests;
