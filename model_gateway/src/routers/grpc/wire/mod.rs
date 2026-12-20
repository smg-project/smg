//! The wire, chosen once per request from the provider profile alone, covers chat stream shape and
//! rechunking, not error bodies or SSE errors inside a 200 stream.

use openai_protocol::{common::StreamOptions, profile::ProviderProfile};

use crate::routers::common::sse_rechunk::RechunkPolicy;

pub(crate) mod deepseek;
pub(crate) mod minimax;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wire {
    OpenAi,
    DeepSeek,
    Minimax,
}

impl Wire {
    pub(crate) fn of(profile: ProviderProfile) -> Self {
        match profile {
            ProviderProfile::DeepSeek => Self::DeepSeek,
            ProviderProfile::Minimax => Self::Minimax,
            ProviderProfile::Generic
            | ProviderProfile::OpenAi
            | ProviderProfile::Kimi
            | ProviderProfile::Zai => Self::OpenAi,
        }
    }

    /// Pass the model name as requested, including any alias, to match request validation.
    pub(crate) fn for_model(model: &str) -> Self {
        Self::of(ProviderProfile::for_model(model))
    }

    pub(crate) fn stream(self, options: Option<&StreamOptions>) -> StreamShape {
        match self {
            Self::OpenAi | Self::Minimax => StreamShape::openai(options),
            Self::DeepSeek => deepseek::stream(options),
        }
    }

    /// `None` preserves the engine's chunk boundaries.
    pub(crate) fn rechunk_policy(self) -> Option<RechunkPolicy> {
        match self {
            Self::Minimax => Some(minimax::RECHUNK),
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
