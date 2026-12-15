//! Built when a plugin kind is enabled. Each kind implements the internal `BoundPlugin` trait.
//! The engine sees the stages and their shared [`DecisionScope`](crate::engine::DecisionScope)
//! for each binding, never the kind. The host may give each stage a fallback.

pub(crate) mod breaker;
pub(crate) mod config;
mod counters;
mod open;
mod stages;

pub use config::{BreakerSpec, Exposure, Failure, FrameBudget, HeaderSet, Reveal};
pub use counters::Counters;
pub use open::OpenDecisions;
pub(crate) use open::{Budget, HalfOpen, Part};
pub(crate) use stages::{BoundPlugin, BuildHold, Fallback, Loaded};
pub use stages::{PluginFilter, PluginPicker, PluginScorer};
#[cfg(feature = "controller")]
pub(crate) use stages::{Shown, Stage};

// Traces and sheds need stage names with a `'static` lifetime.
pub(crate) use crate::names::intern;
use crate::{
    document::spec::{Needs, MAX_BLOCK_HASHES},
    engine::view::RequestFacts,
};

/// The contract allows only the first [`MAX_BLOCK_HASHES`] hashes. Regardless of other stages,
/// show none unless this plugin declares token or text hashes ([`Needs::request_hashes`]).
/// Prompt length must not affect view size for a plugin that reads none of the prompt.
pub(crate) fn shown_hashes<'a>(facts: &RequestFacts<'a>, needs: Needs) -> &'a [u64] {
    if !needs.request_hashes() {
        return &[];
    }
    let most = usize::try_from(MAX_BLOCK_HASHES).unwrap_or(usize::MAX);
    facts.block_hashes.get(..most).unwrap_or(facts.block_hashes)
}

/// Show zero unless this plugin declares prompt size, even if the host read the prompt.
/// Otherwise a plugin could pass tests with real sizes but misplace large requests when
/// no stage declares size and the host forwards the prompt unread with size zero.
pub(crate) fn shown_size(facts: &RequestFacts<'_>, needs: Needs) -> u32 {
    if needs.prompt_size {
        facts.prompt_size()
    } else {
        0
    }
}
