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

pub(crate) use crate::names::{check_plugin_name, intern_plugin};
use crate::{
    document::spec::{Needs, MAX_BLOCK_HASHES},
    engine::view::RequestFacts,
};

/// Show none unless this plugin declares token or text hashes, so prompt length does not affect
/// view size.
pub(crate) fn shown_hashes<'a>(facts: &RequestFacts<'a>, needs: Needs) -> &'a [u64] {
    if !needs.request_hashes() {
        return &[];
    }
    let most = usize::try_from(MAX_BLOCK_HASHES).unwrap_or(usize::MAX);
    facts.block_hashes.get(..most).unwrap_or(facts.block_hashes)
}

/// Show zero unless this plugin declares prompt size, even if the host read the prompt.
pub(crate) fn shown_size(facts: &RequestFacts<'_>, needs: Needs) -> u32 {
    if needs.prompt_size {
        facts.prompt_size()
    } else {
        0
    }
}
