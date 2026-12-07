//! The trees a gateway lends Grand Central: this gateway's side.
//!
//! The Grand Central crate keeps the owner of the lent trees and placement
//! maps ([`LentTrees`]), and the one object the engine reads this process's
//! caches through ([`EngineCaches`]). The gateway makes the owner, holds it
//! in the policy registry's cell and lends through it. This module is what
//! the owner asks of the gateway ([`Host`]): the classic policy's own size
//! pass and its sweep, the gauges of a tree or a map a retirement let go,
//! the key the unnamed model is kept under, and the owner's words as this
//! gateway's log lines. The owner writes no line and no series itself.

use std::time::{Duration, Instant};

use kv_index::{ModelPlacements, ModelTrees};
use smg_grand_central::engine::{self, LentTree, TreeHost, TreeWord};
use tracing::{debug, error, warn};

use super::{
    cache_aware::{evict_trees, CacheAwarePolicy},
    kv_index::event_monitor::KvEventMonitor,
    normalize_model_key,
};
use crate::observability::metrics::Metrics;

/// The owner of the trees Grand Central is lent, over this gateway's
/// answers.
pub(crate) type LentTrees = engine::LentTrees<Host>;

/// What this gateway answers Grand Central of its workers' caches, as one
/// object: the indexes of the cache-event monitor, and the trees and
/// placement maps it lends.
pub(crate) type EngineCaches = engine::EngineCaches<KvEventMonitor, Host>;

/// This gateway's side of the lent trees: what their owner asks of it.
#[derive(Debug, Default)]
pub(crate) struct Host;

impl TreeHost for Host {
    /// The classic policy's own pass: it evicts, and it sets the trees'
    /// gauges.
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize) {
        evict_trees(trees, max_size);
    }

    /// The classic policy's own sweep: it drops the holders past their
    /// lifetime, and it sets the maps' gauge.
    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant) {
        CacheAwarePolicy::sweep_placement_index(maps, ttl, now);
    }

    /// The gauges of the tree's kind at nothing: the pass that set them
    /// ended with the tree's store.
    fn tree_let_go(&self, model: &str, tree: LentTree) {
        match tree {
            LentTree::Token => {
                Metrics::set_cache_tree_tokens(model, 0);
                Metrics::set_cache_tree_tenants(model, "token", 0);
            }
            LentTree::String => {
                Metrics::set_cache_tree_chars(model, 0);
                Metrics::set_cache_tree_tenants(model, "string", 0);
            }
            // A kind the crate names later: a host keeps nothing of a kind
            // it does not know.
            _ => {}
        }
    }

    /// The map's gauge at nothing, as a tree's.
    fn map_let_go(&self, model: &str) {
        Metrics::set_cache_placement_entries(model, 0);
    }

    /// The name the classic policy keeps the unnamed model under, by the
    /// classic policy's own rule.
    fn unnamed_key(&self) -> &str {
        normalize_model_key("")
    }

    /// The owner's words as this gateway's lines.
    fn says(&self, word: TreeWord<'_>) {
        match word {
            TreeWord::NoRuntime => debug!("No runtime is entered: no task takes a worker that leaves out of the lent trees and placement maps"),
            TreeWord::NoSweep {
                index,
                ttl_s,
                sweep_s,
                ..
            } => warn!(
                ?index,
                ttl_s,
                sweep_s,
                "No periodic sweep starts for the lent placement maps of this ttl_s and sweep_s: this sweep_s is the longest cadence, at which none starts, so no timer drops a key whose holders are past their lifetime"
            ),
            TreeWord::NoSizePass {
                index,
                max_size,
                sweep_s,
                ..
            } => warn!(
                ?index,
                max_size,
                sweep_s,
                "The lent token trees of this max_size are held to no size: this sweep_s is the longest cadence, at which no size pass starts"
            ),
            TreeWord::PurgePanicked => error!("A purge of the lent trees and placement maps panicked: no worker that leaves is taken out of them from here on"),
            TreeWord::Unheard { events, .. } => warn!(
                "{events} events of the worker registry went unheard: the lent trees are emptied and the placement maps lose every holder touched before this purge, and cache_aware fills them again from the requests that follow"
            ),
            // A word the crate says later, which this gateway has no line of
            // its own for yet: said by the word itself, so none is lost in
            // silence. No word of today's comes here.
            later => warn!(
                word = ?later,
                "The lent trees and placement maps say a word this gateway has no line of its own for"
            ),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/lent_trees/tests.rs"]
mod tests;
