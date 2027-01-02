use std::time::{Duration, Instant};

use kv_index::{ModelPlacements, ModelTrees, TokenTree, Tree};
use smg_grand_central::engine::{self, LentTree, TreeHost, TreeWord};
use tracing::{debug, error, warn};

use super::normalize_model_key;
use crate::{kv_events::event_monitor::KvEventMonitor, observability::metrics::Metrics};

fn string_tree_totals(tree: &Tree) -> (usize, usize) {
    let counts = tree.get_tenant_char_count();
    (counts.values().sum(), counts.len())
}

fn token_tree_totals(tree: &TokenTree) -> (usize, usize) {
    let counts = tree.get_tenant_token_counts();
    (counts.values().sum(), counts.len())
}

pub(crate) fn evict_trees(trees: &ModelTrees, max_tree_size: usize, ttl: Duration) {
    trees.evict_idle(ttl, Instant::now());
    let mut total_size: usize = 0;
    let mut string_hashed: usize = 0;
    trees.evict_string_trees(max_tree_size, |model_id, tree| {
        let (size, tenants) = string_tree_totals(tree);
        total_size += size;
        string_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_chars(model_id, size);
        Metrics::set_cache_tree_tenants(model_id, "string", tenants);

        debug!(
            "String tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    let mut total_tokens: usize = 0;
    let mut token_hashed: usize = 0;
    trees.evict_token_trees(max_tree_size, |model_id, tree| {
        let (tokens, tenants) = token_tree_totals(tree);
        total_tokens += tokens;
        token_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_tokens(model_id, tokens);
        Metrics::set_cache_tree_tenants(model_id, "token", tenants);

        debug!(
            "Token tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    // DO NOT call tree.snapshot() here: it clones all edge text every cycle.
    tracing::info!(
        "Tree memory: string_trees={} models / {} chars with 1024 a node / {} hashed paths, \
         token_trees={} models / {} tokens / {} hashed paths",
        trees.string_tree_count(),
        total_size,
        string_hashed,
        trees.token_tree_count(),
        total_tokens,
        token_hashed,
    );
}

pub(crate) fn sweep_placement_index(index: &ModelPlacements, ttl: Duration, now: Instant) -> usize {
    index.sweep(ttl, now, Metrics::set_cache_placement_entries)
}

pub(crate) type LentTrees = engine::LentTrees<Host>;

/// The copies' trees: no gauge shows their size, for each is the live trees' own.
pub(crate) type CopyTrees = engine::LentTrees<Host<false>>;

pub(crate) type EngineCaches = engine::EngineCaches<KvEventMonitor, Host>;

#[derive(Debug, Default)]
pub(crate) struct Host<const SHOWN: bool = true>;

impl<const SHOWN: bool> TreeHost for Host<SHOWN> {
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize, ttl: Duration) {
        if SHOWN {
            return evict_trees(trees, max_size, ttl);
        }
        trees.evict_idle(ttl, Instant::now());
        trees.evict_string_trees(max_size, |_, _| {});
        trees.evict_token_trees(max_size, |_, _| {});
    }

    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant) {
        if SHOWN {
            sweep_placement_index(maps, ttl, now);
        } else {
            maps.sweep(ttl, now, |_, _| {});
        }
    }

    /// Retiring a store stops the pass that refreshed its gauges. Clear them on retirement.
    fn tree_let_go(&self, model: &str, tree: LentTree) {
        if !SHOWN {
            return;
        }
        match tree {
            LentTree::Token => {
                Metrics::set_cache_tree_tokens(model, 0);
                Metrics::set_cache_tree_tenants(model, "token", 0);
            }
            LentTree::String => {
                Metrics::set_cache_tree_chars(model, 0);
                Metrics::set_cache_tree_tenants(model, "string", 0);
            }
            _ => {}
        }
    }

    fn map_let_go(&self, model: &str) {
        if !SHOWN {
            return;
        }
        Metrics::set_cache_placement_entries(model, 0);
    }

    /// The empty model ID must use the same key as the classic policy.
    fn unnamed_key(&self) -> &str {
        normalize_model_key("")
    }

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
            later => warn!(
                word = ?later,
                "The lent trees and placement maps say a word this gateway has no line of its own for"
            ),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine_host/lent_trees/tests.rs"]
mod tests;
