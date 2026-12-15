//! One placement map per model: the workers each head of a prompt was sent
//! to.

use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use rustc_hash::FxBuildHasher;

/// One model's placement map: (boundary position, xxh3 of the token head up
/// to that boundary) → workers recently routed that exact head.
pub type PlacementMap = DashMap<(usize, u64), Vec<PlacementHolder>>;

/// One worker's most recent dispatch of a head; live while `last_touch` is
/// within the lifetime its reader states.
#[derive(Debug, Clone)]
pub struct PlacementHolder {
    /// The worker, by the name its router sends to.
    pub worker_url: String,
    /// When the head was last sent to the worker.
    pub last_touch: Instant,
}

/// Max workers remembered per (boundary, head) key; recording a fourth
/// evicts the stalest.
pub const PLACEMENT_HOLDER_CAP: usize = 3;

/// The hash of a token head, the second half of a [`PlacementMap`] key.
/// `marker` is the request's partition, where it has one, as its caller
/// holds it: whatever gives the two token ids the caller states for the
/// partition. They are read from it here, for a partitioned head alone,
/// and hashed ahead of the head: one head keys apart under two partitions.
pub fn hash_token_head(marker: Option<impl Into<[u32; 2]>>, head: &[u32]) -> u64 {
    match marker {
        // An unpartitioned head hashes exactly as before.
        None => xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(head)),
        // A partitioned head hashes as marker ‖ head (the placement map has
        // no pages, so the bare marker suffices): a differing partition is a
        // different key, and a same-partition head keys as before.
        Some(marker) => {
            let marker: [u32; 2] = marker.into();
            let mut hasher = xxhash_rust::xxh3::Xxh3::new();
            hasher.update(bytemuck::cast_slice(&marker));
            hasher.update(bytemuck::cast_slice(head));
            hasher.digest()
        }
    }
}

/// Hands `with` the live holders of `key` in one model's `map`: those
/// touched within `ttl` of `now`. Expired holders are pruned in place (lazy
/// expiry on read). `with` runs under the key's guard, over the holders the
/// store's writes left, the cap at most, and the store's own lines of this
/// read allocate nothing. `None` where the map has no such key.
///
/// `with` asks nothing of any model's map: a read or a write from inside
/// `with` can wait for good on a guard a caller holds, its own or another's.
///
/// Inlined into its callers: the store's own read
/// ([`ModelPlacements::live_holders`]) is this body, with no call between
/// the two.
#[inline(always)]
pub fn live_holders_in<R>(
    map: &PlacementMap,
    key: (usize, u64),
    now: Instant,
    ttl: Duration,
    with: impl FnOnce(&[PlacementHolder]) -> R,
) -> Option<R> {
    let mut holders = map.get_mut(&key)?;
    holders.retain(|h| now.duration_since(h.last_touch) <= ttl);
    Some(with(&holders))
}

/// Record/touch `worker_url` in one model's `map` at every boundary of
/// `boundaries` for the request of `tokens`; above the holder cap the
/// stalest holder is evicted. `marker` is the request's partition
/// ([`hash_token_head`]).
///
/// # Panics
///
/// Where a boundary lies past the request's end: the caller hands the
/// boundaries the request reaches. Those ahead of it in `boundaries` are
/// written by then.
///
/// Inlined into its callers: the store's own write
/// ([`ModelPlacements::record`]) is this body, with no call between the
/// two.
#[inline(always)]
pub fn record_in(
    map: &PlacementMap,
    marker: Option<impl Copy + Into<[u32; 2]>>,
    tokens: &[u32],
    boundaries: &[usize],
    worker_url: &str,
    now: Instant,
    ttl: Duration,
) {
    for &boundary in boundaries {
        let key = (boundary, hash_token_head(marker, &tokens[..boundary]));
        let mut holders = map.entry(key).or_default();
        holders.retain(|h| now.duration_since(h.last_touch) <= ttl);
        if let Some(holder) = holders.iter_mut().find(|h| h.worker_url == worker_url) {
            holder.last_touch = now;
            continue;
        }
        if holders.len() >= PLACEMENT_HOLDER_CAP {
            if let Some(stalest) = holders
                .iter()
                .enumerate()
                .min_by_key(|(_, h)| h.last_touch)
                .map(|(i, _)| i)
            {
                holders.swap_remove(stalest);
            }
        }
        holders.push(PlacementHolder {
            worker_url: worker_url.to_string(),
            last_touch: now,
        });
    }
}

/// The placement maps of one router, by model. A model's map is made at the
/// model's first write ([`Self::record`]), or where its owner asks for it to
/// lend ([`Self::get_or_new`]), and is never removed. So a handle on it
/// stays the model's map, and a walk of it holds no guard of this store.
///
/// The owner states a holder's lifetime at each call. It bounds the maps by
/// its sweep ([`Self::sweep`]) and takes a worker that left out of them
/// ([`Self::remove_worker`], [`Self::remove_workers_from_model`]).
#[derive(Debug, Default)]
pub struct ModelPlacements {
    /// Keyed by the operator's model ids. Every call that names a model
    /// looks it up here, a request's read of a head's holders and its
    /// write among them: the Fx hasher.
    maps: DashMap<String, Arc<PlacementMap>, FxBuildHasher>,
}

impl ModelPlacements {
    /// No map yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// `model_id`'s map, where a write named the model ([`Self::record`]) or
    /// its owner asked for it to lend ([`Self::get_or_new`]).
    pub fn get(&self, model_id: &str) -> Option<Arc<PlacementMap>> {
        self.maps
            .get(model_id)
            .map(|entry| Arc::clone(entry.value()))
    }

    /// `model_id`'s map, made where the model has none yet: the map its
    /// owner lends for the model. The lender alone asks this. A write makes
    /// the map of a model that has none ([`Self::record`]), and a read makes
    /// none.
    pub fn get_or_new(&self, model_id: &str) -> Arc<PlacementMap> {
        self.get(model_id).unwrap_or_else(|| {
            Arc::clone(self.maps.entry(model_id.to_string()).or_default().value())
        })
    }

    /// Whether no model has a map.
    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }

    /// Hands `with` the live holders of `key` in `model_id`'s map
    /// ([`live_holders_in`], with its word on what `with` may ask). `None`
    /// where the model has no map, or its map no such key.
    pub fn live_holders<R>(
        &self,
        model_id: &str,
        key: (usize, u64),
        now: Instant,
        ttl: Duration,
        with: impl FnOnce(&[PlacementHolder]) -> R,
    ) -> Option<R> {
        live_holders_in(&*self.get(model_id)?, key, now, ttl, with)
    }

    /// Record/touch `worker_url` in `model_id`'s map at every boundary of
    /// `boundaries` ([`record_in`]). The model's map is made where it has
    /// none, ahead of the first boundary: a write of no boundary makes it
    /// too.
    ///
    /// # Panics
    ///
    /// As [`record_in`]: where a boundary lies past the request's end.
    #[expect(
        clippy::too_many_arguments,
        reason = "what the caller holds at the call, no state of the store"
    )]
    pub fn record(
        &self,
        model_id: &str,
        marker: Option<impl Copy + Into<[u32; 2]>>,
        tokens: &[u32],
        boundaries: &[usize],
        worker_url: &str,
        now: Instant,
        ttl: Duration,
    ) {
        let model = if let Some(entry) = self.maps.get(model_id) {
            Arc::clone(entry.value())
        } else {
            Arc::clone(self.maps.entry(model_id.to_string()).or_default().value())
        };
        record_in(&model, marker, tokens, boundaries, worker_url, now, ttl);
    }

    /// Drops expired holders and empty keys, and hands `each` every model
    /// with the keys its map keeps. Returns the keys kept across models.
    pub fn sweep(&self, ttl: Duration, now: Instant, mut each: impl FnMut(&str, usize)) -> usize {
        let models: Vec<(String, Arc<PlacementMap>)> = self
            .maps
            .iter()
            .map(|model| (model.key().clone(), Arc::clone(model.value())))
            .collect();
        let mut total = 0usize;
        for (model_id, placements) in models {
            placements.retain(|_, holders| {
                holders.retain(|h| now.duration_since(h.last_touch) <= ttl);
                !holders.is_empty()
            });
            let entries = placements.len();
            total += entries;
            each(&model_id, entries);
        }
        total
    }

    /// Takes `worker_url` out of every model's map.
    pub fn remove_worker(&self, worker_url: &str) {
        let placement_maps: Vec<Arc<PlacementMap>> = self
            .maps
            .iter()
            .map(|model| Arc::clone(model.value()))
            .collect();
        for placements in placement_maps {
            placements.retain(|_, holders| {
                holders.retain(|h| h.worker_url != worker_url);
                !holders.is_empty()
            });
        }
    }

    /// Takes `worker_urls` out of `model_id`'s map in one scan of it, and
    /// out of no other model's.
    pub fn remove_workers_from_model(&self, model_id: &str, worker_urls: &HashSet<String>) {
        if let Some(placements) = self.get(model_id) {
            placements.retain(|_, holders| {
                holders.retain(|holder| !worker_urls.contains(&holder.worker_url));
                !holders.is_empty()
            });
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/placements/tests.rs"]
mod tests;
