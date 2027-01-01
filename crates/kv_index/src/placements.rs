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

/// One worker's most recent dispatch of a head; live while `last_touch` is within the lifetime its
/// reader states.
#[derive(Debug, Clone)]
pub struct PlacementHolder {
    pub worker_url: String,
    pub last_touch: Instant,
}

/// Max workers remembered per (boundary, head) key; recording a fourth evicts the stalest.
pub const PLACEMENT_HOLDER_CAP: usize = 3;

/// The marker's ids are hashed ahead of the head, so one head keys apart under two partitions.
pub fn hash_token_head(marker: Option<impl Into<[u32; 2]>>, head: &[u32]) -> u64 {
    match marker {
        None => xxhash_rust::xxh3::xxh3_64(bytemuck::cast_slice(head)),
        Some(marker) => {
            let marker: [u32; 2] = marker.into();
            let mut hasher = xxhash_rust::xxh3::Xxh3::new();
            hasher.update(bytemuck::cast_slice(&marker));
            hasher.update(bytemuck::cast_slice(head));
            hasher.digest()
        }
    }
}

/// `with` runs under the key's guard and must not read or write any model's map: that can wait
/// forever on a guard a caller holds.
#[inline(always)]
pub fn live_holders_in<R>(
    map: &PlacementMap,
    key: (usize, u64),
    now: Instant,
    ttl: Duration,
    with: impl FnOnce(&[PlacementHolder]) -> R,
) -> Option<R> {
    {
        let holders = map.get(&key)?;
        if holders
            .iter()
            .all(|h| now.duration_since(h.last_touch) <= ttl)
        {
            return Some(with(&holders));
        }
    }
    let mut holders = map.get_mut(&key)?;
    holders.retain(|h| now.duration_since(h.last_touch) <= ttl);
    Some(with(&holders))
}

/// Panics: where a boundary lies past the request's end.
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

/// The placement maps of one router, by model.
#[derive(Debug, Default)]
pub struct ModelPlacements {
    maps: DashMap<String, Arc<PlacementMap>, FxBuildHasher>,
}

impl ModelPlacements {
    /// No map yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// `model_id`'s map, if [`Self::record`] or [`Self::get_or_new`] made one.
    pub fn get(&self, model_id: &str) -> Option<Arc<PlacementMap>> {
        self.maps
            .get(model_id)
            .map(|entry| Arc::clone(entry.value()))
    }

    /// Only the owner calls this; a write makes a missing map ([`Self::record`]), and a read makes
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

    /// Hands `with` the live holders of `key` in `model_id`'s map ([`live_holders_in`], including
    /// what `with` must not do).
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

    /// Record/touch `worker_url` in `model_id`'s map at every boundary of `boundaries`
    /// ([`record_in`]).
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

    /// Drops expired holders and empty keys, and hands `each` every model with the keys its map
    /// keeps.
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
        self.retain_workers(|url| url != worker_url);
    }

    /// Takes every URL in `worker_urls` out of every model's map in one scan per map.
    pub fn remove_workers<S: AsRef<str>>(&self, worker_urls: &[S]) {
        match worker_urls {
            [] => {}
            [only] => self.remove_worker(only.as_ref()),
            many => {
                let removed: HashSet<&str, FxBuildHasher> =
                    many.iter().map(AsRef::as_ref).collect();
                self.retain_workers(|url| !removed.contains(url));
            }
        }
    }

    fn retain_workers(&self, keep: impl Fn(&str) -> bool) {
        let placement_maps: Vec<Arc<PlacementMap>> = self
            .maps
            .iter()
            .map(|model| Arc::clone(model.value()))
            .collect();
        for placements in placement_maps {
            placements.retain(|_, holders| {
                holders.retain(|h| keep(&h.worker_url));
                !holders.is_empty()
            });
        }
    }

    /// Takes `worker_urls` out of `model_id`'s map in one scan of it, and out of no other model's.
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
