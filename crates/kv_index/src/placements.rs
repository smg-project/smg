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

#[derive(Debug, Clone)]
pub struct PlacementHolder {
    pub worker_url: String,
    pub last_touch: Instant,
}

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

#[derive(Debug, Default)]
pub struct ModelPlacements {
    maps: DashMap<String, Arc<PlacementMap>, FxBuildHasher>,
}

impl ModelPlacements {
    pub fn new() -> Self {
        Self::default()
    }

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

    pub fn is_empty(&self) -> bool {
        self.maps.is_empty()
    }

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
