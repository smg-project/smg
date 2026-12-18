//! Each generation's snapshot cell can be filled once with a ring over its members' URLs.
//! The warm task keeps the last ring it filled for each model. That ring can seed
//! [`HashRing::updated`] and serve requests while the next ring warms (see [`KeptRings::of`]).
//!
//! Policies must check each URL against the request's eligible workers. A URL's positions
//! depend only on that URL, so departures are skipped immediately. The kept ring gives
//! the same owner as the new ring unless the new owner just joined. Until the fill, such
//! keys stay with the previous eligible owner or pass clockwise to the next eligible URL.
//! If no kept URL qualifies, placement falls back as with no ring and can pick a new worker.
//!
//! The registry publishes a generation before its event. The warm task reads that generation
//! or a newer one. It alone updates the kept ring, so earlier events cannot roll it back.
//! Requests can fill snapshot cells but never write the kept ring.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use dashmap::DashMap;
use openai_protocol::UNKNOWN_MODEL_ID;
use rustc_hash::FxBuildHasher;
use smg_worker::registry::{event::WorkerEvent, worker_model_ids};
use tokio::sync::broadcast::{
    self,
    error::{RecvError, TryRecvError},
};
use tracing::{debug, error};

use super::hash_ring::HashRing;
use crate::routers::common::snapshot::{ModelWorkerSnapshot, WorkerRegistry, WorkerRegistryExt};

/// The model-less ring is keyed by [`UNKNOWN_MODEL_ID`].
#[derive(Debug, Default)]
pub(crate) struct KeptRings {
    kept: DashMap<Box<str>, Kept, FxBuildHasher>,
    /// A stale task count is harmless when a request fills its own generation's ring.
    warming: Arc<AtomicUsize>,
}

impl KeptRings {
    /// Pass the registry snapshot for `model_id`. Empty generations have no ring. Otherwise
    /// use the generation's own ring once filled. While warming, an unfilled generation uses
    /// the kept ring or `None` if none exists. Without a warm task the first request fills it.
    pub(crate) fn of(
        &self,
        model_id: &str,
        generation: &ModelWorkerSnapshot,
    ) -> Option<Arc<HashRing>> {
        if generation.is_empty() {
            return None;
        }
        match generation.hash_ring() {
            Some(ring) => Some(Arc::clone(ring)),
            None => self.standing(model_id, generation),
        }
    }

    #[cold]
    fn standing(&self, model_id: &str, generation: &ModelWorkerSnapshot) -> Option<Arc<HashRing>> {
        if self.warming.load(Ordering::Relaxed) == 0 {
            let kept = self.kept_for(model_id);
            return Some(Arc::clone(generation.fill_hash_ring(kept)));
        }
        let kept = self.kept.get(model_id).map(|kept| Kept::clone(&kept))?;
        // Model card refreshes can republish the same list without an event. Cache the kept
        // ring on first read only if the listed URLs still match in order.
        generation.put_hash_ring(&kept.ring, &kept.listed);
        Some(kept.ring)
    }

    /// Tests can wait for requests to use their own generation's ring. With no warm task
    /// this is true by construction. Otherwise check every nonempty generation through
    /// [`Self::of`] so even those republished without events can adopt their kept rings.
    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn are_current(&self, registry: &WorkerRegistry) -> bool {
        if self.warming.load(Ordering::Relaxed) == 0 {
            return true;
        }
        registry
            .get_models()
            .iter()
            .map(String::as_str)
            .chain([UNKNOWN_MODEL_ID])
            .all(|model_id| {
                let generation = registry.get_routing_snapshot(model_id);
                generation.is_empty()
                    || (self.of(model_id, &generation).is_some()
                        && generation.hash_ring().is_some())
            })
    }

    fn kept_for(&self, model_id: &str) -> Option<Arc<HashRing>> {
        self.kept.get(model_id).map(|kept| Arc::clone(&kept.ring))
    }

    fn warm(&self, registry: &WorkerRegistry, model_id: &str) {
        let generation = registry.get_routing_snapshot(model_id);
        if generation.is_empty() {
            self.kept.remove(model_id);
            return;
        }
        let started = Instant::now();
        let start = self.start(registry, model_id, &generation);
        let ring = Arc::clone(generation.fill_hash_ring(start));
        debug!(
            model_id,
            workers = ring.worker_count(),
            elapsed = ?started.elapsed(),
            "Filled the hash ring"
        );
        let listed = generation.listed_urls(&ring);
        self.kept.insert(model_id.into(), Kept { ring, listed });
    }

    /// The model-less ring covers all workers. A sole model's ring of the same size can
    /// seed it to avoid hashing shared URLs twice. Otherwise start from the model's kept ring.
    fn start(
        &self,
        registry: &WorkerRegistry,
        model_id: &str,
        generation: &ModelWorkerSnapshot,
    ) -> Option<Arc<HashRing>> {
        if model_id == UNKNOWN_MODEL_ID {
            if let [only] = registry.get_models().as_slice() {
                let ring = self.kept_for(only);
                if ring
                    .as_ref()
                    .is_some_and(|ring| ring.worker_count() == generation.len())
                {
                    return ring;
                }
            }
        }
        self.kept_for(model_id)
    }

    /// Warm models before the model-less ring so `start` can reuse their work.
    fn fill(&self, registry: &WorkerRegistry, mut changed: Changed) {
        if changed.everything {
            changed.models = registry.get_models();
            self.kept
                .retain(|model, _| **model == *UNKNOWN_MODEL_ID || registry.contains_model(model));
        }
        changed.models.sort_unstable();
        changed.models.dedup();
        for model in &changed.models {
            self.warm(registry, model);
        }
        if changed.everything || !changed.models.is_empty() {
            self.warm(registry, UNKNOWN_MODEL_ID);
        }
    }

    /// Batch pending registrations, removals and replacements into one fill for the affected
    /// models and the model-less ring. At startup and after lag, refresh all models and drop
    /// rings for departed models. Hash off the runtime threads because building a large ring
    /// from scratch can take tens of milliseconds.
    ///
    /// The task holds weak references between fills and ends with the registry, the rings
    /// or the runtime. A fill panic also ends the task. See [`Self::of`] for request fallback.
    pub(crate) fn keep_warm(
        self: &Arc<Self>,
        registry: &Arc<WorkerRegistry>,
        runtime: &tokio::runtime::Handle,
    ) {
        let mut events = registry.subscribe_events();
        let rings = Arc::downgrade(self);
        let registry = Arc::downgrade(registry);
        let warming = Warming::start(&self.warming);
        runtime.spawn(async move {
            let _warming = warming;
            let mut changed = Changed {
                everything: true,
                models: Vec::new(),
            };
            loop {
                changed.drain(&mut events);
                let (Some(rings), Some(registry)) = (rings.upgrade(), registry.upgrade()) else {
                    return;
                };
                let heard = std::mem::take(&mut changed);
                let filled = tokio::task::spawn_blocking(move || rings.fill(&registry, heard));
                if let Err(ended) = filled.await {
                    if ended.is_panic() {
                        error!("A hash ring fill panicked: requests fill the rings from here on");
                    }
                    return;
                }
                match events.recv().await {
                    Ok(event) => changed.note(&event),
                    Err(RecvError::Lagged(_)) => changed.everything = true,
                    Err(RecvError::Closed) => return,
                }
            }
        });
    }
}

#[derive(Debug, Clone)]
struct Kept {
    ring: Arc<HashRing>,
    /// Generation order can diverge from ring order on replacement. Keep it for `put_hash_ring`.
    listed: Arc<[Arc<str>]>,
}

/// Count from before spawn until drop, even if the runtime drops a task that never ran.
struct Warming(Arc<AtomicUsize>);

impl Warming {
    fn start(warming: &Arc<AtomicUsize>) -> Self {
        warming.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(warming))
    }
}

impl Drop for Warming {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Changed {
    everything: bool,
    models: Vec<String>,
}

impl Changed {
    fn drain(&mut self, events: &mut broadcast::Receiver<WorkerEvent>) {
        loop {
            match events.try_recv() {
                Ok(event) => self.note(&event),
                Err(TryRecvError::Lagged(_)) => self.everything = true,
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
    }

    fn note(&mut self, event: &WorkerEvent) {
        match event {
            WorkerEvent::Registered { worker, .. } | WorkerEvent::Removed { worker, .. } => {
                self.models.extend(worker_model_ids(worker));
            }
            WorkerEvent::Replaced { old, new, .. } => {
                self.models.extend(worker_model_ids(old));
                self.models.extend(worker_model_ids(new));
            }
            // A status change publishes no generation.
            WorkerEvent::StatusChanged { .. } => {}
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/kept_rings/tests.rs"]
mod tests;
