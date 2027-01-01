//! Pre-fills controller worker list cells off the deciding thread on membership and spec updates.

use std::sync::Arc;

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, Generation, WorkerRegistry},
    UNKNOWN_MODEL_ID,
};
use tokio::sync::{
    broadcast::{
        self,
        error::{RecvError, TryRecvError},
    },
    watch,
};

use crate::{
    engine::view::Role,
    store::{MemoryStore, StoreSnapshot},
    worker_host::{Members, Objects},
};

const ROLES: [Role; 4] = [Role::Single, Role::Prefill, Role::Decode, Role::Encode];
const SCRATCH_CAP: usize = 64;
const MAX_BATCH_EVENTS: usize = 64;

/// Warms every standing generation's populated role cells under the active policy front.
pub(crate) fn warm_all(store: &MemoryStore, objects: &Objects<Members>) {
    let mut world = store.snapshot();
    if world.spec().generation() == 0 {
        return;
    }
    warm_fleet(store, &mut world, objects, false);
    let registry = objects.registry();
    for model in registry.get_models() {
        if model != UNKNOWN_MODEL_ID {
            if let Some(generation) = registry.canonical_model_generation(&model) {
                warm_generation(store, &mut world, objects, &generation, false);
            }
        }
    }
}

fn warm_fleet(
    store: &MemoryStore,
    world: &mut Arc<StoreSnapshot>,
    objects: &Objects<Members>,
    force: bool,
) {
    let registry = objects.registry();
    let cut_lazy = force || registry.contains_canonical_model(UNKNOWN_MODEL_ID);
    let global = registry.global_generation();
    if !cut_lazy && registry.model_count() <= 1 {
        return;
    }
    warm_generation(store, world, objects, &global, cut_lazy);
}

fn warm_generation(
    store: &MemoryStore,
    world: &mut Arc<StoreSnapshot>,
    objects: &Objects<Members>,
    generation: &Members,
    cut_lazy: bool,
) {
    if generation.members().is_empty() {
        return;
    }
    // Check in-force status after loading `generation` so a post-reload cell never takes a
    // retired document's applied number at its head.
    if !world.front().still_in_force() {
        *world = store.snapshot();
        if !world.front().still_in_force() {
            return;
        }
    }
    if world.spec().generation() == 0 {
        return;
    }
    let front = world.front();
    for role in ROLES {
        let Some(lent) = (if cut_lazy {
            Some(objects.lent(generation, role))
        } else {
            generation.lent_if_cut(role)
        }) else {
            return;
        };
        if !lent.workers.is_empty() {
            let reach = objects.reach(generation, role);
            let live = front.members_of(lent);
            if reach.is_staged() {
                live.records(world.spec(), front.clock())
                    .prepare_wire_cuts(reach);
            }
            if role == Role::Single {
                if let Some(copies) = world.copies_world() {
                    let m = copies.front().members_of(lent);
                    if reach.is_staged() {
                        m.records(copies.spec(), copies.front().clock())
                            .prepare_wire_cuts(reach);
                    }
                }
            }
        }
    }
}

fn collect_event(event: &WorkerEvent, models: &mut Vec<String>, fleet: &mut bool) {
    let mut collect = |worker: &Arc<dyn Worker>| {
        for model in WorkerRegistry::<Members>::policy_model_ids(worker) {
            if model == UNKNOWN_MODEL_ID {
                *fleet = true;
            } else {
                models.push(model);
            }
        }
    };
    match event {
        WorkerEvent::Registered { worker, .. } | WorkerEvent::Removed { worker, .. } => {
            collect(worker);
        }
        WorkerEvent::Replaced { old, new, .. } => {
            collect(old);
            collect(new);
        }
        WorkerEvent::StatusChanged { .. } => {}
    }
}

/// Follows registry membership events and pre-fills affected list cells for the active policy.
pub(crate) struct ListWarmer {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    events: broadcast::Receiver<WorkerEvent>,
    models: Vec<String>,
}

impl ListWarmer {
    pub(crate) fn new(store: Arc<MemoryStore>, objects: Arc<Objects<Members>>) -> Self {
        let events = objects.registry().subscribe_events();
        Self {
            store,
            objects,
            events,
            models: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn drain(&mut self) -> bool {
        self.drain_after(None)
    }

    pub(crate) async fn run(mut self, mut stop: watch::Receiver<bool>) {
        if *stop.borrow() {
            return;
        }
        warm_all(&self.store, &self.objects);
        loop {
            if *stop.borrow() {
                break;
            }
            let first = tokio::select! {
                biased;
                _ = stop.wait_for(|stop| *stop) => break,
                event = self.events.recv() => event,
            };
            if !self.drain_after(Some(first)) {
                break;
            }
            tokio::task::yield_now().await;
        }
    }

    fn drain_after(&mut self, first: Option<Result<WorkerEvent, RecvError>>) -> bool {
        self.models.clear();
        let (mut fleet, mut lagged, mut open) = (false, false, true);
        let mut drained = 0usize;
        match first {
            Some(Ok(event)) => {
                collect_event(&event, &mut self.models, &mut fleet);
                drained = 1;
            }
            Some(Err(RecvError::Lagged(_))) => lagged = true,
            Some(Err(RecvError::Closed)) => return false,
            None => {}
        }
        while !lagged && drained < MAX_BATCH_EVENTS {
            match self.events.try_recv() {
                Ok(event) => {
                    collect_event(&event, &mut self.models, &mut fleet);
                    drained += 1;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Lagged(_)) => {
                    lagged = true;
                    break;
                }
                Err(TryRecvError::Closed) => {
                    open = false;
                    break;
                }
            }
        }
        if lagged {
            // Subscribe before `warm_all`: a write it misses still reaches the new receiver.
            self.events = self.objects.registry().subscribe_events();
            warm_all(&self.store, &self.objects);
        } else if !self.models.is_empty() || fleet {
            let mut world = self.store.snapshot();
            if world.spec().generation() != 0 {
                self.models.sort_unstable();
                self.models.dedup();
                let registry = self.objects.registry();
                for model in &self.models {
                    if let Some(generation) = registry.model_generation(model) {
                        warm_generation(&self.store, &mut world, &self.objects, &generation, false);
                    }
                }
                warm_fleet(&self.store, &mut world, &self.objects, fleet);
            }
        }
        self.models.clear();
        if self.models.capacity() > SCRATCH_CAP {
            self.models.shrink_to(SCRATCH_CAP);
        }
        open
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/warm_lists/tests.rs"]
mod tests;
