use std::{future::Future, sync::Arc};

use smg_worker::load::state::LoadReceiver;

use super::{membership::Members, overlap::CacheIndexes, InProcess};
use crate::document::spec::AppliedSpec;

/// The workers' data a program hands the engine once, at its start ([`InProcess::start`]).
/// The engine reads each in place.
#[non_exhaustive]
pub struct WorkerData {
    pub registry: Arc<dyn Members>,
    /// The load monitor's subscription, kept whatever the document. `None`: a decision whose
    /// request gives no snapshot reads no load report until [`InProcess::set_loads`] hands one.
    pub loads: Option<LoadReceiver>,
    /// Cache-event indexes by model, with the two trees and the placement maps. `None`: every
    /// worker reads as publishing no cache events; no request is decided in the program's tree
    /// or map.
    pub cache_indexes: Option<Arc<dyn CacheIndexes>>,
}

impl WorkerData {
    /// The host's worker data from its parts, unchecked.
    #[must_use]
    pub fn of(
        registry: Arc<dyn Members>,
        loads: Option<LoadReceiver>,
        cache_indexes: Option<Arc<dyn CacheIndexes>>,
    ) -> Self {
        Self {
            registry,
            loads,
            cache_indexes,
        }
    }
}

impl InProcess {
    /// The program spawns the task once, before its first request, on a runtime with its timer on;
    /// without a timer the task panics at its first poll.
    #[must_use = "the engine's task does nothing until it is spawned"]
    pub fn start(
        spec: AppliedSpec,
        data: WorkerData,
    ) -> (&'static Self, impl Future<Output = ()> + Send + 'static) {
        // Every field by name: a field added later must be handed here, or the build fails.
        let WorkerData {
            registry,
            loads,
            cache_indexes,
        } = data;
        let engine = Self::new(spec);
        engine.set_registry(registry);
        if let Some(loads) = loads {
            engine.set_loads(loads);
        }
        if let Some(indexes) = cache_indexes {
            engine.affinity.set_indexes(indexes);
        }
        let engine: &'static Self = Box::leak(Box::new(engine));
        (engine, engine.run())
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/start/tests.rs"]
mod tests;
