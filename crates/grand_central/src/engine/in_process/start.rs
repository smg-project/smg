//! The engine's start: the one call a program makes to have an engine.
//!
//! A program that decides in its own process keeps its workers' data itself: the registry, the
//! load monitor's load reports, and each model's cache events in an index. [`InProcess::start`]
//! takes each of the three once ([`WorkerData`]) and returns the engine, which lives as long as
//! the process, and the engine's task, which the program spawns.
//!
//! The start adds no logic: it builds the engine as [`InProcess::new`] does and hands over each
//! datum through its own call ([`InProcess::set_registry`], [`InProcess::set_loads`],
//! [`Affinity::set_indexes`]); the task is [`InProcess::run`].
//!
//! [`Affinity::set_indexes`]: super::overlap::Affinity::set_indexes

use std::{future::Future, sync::Arc};

use smg_worker::load::state::LoadReceiver;

use super::{membership::Members, overlap::CacheIndexes, InProcess};
use crate::document::spec::AppliedSpec;

/// The workers' data a program hands the engine once, at its start ([`InProcess::start`]).
///
/// The engine reads each in place. A load channel or indexes the program does not have are `None`.
#[non_exhaustive]
pub struct WorkerData {
    /// The worker registry. The engine's task follows its events and tells the document's stages
    /// of each worker that joined or was removed, by the rule [`InProcess::set_registry`] states.
    pub registry: Arc<dyn Members>,
    /// The load monitor's subscription. The engine keeps it whatever its document; its task keeps
    /// the channel's newest snapshot at hand, which nothing reads under a document that reads no
    /// load report or named signal and has no stage that keeps a report. `None`: a decision whose
    /// request gives no snapshot reads no load report until [`InProcess::set_loads`] hands one.
    pub loads: Option<LoadReceiver>,
    /// The indexes of cache events by model, with the two trees and the placement maps
    /// ([`CacheIndexes::token_tree`], [`CacheIndexes::string_tree`],
    /// [`CacheIndexes::placement_map`]). `None`: every worker reads as publishing no cache events,
    /// and no request is decided inside a tree or map of the program's.
    pub cache_indexes: Option<Arc<dyn CacheIndexes>>,
}

impl WorkerData {
    /// Takes the registry, the load channel and the indexes of cache events, `None` for one the
    /// program does not have. It checks nothing. Code outside this crate starts here: the
    /// record gains fields, so no literal of it builds there.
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
    /// Starts the engine of `spec` over `data`. Called once, at the program's start; a later
    /// document goes in by [`Self::apply`]. Returns:
    ///
    /// - The engine, for the life of the process. It is never dropped, so a request's guard holds
    ///   it by a plain reference ([`DecisionGuard`]). Nothing checks that a process starts one.
    /// - The engine's task ([`Self::run`]). The program spawns it once, before its first request,
    ///   on a runtime with its timer on: the engine spawns nothing, and without a timer the task
    ///   panics at its first poll. The task runs the upkeep off a request's path, keeps the
    ///   newest load snapshot at hand, tells the document's stages of each worker that joined or
    ///   was removed, tells the stages that keep load reports each new one, and fills the cells
    ///   of the worker lists ([`Self::set_lists`]); without it the engine does none of the five.
    ///
    /// Every hand-over of `data` is made when the call returns, but the task takes the registry
    /// (read whole, so the stages are told the workers that stand) and the load channel at its
    /// first poll. A request decided ahead of that poll reaches stages told no worker and reads
    /// no load report but its own. Only the load channel can be handed again
    /// ([`Self::set_loads`]), since it ends with its monitor; registry and indexes stand.
    /// Worker lists are not handed here: [`Self::set_lists`] takes them.
    ///
    /// [`DecisionGuard`]: crate::tracking::DecisionGuard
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
