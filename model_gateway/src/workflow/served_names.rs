//! Keeps the request parser told which model stands behind each name the registered workers serve.

use std::collections::BTreeMap;

use openai_protocol::{
    profile::{ProviderProfile, ServedModel},
    UNKNOWN_MODEL_ID,
};
use smg_worker::{identity::basic::RuntimeType, registry::event::WorkerEvent};

use crate::routers::common::snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt};

/// What the parser was last told of each model.
#[derive(Default)]
pub(super) struct ServedNames {
    told: BTreeMap<String, ServedModel>,
    /// A worker came, changed or left since.
    stale: bool,
}

impl ServedNames {
    /// Reads the registry again once its workers changed; with `more` events waiting, after the
    /// last of them. `event` is `None` where the registry is to be read whole.
    pub(super) fn follow(
        &mut self,
        registry: &WorkerRegistry,
        event: Option<&WorkerEvent>,
        more: bool,
    ) {
        self.stale |= !matches!(event, Some(WorkerEvent::StatusChanged { .. }));
        if more || !self.stale {
            return;
        }
        self.stale = false;
        let served = served_models(registry);
        let nothing = ServedModel::default();
        let left = self
            .told
            .keys()
            .filter(|model| !served.contains_key(*model));
        let left = left.map(|model| (model.as_str(), &nothing));
        let changed = served
            .iter()
            .filter(|(model, now)| self.told.get(*model) != Some(*now))
            .map(|(model, now)| (model.as_str(), now));
        ProviderProfile::set_served_models(&left.chain(changed).collect());
        self.told = served;
    }
}

/// Reads what is published, where an alias has the one model that a request for it reaches.
fn served_models(registry: &WorkerRegistry) -> BTreeMap<String, ServedModel> {
    let fleet = registry.global_generation();
    let mut served = BTreeMap::<String, ServedModel>::new();
    for worker in fleet.iter() {
        let spec = &worker.metadata().spec;
        if spec.runtime_type == RuntimeType::External {
            continue;
        }
        // An engine loads one checkpoint, whichever names its cards give it. TensorRT-LLM reports
        // its path as the model's id.
        let label = |name: &str| spec.labels.get(name).map(String::as_str);
        let path = label("model_path").or_else(|| label("model_id"));
        worker.any_model(&mut |card| {
            if card.id != UNKNOWN_MODEL_ID {
                let model = served.entry(card.id.clone()).or_default();
                let model_type = card.hf_model_type.as_deref();
                let release = ProviderProfile::checkpoint_release(path, model_type);
                model.checkpoints.insert(release);
            }
            false
        });
    }
    // Requests for a name can go to a provider that has it too, which has rules of its own.
    for (name, model) in &mut served {
        let route = registry.get_routing_snapshot(name);
        if !route.pool(RoutingPool::External).is_empty() {
            model.checkpoints.insert(UNKNOWN_MODEL_ID);
        }
    }
    for alias in fleet.aliases().iter().filter(|alias| alias.self_hosted) {
        if let Some(model) = served.get_mut(&*alias.canonical_id) {
            model.aliases.insert(alias.alias.clone());
        }
    }
    served
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/served_names/tests.rs"]
mod tests;
