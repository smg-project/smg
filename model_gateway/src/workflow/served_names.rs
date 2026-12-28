//! Keeps the request parser told which model stands behind each name the registered workers serve.

use std::collections::BTreeMap;

use openai_protocol::{
    profile::{ProviderProfile, ServedModel},
    UNKNOWN_MODEL_ID,
};
use smg_worker::{identity::basic::RuntimeType, registry::event::WorkerEvent};

use crate::routers::common::snapshot::WorkerRegistry;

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
        for model in self
            .told
            .keys()
            .filter(|&model| !served.contains_key(model))
        {
            ProviderProfile::set_served_model(model, &ServedModel::default());
        }
        for (model, now) in &served {
            if self.told.get(model) != Some(now) {
                ProviderProfile::set_served_model(model, now);
            }
        }
        self.told = served;
    }
}

fn served_models(registry: &WorkerRegistry) -> BTreeMap<String, ServedModel> {
    let mut served = BTreeMap::<String, ServedModel>::new();
    for worker in registry.get_all() {
        let spec = &worker.metadata().spec;
        // The provider behind an external worker has rules of its own.
        if spec.runtime_type == RuntimeType::External {
            continue;
        }
        // An engine loads one checkpoint, whichever names its cards give it. TensorRT-LLM reports
        // its path as the model's id.
        let label = |name: &str| spec.labels.get(name).map(String::as_str);
        let path = label("model_path").or_else(|| label("model_id"));
        worker.any_model(&mut |card| {
            if card.id == UNKNOWN_MODEL_ID {
                return false;
            }
            let model = served.entry(card.id.clone()).or_default();
            let loaded = ProviderProfile::checkpoint_name(path, card.hf_model_type.as_deref());
            if let Some(name) = loaded.filter(|&name| !model.checkpoints.contains(name)) {
                model.checkpoints.insert(name.to_owned());
            }
            for alias in &card.aliases {
                if !model.aliases.contains(alias) && reaches(registry, alias, &card.id) {
                    model.aliases.insert(alias.clone());
                }
            }
            false
        });
    }
    served
}

/// Whether a request for `alias` goes to `model`: a model served under that very name comes first,
/// then the model that claimed the alias first.
fn reaches(registry: &WorkerRegistry, alias: &str, model: &str) -> bool {
    registry.get_canonical_by_model(alias).is_empty()
        && registry
            .resolve_model_alias(alias)
            .is_none_or(|first| *first == *model)
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/served_names/tests.rs"]
mod tests;
