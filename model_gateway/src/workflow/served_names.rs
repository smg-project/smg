//! Keeps the request parser told which model stands behind each name the registered workers serve.

use std::collections::BTreeMap;

use openai_protocol::{
    model_card::ModelCard,
    profile::{ProviderProfile, ServedModel},
    UNKNOWN_MODEL_ID,
};
use smg_worker::{identity::basic::RuntimeType, registry::event::WorkerEvent};

use crate::routers::common::snapshot::{ModelWorkerSnapshot, WorkerRegistry};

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
        let served = served_models(&registry.global_generation());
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

/// Reads one published fleet, in which an alias has the one model that a request for it reaches.
fn served_models(fleet: &ModelWorkerSnapshot) -> BTreeMap<String, ServedModel> {
    let mut served = BTreeMap::<String, ServedModel>::new();
    for worker in fleet.iter() {
        let spec = &worker.metadata().spec;
        let mut tell = |card: &ModelCard, release| {
            if card.id != UNKNOWN_MODEL_ID {
                let model = served.entry(card.id.clone()).or_default();
                model.checkpoints.insert(release);
            }
        };
        // The provider behind an external worker has rules of its own, for all requests to a name
        // that the worker was registered with. The inventory it lists later moves no name to it.
        if spec.runtime_type == RuntimeType::External {
            let cards = spec.models.all().iter();
            cards.for_each(|card| tell(card, UNKNOWN_MODEL_ID));
            continue;
        }
        // An engine loads one checkpoint, whichever names its cards give it. TensorRT-LLM reports
        // its path as the model's id.
        let label = |name: &str| spec.labels.get(name).map(String::as_str);
        let path = label("model_path").or_else(|| label("model_id"));
        worker.any_model(&mut |card| {
            let model_type = card.hf_model_type.as_deref();
            tell(card, ProviderProfile::checkpoint_release(path, model_type));
            false
        });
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
