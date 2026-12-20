//! The engine's front end refuses prompts above its media limits but never sees the router's
//! precomputed inputs, so the router enforces the smallest limit a model's workers advertise.

use std::{collections::HashMap, sync::Arc};

use llm_multimodal::Modality;
use smg_worker::identity::basic::{RuntimeType, Worker};

use super::{capability::media_facts, plan::MediaPlan};
use crate::routers::common::snapshot::WorkerRegistry;

/// vLLM's `GetServerInfo.mm_item_limits`, the `mm_item_limits` key of SGLang's and TokenSpeed's
/// `server_args`, as `image=8,video=2` pairs.
const MM_ITEM_LIMITS_LABEL: &str = "mm_item_limits";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EngineItemLimit {
    pub(crate) limit: usize,
    pub(crate) runtime: RuntimeType,
}

fn parse_item_limits(label: &str) -> HashMap<Modality, usize> {
    label
        .split(',')
        .filter_map(|pair| {
            let (modality, count) = pair.split_once('=')?;
            let modality = match modality.trim() {
                "image" => Modality::Image,
                "video" => Modality::Video,
                "audio" => Modality::Audio,
                _ => return None,
            };
            let count: usize = count.trim().parse().ok()?;
            (count > 0).then_some((modality, count))
        })
        .collect()
}

fn worker_item_limits(worker: &dyn Worker) -> HashMap<Modality, usize> {
    worker
        .metadata()
        .spec
        .labels
        .get(MM_ITEM_LIMITS_LABEL)
        .map(|label| parse_item_limits(label))
        .unwrap_or_default()
}

/// Health is ignored so a health flap does not move a model's limit request to request.
pub(crate) fn engine_item_limits(
    registry: &WorkerRegistry,
    model_id: &str,
) -> HashMap<Modality, EngineItemLimit> {
    media_facts(registry, model_id, |facts| facts.item_limits.clone())
}

pub(super) fn item_limits_over(workers: &[Arc<dyn Worker>]) -> HashMap<Modality, EngineItemLimit> {
    let mut limits: HashMap<Modality, EngineItemLimit> = HashMap::new();
    for worker in workers {
        let runtime = worker.metadata().spec.runtime_type;
        for (modality, limit) in worker_item_limits(worker.as_ref()) {
            let candidate = EngineItemLimit { limit, runtime };
            limits
                .entry(modality)
                .and_modify(|current| {
                    if candidate.limit < current.limit {
                        *current = candidate;
                    }
                })
                .or_insert(candidate);
        }
    }
    limits
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ItemLimitSource {
    Engine(RuntimeType),
    Flag,
    Env,
    Spec,
}

impl ItemLimitSource {
    fn describe(self, modality: Modality) -> String {
        match self {
            Self::Engine(RuntimeType::Vllm) => "the engine's --limit-mm-per-prompt".to_string(),
            Self::Engine(RuntimeType::Sglang) => {
                "the engine's --limit-mm-data-per-request".to_string()
            }
            Self::Engine(_) => "the engine's per-request media limit".to_string(),
            Self::Flag => "--mm-per-request-image-limit".to_string(),
            Self::Env => format!(
                "SMG_{}_MAX_COUNT",
                modality.to_string().to_ascii_uppercase()
            ),
            Self::Spec => "the model spec".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ItemLimit {
    pub(super) limit: usize,
    pub(super) source: ItemLimitSource,
}

/// The engine sizes its encoder budget by its limit and its own server refuses above it, so the
/// router must not send it more.
pub(super) fn effective_item_limits(
    spec_limits: &HashMap<Modality, usize>,
    engine_limits: &HashMap<Modality, EngineItemLimit>,
    flag_overrides: &HashMap<Modality, usize>,
    env_override: impl Fn(Modality) -> Option<usize>,
) -> HashMap<Modality, ItemLimit> {
    spec_limits
        .iter()
        .map(|(&modality, &spec_limit)| {
            let own = match (flag_overrides.get(&modality), env_override(modality)) {
                (Some(&limit), _) => ItemLimit {
                    limit,
                    source: ItemLimitSource::Flag,
                },
                (None, Some(limit)) => ItemLimit {
                    limit,
                    source: ItemLimitSource::Env,
                },
                (None, None) => ItemLimit {
                    limit: spec_limit,
                    source: ItemLimitSource::Spec,
                },
            };
            let effective = match engine_limits.get(&modality) {
                Some(engine) if engine.limit <= own.limit => ItemLimit {
                    limit: engine.limit,
                    source: ItemLimitSource::Engine(engine.runtime),
                },
                _ => own,
            };
            (modality, effective)
        })
        .collect()
}

pub(super) fn limit_numbers(limits: &HashMap<Modality, ItemLimit>) -> HashMap<Modality, usize> {
    limits
        .iter()
        .map(|(&modality, limit)| (modality, limit.limit))
        .collect()
}

pub(super) fn check_item_counts(
    plan: &MediaPlan,
    limits: &HashMap<Modality, ItemLimit>,
) -> Result<(), String> {
    for &modality in plan.modalities() {
        let count = plan.count(modality);
        let Some(limit) = limits.get(&modality) else {
            continue;
        };
        if count > limit.limit {
            return Err(format!(
                "the request carries {count} {modality} items, above this model's limit of {} ({})",
                limit.limit,
                limit.source.describe(modality)
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/item_limits/tests.rs"]
mod tests;
