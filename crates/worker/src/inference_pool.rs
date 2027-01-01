#[cfg(feature = "runtime")]
use std::sync::Arc;

#[doc(inline)]
pub use smg_worker_types::inference_pool::*;

#[cfg(feature = "runtime")]
use crate::{
    identity::basic::Worker,
    registry::{Generation, WorkerRegistry},
};

/// `None` also for a malformed label value; `validate_labels` does not reject one.
#[cfg(feature = "runtime")]
pub fn inference_pool_key_of(worker: &dyn Worker) -> Option<InferencePoolKey> {
    worker
        .metadata()
        .spec
        .labels
        .get(INFERENCE_POOL_LABEL)
        .and_then(|value| InferencePoolKey::parse(value).ok())
}

/// Whether a worker's spec labels place it in `pool`, without allocating.
#[cfg(feature = "runtime")]
pub fn worker_in_inference_pool(worker: &dyn Worker, pool: &InferencePoolKey) -> bool {
    worker
        .metadata()
        .spec
        .labels
        .get(INFERENCE_POOL_LABEL)
        .is_some_and(|value| pool.matches_label(value))
}

/// The members of `workers` that `pool` holds, in their order.
#[cfg(feature = "runtime")]
pub fn filter_inference_pool(
    workers: &[Arc<dyn Worker>],
    pool: &InferencePoolKey,
) -> Vec<Arc<dyn Worker>> {
    workers
        .iter()
        .filter(|worker| worker_in_inference_pool(worker.as_ref(), pool))
        .cloned()
        .collect()
}

/// Every registered worker that `pool` holds. Walks the whole registry: for cold paths (admin,
/// status). A request path uses [`model_workers_in_inference_pool`].
#[cfg(feature = "runtime")]
pub fn workers_in_inference_pool<G: Generation>(
    registry: &WorkerRegistry<G>,
    pool: &InferencePoolKey,
) -> Vec<Arc<dyn Worker>> {
    filter_inference_pool(&registry.get_all(), pool)
}

/// The workers of `model_id` (canonical or alias) that `pool` holds: the registry's model index
/// read, narrowed by the pool label.
#[cfg(feature = "runtime")]
pub fn model_workers_in_inference_pool<G: Generation>(
    registry: &WorkerRegistry<G>,
    model_id: &str,
    pool: &InferencePoolKey,
) -> Vec<Arc<dyn Worker>> {
    filter_inference_pool(&registry.get_by_model(model_id), pool)
}

/// The workers of `model_id`, scoped to `pool` when one is given.
#[cfg(feature = "runtime")]
pub fn model_workers_scoped<G: Generation>(
    registry: &WorkerRegistry<G>,
    model_id: &str,
    pool: Option<&InferencePoolKey>,
) -> Arc<[Arc<dyn Worker>]> {
    let workers = registry.get_by_model(model_id);
    match pool {
        None => workers,
        Some(pool) => Arc::from(filter_inference_pool(&workers, pool)),
    }
}

#[cfg(test)]
#[cfg(feature = "runtime")]
mod tests {
    mod scoping {
        use std::{collections::HashMap, sync::Arc};

        use super::super::*;
        use crate::{
            identity::basic::{Worker, WorkerType},
            test_support::{BasicWorkerBuilder, WorkerRegistry},
        };

        fn worker(url: &str, model_id: &str, pool: Option<&str>) -> Arc<dyn Worker> {
            let mut labels = HashMap::from([("model_id".to_string(), model_id.to_string())]);
            if let Some(pool) = pool {
                labels.insert(INFERENCE_POOL_LABEL.to_string(), pool.to_string());
            }
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .labels(labels)
                    .build(),
            )
        }

        fn urls(workers: &[Arc<dyn Worker>]) -> Vec<String> {
            let mut urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();
            urls.sort();
            urls
        }

        fn registry() -> WorkerRegistry {
            let registry = WorkerRegistry::new();
            for worker in [
                worker(
                    "http://10.0.0.1:8000",
                    "llama3",
                    Some("ml-serving/llama3-stable"),
                ),
                worker(
                    "http://10.0.0.2:8000",
                    "llama3",
                    Some("ml-serving/llama3-stable"),
                ),
                worker(
                    "http://10.0.0.3:8000",
                    "llama3",
                    Some("ml-serving/llama3-canary"),
                ),
                worker("http://10.0.0.4:8000", "llama3", None),
                worker(
                    "http://10.0.0.5:8000",
                    "mistral",
                    Some("ml-serving/llama3-stable"),
                ),
                worker("http://10.0.0.6:8000", "llama3", Some("not a key")),
            ] {
                registry.register(worker).unwrap();
            }
            registry
        }

        #[test]
        fn a_worker_reads_its_pool_from_its_spec_label() {
            let pooled = worker(
                "http://10.0.0.1:8000",
                "m",
                Some("ml-serving/llama3-stable"),
            );
            let stable = InferencePoolKey::parse("ml-serving/llama3-stable").unwrap();
            assert_eq!(inference_pool_key_of(pooled.as_ref()), Some(stable.clone()));
            assert!(worker_in_inference_pool(pooled.as_ref(), &stable));

            let unpooled = worker("http://10.0.0.2:8000", "m", None);
            assert_eq!(inference_pool_key_of(unpooled.as_ref()), None);
            assert!(!worker_in_inference_pool(unpooled.as_ref(), &stable));

            let garbled = worker("http://10.0.0.3:8000", "m", Some("garbled"));
            assert_eq!(inference_pool_key_of(garbled.as_ref()), None);
        }

        #[test]
        fn two_pools_of_one_model_stay_apart_while_the_unscoped_read_sees_both() {
            let registry = registry();
            let stable = InferencePoolKey::parse("ml-serving/llama3-stable").unwrap();
            let canary = InferencePoolKey::parse("ml-serving/llama3-canary").unwrap();

            assert_eq!(
                urls(&model_workers_in_inference_pool(
                    &registry, "llama3", &stable
                )),
                ["http://10.0.0.1:8000", "http://10.0.0.2:8000"]
            );
            assert_eq!(
                urls(&model_workers_in_inference_pool(
                    &registry, "llama3", &canary
                )),
                ["http://10.0.0.3:8000"]
            );
            assert_eq!(registry.get_by_model("llama3").len(), 5);

            assert_eq!(
                urls(&workers_in_inference_pool(&registry, &stable)),
                [
                    "http://10.0.0.1:8000",
                    "http://10.0.0.2:8000",
                    "http://10.0.0.5:8000"
                ]
            );
            let absent = InferencePoolKey::parse("ml-serving/none").unwrap();
            assert!(workers_in_inference_pool(&registry, &absent).is_empty());
            assert!(
                model_workers_in_inference_pool(&registry, "unknown-model", &stable).is_empty()
            );
        }

        #[test]
        fn an_unscoped_read_is_the_registrys_own_slice() {
            let registry = registry();
            let unscoped = model_workers_scoped(&registry, "llama3", None);
            assert!(Arc::ptr_eq(&unscoped, &registry.get_by_model("llama3")));

            let canary = InferencePoolKey::parse("ml-serving/llama3-canary").unwrap();
            let scoped = model_workers_scoped(&registry, "llama3", Some(&canary));
            assert_eq!(urls(&scoped), ["http://10.0.0.3:8000"]);
        }
    }
}
