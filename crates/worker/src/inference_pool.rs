//! The Gateway API `InferencePool` a worker belongs to.
//!
//! A worker that discovery projects from an `InferencePool` carries the pool's
//! key on its spec labels, under [`INFERENCE_POOL_LABEL`], as the canonical
//! `{namespace}/{name}`. The labels already travel with the spec (mesh sync
//! included), so the key reaches every router that imports the worker
//! without a wire change.
//!
//! The key is distinct from the registry's internal worker-pool grouping
//! (its pool-size gauge groups by worker type, connection mode and model):
//! an `InferencePool` is an operator-declared set of model-server Pods, and
//! two pools may serve the very same model, for example a stable and a canary
//! rollout.

#[cfg(feature = "runtime")]
use std::sync::Arc;
use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[cfg(feature = "runtime")]
use crate::{
    identity::basic::Worker,
    registry::{Generation, WorkerRegistry},
};

/// The spec label that carries the `InferencePool` a worker belongs to, as
/// the canonical `{namespace}/{name}` of an [`InferencePoolKey`].
///
/// Nothing stamps this label yet: the Gateway API integration will have
/// discovery and controllers stamp it on every worker they project from a
/// pool, and a worker outside every pool will carry none. It intentionally
/// sits outside the `smg.ai/discovery-` prefix because discovery's reconciler
/// reserves that prefix for provenance metadata and strips it from provider
/// compatibility labels. Admin-API label validation (`validate_labels`) does
/// not check `smg.ai/inference-pool` yet; it will once the Gateway API
/// integration lands. Until then, malformed values on a worker spec are
/// ignored and read back as `None`.
/// [`crate::labels`] re-exports this constant beside the other label names.
pub const INFERENCE_POOL_LABEL: &str = "smg.ai/inference-pool";

/// Value of [`crate::labels::DISCOVERY_PROVIDER_LABEL`] stamped on workers
/// registered by `InferencePool` discovery.
///
/// Checking this alongside [`INFERENCE_POOL_LABEL`] ensures hand-labelled
/// admin, classic Kubernetes, or mesh-imported workers cannot join an
/// `InferencePool` selection scope or pick up pool backend TLS policies.
/// `smg_service_discovery::DiscoveryKind::InferencePool::as_label()` returns
/// this exact constant.
pub const INFERENCE_POOL_DISCOVERY_PROVIDER: &str = "inference-pool";

/// Whether `spec` describes a discovery-owned `InferencePool` worker
/// (`smg.ai/discovery-provider=inference-pool`).
pub fn is_inference_pool_spec(spec: &crate::worker::WorkerSpec) -> bool {
    spec.labels
        .get(crate::labels::DISCOVERY_PROVIDER_LABEL)
        .map(String::as_str)
        == Some(INFERENCE_POOL_DISCOVERY_PROVIDER)
}

/// Whether `spec` describes an `https://` discovery-owned `InferencePool`
/// worker whose TLS trust roots, SNI hostname, and optional client certificate
/// come from the process-local `PoolBackendTlsRegistry`.
pub fn is_https_inference_pool_spec(spec: &crate::worker::WorkerSpec) -> bool {
    spec.url
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
        && is_inference_pool_spec(spec)
}

/// The longest namespace Kubernetes admits (an RFC 1123 label).
const MAX_NAMESPACE_LEN: usize = 63;
/// The longest object name Kubernetes admits (an RFC 1123 subdomain).
const MAX_NAME_LEN: usize = 253;

/// One `InferencePool`, by its namespace and name.
///
/// Fields are kept private so every value is constructed through
/// [`Self::new`] or [`Self::parse`] and satisfies Kubernetes RFC 1123 rules,
/// guaranteeing lossless `Display` / `Serialize` / `Deserialize` /
/// [`Self::matches_label`] round-trips. Ordering is by namespace, then name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InferencePoolKey {
    namespace: String,
    name: String,
}

/// Why a string is not an [`InferencePoolKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferencePoolKeyError {
    /// No `/` between the namespace and the name, or more than one.
    MissingSeparator,
    /// The namespace is not an RFC 1123 label of at most 63 characters.
    InvalidNamespace(String),
    /// The name is not an RFC 1123 subdomain of at most 253 characters.
    InvalidName(String),
}

impl fmt::Display for InferencePoolKeyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSeparator => {
                f.write_str("an inference pool key is `{namespace}/{name}` with exactly one `/`")
            }
            Self::InvalidNamespace(namespace) => write!(
                f,
                "inference pool namespace {namespace:?} is not a lowercase RFC 1123 label of at most {MAX_NAMESPACE_LEN} characters"
            ),
            Self::InvalidName(name) => write!(
                f,
                "inference pool name {name:?} is not a lowercase RFC 1123 subdomain of at most {MAX_NAME_LEN} characters"
            ),
        }
    }
}

impl std::error::Error for InferencePoolKeyError {}

impl InferencePoolKey {
    /// The key of the pool `name` in `namespace`, checked the way the API
    /// server checks them.
    pub fn new(
        namespace: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, InferencePoolKeyError> {
        let namespace = namespace.into();
        let name = name.into();
        if !is_rfc1123_label(&namespace) {
            return Err(InferencePoolKeyError::InvalidNamespace(namespace));
        }
        if !is_rfc1123_subdomain(&name) {
            return Err(InferencePoolKeyError::InvalidName(name));
        }
        Ok(Self { namespace, name })
    }

    /// Parse the canonical `{namespace}/{name}`.
    pub fn parse(value: &str) -> Result<Self, InferencePoolKeyError> {
        let (namespace, name) = split_key(value).ok_or(InferencePoolKeyError::MissingSeparator)?;
        Self::new(namespace, name)
    }

    /// The Kubernetes namespace of the `InferencePool`.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// The Kubernetes object name of the `InferencePool`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether a label value names this pool, without allocating.
    pub fn matches_label(&self, value: &str) -> bool {
        split_key(value).is_some_and(|(namespace, name)| {
            namespace == self.namespace.as_str() && name == self.name.as_str()
        })
    }
}

/// `{namespace}/{name}` split at its one `/`.
fn split_key(value: &str) -> Option<(&str, &str)> {
    let (namespace, name) = value.split_once('/')?;
    (!name.contains('/')).then_some((namespace, name))
}

fn is_rfc1123_label(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_NAMESPACE_LEN
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
}

fn is_rfc1123_subdomain(value: &str) -> bool {
    value.len() <= MAX_NAME_LEN
        && value.split('.').all(|part| {
            let bytes = part.as_bytes();
            !bytes.is_empty()
                && bytes
                    .iter()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
                && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
                && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        })
}

impl fmt::Display for InferencePoolKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.name)
    }
}

impl FromStr for InferencePoolKey {
    type Err = InferencePoolKeyError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl Serialize for InferencePoolKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for InferencePoolKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// The `InferencePool` a worker's spec labels place it in.
///
/// Returns `None` for a worker outside every pool and ignores malformed
/// [`INFERENCE_POOL_LABEL`] values (`None`, without mutating or failing the
/// read). Admin-API validation for [`INFERENCE_POOL_LABEL`] will be added
/// with the Gateway API integration; until then nothing rejects a malformed
/// value at write time.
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

/// Every registered worker that `pool` holds. Walks the whole registry, so
/// it is for cold paths (admin, status); a request path scopes a model's
/// workers with [`model_workers_in_inference_pool`].
#[cfg(feature = "runtime")]
pub fn workers_in_inference_pool<G: Generation>(
    registry: &WorkerRegistry<G>,
    pool: &InferencePoolKey,
) -> Vec<Arc<dyn Worker>> {
    filter_inference_pool(&registry.get_all(), pool)
}

/// The workers of `model_id` (canonical or alias) that `pool` holds: the
/// registry's model index read, narrowed by the pool label. Two pools that
/// serve the same model stay apart here, while the unscoped read still sees
/// both.
#[cfg(feature = "runtime")]
pub fn model_workers_in_inference_pool<G: Generation>(
    registry: &WorkerRegistry<G>,
    model_id: &str,
    pool: &InferencePoolKey,
) -> Vec<Arc<dyn Worker>> {
    filter_inference_pool(&registry.get_by_model(model_id), pool)
}

/// The workers of `model_id`, scoped to `pool` when one is given. With no
/// pool it is the registry's own model read, returned as is: the unscoped
/// path pays nothing for the scoping.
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
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn a_key_renders_and_parses_as_namespace_slash_name() {
        let key = InferencePoolKey::new("ml-serving", "llama3-stable").unwrap();
        assert_eq!(key.namespace(), "ml-serving");
        assert_eq!(key.name(), "llama3-stable");
        assert_eq!(key.to_string(), "ml-serving/llama3-stable");
        assert_eq!(
            "ml-serving/llama3-stable".parse::<InferencePoolKey>(),
            Ok(key.clone())
        );
        assert_eq!(InferencePoolKey::parse(&key.to_string()), Ok(key));
    }

    #[test]
    fn a_name_may_be_a_dotted_subdomain() {
        let key = InferencePoolKey::parse("ns/pool.v1.example").unwrap();
        assert_eq!(key.namespace(), "ns");
        assert_eq!(key.name(), "pool.v1.example");
    }

    #[test]
    fn a_malformed_key_is_refused() {
        assert_eq!(
            InferencePoolKey::parse("no-separator"),
            Err(InferencePoolKeyError::MissingSeparator)
        );
        assert_eq!(
            InferencePoolKey::parse("a/b/c"),
            Err(InferencePoolKeyError::MissingSeparator)
        );
        assert!(matches!(
            InferencePoolKey::parse("/pool"),
            Err(InferencePoolKeyError::InvalidNamespace(_))
        ));
        assert!(matches!(
            InferencePoolKey::parse("ns/"),
            Err(InferencePoolKeyError::InvalidName(_))
        ));
        assert!(matches!(
            InferencePoolKey::parse("Upper/pool"),
            Err(InferencePoolKeyError::InvalidNamespace(_))
        ));
        assert!(matches!(
            InferencePoolKey::parse("ns.dotted/pool"),
            Err(InferencePoolKeyError::InvalidNamespace(_))
        ));
        assert!(matches!(
            InferencePoolKey::parse("ns/-pool"),
            Err(InferencePoolKeyError::InvalidName(_))
        ));
        assert!(matches!(
            InferencePoolKey::parse("ns/pool..x"),
            Err(InferencePoolKeyError::InvalidName(_))
        ));
        let long_namespace = "a".repeat(64);
        assert!(InferencePoolKey::new(long_namespace, "pool").is_err());
        let long_name = "a".repeat(254);
        assert!(InferencePoolKey::new("ns", long_name).is_err());
    }

    #[test]
    fn a_key_serializes_as_its_canonical_string() {
        let key = InferencePoolKey::new("ml-serving", "llama3-canary").unwrap();
        let json = serde_json::to_string(&key).unwrap();
        assert_eq!(json, "\"ml-serving/llama3-canary\"");
        assert_eq!(
            serde_json::from_str::<InferencePoolKey>(&json).unwrap(),
            key
        );
        assert!(serde_json::from_str::<InferencePoolKey>("\"bad\"").is_err());
    }

    #[test]
    fn keys_order_and_hash_by_namespace_then_name() {
        let a = InferencePoolKey::parse("a/z").unwrap();
        let b = InferencePoolKey::parse("b/a").unwrap();
        let c = InferencePoolKey::parse("b/b").unwrap();
        let mut keys = vec![c.clone(), a.clone(), b.clone()];
        keys.sort();
        assert_eq!(keys, vec![a.clone(), b.clone(), c.clone()]);
        let set: HashSet<_> = [a.clone(), a, b].into_iter().collect();
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn a_label_value_matches_only_its_own_pool() {
        let key = InferencePoolKey::parse("ml-serving/llama3-stable").unwrap();
        assert!(key.matches_label("ml-serving/llama3-stable"));
        assert!(!key.matches_label("ml-serving/llama3-canary"));
        assert!(!key.matches_label("other/llama3-stable"));
        assert!(!key.matches_label("ml-serving/llama3-stable/x"));
        assert!(!key.matches_label("ml-serving"));
    }

    mod reexport {
        #[test]
        fn the_labels_module_names_the_same_label() {
            assert_eq!(crate::labels::INFERENCE_POOL_LABEL, "smg.ai/inference-pool");
        }
    }

    #[cfg(feature = "runtime")]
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
