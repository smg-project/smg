use std::collections::BTreeMap;
#[cfg(any(feature = "consul", feature = "slurm"))]
use std::net::Ipv6Addr;

use openai_protocol::worker::WorkerType;
use smg_worker::identity::endpoint::Endpoint;
#[cfg(any(feature = "consul", feature = "slurm"))]
use smg_worker::identity::endpoint::EndpointError;

#[cfg(any(
    test,
    feature = "consul",
    feature = "file",
    feature = "kubernetes",
    feature = "slurm"
))]
use super::series;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum DiscoveryKind {
    #[cfg(any(test, feature = "kubernetes"))]
    Kubernetes,
    #[cfg(any(test, feature = "kubernetes"))]
    InferencePool,
    #[cfg(any(test, feature = "file"))]
    File,
    #[cfg(any(test, feature = "slurm"))]
    Slurm,
    #[cfg(any(test, feature = "consul"))]
    Consul,
}

impl DiscoveryKind {
    /// Not the metric label: renaming a metric must not silently orphan registered workers.
    pub(super) fn as_label(self) -> &'static str {
        match self {
            #[cfg(any(test, feature = "kubernetes"))]
            DiscoveryKind::Kubernetes => "kubernetes",
            #[cfg(any(test, feature = "kubernetes"))]
            DiscoveryKind::InferencePool => {
                smg_worker::inference_pool::INFERENCE_POOL_DISCOVERY_PROVIDER
            }
            #[cfg(any(test, feature = "file"))]
            DiscoveryKind::File => "file",
            #[cfg(any(test, feature = "slurm"))]
            DiscoveryKind::Slurm => "slurm",
            #[cfg(any(test, feature = "consul"))]
            DiscoveryKind::Consul => "consul",
        }
    }

    pub(super) fn metric_label(self) -> &'static str {
        match self {
            #[cfg(any(test, feature = "kubernetes"))]
            DiscoveryKind::Kubernetes => series::DISCOVERY_KUBERNETES,
            #[cfg(any(test, feature = "kubernetes"))]
            DiscoveryKind::InferencePool => series::DISCOVERY_INFERENCE_POOL,
            #[cfg(any(test, feature = "file"))]
            DiscoveryKind::File => series::DISCOVERY_FILE,
            #[cfg(any(test, feature = "slurm"))]
            DiscoveryKind::Slurm => series::DISCOVERY_SLURM,
            #[cfg(any(test, feature = "consul"))]
            DiscoveryKind::Consul => series::DISCOVERY_CONSUL,
        }
    }
}

/// The worker types a routing mode accepts, for a provider whose records name their own type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Roles {
    Regular,
    PrefillDecode,
    EncodePrefillDecode,
}

impl Roles {
    #[cfg(any(feature = "consul", feature = "file"))]
    pub(super) fn allows(self, worker_type: WorkerType) -> bool {
        matches!(
            (self, worker_type),
            (Self::Regular, WorkerType::Regular)
                | (
                    Self::PrefillDecode,
                    WorkerType::Prefill | WorkerType::Decode
                )
                | (
                    Self::EncodePrefillDecode,
                    WorkerType::Encode | WorkerType::Prefill | WorkerType::Decode
                )
        )
    }

    #[cfg(any(feature = "consul", feature = "file"))]
    pub(super) fn default_type(self) -> Option<WorkerType> {
        (self == Self::Regular).then_some(WorkerType::Regular)
    }

    #[cfg(any(feature = "consul", feature = "file"))]
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Regular => "regular",
            Self::PrefillDecode => "prefill-decode",
            Self::EncodePrefillDecode => "encode-prefill-decode",
        }
    }
}

#[cfg(any(feature = "consul", feature = "slurm"))]
pub(super) fn endpoint_at(host: &str, port: u16) -> Result<Endpoint, EndpointError> {
    let authority = if host.parse::<Ipv6Addr>().is_ok() {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    Endpoint::parse(&authority)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DiscoveredWorker {
    /// Stable identity of the worker instance, unique within a snapshot; a different value at an
    /// endpoint is a different instance, which the reconciler removes and re-registers.
    pub(super) discovery_id: String,
    pub(super) endpoint: Endpoint,
    pub(super) worker_type: WorkerType,
    pub(super) bootstrap_port: Option<u16>,
    pub(super) model_id_override: Option<String>,
    pub(super) kv_connector: Option<String>,
    pub(super) kv_role: Option<String>,
    pub(super) kv_engine_id: Option<String>,
    pub(super) pairing_protocol: Option<String>,
    pub(super) transport_tag: Option<String>,
    pub(super) expected_pool_tls_digest: Option<[u8; 32]>,
    /// They do not move the fingerprint, so a label whose value can change for the same instance
    /// must derive from [`Self::discovery_id`] or become a typed field.
    pub(super) compat_labels: BTreeMap<String, String>,
}

impl DiscoveredWorker {
    /// Never log this next to the endpoint: the rendered form can carry credentials, and the pair
    /// would let a reader test guesses offline.
    pub(super) fn fingerprint(&self) -> String {
        // Exhaustive, no `..`: a new field is a compile error until hashed or set aside.
        let DiscoveredWorker {
            discovery_id: _,  // identity, not configuration
            compat_labels: _, // provider compatibility, not configuration
            endpoint,
            worker_type,
            bootstrap_port,
            model_id_override,
            kv_connector,
            kv_role,
            kv_engine_id,
            pairing_protocol,
            transport_tag,
            expected_pool_tls_digest: _, // already hashed via `transport_tag`
        } = self;
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"smg-discovered-worker-spec/v1");
        hash_field(&mut hasher, Some(&endpoint.render()));
        hash_field(&mut hasher, Some(&worker_type.to_string()));
        hash_field(
            &mut hasher,
            bootstrap_port.map(|p| p.to_string()).as_deref(),
        );
        hash_field(&mut hasher, model_id_override.as_deref());
        hash_field(&mut hasher, kv_connector.as_deref());
        hash_field(&mut hasher, kv_role.as_deref());
        hash_field(&mut hasher, kv_engine_id.as_deref());
        // Written only where stated, under a tag of its own, so a worker that states none keeps
        // its fingerprint and adding the field re-registers nobody.
        if let Some(protocol) = pairing_protocol {
            hasher.update(b"pairing_protocol");
            hash_field(&mut hasher, Some(protocol));
        }
        if let Some(tag) = transport_tag {
            hasher.update(b"transport_tag");
            hash_field(&mut hasher, Some(tag));
        }
        hasher.finalize().to_hex().to_string()
    }
}

/// The length prefix stops a value from forging the boundary to the next field.
fn hash_field(hasher: &mut blake3::Hasher, value: Option<&str>) {
    match value {
        None => {
            hasher.update(&[0]);
        }
        Some(value) => {
            hasher.update(&[1]);
            hasher.update(&(value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/provider/tests.rs"]
mod tests;
