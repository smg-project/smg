//! Worker service discovery, split so a new source can be added without touching reconciliation.
//!
//! - `kubernetes`: the client, reflector lifecycle and Pod-to-desired-worker conversion.
//! - `file`: rereads a JSON manifest of workers when it changes and on a fixed interval.
//! - `fs_watch`: the directory watch `file` needs; public so a host's own file readers share it.
//! - `slurm`: polls Slurm for running jobs whose names map to worker types; a worker per node.
//! - `consul`: watches a Consul service by blocking query; a worker per instance whose checks pass.
//! - `snapshot`: the last good snapshot the file, Slurm and Consul providers read; every pass
//!   reconciles it, and it logs what a read left out.
//! - `provider`: the contract every provider produces, a `provider::DiscoveredWorker` per worker
//!   plus the provider's kind.
//! - `reconciler`: ownership, the registry diff and what is asked of the host's job queue. It sees
//!   only that contract, never a `Pod`, a Pod UID, or which provider runs beyond its kind.
//! - `host`: what the providers ask of the hosting process (its registry and job queue).
//! - `config`: the settings a host reads per provider, and the error a provider refuses them with.
//! - `series`: the metric series the providers and the reconciler record.
//! - `runtime`: checks configuration with `validation`, resolves it into the selected provider's
//!   settings, and starts that provider.
//!
//! Each provider is a feature (`kubernetes`, `file`, `slurm`, `consul`); the directory watch has
//! its own (`fs-watch`), which `file` names. `runtime` refuses settings for a provider the build
//! does not hold.
//!
//! SMG mesh-router peer discovery discovers router peers, not inference workers, and lives in the
//! gateway's `mesh::discovery` module.

// A build with no provider leaves the provider contract, the reconciler and the series' recorders
// uncalled; it serves a host that reads only the settings, the labels and the host trait.
#![cfg_attr(
    not(any(
        test,
        feature = "consul",
        feature = "file",
        feature = "kubernetes",
        feature = "slurm"
    )),
    expect(
        dead_code,
        reason = "no provider is built, so nothing calls the contract or the reconciler"
    )
)]

mod config;
#[cfg(feature = "consul")]
mod consul;
#[cfg(feature = "kubernetes")]
pub mod endpoint_slice;
#[cfg(feature = "file")]
mod file;
#[cfg(feature = "fs-watch")]
pub mod fs_watch;
mod host;
#[cfg(feature = "kubernetes")]
pub mod inference_pool;
#[cfg(feature = "kubernetes")]
pub mod inference_pool_endpoints;
#[cfg(feature = "kubernetes")]
mod kubernetes;
#[cfg(feature = "kubernetes")]
pub mod label_selector;
mod provider;
mod reconciler;
mod runtime;
mod series;
#[cfg(feature = "slurm")]
mod slurm;
#[cfg(any(feature = "consul", feature = "file", feature = "slurm"))]
mod snapshot;
#[cfg(any(test, feature = "test-util"))]
pub mod testing;
mod validation;

pub use config::{
    deserialize_discovery, ConsulDiscoveryConfig, DiscoveryConfig, DiscoveryConfigError,
    DiscoveryConfigResult, FileDiscoveryConfig, KubernetesDiscoveryConfig, SlurmDiscoveryConfig,
    DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
};
#[cfg(feature = "consul")]
pub use consul::ConsulProviderConfig;
#[cfg(feature = "kubernetes")]
pub use endpoint_slice::{
    resolve_endpoint_slice, service_key_of, watch_endpoint_slices, EndpointAddress,
    EndpointSliceStore, EndpointSnapshot, NamespaceEndpoints, ResolvedEndpoint, ServiceEndpoints,
    ServiceKey, SERVICE_NAME_LABEL,
};
#[cfg(feature = "file")]
pub use file::{export_manifest, FileProviderConfig, Manifest};
pub use host::DiscoveryHost;
#[cfg(feature = "kubernetes")]
pub use inference_pool::{
    project_inference_pool_endpoints, run_inference_pool_discovery,
    shadowed_inference_pool_endpoints, InferencePoolDiscoveryConfig, InferencePoolEndpoint,
    InferencePoolTarget, InferencePoolTargetError, PoolTransport, ShadowedInferencePoolEndpoint,
    H2C_APP_PROTOCOL, HTTP_APP_PROTOCOL,
};
#[cfg(feature = "kubernetes")]
pub use inference_pool_endpoints::{
    project_endpoints_from_slices, project_endpoints_from_snapshot, EndpointSliceSource,
    InferencePoolSliceEndpoint, InferencePoolSliceError, InferencePoolSliceTarget, RoleSelectors,
};
#[cfg(all(feature = "kubernetes", feature = "test-util"))]
pub use kubernetes::start_service_discovery_on;
#[cfg(feature = "kubernetes")]
pub use kubernetes::{
    build_watcher_config, matches_selector, pod_ip, pod_is_ready, selector_string, watch_client,
    ModelIdSource, PodInfo, PodType, ServiceDiscoveryConfig, POD_NAME_LABEL, POD_UID_LABEL,
};
#[cfg(feature = "kubernetes")]
pub use label_selector::{LabelSelectorError, LabelSelectorMatcher};
pub use provider::Roles;
pub use reconciler::{
    DISCOVERY_ID_LABEL, DISCOVERY_LABEL_PREFIX, DISCOVERY_PROVIDER_LABEL, DISCOVERY_SPEC_HASH_LABEL,
};
pub use runtime::{start_service_discovery, RuntimeDiscoveryConfig};
pub use series::describe_series;
#[cfg(feature = "slurm")]
pub use slurm::SlurmProviderConfig;
