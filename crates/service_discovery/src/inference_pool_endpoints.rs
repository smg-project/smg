//! `EndpointSlice`-backed worker projection for Gateway API `InferencePool`s, for engines at
//! addresses outside `Pod.status.podIP`.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt,
    sync::Arc,
};

use k8s_openapi::api::discovery::v1::EndpointSlice;
use openai_protocol::worker::{ConnectionMode, WorkerType};
use smg_worker::{
    identity::endpoint::Endpoint,
    inference_pool::{InferencePoolKey, INFERENCE_POOL_LABEL},
};
use tracing::warn;

use super::{
    endpoint_slice::{
        resolve_endpoint_slice, service_key_of, EndpointAddress, EndpointSnapshot, ResolvedEndpoint,
    },
    inference_pool::{H2C_APP_PROTOCOL, HTTP_APP_PROTOCOL},
    kubernetes::{POD_NAME_LABEL, POD_UID_LABEL},
    label_selector::LabelSelectorMatcher,
    provider::DiscoveredWorker,
};

/// Why an [`InferencePoolSliceTarget`] specification cannot be projected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferencePoolSliceError {
    EmptyServiceName,
    EmptySelector,
    UnsupportedAppProtocol(String),
    InvalidTargetPorts,
}

impl fmt::Display for InferencePoolSliceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyServiceName => f.write_str("inference pool service name must not be empty"),
            Self::EmptySelector => f.write_str("the selector selects every EndpointSlice in the namespace"),
            Self::UnsupportedAppProtocol(protocol) => write!(
                f,
                "app protocol {protocol:?} is neither {HTTP_APP_PROTOCOL:?} nor {H2C_APP_PROTOCOL:?}"
            ),
            Self::InvalidTargetPorts => f.write_str("an inference pool target port must be non-zero"),
        }
    }
}

impl std::error::Error for InferencePoolSliceError {}

/// How an `InferencePool` selects `EndpointSlice`s in its own namespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointSliceSource {
    Service(String),
    Selector(LabelSelectorMatcher),
}

/// Optional label selectors mapping `EndpointSlice` labels to a disaggregated [`WorkerType`] in
/// `encode` -> `prefill` -> `decode` precedence order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RoleSelectors {
    pub encode: Option<LabelSelectorMatcher>,
    pub prefill: Option<LabelSelectorMatcher>,
    pub decode: Option<LabelSelectorMatcher>,
}

impl RoleSelectors {
    /// The worker type whose non-empty selector matches `labels`, trying encode, prefill, then
    /// decode; `Regular` when none matches.
    pub fn worker_type_for(&self, labels: Option<&BTreeMap<String, String>>) -> WorkerType {
        let matches = |sel: Option<&LabelSelectorMatcher>| {
            sel.is_some_and(|m| !m.is_empty() && m.matches_optional(labels))
        };
        if matches(self.encode.as_ref()) {
            WorkerType::Encode
        } else if matches(self.prefill.as_ref()) {
            WorkerType::Prefill
        } else if matches(self.decode.as_ref()) {
            WorkerType::Decode
        } else {
            WorkerType::Regular
        }
    }
}

/// One validated `EndpointSlice`-backed `InferencePool` projection target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferencePoolSliceTarget {
    key: InferencePoolKey,
    source: EndpointSliceSource,
    port_name: Option<String>,
    target_ports: Vec<u16>,
    connection_mode: ConnectionMode,
    role_selectors: RoleSelectors,
}

impl InferencePoolSliceTarget {
    /// A target of the Service `service_name` in the pool's namespace, on its port named
    /// `port_name` (`None` or empty for its unnamed port); an empty Service name is refused.
    pub fn for_service(
        key: InferencePoolKey,
        service_name: impl Into<String>,
        port_name: Option<&str>,
        app_protocol: Option<&str>,
    ) -> Result<Self, InferencePoolSliceError> {
        let service_name = service_name.into();
        if service_name.is_empty() {
            return Err(InferencePoolSliceError::EmptyServiceName);
        }
        Ok(Self {
            key,
            source: EndpointSliceSource::Service(service_name),
            port_name: port_name.filter(|p| !p.is_empty()).map(str::to_owned),
            target_ports: Vec::new(),
            connection_mode: parse_app_protocol(app_protocol)?,
            role_selectors: RoleSelectors::default(),
        })
    }

    /// Project endpoints from `EndpointSlice`s matching `selector` in the pool's namespace, on the
    /// port named `port_name` as in [`Self::for_service`].
    pub fn for_selector(
        key: InferencePoolKey,
        selector: LabelSelectorMatcher,
        port_name: Option<&str>,
        app_protocol: Option<&str>,
    ) -> Result<Self, InferencePoolSliceError> {
        if selector.is_empty() {
            return Err(InferencePoolSliceError::EmptySelector);
        }
        Ok(Self {
            key,
            source: EndpointSliceSource::Selector(selector),
            port_name: port_name.filter(|p| !p.is_empty()).map(str::to_owned),
            target_ports: Vec::new(),
            connection_mode: parse_app_protocol(app_protocol)?,
            role_selectors: RoleSelectors::default(),
        })
    }

    /// With target ports set, an unset port name matches any name; a set one must match too.
    pub fn with_target_ports(mut self, ports: &[u16]) -> Result<Self, InferencePoolSliceError> {
        if ports.contains(&0) {
            return Err(InferencePoolSliceError::InvalidTargetPorts);
        }
        self.target_ports.clear();
        for port in ports {
            if !self.target_ports.contains(port) {
                self.target_ports.push(*port);
            }
        }
        Ok(self)
    }

    /// Only `project_endpoints_from_slices` applies role selectors;
    /// `project_endpoints_from_snapshot` skips a target that has a non-empty one.
    pub fn with_role_selectors(mut self, role_selectors: RoleSelectors) -> Self {
        self.role_selectors = role_selectors;
        self
    }

    pub fn key(&self) -> &InferencePoolKey {
        &self.key
    }

    pub fn source(&self) -> &EndpointSliceSource {
        &self.source
    }

    pub fn port_name(&self) -> Option<&str> {
        self.port_name.as_deref()
    }

    pub fn target_ports(&self) -> &[u16] {
        &self.target_ports
    }

    pub fn connection_mode(&self) -> ConnectionMode {
        self.connection_mode
    }

    pub fn role_selectors(&self) -> &RoleSelectors {
        &self.role_selectors
    }

    /// Whether `slice` belongs to this target's namespace and matches its source.
    pub fn selects_slice(&self, slice: &EndpointSlice) -> bool {
        if slice.metadata.deletion_timestamp.is_some() {
            return false;
        }
        match &self.source {
            EndpointSliceSource::Service(svc) => service_key_of(slice)
                .is_some_and(|sk| sk.namespace == self.key.namespace() && sk.name == *svc),
            EndpointSliceSource::Selector(matcher) => {
                slice.metadata.namespace.as_deref() == Some(self.key.namespace())
                    && matcher.matches_optional(slice.metadata.labels.as_ref())
            }
        }
    }

    /// With neither target ports nor a port name, only the unnamed port matches, so a metrics or
    /// sidecar port never becomes a worker.
    fn matches_port(&self, endpoint: &ResolvedEndpoint) -> bool {
        if !self.target_ports.is_empty() && !self.target_ports.contains(&endpoint.port) {
            return false;
        }
        match &self.port_name {
            Some(expected) => endpoint.port_name.as_deref() == Some(expected.as_str()),
            None => !self.target_ports.is_empty() || endpoint.port_name.is_none(),
        }
    }

    fn has_role_selectors(&self) -> bool {
        [
            &self.role_selectors.encode,
            &self.role_selectors.prefill,
            &self.role_selectors.decode,
        ]
        .into_iter()
        .any(|sel| sel.as_ref().is_some_and(|m| !m.is_empty()))
    }
}

fn parse_app_protocol(
    app_protocol: Option<&str>,
) -> Result<ConnectionMode, InferencePoolSliceError> {
    match app_protocol {
        None | Some(HTTP_APP_PROTOCOL) => Ok(ConnectionMode::Http),
        Some(H2C_APP_PROTOCOL) => Ok(ConnectionMode::Grpc),
        Some(other) => Err(InferencePoolSliceError::UnsupportedAppProtocol(
            other.to_string(),
        )),
    }
}

/// One ready `EndpointSlice` endpoint projected for an `InferencePool`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferencePoolSliceEndpoint {
    pub pool: InferencePoolKey,
    pub address: EndpointAddress,
    pub port: u16,
    pub connection_mode: ConnectionMode,
    pub worker_type: WorkerType,
    pub target_pod: Option<String>,
    pub target_pod_uid: Option<String>,
}

impl InferencePoolSliceEndpoint {
    /// `http://{host}:{port}` or `grpc://{host}:{port}`, preserving bracketed IPv6 addresses and
    /// DNS FQDNs verbatim.
    pub fn url(&self) -> String {
        let scheme = match self.connection_mode {
            ConnectionMode::Grpc => "grpc",
            _ => "http",
        };
        format!("{scheme}://{}:{}", self.address, self.port)
    }

    /// The UID makes a Pod recreated at the same address a new instance; the address keeps it
    /// unique when one Pod is published at several addresses.
    pub fn discovery_id(&self) -> String {
        match &self.target_pod_uid {
            Some(uid) => format!("{}:{uid}:{}:{}", self.pool, self.address, self.port),
            None => format!("{}:{}:{}", self.pool, self.address, self.port),
        }
    }
}

/// The snapshot keeps endpoints, not slice labels, so a target with role selectors is skipped with
/// a warning, not projected as [`WorkerType::Regular`].
pub fn project_endpoints_from_snapshot(
    targets: &[InferencePoolSliceTarget],
    snapshot: &EndpointSnapshot,
) -> Vec<InferencePoolSliceEndpoint> {
    let mut ordered: Vec<&InferencePoolSliceTarget> = targets.iter().collect();
    ordered.sort_by(|a, b| a.key.cmp(&b.key));
    let mut out = Vec::new();
    for target in ordered {
        let EndpointSliceSource::Service(svc) = &target.source else {
            continue;
        };
        if target.has_role_selectors() {
            warn!(
                "inference pool {} has role selectors, which a snapshot cannot apply; skipping it here",
                target.key
            );
            continue;
        }
        let Some(service) = snapshot
            .get(target.key.namespace())
            .and_then(|services| services.get(svc.as_str()))
        else {
            continue;
        };
        let mut seen = BTreeSet::new();
        for ep in service.all().iter().filter(|ep| target.matches_port(ep)) {
            if seen.insert((&ep.address, ep.port)) {
                out.push(InferencePoolSliceEndpoint {
                    pool: target.key.clone(),
                    address: ep.address.clone(),
                    port: ep.port,
                    connection_mode: target.connection_mode,
                    worker_type: WorkerType::Regular,
                    target_pod: ep.target_pod.clone(),
                    target_pod_uid: ep.target_pod_uid.clone(),
                });
            }
        }
    }
    out
}

/// When several slices of one pool publish the same address and port, the slice whose name sorts
/// first wins, and with it the endpoint's role and backing Pod.
pub fn project_endpoints_from_slices(
    targets: &[InferencePoolSliceTarget],
    slices: &[Arc<EndpointSlice>],
) -> Vec<InferencePoolSliceEndpoint> {
    let mut ordered_targets: Vec<&InferencePoolSliceTarget> = targets.iter().collect();
    ordered_targets.sort_by(|a, b| a.key.cmp(&b.key));
    let mut ordered_slices: Vec<&EndpointSlice> = slices.iter().map(Arc::as_ref).collect();
    ordered_slices.sort_by(|a, b| {
        a.metadata
            .namespace
            .cmp(&b.metadata.namespace)
            .then_with(|| a.metadata.name.cmp(&b.metadata.name))
    });

    let mut out = Vec::new();
    for target in ordered_targets {
        let mut per_target: BTreeMap<(EndpointAddress, u16), InferencePoolSliceEndpoint> =
            BTreeMap::new();
        for slice in &ordered_slices {
            if !target.selects_slice(slice) {
                continue;
            }
            let worker_type = target
                .role_selectors
                .worker_type_for(slice.metadata.labels.as_ref());
            for ep in resolve_endpoint_slice(slice)
                .into_iter()
                .filter(|ep| target.matches_port(ep))
            {
                per_target
                    .entry((ep.address.clone(), ep.port))
                    .or_insert_with(|| InferencePoolSliceEndpoint {
                        pool: target.key.clone(),
                        address: ep.address,
                        port: ep.port,
                        connection_mode: target.connection_mode,
                        worker_type,
                        target_pod: ep.target_pod,
                        target_pod_uid: ep.target_pod_uid,
                    });
            }
        }
        out.extend(per_target.into_values());
    }
    out
}

/// An `EndpointSlice` endpoint whose address and port the earlier pool `kept_by` already claims, so
/// the reconciler drops it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowedInferencePoolSliceEndpoint {
    pub endpoint: InferencePoolSliceEndpoint,
    pub kept_by: InferencePoolKey,
}

/// `endpoints` must be as the projections return them, pools in key order; a pool listed earlier
/// wins the same address and port.
pub fn shadowed_inference_pool_slice_endpoints(
    endpoints: &[InferencePoolSliceEndpoint],
) -> Vec<ShadowedInferencePoolSliceEndpoint> {
    let mut kept: HashMap<(&EndpointAddress, u16), &InferencePoolKey> = HashMap::new();
    let mut shadowed = Vec::new();
    for endpoint in endpoints {
        let key = (&endpoint.address, endpoint.port);
        match kept.get(&key) {
            Some(winner) if **winner != endpoint.pool => {
                shadowed.push(ShadowedInferencePoolSliceEndpoint {
                    endpoint: endpoint.clone(),
                    kept_by: (*winner).clone(),
                });
            }
            Some(_) => {}
            None => {
                kept.insert(key, &endpoint.pool);
            }
        }
    }
    shadowed
}

/// A caller that also wants [`shadowed_inference_pool_slice_endpoints`] projects once, passes
/// `&endpoints` to it, then moves `endpoints` here.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the EndpointSlice-backed InferencePool provider loop lands separately"
    )
)]
pub(crate) fn inference_pool_slice_workers(
    endpoints: Vec<InferencePoolSliceEndpoint>,
) -> Vec<DiscoveredWorker> {
    endpoints
        .into_iter()
        .filter_map(|endpoint| {
            let url = endpoint.url();
            let Ok(parsed) = Endpoint::parse(&url) else {
                warn!(
                    "EndpointSlice address {} of inference pool {} is unusable, skipping",
                    endpoint.address, endpoint.pool
                );
                return None;
            };
            let discovery_id = endpoint.discovery_id();
            let mut compat_labels =
                BTreeMap::from([(INFERENCE_POOL_LABEL.to_string(), endpoint.pool.to_string())]);
            if let Some(pod_name) = endpoint.target_pod {
                compat_labels.insert(POD_NAME_LABEL.to_string(), pod_name);
            }
            if let Some(pod_uid) = endpoint.target_pod_uid {
                compat_labels.insert(POD_UID_LABEL.to_string(), pod_uid);
            }
            Some(DiscoveredWorker {
                discovery_id,
                endpoint: parsed,
                worker_type: endpoint.worker_type,
                bootstrap_port: None,
                model_id_override: None,
                kv_connector: None,
                kv_role: None,
                kv_engine_id: None,
                pairing_protocol: None,
                transport_tag: None,
                expected_pool_tls_digest: None,
                compat_labels,
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "../tests/unit/inference_pool_endpoints/tests.rs"]
mod tests;
