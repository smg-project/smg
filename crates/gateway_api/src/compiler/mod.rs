//! [`compile`] is pure. Given the same config, resources and time it produces the same
//! [`CompiledGatewayState`], so the controller can rebuild on any change without cluster I/O.
//!
//! The compiler fails closed in the following cases, among others.
//!
//! - Cross-namespace backend and certificate references need a matching `ReferenceGrant` in the
//!   target namespace. Denials use `ResolvedRefs: False` and `RefNotPermitted`. See
//!   [`crate::matcher::WeightedBackend`] for the refused backend's share of requests.
//! - If set, `endpointPickerRef` must name the Service in [`CompilerConfig::self_endpoint_picker`].
//!   SMG rejects other pickers with `UnsupportedEndpointPicker`.
//!   See [`crate::crds::InferencePoolSpec::endpoint_picker_ref`] for version requirements.
//! - Unsupported matches, filters or timeouts reject the whole route (`Accepted: False`).
//!   This includes `CORS` and `ExternalAuth` to avoid bypassing policy. SMG can still accept
//!   a route with an unresolved mirror target, skipping that mirror with `ResolvedRefs: False`.
//! - For backend client certificate errors, see
//!   [`CompiledGateway::backend_client_certificate_error`].
//! - HTTPS frontend client validation supports `AllowValidOnly` with core ConfigMap CA refs.
//!   Missing or invalid CA ConfigMaps fail closed even with the watch off
//!   (`ResolvedRefs: False`, `InvalidCACertificateRef`). Unsupported modes such as
//!   `AllowInsecureFallback` cause `Accepted: False` with `UnsupportedValue`.
//! - SMG takes no class parameters and rejects a GatewayClass with `parametersRef`
//!   (`InvalidParameters`).
//! - Gateways share a data plane. Listeners that would shadow an older Gateway's listener
//!   or take its hostnames are `Conflicted` and stay unprogrammed.

pub(crate) mod conditions;
mod listeners;
mod pools;
mod reference_grants;
mod routes;
pub mod rule;
pub mod tls;

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub use conditions::{reasons, types};
use http::{HeaderMap, Method};
use k8s_openapi::{
    api::core::v1::{ConfigMap, Secret},
    apimachinery::pkg::apis::meta::v1::Time,
};
use kube::ResourceExt;
pub use pools::CompiledInferencePool;
pub(crate) use routes::gateway_parent_key;
pub(crate) use tls::MAX_POLICY_STATUS_ANCESTORS;
pub use tls::{
    BackendTlsResolution, BackendTlsTargetKey, CompiledBackendTls, CompiledClientValidation,
    CompiledSubjectAltName, CompiledTlsCertificate,
};

use crate::{
    crds::{
        BackendTLSPolicy, Gateway, GatewayClass, GatewayClassStatus, GatewayStatus,
        GatewayStatusAddress, HTTPRoute, InferencePool, InferencePoolParentStatus,
        PolicyAncestorStatus, ReferenceGrant, RouteParentStatus, SupportedFeature,
    },
    matcher::{CompiledListener, RouteMatch, RouteTable},
    ObjectKey,
};

/// The controller name SMG answers to in `GatewayClass.spec.controllerName`.
pub const SMG_CONTROLLER_NAME: &str = "smg.ai/gateway-controller";

/// Base `status.supportedFeatures` of an accepted `GatewayClass` (GEP-2162).
pub const GATEWAY_CLASS_BASE_SUPPORTED_FEATURES: &[&str] =
    &["Gateway", "HTTPRoute", "ReferenceGrant"];

/// An accepted `GatewayClass` advertises this v1 feature only with
/// [`CompilerConfig::backend_tls_policies_watched`].
pub const BACKEND_TLS_POLICY_FEATURE: &str = "BackendTLSPolicy";

/// Accepted classes advertise GEP-91 only with [`CompilerConfig::config_maps_watched`].
/// They omit `GatewayFrontendClientCertificateValidationInsecureFallback` since SMG rejects it.
pub const GATEWAY_FRONTEND_CLIENT_CERT_VALIDATION_FEATURE: &str =
    "GatewayFrontendClientCertificateValidation";

/// A pool naming the gateway's own Service asks the gateway to pick endpoints itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelfEndpointPicker {
    pub name: String,
    /// If set, only pools here can name the Service. Picker references are namespace-local.
    pub namespace: Option<String>,
    /// If set, any port specified by the reference must match.
    pub port: Option<u16>,
}

/// `GatewayController` enables `require_secret_objects` with `watch_tls_secrets` and sets
/// the other watch flags from `watch_config_maps` and `watch_backend_tls_policies`.
/// For missing frontend or `BackendTLSPolicy` CA ConfigMaps, a disabled watch changes
/// the diagnostic from missing object to disabled watch. Traffic fails closed either way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilerConfig {
    /// The controller name GatewayClasses must name.
    pub controller_name: String,
    /// The gateway's own Service, accepted as a pool's endpoint picker.
    pub self_endpoint_picker: Option<SelfEndpointPicker>,
    /// The addresses reported in each Gateway's status.
    pub gateway_addresses: Vec<GatewayStatusAddress>,
    /// If true, listener and backend client cert refs must resolve in `GatewayInputs::secrets`
    /// with nonempty `tls.crt` and `tls.key` or fail with `ResolvedRefs: False`.
    pub require_secret_objects: bool,
    /// Whether `GatewayInputs::config_maps` reflects the cluster's ConfigMaps.
    pub config_maps_watched: bool,
    /// Whether `GatewayInputs::backend_tls_policies` reflects the cluster's policies.
    pub backend_tls_policies_watched: bool,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            controller_name: SMG_CONTROLLER_NAME.to_owned(),
            self_endpoint_picker: None,
            gateway_addresses: Vec::new(),
            require_secret_objects: false,
            config_maps_watched: false,
            backend_tls_policies_watched: false,
        }
    }
}

/// Include every GatewayClass and all resources in view, except as scoped by [`Self::gateways`].
#[derive(Clone, Debug, Default)]
pub struct GatewayInputs {
    pub gateway_classes: Vec<Arc<GatewayClass>>,
    /// Pass only Gateways this instance serves. With `--gateway-name`, pass just that Gateway
    /// because this data plane handles programming and status for each Gateway in scope.
    pub gateways: Vec<Arc<Gateway>>,
    pub http_routes: Vec<Arc<HTTPRoute>>,
    pub inference_pools: Vec<Arc<InferencePool>>,
    pub reference_grants: Vec<Arc<ReferenceGrant>>,
    pub backend_tls_policies: Vec<Arc<BackendTLSPolicy>>,
    /// Secrets for listener and Gateway client certificates and `BackendTLSPolicy` CA refs.
    pub secrets: Vec<Arc<Secret>>,
    /// ConfigMaps for frontend and `BackendTLSPolicy` CA refs.
    pub config_maps: Vec<Arc<ConfigMap>>,
    /// A missing namespace matches no listener's namespace selector.
    pub namespace_labels: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledGateway {
    pub key: ObjectKey,
    /// The client certificate Secret the Gateway presents to backends
    /// (GEP-3155), in its own namespace or permitted by a ReferenceGrant.
    pub backend_client_certificate: Option<ObjectKey>,
    /// An unresolved `spec.tls.backend.clientCertificateRef` sets `ResolvedRefs: False`.
    /// Keep the error so backend TLS cannot silently drop the client identity.
    pub backend_client_certificate_error: Option<String>,
}

/// Status for this controller's objects. For route and pool parents, update only entries
/// whose `parentRef` names a Gateway this instance serves. Preserve other entries even when
/// another instance uses the same `controllerName`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StatusUpdates {
    pub gateway_classes: BTreeMap<String, GatewayClassStatus>,
    pub gateways: BTreeMap<ObjectKey, GatewayStatus>,
    /// Parent entries for routes naming this controller's Gateways.
    pub http_routes: BTreeMap<ObjectKey, Vec<RouteParentStatus>>,
    /// Parent entries for pools this controller's Gateways route to.
    pub inference_pools: BTreeMap<ObjectKey, Vec<InferencePoolParentStatus>>,
    /// Ancestors for policies targeting backends this controller's Gateways route to.
    pub backend_tls_policies: BTreeMap<ObjectKey, Vec<PolicyAncestorStatus>>,
}

/// Swap the immutable Gateway API snapshot as a whole.
#[derive(Clone, Debug, Default)]
pub struct CompiledGatewayState {
    /// The routing table of every programmed listener.
    pub routes: RouteTable,
    pub gateways: Vec<CompiledGateway>,
    /// Serve only valid pools without external pickers that our accepted routes send traffic to.
    /// Skip status for pools without such traffic. Another implementation may own them.
    pub inference_pools: BTreeMap<ObjectKey, CompiledInferencePool>,
    /// Listener and Gateway backend client certificates and private keys by Secret.
    pub tls_certificates: BTreeMap<ObjectKey, CompiledTlsCertificate>,
    /// Keep validation errors by target so callers cannot fall back to plaintext.
    pub backend_tls: BTreeMap<BackendTlsTargetKey, Result<Arc<CompiledBackendTls>, String>>,
    /// Rejected Gateway and target pairs beyond the policy's 16-ancestor status limit.
    pub backend_tls_overflow: BTreeMap<(ObjectKey, BackendTlsTargetKey), String>,
    /// For routed targets, merge a resolved client cert once per (Gateway, policy) per snapshot
    /// to avoid PEM copies and hashing. [`Self::backend_tls_for`] merges other pairs on demand.
    pub backend_tls_with_client:
        BTreeMap<ObjectKey, BTreeMap<BackendTlsTargetKey, Arc<CompiledBackendTls>>>,
    pub status: StatusUpdates,
}

impl CompiledGatewayState {
    /// Match a request; see [`RouteTable::match_request`].
    pub fn match_request<'a>(
        &'a self,
        listener_port: u16,
        host: &str,
        method: &Method,
        path: &str,
        query: Option<&str>,
        headers: &HeaderMap,
    ) -> Option<RouteMatch<'a>> {
        self.routes
            .match_request(listener_port, host, method, path, query, headers)
    }

    /// The ports of every programmed listener, each once, in order.
    pub fn listener_ports(&self) -> Vec<u16> {
        let ports: BTreeSet<u16> = self.routes.listeners().iter().map(|l| l.port).collect();
        ports.into_iter().collect()
    }

    /// Returns the certificate and private key for a listener or Gateway client Secret.
    pub fn listener_certificate(&self, secret: &ObjectKey) -> Option<&CompiledTlsCertificate> {
        self.tls_certificates.get(secret)
    }

    /// An exact `section_name` takes precedence even if invalid. Try the target-wide policy
    /// only if the section has none. Only a miss yields [`BackendTlsResolution::Plaintext`].
    /// With a match, return [`BackendTlsResolution::Invalid`] for an invalid policy, ancestor
    /// overflow or an unresolved Gateway client certificate ref. Without a cached merge,
    /// a referenced Secret missing from `tls_certificates` also yields `Invalid`.
    pub fn backend_tls_for(
        &self,
        gateway: &ObjectKey,
        target: &BackendTlsTargetKey,
    ) -> BackendTlsResolution {
        let whole;
        let found = match self.backend_tls.get_key_value(target) {
            Some(found) => Some(found),
            None if target.section_name.is_some() => {
                whole = BackendTlsTargetKey {
                    section_name: None,
                    ..target.clone()
                };
                self.backend_tls.get_key_value(&whole)
            }
            None => None,
        };
        let (key, base) = match found {
            None => return BackendTlsResolution::Plaintext,
            Some((_, Err(reason))) => return BackendTlsResolution::Invalid(reason.clone()),
            Some((key, Ok(base))) => (key, base),
        };
        if let Some(reason) = self
            .backend_tls_overflow
            .get(&(gateway.clone(), key.clone()))
        {
            return BackendTlsResolution::Invalid(reason.clone());
        }
        if let Some(gw) = self.gateways.iter().find(|g| &g.key == gateway) {
            if let Some(err) = &gw.backend_client_certificate_error {
                return BackendTlsResolution::Invalid(format!(
                    "Gateway {gateway} backend clientCertificateRef invalid: {err}"
                ));
            }
            if let Some(secret_key) = &gw.backend_client_certificate {
                if let Some(merged) = self
                    .backend_tls_with_client
                    .get(gateway)
                    .and_then(|policies| policies.get(key))
                {
                    return BackendTlsResolution::Configured(merged.clone());
                }
                return match self.tls_certificates.get(secret_key) {
                    Some(cert) => BackendTlsResolution::Configured(Arc::new(
                        base.with_client_certificate(cert.clone()),
                    )),
                    None => BackendTlsResolution::Invalid(format!(
                        "Gateway {gateway} backend clientCertificateRef Secret {secret_key} is not loaded"
                    )),
                };
            }
        }
        BackendTlsResolution::Configured(base.clone())
    }
}

fn sorted<K: kube::Resource>(objects: &[Arc<K>]) -> Vec<&Arc<K>> {
    let mut out: Vec<&Arc<K>> = objects.iter().collect();
    out.sort_by_key(|o| (o.meta().namespace.clone(), o.meta().name.clone()));
    out
}

/// `now` timestamps conditions. The status writer preserves transition times for unchanged ones.
pub fn compile(
    config: &CompilerConfig,
    inputs: &GatewayInputs,
    now: &Time,
) -> CompiledGatewayState {
    let mut status = StatusUpdates::default();

    let mut classes = BTreeSet::new();
    let mut owned_classes = BTreeSet::new();
    for class in sorted(&inputs.gateway_classes) {
        if class.spec.controller_name != config.controller_name {
            continue;
        }
        let name = class.name_any();
        owned_classes.insert(name.clone());
        let generation = class.metadata.generation;
        let accepted = class.spec.parameters_ref.is_none();
        let conditions = vec![
            if accepted {
                conditions::condition(
                    types::ACCEPTED,
                    true,
                    reasons::ACCEPTED,
                    "",
                    generation,
                    now,
                )
            } else {
                conditions::condition(
                    types::ACCEPTED,
                    false,
                    reasons::INVALID_PARAMETERS,
                    "parametersRef is not supported; the gateway takes no class parameters",
                    generation,
                    now,
                )
            },
            conditions::condition(
                types::SUPPORTED_VERSION,
                true,
                reasons::SUPPORTED_VERSION,
                "",
                generation,
                now,
            ),
        ];
        let supported_features = if accepted {
            let mut names: Vec<&str> = GATEWAY_CLASS_BASE_SUPPORTED_FEATURES.to_vec();
            if config.backend_tls_policies_watched {
                names.push(BACKEND_TLS_POLICY_FEATURE);
            }
            if config.config_maps_watched {
                names.push(GATEWAY_FRONTEND_CLIENT_CERT_VALIDATION_FEATURE);
            }
            names.sort_unstable();
            names
                .into_iter()
                .map(|name| SupportedFeature {
                    name: name.to_owned(),
                })
                .collect()
        } else {
            Vec::new()
        };
        status.gateway_classes.insert(
            name.clone(),
            GatewayClassStatus {
                conditions: Some(conditions),
                supported_features,
            },
        );
        if accepted {
            classes.insert(name);
        }
    }

    let grants = reference_grants::ReferenceGrantIndex::new(&inputs.reference_grants);
    let secrets = tls::index_secrets(&inputs.secrets);
    let config_maps = tls::index_config_maps(&inputs.config_maps);
    let mut tls_certificates = BTreeMap::new();

    // The older Gateway keeps a contested port or hostname. Gateways of our rejected classes
    // skip cross-Gateway checks but stay unprogrammed for Gateway and route status.
    let mut owned: Vec<&Arc<Gateway>> = Vec::new();
    let mut rejected_gateways: Vec<&Arc<Gateway>> = Vec::new();
    for gateway in sorted(&inputs.gateways) {
        if classes.contains(&gateway.spec.gateway_class_name) {
            owned.push(gateway);
        } else if owned_classes.contains(&gateway.spec.gateway_class_name) {
            rejected_gateways.push(gateway);
        }
    }
    owned.sort_by(|a, b| {
        let created = |g: &Gateway| g.metadata.creation_timestamp.clone();
        match (created(a), created(b)) {
            (Some(a), Some(b)) => a.cmp(&b),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
    });
    let gateway_order: BTreeMap<ObjectKey, usize> = owned
        .iter()
        .enumerate()
        .map(|(idx, g)| {
            (
                ObjectKey::new(g.namespace().unwrap_or_default(), g.name_any()),
                idx,
            )
        })
        .collect();
    let mut secret_ctx = listeners::SecretContext {
        grants: &grants,
        secrets: &secrets,
        require_secret_objects: config.require_secret_objects,
        config_maps: &config_maps,
        config_maps_watched: config.config_maps_watched,
        resolved_certs: &mut tls_certificates,
    };
    let alone: Vec<listeners::GatewayPlan> = owned
        .iter()
        .map(|g| listeners::plan_gateway(g, &mut secret_ctx, now, &[]))
        .collect();
    let external = listeners::cross_gateway_conflicts(&alone.iter().collect::<Vec<_>>());
    let mut gateways = BTreeMap::new();
    for (gateway, plan) in owned.into_iter().zip(alone) {
        let plan = match external.get(&plan.key) {
            Some(conflicts) => listeners::plan_gateway(gateway, &mut secret_ctx, now, conflicts),
            None => plan,
        };
        gateways.insert(plan.key.clone(), plan);
    }
    for gateway in rejected_gateways {
        let plan = listeners::reject_gateway(
            gateway,
            reasons::INVALID_PARAMETERS,
            &format!(
                "GatewayClass {} is not accepted: parametersRef is not supported",
                gateway.spec.gateway_class_name
            ),
            now,
        );
        gateways.insert(plan.key.clone(), plan);
    }

    let pools = pools::plan_pools(
        &inputs.inference_pools,
        config.self_endpoint_picker.as_ref(),
    );
    let mut pool_parents = BTreeMap::new();
    let mut backend_gateways = BTreeMap::new();
    let mut backend_routes = BTreeMap::new();
    let mut ctx = routes::RouteContext {
        controller_name: &config.controller_name,
        gateways: &mut gateways,
        pools: &pools,
        grants: &grants,
        namespace_labels: &inputs.namespace_labels,
        pool_parents: &mut pool_parents,
        backend_gateways: &mut backend_gateways,
        backend_routes: &mut backend_routes,
        now,
    };
    for route in sorted(&inputs.http_routes) {
        if let Some(parents) = routes::attach_route(route, &mut ctx) {
            let key = ObjectKey::new(route.namespace().unwrap_or_default(), route.name_any());
            status.http_routes.insert(key, parents);
        }
    }

    let backend_tls_result = tls::compile_backend_tls_policies(
        &inputs.backend_tls_policies,
        &config_maps,
        &secrets,
        tls::CaRefSources {
            secrets_watched: config.require_secret_objects,
            config_maps_watched: config.config_maps_watched,
        },
        &backend_gateways,
        &gateway_order,
        &config.controller_name,
        now,
    );
    status.backend_tls_policies = backend_tls_result.statuses;

    // Explain failed policy attachment on the excess Gateway's affected HTTPRoute parents.
    for ((excess_gw, target), reason) in &backend_tls_result.overflowed_gateways {
        let ident = (
            target.group.clone(),
            target.kind.clone(),
            target.namespace.clone(),
            target.name.clone(),
        );
        for route_key in backend_routes
            .get(&(excess_gw.clone(), ident))
            .into_iter()
            .flatten()
        {
            let Some(parents) = status.http_routes.get_mut(route_key) else {
                continue;
            };
            for parent in parents {
                if gateway_parent_key(
                    parent.parent_ref.group.as_deref(),
                    parent.parent_ref.kind.as_deref(),
                    parent.parent_ref.namespace.as_deref(),
                    &parent.parent_ref.name,
                    &route_key.namespace,
                )
                .as_ref()
                    != Some(excess_gw)
                {
                    continue;
                }
                if let Some(resolved) = parent
                    .conditions
                    .iter_mut()
                    .find(|c| c.type_ == types::RESOLVED_REFS && c.status == "True")
                {
                    *resolved = conditions::condition(
                        types::RESOLVED_REFS,
                        false,
                        reasons::INVALID,
                        reason.as_str(),
                        resolved.observed_generation,
                        now,
                    );
                }
            }
        }
    }

    let mut inference_pools = BTreeMap::new();
    for (key, (plan, generation)) in &pools {
        let parents = pool_parents.remove(key).unwrap_or_default();
        if parents.is_empty() {
            continue;
        }
        let entries =
            pools::pool_parent_statuses(plan, *generation, &parents, &config.controller_name, now);
        status.inference_pools.insert(key.clone(), entries);
        if let pools::PoolPlan::Native(pool) = plan {
            let mut pool = pool.clone();
            pool.referenced_by = parents;
            inference_pools.insert(key.clone(), pool);
        }
    }

    let mut listeners = Vec::new();
    let mut compiled_gateways = Vec::new();
    for (key, mut plan) in gateways {
        status
            .gateways
            .insert(key.clone(), plan.status(&config.gateway_addresses));
        compiled_gateways.push(CompiledGateway {
            key: key.clone(),
            backend_client_certificate: plan.backend_client_certificate.take(),
            backend_client_certificate_error: plan.backend_client_certificate_error.take(),
        });
        for listener in plan.listeners.drain(..) {
            let Some(protocol) = listener.protocol.filter(|_| listener.programmed) else {
                continue;
            };
            listeners.push(CompiledListener::new(
                key.clone(),
                listener.name,
                listener.port,
                protocol,
                listener.hostname,
                listener.tls,
                listener.entries,
            ));
        }
    }

    let mut backend_tls_with_client: BTreeMap<_, BTreeMap<_, _>> = BTreeMap::new();
    {
        let client_certs: BTreeMap<&ObjectKey, &CompiledTlsCertificate> = compiled_gateways
            .iter()
            .filter(|g| g.backend_client_certificate_error.is_none())
            .filter_map(|g| {
                let secret = g.backend_client_certificate.as_ref()?;
                Some((&g.key, tls_certificates.get(secret)?))
            })
            .collect();
        let mut merged_by_policy = BTreeMap::new();
        for (target, policy) in &backend_tls_result.policies {
            let Ok(policy) = policy else {
                continue;
            };
            let identity = (
                target.group.clone(),
                target.kind.clone(),
                target.namespace.clone(),
                target.name.clone(),
            );
            for gateway in backend_gateways.get(&identity).into_iter().flatten() {
                let Some(cert) = client_certs.get(gateway) else {
                    continue;
                };
                let merged: &Arc<CompiledBackendTls> = merged_by_policy
                    .entry((gateway, Arc::as_ptr(policy)))
                    .or_insert_with(|| Arc::new(policy.with_client_certificate((*cert).clone())));
                backend_tls_with_client
                    .entry(gateway.clone())
                    .or_default()
                    .insert(target.clone(), merged.clone());
            }
        }
    }

    CompiledGatewayState {
        routes: RouteTable::new(listeners),
        gateways: compiled_gateways,
        inference_pools,
        tls_certificates,
        backend_tls: backend_tls_result.policies,
        backend_tls_overflow: backend_tls_result.overflowed_gateways,
        backend_tls_with_client,
        status,
    }
}

#[cfg(test)]
mod tests;
