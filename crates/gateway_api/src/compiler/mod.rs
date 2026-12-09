//! The compilation of Gateway API resources into the gateway's routing
//! table, the pools it serves and the status it reports.
//!
//! [`compile`] is pure: the same resources always give the same
//! [`CompiledGatewayState`], so the controller can rebuild it on any change
//! and the rules can be tested without a cluster.
//!
//! The compiler fails closed:
//!
//! - a backend or certificate reference into another namespace is refused
//!   with `ResolvedRefs: False` / `RefNotPermitted` unless a matching
//!   `ReferenceGrant` in the target namespace permits it; a refused backend
//!   keeps its weight, and the requests that fall on it get HTTP 500;
//! - a pool's `endpointPickerRef` either is absent, or names the gateway's
//!   own Service ([`CompilerConfig::self_endpoint_picker`], for pools
//!   written against Inference Extension releases through v1.5, where the
//!   field is required; it is optional from v1.6.0 on); any other picker is
//!   refused with `UnsupportedEndpointPicker`;
//! - a Gateway's backend client certificate reference that does not
//!   resolve is reported with `ResolvedRefs: False`, and the failure is kept
//!   in [`CompiledGateway::backend_client_certificate_error`] so backend TLS
//!   fails closed instead of connecting without the client identity;
//! - a rule with a match, filter or timeout the gateway cannot honor
//!   exactly makes its whole route `Accepted: False`; so does a `CORS` or
//!   `ExternalAuth` filter, which would otherwise be served without its
//!   policy;
//! - an HTTPS listener with frontend client-certificate validation
//!   (`spec.tls.frontend`, GEP-91) supports `mode: AllowValidOnly` with core
//!   `ConfigMap` CA refs (same namespace or permitted by a `ReferenceGrant`),
//!   failing closed on missing/unwatched/invalid ConfigMaps (`ResolvedRefs:
//!   False / InvalidCACertificateRef`) or unsupported modes such as
//!   `AllowInsecureFallback` (`Accepted: False / UnsupportedValue`);
//! - a GatewayClass with `parametersRef` is refused with
//!   `InvalidParameters`, since the gateway takes no class parameters;
//! - listeners of different Gateways share the data plane, so a listener
//!   that would shadow or take hostnames from an older Gateway's listener
//!   is `Conflicted` and not programmed.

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

/// Base Gateway API features advertised on an accepted `GatewayClass`
/// (`status.supportedFeatures`, GEP-2162).
///
/// Extended `HTTPRoute` features are added incrementally as conformance
/// coverage expands.
pub const GATEWAY_CLASS_BASE_SUPPORTED_FEATURES: &[&str] =
    &["Gateway", "HTTPRoute", "ReferenceGrant"];

/// Gateway API feature name for `BackendTLSPolicy` (`gateway.networking.k8s.io/v1`).
///
/// Advertised on an accepted `GatewayClass` only when
/// [`CompilerConfig::backend_tls_policies_watched`] is enabled.
pub const BACKEND_TLS_POLICY_FEATURE: &str = "BackendTLSPolicy";

/// Gateway API feature name for `Gateway.spec.tls.frontend` client-certificate
/// validation (`mode: AllowValidOnly`, GEP-91).
///
/// Advertised on an accepted `GatewayClass` only when
/// [`CompilerConfig::config_maps_watched`] is enabled (otherwise frontend CA
/// `ConfigMap` references fail closed).
/// `GatewayFrontendClientCertificateValidationInsecureFallback` is
/// intentionally omitted because `AllowInsecureFallback` fails closed with
/// `UnsupportedValue`.
pub const GATEWAY_FRONTEND_CLIENT_CERT_VALIDATION_FEATURE: &str =
    "GatewayFrontendClientCertificateValidation";

/// The gateway's own Service, which a pool's `endpointPickerRef` may name to
/// mean "the gateway picks the endpoint itself".
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelfEndpointPicker {
    /// The Service's name.
    pub name: String,
    /// The Service's namespace; when set, only pools in that namespace may
    /// name it (the reference cannot leave the pool's namespace).
    pub namespace: Option<String>,
    /// The Service's port; when set, a reference that names a port must
    /// name this one.
    pub port: Option<u16>,
}

/// The settings of the compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilerConfig {
    /// The controller name GatewayClasses must name.
    pub controller_name: String,
    /// The gateway's own Service, accepted as a pool's endpoint picker.
    pub self_endpoint_picker: Option<SelfEndpointPicker>,
    /// The addresses reported in each Gateway's status.
    pub gateway_addresses: Vec<GatewayStatusAddress>,
    /// When true, `Gateway` listener `certificateRefs` and
    /// `tls.backend.clientCertificateRef` must resolve to an existing `Secret`
    /// in `GatewayInputs::secrets` with non-empty `tls.crt` and `tls.key`, or
    /// fail closed (`ResolvedRefs: False`). Enabled automatically by
    /// `GatewayController` when `watch_tls_secrets` is enabled.
    pub require_secret_objects: bool,
    /// Whether `GatewayInputs::config_maps` reflects the cluster's
    /// ConfigMaps. When false, a `BackendTLSPolicy` or `Gateway.spec.tls.frontend`
    /// CA ref to a ConfigMap that is not in the inputs reports the disabled
    /// watch rather than a missing object (traffic fails closed either way).
    /// Enabled automatically by `GatewayController` when `watch_config_maps`
    /// is enabled.
    pub config_maps_watched: bool,
    /// Whether `GatewayInputs::backend_tls_policies` reflects the cluster's
    /// `BackendTLSPolicy` resources. Enabled automatically by
    /// `GatewayController` when `watch_backend_tls_policies` is enabled.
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

/// The resources the compiler reads.
#[derive(Clone, Debug, Default)]
pub struct GatewayInputs {
    /// Every GatewayClass.
    pub gateway_classes: Vec<Arc<GatewayClass>>,
    /// The Gateways this instance serves. With one SMG per Gateway
    /// (`--gateway-name`), pass only that Gateway: each Gateway given here
    /// is programmed into this data plane and gets its status from here.
    pub gateways: Vec<Arc<Gateway>>,
    /// Every HTTPRoute in view.
    pub http_routes: Vec<Arc<HTTPRoute>>,
    /// Every InferencePool in view.
    pub inference_pools: Vec<Arc<InferencePool>>,
    /// Every ReferenceGrant in view, authorizing cross-namespace references.
    pub reference_grants: Vec<Arc<ReferenceGrant>>,
    /// Every BackendTLSPolicy in view.
    pub backend_tls_policies: Vec<Arc<BackendTLSPolicy>>,
    /// Every Secret in view, for listener TLS certs, Gateway client certs, and
    /// `BackendTLSPolicy` CA refs.
    pub secrets: Vec<Arc<Secret>>,
    /// Every ConfigMap in view, for `BackendTLSPolicy` CA refs.
    pub config_maps: Vec<Arc<ConfigMap>>,
    /// The labels of each namespace, for listeners that admit routes by
    /// namespace selector. A namespace missing here matches no selector.
    pub namespace_labels: BTreeMap<String, BTreeMap<String, String>>,
}

/// A Gateway of this controller, as programmed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledGateway {
    /// The Gateway.
    pub key: ObjectKey,
    /// The client certificate Secret the Gateway presents to backends
    /// (GEP-3155), in its own namespace or permitted by a ReferenceGrant.
    pub backend_client_certificate: Option<ObjectKey>,
    /// Why `spec.tls.backend.clientCertificateRef` did not resolve, when the
    /// Gateway sets one that does not: kept so backend TLS fails closed
    /// instead of downgrading mutual TLS to one-way TLS.
    pub backend_client_certificate_error: Option<String>,
}

/// The status the controller reports, for the objects it owns. A status writer
/// owns only the route and pool parent entries whose `parentRef` names a
/// Gateway this instance serves. Other entries, including those another SMG
/// instance with the same `controllerName` wrote for its own Gateway, are kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StatusUpdates {
    /// The status of each GatewayClass of this controller, by name.
    pub gateway_classes: BTreeMap<String, GatewayClassStatus>,
    /// The status of each Gateway of this controller.
    pub gateways: BTreeMap<ObjectKey, GatewayStatus>,
    /// This controller's parent entries of each HTTPRoute that names one of
    /// its Gateways.
    pub http_routes: BTreeMap<ObjectKey, Vec<RouteParentStatus>>,
    /// This controller's parent entries of each InferencePool its Gateways
    /// route to.
    pub inference_pools: BTreeMap<ObjectKey, Vec<InferencePoolParentStatus>>,
    /// This controller's ancestor entries of each BackendTLSPolicy targeting a
    /// backend routed to by one of its Gateways.
    pub backend_tls_policies: BTreeMap<ObjectKey, Vec<PolicyAncestorStatus>>,
}

/// An immutable snapshot of everything the gateway serves in Gateway API
/// mode, meant to be swapped in whole.
#[derive(Clone, Debug, Default)]
pub struct CompiledGatewayState {
    /// The routing table of every programmed listener.
    pub routes: RouteTable,
    /// The Gateways of this controller.
    pub gateways: Vec<CompiledGateway>,
    /// The pools the gateway serves itself, by key: the valid pools without
    /// an external endpoint picker that an accepted route of this
    /// controller sends traffic to.
    pub inference_pools: BTreeMap<ObjectKey, CompiledInferencePool>,
    /// Resolved TLS certificate + key PEM materials (listener certs and
    /// Gateway-level GEP-3155 backend client certs), keyed by Secret key.
    pub tls_certificates: BTreeMap<ObjectKey, CompiledTlsCertificate>,
    /// Per-backend TLS validation policies (GEP-713), keyed by target: `Ok`
    /// for a valid policy, `Err(reason)` when a policy targeting this backend
    /// failed validation (preserved fail-closed so callers never downgrade to
    /// plaintext).
    pub backend_tls: BTreeMap<BackendTlsTargetKey, Result<Arc<CompiledBackendTls>, String>>,
    /// Per-(Gateway, target) fail-closed rejections for Gateways that exceeded
    /// a `BackendTLSPolicy`'s 16-ancestor status limit.
    pub backend_tls_overflow: BTreeMap<(ObjectKey, BackendTlsTargetKey), String>,
    /// The `backend_tls` policies merged with each Gateway's resolved
    /// GEP-3155 client certificate, for the backends the Gateway routes to:
    /// built once per (Gateway, policy) per snapshot so lookups copy and hash
    /// nothing. `backend_tls_for` merges any other pair on demand.
    pub backend_tls_with_client:
        BTreeMap<ObjectKey, BTreeMap<BackendTlsTargetKey, Arc<CompiledBackendTls>>>,
    /// The status to report.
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

    /// Look up the resolved certificate + private key PEM material for a
    /// listener or Gateway client certificate `Secret`.
    pub fn listener_certificate(&self, secret: &ObjectKey) -> Option<&CompiledTlsCertificate> {
        self.tls_certificates.get(secret)
    }

    /// Resolve the effective backend TLS state for `target` when reached
    /// through `gateway`:
    /// - Checks exact `section_name` first, falling back to a target-wide
    ///   (`section_name: None`) policy only when no section-specific policy
    ///   exists.
    /// - Fails closed with [`BackendTlsResolution::Invalid`] if the matching
    ///   `BackendTLSPolicy` is invalid, or if `gateway` configured
    ///   `spec.tls.backend.clientCertificateRef` and its Secret failed to
    ///   resolve or is absent from `tls_certificates`.
    /// - Returns [`BackendTlsResolution::Plaintext`] only when no
    ///   `BackendTLSPolicy` targets the backend.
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

/// Compile the resources into the state the gateway serves. `now` stamps
/// the conditions; the status writer keeps an older transition time when a
/// condition did not change.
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
        // SMG takes no class parameters, so a class that names some would be
        // served without them.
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

    // Oldest Gateway first, so that across Gateways the older listener keeps
    // a contested port or hostname. Gateways owned by a rejected class of ours
    // skip cross-Gateway conflict checks, then join `gateways` with every
    // listener unprogrammed so both Gateway and route statuses are updated.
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

    // Signal BackendTLSPolicy ancestor-limit overflow on affected HTTPRoute
    // parent statuses so operators inspecting the excess Gateway's routes see
    // why the policy could not attach.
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
        // A pool no accepted route of ours sends traffic to is neither
        // reported nor served, even when it is valid: it may belong to
        // another implementation.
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

    // Merge each policy with the client certificate of each Gateway that
    // routes to one of its targets: once per (Gateway, policy), shared by the
    // policy's targets. Pairs no route uses are merged on demand instead.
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
