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
//! - an HTTPS listener of a Gateway that asks for client certificate
//!   validation (`spec.tls.frontend`) is refused with `UnsupportedValue`;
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

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub use conditions::{reasons, types};
use http::{HeaderMap, Method};
use k8s_openapi::apimachinery::pkg::apis::meta::v1::Time;
use kube::ResourceExt;
pub use pools::CompiledInferencePool;
pub(crate) use routes::gateway_parent_key;

use crate::{
    crds::{
        Gateway, GatewayClass, GatewayClassStatus, GatewayStatus, GatewayStatusAddress, HTTPRoute,
        InferencePool, InferencePoolParentStatus, ReferenceGrant, RouteParentStatus,
    },
    matcher::{CompiledListener, RouteMatch, RouteTable},
    ObjectKey,
};

/// The controller name SMG answers to in `GatewayClass.spec.controllerName`.
pub const SMG_CONTROLLER_NAME: &str = "smg.ai/gateway-controller";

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
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            controller_name: SMG_CONTROLLER_NAME.to_owned(),
            self_endpoint_picker: None,
            gateway_addresses: Vec::new(),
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
        status.gateway_classes.insert(
            name.clone(),
            GatewayClassStatus {
                conditions: Some(conditions),
                supported_features: Vec::new(),
            },
        );
        if accepted {
            classes.insert(name);
        }
    }

    let grants = reference_grants::ReferenceGrantIndex::new(&inputs.reference_grants);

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
    let alone: Vec<listeners::GatewayPlan> = owned
        .iter()
        .map(|g| listeners::plan_gateway(g, &grants, now, &[]))
        .collect();
    let external = listeners::cross_gateway_conflicts(&alone.iter().collect::<Vec<_>>());
    let mut gateways = BTreeMap::new();
    for (gateway, plan) in owned.into_iter().zip(alone) {
        let plan = match external.get(&plan.key) {
            Some(conflicts) => listeners::plan_gateway(gateway, &grants, now, conflicts),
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
    let mut ctx = routes::RouteContext {
        controller_name: &config.controller_name,
        gateways: &mut gateways,
        pools: &pools,
        grants: &grants,
        namespace_labels: &inputs.namespace_labels,
        pool_parents: &mut pool_parents,
        now,
    };
    for route in sorted(&inputs.http_routes) {
        if let Some(parents) = routes::attach_route(route, &mut ctx) {
            let key = ObjectKey::new(route.namespace().unwrap_or_default(), route.name_any());
            status.http_routes.insert(key, parents);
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

    CompiledGatewayState {
        routes: RouteTable::new(listeners),
        gateways: compiled_gateways,
        inference_pools,
        status,
    }
}

#[cfg(test)]
mod tests;
