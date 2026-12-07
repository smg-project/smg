//! The attachment of HTTPRoutes to listeners and the resolution of their
//! backends.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::Arc,
};

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{Condition, LabelSelector, Time};
use kube::ResourceExt;

use super::{
    conditions::{condition, reasons, types},
    listeners::{AllowedFrom, GatewayPlan},
    pools::PoolPlan,
    reference_grants::ReferenceGrantIndex,
    rule::{self, RuleError},
};
use crate::{
    crds::{
        BackendObjectReference, HTTPBackendRef, HTTPRoute, HTTPRouteFilterType, ParentReference,
        RouteParentStatus, CORE_GROUP, GATEWAY_API_GROUP, INFERENCE_API_GROUP,
    },
    matcher::{
        hostname, BackendTarget, CompiledRule, RequestMatcher, RouteEntry, RouteFilter,
        WeightedBackend, WeightedBackends,
    },
    ObjectKey,
};

/// The largest weight a backend reference may carry.
const MAX_WEIGHT: i32 = 1_000_000;

/// `(group, kind, namespace, name)` identity of a resolved backend.
pub(crate) type BackendIdentity = (String, String, String, String);

/// What route attachment reads and updates.
pub(crate) struct RouteContext<'a> {
    pub controller_name: &'a str,
    pub gateways: &'a mut BTreeMap<ObjectKey, GatewayPlan>,
    pub pools: &'a BTreeMap<ObjectKey, (PoolPlan, Option<i64>)>,
    pub grants: &'a ReferenceGrantIndex,
    pub namespace_labels: &'a BTreeMap<String, BTreeMap<String, String>>,
    /// The Gateways each pool is routed to from, filled in by attachment.
    pub pool_parents: &'a mut BTreeMap<ObjectKey, BTreeSet<ObjectKey>>,
    /// The Gateways each backend (Service or InferencePool) is routed to from,
    /// used to compute `BackendTLSPolicy` ancestors.
    pub backend_gateways: &'a mut BTreeMap<BackendIdentity, BTreeSet<ObjectKey>>,
    /// The attached routes reaching each `(Gateway, backend)` pair, used to
    /// signal `BackendTLSPolicy` ancestor-limit overflow on affected routes.
    pub backend_routes: &'a mut BTreeMap<(ObjectKey, BackendIdentity), BTreeSet<ObjectKey>>,
    pub now: &'a Time,
}

/// A failed reference, as a reason and message.
type RefError = (&'static str, String);

/// The compiled rules of a route, each with the matches it lists.
type Rules = Vec<(Arc<CompiledRule>, Vec<RequestMatcher>)>;

/// The backend references of a route.
#[derive(Default)]
struct RouteRefs {
    /// The first backend reference that did not resolve.
    unresolved: Option<RefError>,
    /// The pools the route sends traffic to (same-namespace or ReferenceGrant-permitted).
    pools: BTreeSet<ObjectKey>,
    /// The backends (Services and InferencePools) the route sends traffic to
    /// (weight > 0); feeds `BackendTLSPolicy` ancestors and client-cert merges.
    backends: BTreeSet<BackendIdentity>,
}

#[derive(Clone, Copy)]
struct BackendRefView<'a> {
    group: Option<&'a str>,
    kind: Option<&'a str>,
    name: &'a str,
    namespace: Option<&'a str>,
    port: Option<i32>,
}

impl<'a> From<&'a HTTPBackendRef> for BackendRefView<'a> {
    fn from(b: &'a HTTPBackendRef) -> Self {
        Self {
            group: b.group.as_deref(),
            kind: b.kind.as_deref(),
            name: &b.name,
            namespace: b.namespace.as_deref(),
            port: b.port,
        }
    }
}

impl<'a> From<&'a BackendObjectReference> for BackendRefView<'a> {
    fn from(b: &'a BackendObjectReference) -> Self {
        Self {
            group: b.group.as_deref(),
            kind: b.kind.as_deref(),
            name: &b.name,
            namespace: b.namespace.as_deref(),
            port: b.port,
        }
    }
}

fn resolve_backend(
    backend: BackendRefView<'_>,
    namespace: &str,
    pools: &BTreeMap<ObjectKey, (PoolPlan, Option<i64>)>,
    grants: &ReferenceGrantIndex,
    filters: Arc<[RouteFilter]>,
    register_traffic: bool,
    out: &mut RouteRefs,
) -> Result<BackendTarget, RefError> {
    let group = backend.group.unwrap_or(CORE_GROUP);
    let kind = backend.kind.unwrap_or("Service");
    let is_service = group == CORE_GROUP && kind == "Service";
    let is_pool = group == INFERENCE_API_GROUP && kind == "InferencePool";
    if !is_service && !is_pool {
        return Err((
            reasons::INVALID_KIND,
            format!("backend kind {group}/{kind} is not supported"),
        ));
    }
    let target_ns = backend.namespace.unwrap_or(namespace);
    if !grants.is_allowed(
        (GATEWAY_API_GROUP, "HTTPRoute", namespace),
        (group, kind, target_ns, backend.name),
    ) {
        return Err((
            reasons::REF_NOT_PERMITTED,
            format!(
                "backend {target_ns}/{} is in another namespace without a matching ReferenceGrant",
                backend.name
            ),
        ));
    }
    if is_service {
        let port = backend
            .port
            .and_then(|p| u16::try_from(p).ok())
            .filter(|p| *p != 0);
        let Some(port) = port else {
            return Err((
                reasons::BACKEND_NOT_FOUND,
                format!("Service {} needs a valid port", backend.name),
            ));
        };
        if register_traffic {
            out.backends.insert((
                CORE_GROUP.to_owned(),
                "Service".to_owned(),
                target_ns.to_owned(),
                backend.name.to_owned(),
            ));
        }
        return Ok(BackendTarget::Service {
            namespace: target_ns.to_owned(),
            name: backend.name.to_owned(),
            port,
            filters,
        });
    }
    let key = ObjectKey::new(target_ns, backend.name);
    match pools.get(&key) {
        None => Err((
            reasons::BACKEND_NOT_FOUND,
            format!("InferencePool {key} does not exist"),
        )),
        Some((plan, _)) => {
            if register_traffic {
                out.pools.insert(key.clone());
            }
            match plan {
                PoolPlan::Native(pool) => {
                    if register_traffic {
                        out.backends.insert((
                            INFERENCE_API_GROUP.to_owned(),
                            "InferencePool".to_owned(),
                            key.namespace.clone(),
                            key.name.clone(),
                        ));
                    }
                    Ok(BackendTarget::InferencePool {
                        namespace: key.namespace,
                        name: key.name,
                        app_protocol: pool.app_protocol,
                        filters,
                    })
                }
                PoolPlan::Rejected { reason, message } => {
                    Err((reason, format!("InferencePool {key}: {message}")))
                }
            }
        }
    }
}

/// Compile the rules of a route and resolve its backends. Every rule is
/// compiled even after one fails so the references of all are reported.
fn compile_route(
    route: &HTTPRoute,
    key: &ObjectKey,
    ctx: &RouteContext<'_>,
) -> (Result<Rules, RuleError>, RouteRefs) {
    let mut out = RouteRefs::default();
    let mut rules = Vec::new();
    let mut result = Ok(());
    for (rule_index, r) in route.spec.rules.iter().flatten().enumerate() {
        let mut backends = Vec::new();
        for backend in r.backend_refs.iter().flatten() {
            let weight = backend.weight.unwrap_or(1);
            if !(0..=MAX_WEIGHT).contains(&weight) {
                result = result.and_then(|()| {
                    Err(RuleError::Invalid {
                        what: "weight",
                        value: weight.to_string(),
                    })
                });
                continue;
            }
            let filters = match rule::compile_backend_filters(backend.filters.as_deref()) {
                Ok(f) => Arc::from(f),
                Err(e) => {
                    result = result.and(Err(e));
                    continue;
                }
            };
            let target = match resolve_backend(
                BackendRefView::from(backend),
                &key.namespace,
                ctx.pools,
                ctx.grants,
                filters,
                weight > 0,
                &mut out,
            ) {
                Ok(target) => Some(target),
                Err(e) => {
                    out.unresolved.get_or_insert(e);
                    None
                }
            };
            backends.push(WeightedBackend {
                weight: weight.unsigned_abs(),
                target,
            });
        }
        // Resolve mirror targets up front, like `backendRefs`, so a missing
        // or unauthorized mirror shows in `ResolvedRefs` even when the rule
        // fails for another reason.
        let mirrors: Vec<_> = r
            .filters
            .iter()
            .flatten()
            .filter(|f| f.type_ == HTTPRouteFilterType::RequestMirror)
            .filter_map(|f| f.request_mirror.as_ref())
            .map(|mirror| {
                let receives_traffic = mirror.percent != Some(0)
                    && mirror.fraction.as_ref().is_none_or(|f| f.numerator != 0);
                let target = match resolve_backend(
                    BackendRefView::from(&mirror.backend_ref),
                    &key.namespace,
                    ctx.pools,
                    ctx.grants,
                    Arc::from(Vec::new()),
                    receives_traffic,
                    &mut out,
                ) {
                    Ok(target) => Some(target),
                    Err(e) => {
                        out.unresolved.get_or_insert(e);
                        None
                    }
                };
                (mirror, target)
            })
            .collect();
        let compiled = (|| {
            let matchers = rule::compile_matches(r.matches.as_deref())?;
            let filters = rule::compile_rule_filters(r.filters.as_deref(), |mirror| {
                mirrors
                    .iter()
                    .find(|(m, _)| std::ptr::eq(*m, mirror))
                    .and_then(|(_, target)| target.clone())
            })?;
            let has_redirect = filters
                .iter()
                .any(|f| matches!(f, RouteFilter::RequestRedirect(_)));
            if has_redirect && r.backend_refs.as_ref().is_some_and(|b| !b.is_empty()) {
                return Err(RuleError::IncompatibleFilters(
                    "RequestRedirect with backendRefs".to_owned(),
                ));
            }
            rule::check_prefix_replacement(&matchers, &filters)?;
            let timeouts = rule::compile_timeouts(r.timeouts.as_ref())?;
            let retry = rule::compile_retry(r.retry.as_ref())?;
            Ok::<_, RuleError>((matchers, filters, timeouts, retry))
        })();
        match compiled {
            Ok((matchers, filters, timeouts, retry)) => rules.push((
                Arc::new(CompiledRule {
                    route: key.clone(),
                    route_created: route.metadata.creation_timestamp.clone(),
                    rule_index,
                    rule_name: r.name.clone(),
                    filters,
                    backends: WeightedBackends::new(backends),
                    timeouts,
                    retry,
                }),
                matchers,
            )),
            Err(e) => result = result.and(Err(e)),
        }
    }
    (result.map(|()| rules), out)
}

fn selector_matches(selector: &LabelSelector, labels: &BTreeMap<String, String>) -> bool {
    let labels_ok = selector
        .match_labels
        .iter()
        .flatten()
        .all(|(k, v)| labels.get(k) == Some(v));
    let expressions_ok = selector.match_expressions.iter().flatten().all(|e| {
        let values = e.values.as_deref().unwrap_or_default();
        match e.operator.as_str() {
            "In" => labels.get(&e.key).is_some_and(|v| values.contains(v)),
            "NotIn" => labels.get(&e.key).is_none_or(|v| !values.contains(v)),
            "Exists" => labels.contains_key(&e.key),
            "DoesNotExist" => !labels.contains_key(&e.key),
            _ => false,
        }
    });
    labels_ok && expressions_ok
}

fn namespace_allowed(
    from: &AllowedFrom,
    route_ns: &str,
    gateway_ns: &str,
    labels: &BTreeMap<String, BTreeMap<String, String>>,
) -> bool {
    match from {
        AllowedFrom::All => true,
        AllowedFrom::Same => route_ns == gateway_ns,
        AllowedFrom::Selector(selector) => labels
            .get(route_ns)
            .is_some_and(|l| selector_matches(selector, l)),
        AllowedFrom::None => false,
    }
}

/// Resolve a Gateway parent reference (`group`, `kind`, `namespace`, `name`)
/// against the referrer's namespace when it names a Gateway.
pub(crate) fn gateway_parent_key(
    group: Option<&str>,
    kind: Option<&str>,
    namespace: Option<&str>,
    name: &str,
    default_namespace: &str,
) -> Option<ObjectKey> {
    let group = group.unwrap_or(GATEWAY_API_GROUP);
    let kind = kind.unwrap_or("Gateway");
    (group == GATEWAY_API_GROUP && kind == "Gateway")
        .then(|| ObjectKey::new(namespace.unwrap_or(default_namespace), name))
}

/// The Gateway a parent reference names, when it names a Gateway.
fn parent_gateway(parent: &ParentReference, route_ns: &str) -> Option<ObjectKey> {
    gateway_parent_key(
        parent.group.as_deref(),
        parent.kind.as_deref(),
        parent.namespace.as_deref(),
        &parent.name,
        route_ns,
    )
}

/// Attach a route to the listeners of this controller's Gateways that take
/// it. Returns the route's status entries for those Gateways, or `None`
/// when it names none of them.
pub(crate) fn attach_route(
    route: &HTTPRoute,
    ctx: &mut RouteContext<'_>,
) -> Option<Vec<RouteParentStatus>> {
    let namespace = route.namespace().unwrap_or_default();
    let key = ObjectKey::new(&namespace, route.name_any());
    let generation = route.metadata.generation;
    let parents: Vec<(&ParentReference, ObjectKey)> = route
        .spec
        .parent_refs
        .iter()
        .flatten()
        .filter_map(|p| parent_gateway(p, &namespace).map(|g| (p, g)))
        .filter(|(_, g)| ctx.gateways.contains_key(g))
        .collect();
    if parents.is_empty() {
        return None;
    }

    let (rules, compiled) = compile_route(route, &key, &*ctx);
    let now = ctx.now;
    let resolved = match &compiled.unresolved {
        None => condition(
            types::RESOLVED_REFS,
            true,
            reasons::RESOLVED_REFS,
            "",
            generation,
            now,
        ),
        Some((reason, message)) => condition(
            types::RESOLVED_REFS,
            false,
            reason,
            message.as_str(),
            generation,
            now,
        ),
    };
    let route_hostnames = route.spec.hostnames.clone().unwrap_or_default();
    let mut attached: HashSet<(ObjectKey, usize)> = HashSet::new();
    let mut statuses = Vec::new();
    for (parent, gateway_key) in parents {
        let accepted: Condition = match &rules {
            Err(e) => condition(
                types::ACCEPTED,
                false,
                e.reason(),
                e.to_string(),
                generation,
                now,
            ),
            Ok(rules) => {
                let Some(gateway) = ctx.gateways.get_mut(&gateway_key) else {
                    continue;
                };
                match attach_to_gateway(
                    parent,
                    gateway,
                    &namespace,
                    &route_hostnames,
                    rules,
                    ctx.namespace_labels,
                    &mut attached,
                ) {
                    Ok(()) => {
                        for pool in &compiled.pools {
                            ctx.pool_parents
                                .entry(pool.clone())
                                .or_default()
                                .insert(gateway_key.clone());
                        }
                        for backend in &compiled.backends {
                            ctx.backend_gateways
                                .entry(backend.clone())
                                .or_default()
                                .insert(gateway_key.clone());
                            ctx.backend_routes
                                .entry((gateway_key.clone(), backend.clone()))
                                .or_default()
                                .insert(key.clone());
                        }
                        condition(
                            types::ACCEPTED,
                            true,
                            reasons::ACCEPTED,
                            "",
                            generation,
                            now,
                        )
                    }
                    Err((reason, message)) => {
                        condition(types::ACCEPTED, false, reason, message, generation, now)
                    }
                }
            }
        };
        statuses.push(RouteParentStatus {
            parent_ref: parent.clone(),
            controller_name: ctx.controller_name.to_owned(),
            conditions: vec![accepted, resolved.clone()],
        });
    }
    Some(statuses)
}

fn attach_to_gateway(
    parent: &ParentReference,
    gateway: &mut GatewayPlan,
    route_ns: &str,
    route_hostnames: &[String],
    rules: &Rules,
    labels: &BTreeMap<String, BTreeMap<String, String>>,
    attached: &mut HashSet<(ObjectKey, usize)>,
) -> Result<(), RefError> {
    let gateway_ns = gateway.key.namespace.clone();
    let candidates: Vec<usize> = gateway
        .listeners
        .iter()
        .enumerate()
        .filter(|(_, l)| parent.section_name.as_ref().is_none_or(|s| *s == l.name))
        .filter(|(_, l)| parent.port.is_none_or(|p| i32::from(l.port) == p))
        .filter(|(_, l)| l.programmed)
        .map(|(i, _)| i)
        .collect();
    if candidates.is_empty() {
        return Err((
            reasons::NO_MATCHING_PARENT,
            "no programmed listener matches the parent reference".to_owned(),
        ));
    }
    let allowed: Vec<usize> = candidates
        .into_iter()
        .filter(|&i| {
            let l = &gateway.listeners[i];
            l.allows_http_route && namespace_allowed(&l.allowed_from, route_ns, &gateway_ns, labels)
        })
        .collect();
    if allowed.is_empty() {
        return Err((
            reasons::NOT_ALLOWED_BY_LISTENERS,
            "no listener allows the route".to_owned(),
        ));
    }
    let mut any = false;
    for i in allowed {
        let listener = &mut gateway.listeners[i];
        let Some(hostnames) =
            hostname::effective_hostnames(listener.hostname.as_deref(), route_hostnames)
        else {
            continue;
        };
        any = true;
        if !attached.insert((gateway.key.clone(), i)) {
            continue;
        }
        listener.attached_routes += 1;
        for (rule, matchers) in rules {
            for (match_index, matcher) in matchers.iter().enumerate() {
                listener.entries.push(RouteEntry {
                    rule: rule.clone(),
                    match_index,
                    matcher: matcher.clone(),
                    hostnames: hostnames.clone(),
                });
            }
        }
    }
    if any {
        Ok(())
    } else {
        Err((
            reasons::NO_MATCHING_LISTENER_HOSTNAME,
            "no listener hostname matches the route's".to_owned(),
        ))
    }
}
