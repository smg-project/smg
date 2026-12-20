//! The validation of a Gateway and its listeners.
//!
//! Listeners conflict within a Gateway as the Gateway API defines it, and
//! across the Gateways of the controller too, since they share one data
//! plane: on one port, a listener of another Gateway may not use another
//! protocol, nor a hostname that overlaps an older Gateway's listener, so a
//! newer Gateway can neither shadow nor take hostnames from an older one.

use std::{collections::BTreeMap, sync::Arc};

use k8s_openapi::{
    api::core::v1::{ConfigMap, Secret},
    apimachinery::pkg::apis::meta::v1::{Condition, LabelSelector, Time},
};
use kube::ResourceExt;

use super::{
    conditions::{condition, reasons, types},
    reference_grants::ReferenceGrantIndex,
    tls::{
        config_map_ca_bytes, extract_tls_certificate, parse_and_validate_certs,
        CompiledClientValidation, CompiledTlsCertificate,
    },
};
use crate::{
    crds::{
        FrontendTLSConfig, FrontendTLSValidation, Gateway, GatewayStatus, GatewayStatusAddress,
        Listener, ListenerStatus, ObjectReference, RouteGroupKind, SecretObjectReference,
        CORE_GROUP, GATEWAY_API_GROUP,
    },
    matcher::{hostname, ListenerProtocol, ListenerTls, RouteEntry},
    ObjectKey,
};

/// Why a listener conflicts with another, as a reason and message.
pub(crate) type Conflict = Option<(&'static str, String)>;

/// The namespaces a listener admits Routes from.
#[derive(Clone, Debug)]
pub(crate) enum AllowedFrom {
    Same,
    All,
    Selector(LabelSelector),
    /// Fail-closed: admits no Routes (invalid `allowedRoutes.namespaces`).
    None,
}

/// A listener as validated, with the route entries attached to it.
#[derive(Debug)]
pub(crate) struct ListenerPlan {
    pub name: String,
    pub port: u16,
    pub protocol: Option<ListenerProtocol>,
    pub hostname: Option<String>,
    pub tls: Option<ListenerTls>,
    pub allowed_from: AllowedFrom,
    pub allows_http_route: bool,
    pub programmed: bool,
    pub supported_kinds: Vec<RouteGroupKind>,
    pub conditions: Vec<Condition>,
    pub attached_routes: i32,
    pub entries: Vec<RouteEntry>,
}

/// A Gateway as validated.
#[derive(Debug)]
pub(crate) struct GatewayPlan {
    pub key: ObjectKey,
    pub listeners: Vec<ListenerPlan>,
    pub conditions: Vec<Condition>,
    pub backend_client_certificate: Option<ObjectKey>,
    pub backend_client_certificate_error: Option<String>,
}

impl GatewayPlan {
    /// The status of the Gateway once routes are attached.
    pub fn status(&self, addresses: &[GatewayStatusAddress]) -> GatewayStatus {
        let listeners = self
            .listeners
            .iter()
            .map(|l| ListenerStatus {
                name: l.name.clone(),
                supported_kinds: l.supported_kinds.clone(),
                attached_routes: l.attached_routes,
                conditions: l.conditions.clone(),
            })
            .collect();
        let has_programmed = self.listeners.iter().any(|l| l.programmed);
        GatewayStatus {
            addresses: (has_programmed && !addresses.is_empty()).then(|| addresses.to_vec()),
            conditions: Some(self.conditions.clone()),
            listeners: Some(listeners),
            attached_listener_sets: None,
        }
    }
}

/// Build a rejected `GatewayPlan` for a Gateway owned by SMG whose GatewayClass
/// is not accepted (for example, because the class sets unsupported
/// `parametersRef`). Keeping the plan in `gateways` with every listener
/// unprogrammed ensures routes targeting it receive `Accepted=False` status
/// updates instead of retaining stale `Accepted=True` entries.
pub(crate) fn reject_gateway(
    gateway: &Gateway,
    reason: &'static str,
    message: &str,
    now: &Time,
) -> GatewayPlan {
    let namespace = gateway.namespace().unwrap_or_default();
    let key = ObjectKey::new(&namespace, gateway.name_any());
    let generation = gateway.metadata.generation;
    let listeners = gateway
        .spec
        .listeners
        .iter()
        .map(|l| ListenerPlan {
            name: l.name.clone(),
            port: u16::try_from(l.port).unwrap_or_default(),
            protocol: None,
            hostname: l.hostname.as_deref().map(str::to_ascii_lowercase),
            tls: None,
            allowed_from: AllowedFrom::None,
            allows_http_route: false,
            programmed: false,
            supported_kinds: Vec::new(),
            conditions: vec![
                condition(types::ACCEPTED, false, reason, message, generation, now),
                condition(
                    types::PROGRAMMED,
                    false,
                    reasons::INVALID,
                    "the listener is not programmed",
                    generation,
                    now,
                ),
            ],
            attached_routes: 0,
            entries: Vec::new(),
        })
        .collect();
    GatewayPlan {
        key,
        listeners,
        conditions: vec![
            condition(types::ACCEPTED, false, reason, message, generation, now),
            condition(
                types::PROGRAMMED,
                false,
                reasons::INVALID,
                "no listener is programmed",
                generation,
                now,
            ),
        ],
        backend_client_certificate: None,
        backend_client_certificate_error: None,
    }
}

/// Kubernetes label name / non-empty label value syntax (`[A-Za-z0-9]([-_.A-Za-z0-9]{0,61}[A-Za-z0-9])?`).
fn is_valid_label_segment(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Kubernetes DNS1123 subdomain syntax for a label key prefix (<= 253 bytes,
/// dot-separated lowercase alphanumeric/hyphen labels).
fn is_valid_dns_subdomain(s: &str) -> bool {
    if s.is_empty() || s.len() > 253 {
        return false;
    }
    s.split('.').all(|part| {
        let bytes = part.as_bytes();
        !bytes.is_empty()
            && bytes.len() <= 63
            && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
            && (bytes[bytes.len() - 1].is_ascii_lowercase()
                || bytes[bytes.len() - 1].is_ascii_digit())
            && bytes
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
    })
}

fn is_valid_label_key(key: &str) -> bool {
    match key.split_once('/') {
        Some((prefix, name)) => is_valid_dns_subdomain(prefix) && is_valid_label_segment(name),
        None => is_valid_label_segment(key),
    }
}

fn is_valid_label_value(value: &str) -> bool {
    value.is_empty() || is_valid_label_segment(value)
}

fn validate_label_selector(selector: &LabelSelector) -> Result<(), String> {
    for (key, value) in selector.match_labels.iter().flatten() {
        if !is_valid_label_key(key) {
            return Err(format!(
                "allowedRoutes.namespaces.selector matchLabels key '{key}' is not a valid Kubernetes label key"
            ));
        }
        if !is_valid_label_value(value) {
            return Err(format!(
                "allowedRoutes.namespaces.selector matchLabels value '{value}' for key '{key}' is not a valid Kubernetes label value"
            ));
        }
    }
    for expr in selector.match_expressions.iter().flatten() {
        if !is_valid_label_key(&expr.key) {
            return Err(format!(
                "allowedRoutes.namespaces.selector expression key '{}' is not a valid Kubernetes label key",
                expr.key
            ));
        }
        let values = expr.values.as_deref().unwrap_or_default();
        match expr.operator.as_str() {
            "In" | "NotIn" => {
                if values.is_empty() {
                    return Err(format!(
                        "allowedRoutes.namespaces.selector {} expression for key '{}' requires non-empty values",
                        expr.operator, expr.key
                    ));
                }
                for value in values {
                    if !is_valid_label_value(value) {
                        return Err(format!(
                            "allowedRoutes.namespaces.selector {} expression value '{value}' for key '{}' is not a valid Kubernetes label value",
                            expr.operator, expr.key
                        ));
                    }
                }
            }
            "Exists" | "DoesNotExist" => {
                if !values.is_empty() {
                    return Err(format!(
                        "allowedRoutes.namespaces.selector {} expression for key '{}' must not specify values",
                        expr.operator, expr.key
                    ));
                }
            }
            other => {
                return Err(format!(
                    "allowedRoutes.namespaces.selector operator '{other}' is not supported"
                ));
            }
        }
    }
    Ok(())
}

fn http_route_kind() -> RouteGroupKind {
    RouteGroupKind {
        group: Some(GATEWAY_API_GROUP.to_owned()),
        kind: "HTTPRoute".to_owned(),
    }
}

/// Context for validating and resolving Secret and CA ConfigMap references on a Gateway.
pub(crate) struct SecretContext<'a> {
    pub grants: &'a ReferenceGrantIndex,
    pub secrets: &'a BTreeMap<ObjectKey, Arc<Secret>>,
    pub require_secret_objects: bool,
    pub config_maps: &'a BTreeMap<ObjectKey, Arc<ConfigMap>>,
    pub config_maps_watched: bool,
    pub resolved_certs: &'a mut BTreeMap<ObjectKey, CompiledTlsCertificate>,
}

/// Why a Secret reference cannot be used, as a reason and message, or the
/// referenced Secret.
fn resolve_secret(
    reference: &SecretObjectReference,
    namespace: &str,
    ctx: &mut SecretContext<'_>,
    invalid_reason: &'static str,
) -> Result<ObjectKey, (&'static str, String)> {
    let group = reference.group.as_deref().unwrap_or(CORE_GROUP);
    let kind = reference.kind.as_deref().unwrap_or("Secret");
    if group != CORE_GROUP || kind != "Secret" {
        return Err((
            invalid_reason,
            format!("{group}/{kind} {} is not a Secret", reference.name),
        ));
    }
    let target_ns = reference.namespace.as_deref().unwrap_or(namespace);
    if !ctx.grants.is_allowed(
        (GATEWAY_API_GROUP, "Gateway", namespace),
        (CORE_GROUP, "Secret", target_ns, &reference.name),
    ) {
        return Err((
            reasons::REF_NOT_PERMITTED,
            format!(
                "Secret {target_ns}/{} is in another namespace without a matching ReferenceGrant",
                reference.name
            ),
        ));
    }
    let key = ObjectKey::new(target_ns, &reference.name);
    match ctx.secrets.get(&key) {
        Some(secret) => {
            let material =
                extract_tls_certificate(secret, &key).map_err(|msg| (invalid_reason, msg))?;
            ctx.resolved_certs.insert(key.clone(), material);
        }
        None if ctx.require_secret_objects => {
            return Err((invalid_reason, format!("Secret {key} does not exist")));
        }
        None => {}
    }
    Ok(key)
}

struct ListenerCheck {
    accepted: Result<(), (&'static str, String)>,
    resolved: Result<(), (&'static str, String)>,
}

/// Resolve a frontend client-CA `ObjectReference` (`Gateway.spec.tls.frontend`,
/// GEP-91) to its validated PEM bytes.
fn resolve_frontend_ca_ref(
    reference: &ObjectReference,
    namespace: &str,
    ctx: &SecretContext<'_>,
) -> Result<Vec<u8>, (&'static str, String)> {
    if reference.group != CORE_GROUP || reference.kind != "ConfigMap" {
        return Err((
            reasons::INVALID_CA_CERTIFICATE_KIND,
            format!(
                "frontend CA certificate ref {}/{} {} must be a core ConfigMap",
                reference.group, reference.kind, reference.name
            ),
        ));
    }
    if reference.name.is_empty() {
        return Err((
            reasons::INVALID_CA_CERTIFICATE_REF,
            "frontend CA certificate ref name must not be empty".to_owned(),
        ));
    }
    let target_ns = reference.namespace.as_deref().unwrap_or(namespace);
    if !ctx.grants.is_allowed(
        (GATEWAY_API_GROUP, "Gateway", namespace),
        (CORE_GROUP, "ConfigMap", target_ns, &reference.name),
    ) {
        return Err((
            reasons::REF_NOT_PERMITTED,
            format!(
                "ConfigMap {target_ns}/{} is in another namespace without a matching ReferenceGrant",
                reference.name
            ),
        ));
    }
    let key = ObjectKey::new(target_ns, &reference.name);
    match ctx.config_maps.get(&key) {
        Some(cm) => {
            let Some(pem) = config_map_ca_bytes(cm) else {
                return Err((
                    reasons::INVALID_CA_CERTIFICATE_REF,
                    format!("ConfigMap {key} is missing non-empty ca.crt"),
                ));
            };
            parse_and_validate_certs(&pem).map_err(|e| {
                (
                    reasons::INVALID_CA_CERTIFICATE_REF,
                    format!("ConfigMap {key} ca.crt is malformed: {e}"),
                )
            })?;
            Ok(pem)
        }
        None if !ctx.config_maps_watched => Err((
            reasons::INVALID_CA_CERTIFICATE_REF,
            format!("ConfigMap {key} cannot be resolved: the gateway does not watch ConfigMaps"),
        )),
        None => Err((
            reasons::INVALID_CA_CERTIFICATE_REF,
            format!("ConfigMap {key} does not exist"),
        )),
    }
}

/// Select the effective `FrontendTLSValidation` for an HTTPS listener on
/// `port`: `perPort[port]` overrides `default`.
fn effective_frontend_validation(
    frontend: Option<&FrontendTLSConfig>,
    port: u16,
) -> Result<Option<&FrontendTLSValidation>, (&'static str, String)> {
    let Some(frontend) = frontend else {
        return Ok(None);
    };
    let mut matched = frontend
        .per_port
        .iter()
        .filter(|entry| u16::try_from(entry.port) == Ok(port));
    if let Some(first) = matched.next() {
        if matched.next().is_some() {
            return Err((
                reasons::INVALID,
                format!("duplicate spec.tls.frontend.perPort entries for port {port}"),
            ));
        }
        return Ok(first.tls.validation.as_ref());
    }
    Ok(frontend.default.validation.as_ref())
}

fn plan_listener(
    listener: &Listener,
    namespace: &str,
    frontend: Option<&FrontendTLSConfig>,
    secrets: &mut SecretContext<'_>,
) -> (ListenerPlan, ListenerCheck) {
    let port = u16::try_from(listener.port).ok().filter(|p| *p != 0);
    let protocol = match listener.protocol.as_str() {
        "HTTP" => Some(ListenerProtocol::Http),
        "HTTPS" => Some(ListenerProtocol::Https),
        _ => None,
    };
    let mut accepted = Ok(());
    let mut route_kinds_err: Option<(&'static str, String)> = None;
    let mut cert_resolved = Ok(());
    if port.is_none() {
        accepted = Err((
            reasons::PORT_UNAVAILABLE,
            format!("port {} is out of range", listener.port),
        ));
    } else if protocol.is_none() {
        accepted = Err((
            reasons::UNSUPPORTED_PROTOCOL,
            format!("protocol {} is not supported", listener.protocol),
        ));
    }

    let allowed = listener.allowed_routes.as_ref();
    let supported_kinds = match allowed.and_then(|a| a.kinds.as_deref()) {
        None | Some([]) if protocol.is_some() => vec![http_route_kind()],
        None | Some([]) => Vec::new(),
        Some(kinds) => {
            let (ok, bad): (Vec<_>, Vec<_>) = kinds.iter().partition(|k| {
                k.kind == "HTTPRoute"
                    && k.group.as_deref().unwrap_or(GATEWAY_API_GROUP) == GATEWAY_API_GROUP
            });
            if let Some(kind) = bad.first() {
                route_kinds_err = Some((
                    reasons::INVALID_ROUTE_KINDS,
                    format!("route kind {} is not supported", kind.kind),
                ));
            }
            if ok.is_empty() || protocol.is_none() {
                Vec::new()
            } else {
                vec![http_route_kind()]
            }
        }
    };
    let allowed_from = match allowed.and_then(|a| a.namespaces.as_ref()) {
        None => AllowedFrom::Same,
        Some(ns) => match (ns.from.as_deref(), ns.selector.as_ref()) {
            (None | Some("Same"), _) => AllowedFrom::Same,
            (Some("All"), _) => AllowedFrom::All,
            (Some("Selector"), Some(selector)) => match validate_label_selector(selector) {
                Ok(()) => AllowedFrom::Selector(selector.clone()),
                Err(msg) => {
                    if accepted.is_ok() {
                        accepted = Err((reasons::INVALID, msg));
                    }
                    AllowedFrom::None
                }
            },
            (Some("Selector"), None) => {
                if accepted.is_ok() {
                    accepted = Err((
                        reasons::INVALID,
                        "allowedRoutes.namespaces.selector is required when from is Selector"
                            .to_owned(),
                    ));
                }
                AllowedFrom::None
            }
            (Some(other), _) => {
                if accepted.is_ok() {
                    accepted = Err((
                        reasons::INVALID,
                        format!("allowedRoutes.namespaces.from {other} is not supported"),
                    ));
                }
                AllowedFrom::None
            }
        },
    };

    let frontend_validation = if protocol == Some(ListenerProtocol::Https) && accepted.is_ok() {
        match port.map(|p| effective_frontend_validation(frontend, p)) {
            Some(Ok(Some(validation))) => match validation.mode.as_deref() {
                None | Some("AllowValidOnly") => Some(validation),
                Some(mode) => {
                    accepted = Err((
                        reasons::UNSUPPORTED_VALUE,
                        format!("frontend TLS validation mode {mode} is not supported"),
                    ));
                    None
                }
            },
            Some(Ok(None)) | None => None,
            Some(Err(err)) => {
                accepted = Err(err);
                None
            }
        }
    } else {
        None
    };

    let mut tls = None;
    if protocol == Some(ListenerProtocol::Https) && accepted.is_ok() {
        let config = listener.tls.as_ref();
        match config
            .and_then(|c| c.mode.as_deref())
            .unwrap_or("Terminate")
        {
            "Terminate" => {
                let refs = config
                    .and_then(|c| c.certificate_refs.as_deref())
                    .unwrap_or_default();
                if refs.is_empty() {
                    cert_resolved = Err((
                        reasons::INVALID_CERTIFICATE_REF,
                        "an HTTPS listener needs a certificate".to_owned(),
                    ));
                }
                let mut certificate_refs = Vec::new();
                for reference in refs {
                    match resolve_secret(
                        reference,
                        namespace,
                        secrets,
                        reasons::INVALID_CERTIFICATE_REF,
                    ) {
                        Ok(key) => certificate_refs.push(key),
                        Err(e) => {
                            cert_resolved = Err(e);
                            break;
                        }
                    }
                }
                let mut client_validation = None;
                if let Some(validation) = frontend_validation {
                    if validation.ca_certificate_refs.is_empty() {
                        let msg = "frontend TLS validation requires at least one caCertificateRef"
                            .to_owned();
                        if cert_resolved.is_ok() {
                            cert_resolved = Err((reasons::INVALID_CA_CERTIFICATE_REF, msg.clone()));
                        }
                        accepted = Err((reasons::NO_VALID_CA_CERTIFICATE, msg));
                    } else {
                        let mut ca_pems = Vec::with_capacity(validation.ca_certificate_refs.len());
                        let mut ca_ok = true;
                        let mut first_ca_err: Option<(&'static str, String)> = None;
                        for reference in &validation.ca_certificate_refs {
                            match resolve_frontend_ca_ref(reference, namespace, secrets) {
                                Ok(pem) => ca_pems.push(pem),
                                Err(e) => {
                                    ca_ok = false;
                                    if first_ca_err.is_none() {
                                        first_ca_err = Some(e);
                                    }
                                }
                            }
                        }
                        if ca_ok {
                            client_validation = Some(CompiledClientValidation::new(ca_pems));
                        } else if let Some(err) = first_ca_err {
                            if ca_pems.is_empty() {
                                accepted = Err((reasons::NO_VALID_CA_CERTIFICATE, err.1.clone()));
                            }
                            if cert_resolved.is_ok() {
                                cert_resolved = Err(err);
                            }
                        }
                    }
                }
                tls = Some(ListenerTls {
                    certificate_refs,
                    client_validation,
                });
            }
            mode => {
                accepted = Err((
                    reasons::UNSUPPORTED_PROTOCOL,
                    format!("TLS mode {mode} is not supported for HTTPS"),
                ));
            }
        }
    }

    // `InvalidRouteKinds` on a mixed `allowedRoutes.kinds` list reports
    // `ResolvedRefs=False` while still programming the listener for any valid
    // kinds it supports (`!supported_kinds.is_empty()`). Certificate and TLS
    // errors still block programming.
    let programmed = accepted.is_ok() && cert_resolved.is_ok() && !supported_kinds.is_empty();
    let resolved = cert_resolved.and_then(|()| route_kinds_err.map_or(Ok(()), Err));
    let plan = ListenerPlan {
        name: listener.name.clone(),
        port: port.unwrap_or_default(),
        protocol,
        hostname: listener.hostname.as_deref().map(str::to_ascii_lowercase),
        tls,
        allowed_from,
        allows_http_route: !supported_kinds.is_empty(),
        programmed,
        supported_kinds,
        conditions: Vec::new(),
        attached_routes: 0,
        entries: Vec::new(),
    };
    (plan, ListenerCheck { accepted, resolved })
}

/// Validate a Gateway the controller owns. `external` holds, by listener
/// index, the conflicts with listeners of other Gateways
/// ([`cross_gateway_conflicts`]); a missing entry is no conflict.
pub(crate) fn plan_gateway(
    gateway: &Gateway,
    secrets: &mut SecretContext<'_>,
    now: &Time,
    external: &[Conflict],
) -> GatewayPlan {
    let namespace = gateway.namespace().unwrap_or_default();
    let key = ObjectKey::new(&namespace, gateway.name_any());
    let generation = gateway.metadata.generation;
    let frontend = gateway.spec.tls.as_ref().and_then(|t| t.frontend.as_ref());

    let mut checks = Vec::new();
    let mut listeners = Vec::new();
    for listener in &gateway.spec.listeners {
        let (plan, check) = plan_listener(listener, &namespace, frontend, secrets);
        listeners.push(plan);
        checks.push(check);
    }

    // Conflicts among the listeners that are otherwise valid.
    let mut by_port: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for (i, l) in listeners.iter().enumerate() {
        if checks[i].accepted.is_ok() {
            by_port.entry(l.port).or_default().push(i);
        }
    }
    let mut conflicts: Vec<Conflict> = vec![None; listeners.len()];
    for indexes in by_port.values() {
        let protocols: Vec<_> = indexes.iter().map(|&i| listeners[i].protocol).collect();
        if protocols.windows(2).any(|w| w[0] != w[1]) {
            indexes
                .iter()
                .for_each(|&i| conflicts[i] = Some((reasons::PROTOCOL_CONFLICT, String::new())));
            continue;
        }
        for (a, &i) in indexes.iter().enumerate() {
            for &j in &indexes[a + 1..] {
                if listeners[i].hostname == listeners[j].hostname {
                    conflicts[i] = Some((reasons::HOSTNAME_CONFLICT, String::new()));
                    conflicts[j] = Some((reasons::HOSTNAME_CONFLICT, String::new()));
                }
            }
        }
    }
    for (i, conflict) in conflicts.iter_mut().enumerate() {
        if conflict.is_none() && checks[i].accepted.is_ok() {
            *conflict = external.get(i).cloned().flatten();
        }
    }

    let unsupported_address = gateway
        .spec
        .addresses
        .as_ref()
        .is_some_and(|a| !a.is_empty());
    for (i, listener) in listeners.iter_mut().enumerate() {
        let check = &checks[i];
        if conflicts[i].is_some() || unsupported_address {
            listener.programmed = false;
        }
        let mut conditions = Vec::new();
        conditions.push(match (&check.accepted, &conflicts[i]) {
            (Err((reason, message)), _) => condition(
                types::ACCEPTED,
                false,
                reason,
                message.as_str(),
                generation,
                now,
            ),
            (Ok(()), Some((reason, message))) => condition(
                types::ACCEPTED,
                false,
                reason,
                message.as_str(),
                generation,
                now,
            ),
            (Ok(()), None) => condition(
                types::ACCEPTED,
                true,
                reasons::ACCEPTED,
                "",
                generation,
                now,
            ),
        });
        conditions.push(match &check.resolved {
            Ok(()) => condition(
                types::RESOLVED_REFS,
                true,
                reasons::RESOLVED_REFS,
                "",
                generation,
                now,
            ),
            Err((reason, message)) => condition(
                types::RESOLVED_REFS,
                false,
                reason,
                message.as_str(),
                generation,
                now,
            ),
        });
        conditions.push(match &conflicts[i] {
            Some((reason, message)) => condition(
                types::CONFLICTED,
                true,
                reason,
                message.as_str(),
                generation,
                now,
            ),
            None => condition(
                types::CONFLICTED,
                false,
                reasons::NO_CONFLICTS,
                "",
                generation,
                now,
            ),
        });
        conditions.push(if listener.programmed {
            condition(
                types::PROGRAMMED,
                true,
                reasons::PROGRAMMED,
                "",
                generation,
                now,
            )
        } else {
            condition(
                types::PROGRAMMED,
                false,
                reasons::INVALID,
                "the listener is not programmed",
                generation,
                now,
            )
        });
        listener.conditions = conditions;
    }

    let mut conditions = Vec::new();
    let valid = checks
        .iter()
        .enumerate()
        .filter(|(i, c)| c.accepted.is_ok() && conflicts[*i].is_none())
        .count();
    conditions.push(if unsupported_address {
        condition(
            types::ACCEPTED,
            false,
            reasons::UNSUPPORTED_ADDRESS,
            "spec.addresses is not supported",
            generation,
            now,
        )
    } else if valid == 0 {
        condition(
            types::ACCEPTED,
            false,
            reasons::LISTENERS_NOT_VALID,
            "no listener is valid",
            generation,
            now,
        )
    } else if valid < checks.len() {
        condition(
            types::ACCEPTED,
            true,
            reasons::LISTENERS_NOT_VALID,
            "some listeners are not valid",
            generation,
            now,
        )
    } else {
        condition(
            types::ACCEPTED,
            true,
            reasons::ACCEPTED,
            "",
            generation,
            now,
        )
    });
    conditions.push(if listeners.iter().any(|l| l.programmed) {
        condition(
            types::PROGRAMMED,
            true,
            reasons::PROGRAMMED,
            "",
            generation,
            now,
        )
    } else {
        condition(
            types::PROGRAMMED,
            false,
            reasons::INVALID,
            "no listener is programmed",
            generation,
            now,
        )
    });

    let client_ref = gateway
        .spec
        .tls
        .as_ref()
        .and_then(|t| t.backend.as_ref())
        .and_then(|b| b.client_certificate_ref.as_ref());
    let mut backend_client_certificate = None;
    let mut backend_client_certificate_error = None;
    if let Some(reference) = client_ref {
        match resolve_secret(
            reference,
            &namespace,
            secrets,
            reasons::INVALID_CLIENT_CERTIFICATE_REF,
        ) {
            Ok(key) => {
                backend_client_certificate = Some(key);
                conditions.push(condition(
                    types::RESOLVED_REFS,
                    true,
                    reasons::RESOLVED_REFS,
                    "",
                    generation,
                    now,
                ));
            }
            Err((reason, message)) => {
                backend_client_certificate_error = Some(message.clone());
                conditions.push(condition(
                    types::RESOLVED_REFS,
                    false,
                    reason,
                    message,
                    generation,
                    now,
                ));
            }
        }
    }

    GatewayPlan {
        key,
        listeners,
        conditions,
        backend_client_certificate,
        backend_client_certificate_error,
    }
}

/// The conflicts of each Gateway's listeners with the listeners of other
/// Gateways, by Gateway and listener index. `plans` are the Gateways as
/// planned without them, oldest first: a programmed listener claims its port,
/// protocol and hostname, and a later Gateway's listener on that port
/// conflicts when its protocol or its TLS client validation differs
/// (`ProtocolConflict`) or its hostname overlaps the claimed one
/// (`HostnameConflict`). Listeners of one Gateway never conflict here;
/// [`plan_gateway`] checks those.
pub(crate) fn cross_gateway_conflicts(
    plans: &[&GatewayPlan],
) -> BTreeMap<ObjectKey, Vec<Conflict>> {
    struct Claim<'a> {
        gateway: &'a ObjectKey,
        listener: &'a ListenerPlan,
    }
    let overlap = |a: Option<&str>, b: Option<&str>| match (a, b) {
        (Some(a), Some(b)) => hostname::intersect(a, b).is_some(),
        _ => true,
    };
    let mut claims: BTreeMap<u16, Vec<Claim<'_>>> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for plan in plans {
        let mut conflicts: Vec<Conflict> = vec![None; plan.listeners.len()];
        for (i, listener) in plan.listeners.iter().enumerate() {
            if !listener.programmed {
                continue;
            }
            let claimed = claims.entry(listener.port).or_default();
            let conflict = claimed
                .iter()
                .filter(|c| c.gateway != &plan.key)
                .find_map(|c| {
                    let reason = if c.listener.protocol != listener.protocol
                        || c.listener
                            .tls
                            .as_ref()
                            .and_then(|t| t.client_validation.as_ref())
                            != listener
                                .tls
                                .as_ref()
                                .and_then(|t| t.client_validation.as_ref())
                    {
                        reasons::PROTOCOL_CONFLICT
                    } else if overlap(c.listener.hostname.as_deref(), listener.hostname.as_deref())
                    {
                        reasons::HOSTNAME_CONFLICT
                    } else {
                        return None;
                    };
                    Some((
                        reason,
                        format!(
                            "port {} is already served by listener {} of Gateway {}",
                            listener.port, c.listener.name, c.gateway
                        ),
                    ))
                });
            match conflict {
                Some(conflict) => conflicts[i] = Some(conflict),
                None => claimed.push(Claim {
                    gateway: &plan.key,
                    listener,
                }),
            }
        }
        if conflicts.iter().any(Option::is_some) {
            out.insert(plan.key.clone(), conflicts);
        }
    }
    out
}
