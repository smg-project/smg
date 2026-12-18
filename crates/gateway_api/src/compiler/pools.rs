//! The validation of InferencePools and the endpoint picker rules.

use std::collections::{BTreeMap, BTreeSet};

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{LabelSelector, Time};
use kube::ResourceExt;

use super::{
    conditions::{condition, reasons, types},
    SelfEndpointPicker,
};
use crate::{
    crds::{
        EndpointPickerRef, InferencePool, InferencePoolParentReference, InferencePoolParentStatus,
        APP_PROTOCOL_H2C, APP_PROTOCOL_HTTP, CORE_GROUP, GATEWAY_API_GROUP,
    },
    matcher::AppProtocol,
    ObjectKey,
};

/// The most target ports a pool may list.
const MAX_TARGET_PORTS: usize = 8;

/// A pool the gateway serves by picking among its endpoints itself.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledInferencePool {
    /// The pool.
    pub key: ObjectKey,
    /// The Pods of the pool, in its namespace.
    pub selector: LabelSelector,
    /// The ports of the model servers, in the order the pool lists them.
    pub target_ports: Vec<u16>,
    /// The protocol of the pool's endpoints.
    pub app_protocol: AppProtocol,
    /// The Gateways of this controller whose accepted routes send traffic
    /// to the pool.
    pub referenced_by: BTreeSet<ObjectKey>,
}

/// The outcome of validating a pool.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum PoolPlan {
    Native(CompiledInferencePool),
    Rejected {
        reason: &'static str,
        message: String,
    },
}

/// Whether a pool's endpoint picker reference names the gateway itself. The
/// reference is always in the pool's own namespace.
fn is_self(reference: &EndpointPickerRef, pool_namespace: &str, own: &SelfEndpointPicker) -> bool {
    let group = reference.group.as_deref().unwrap_or(CORE_GROUP);
    let kind = reference.kind.as_deref().unwrap_or("Service");
    group == CORE_GROUP
        && kind == "Service"
        && reference.name == own.name
        && own
            .namespace
            .as_deref()
            .is_none_or(|ns| ns == pool_namespace)
        && match (own.port, reference.port) {
            (Some(want), Some(got)) => want == got.number,
            _ => true,
        }
}

fn plan_pool(pool: &InferencePool, own: Option<&SelfEndpointPicker>) -> PoolPlan {
    let namespace = pool.namespace().unwrap_or_default();
    let key = ObjectKey::new(&namespace, pool.name_any());
    let rejected = |reason, message: String| PoolPlan::Rejected { reason, message };

    if let Some(reference) = &pool.spec.endpoint_picker_ref {
        if !own.is_some_and(|own| is_self(reference, &namespace, own)) {
            return rejected(
                reasons::UNSUPPORTED_ENDPOINT_PICKER,
                format!(
                    "external endpoint picker {} is not supported; reference the configured SMG Service (GAIE v1.5) or omit endpointPickerRef (GAIE v1.6+)",
                    reference.name
                ),
            );
        }
    }

    let spec = &pool.spec;
    let app_protocol = match spec.app_protocol.as_deref().unwrap_or(APP_PROTOCOL_HTTP) {
        APP_PROTOCOL_HTTP => AppProtocol::Http,
        APP_PROTOCOL_H2C => AppProtocol::H2c,
        other => {
            return rejected(
                reasons::NOT_SUPPORTED_BY_PARENT,
                format!("appProtocol {other} is not supported"),
            )
        }
    };
    let mut target_ports: Vec<u16> = Vec::new();
    for port in &spec.target_ports {
        if port.number == 0 || target_ports.contains(&port.number) {
            return rejected(
                reasons::NOT_SUPPORTED_BY_PARENT,
                format!("target port {} is invalid", port.number),
            );
        }
        target_ports.push(port.number);
    }
    if target_ports.is_empty() || target_ports.len() > MAX_TARGET_PORTS {
        return rejected(
            reasons::NOT_SUPPORTED_BY_PARENT,
            "a pool lists one to eight target ports".to_owned(),
        );
    }
    let selects = spec
        .selector
        .match_labels
        .as_ref()
        .is_some_and(|l| !l.is_empty())
        || spec
            .selector
            .match_expressions
            .as_ref()
            .is_some_and(|e| !e.is_empty());
    if !selects {
        return rejected(
            reasons::NOT_SUPPORTED_BY_PARENT,
            "the selector selects every Pod".to_owned(),
        );
    }

    PoolPlan::Native(CompiledInferencePool {
        key,
        selector: spec.selector.clone(),
        target_ports,
        app_protocol,
        referenced_by: BTreeSet::new(),
    })
}

/// Validate every pool.
pub(crate) fn plan_pools(
    pools: &[std::sync::Arc<InferencePool>],
    own: Option<&SelfEndpointPicker>,
) -> BTreeMap<ObjectKey, (PoolPlan, Option<i64>)> {
    pools
        .iter()
        .map(|pool| {
            let key = ObjectKey::new(pool.namespace().unwrap_or_default(), pool.name_any());
            (key, (plan_pool(pool, own), pool.metadata.generation))
        })
        .collect()
}

/// Maximum parent status entries allowed on an `InferencePool` status (Gateway API CRD `maxItems: 32`).
const MAX_POOL_STATUS_PARENTS: usize = 32;

/// The status entries of a pool for the Gateways that route to it.
pub(crate) fn pool_parent_statuses(
    plan: &PoolPlan,
    generation: Option<i64>,
    parents: &BTreeSet<ObjectKey>,
    controller_name: &str,
    now: &Time,
) -> Vec<InferencePoolParentStatus> {
    parents
        .iter()
        .take(MAX_POOL_STATUS_PARENTS)
        .map(|gateway| {
            let conditions = match plan {
                PoolPlan::Native(_) => vec![
                    condition(
                        types::ACCEPTED,
                        true,
                        reasons::ACCEPTED,
                        "",
                        generation,
                        now,
                    ),
                    condition(
                        types::RESOLVED_REFS,
                        true,
                        reasons::RESOLVED_REFS,
                        "",
                        generation,
                        now,
                    ),
                ],
                PoolPlan::Rejected { reason, message } => {
                    let resolved = if *reason == reasons::UNSUPPORTED_ENDPOINT_PICKER {
                        condition(
                            types::RESOLVED_REFS,
                            false,
                            reason,
                            message.as_str(),
                            generation,
                            now,
                        )
                    } else {
                        condition(
                            types::RESOLVED_REFS,
                            true,
                            reasons::RESOLVED_REFS,
                            "",
                            generation,
                            now,
                        )
                    };
                    vec![
                        condition(
                            types::ACCEPTED,
                            false,
                            reason,
                            message.as_str(),
                            generation,
                            now,
                        ),
                        resolved,
                    ]
                }
            };
            InferencePoolParentStatus {
                parent_ref: InferencePoolParentReference {
                    group: Some(GATEWAY_API_GROUP.to_owned()),
                    kind: Some("Gateway".to_owned()),
                    name: gateway.name.clone(),
                    namespace: Some(gateway.namespace.clone()),
                },
                controller_name: Some(controller_name.to_owned()),
                conditions,
            }
        })
        .collect()
}
