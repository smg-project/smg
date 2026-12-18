//! The merge of compiled status into the status an object already has.
//!
//! A condition that did not change keeps its `lastTransitionTime`, so a
//! recompile that finds nothing new writes nothing. Route and pool parent
//! entries owned by other controllers—and, when scoped to a single target
//! Gateway (`--gateway-name`), entries owned by other SMG instances sharing
//! the same `controllerName` for different Gateways—are kept as they are.

use k8s_openapi::apimachinery::pkg::apis::meta::v1::Condition;

use crate::{
    compiler::{gateway_parent_key, MAX_POLICY_STATUS_ANCESTORS},
    crds::{
        GatewayClassStatus, GatewayStatus, HTTPRouteStatus, InferencePoolParentReference,
        InferencePoolParentStatus, InferencePoolStatus, ListenerStatus, ParentReference,
        PolicyAncestorStatus, PolicyStatus, RouteParentStatus,
    },
    ObjectKey,
};

/// Maximum parent status entries allowed on an `InferencePool` status
/// (Gateway API CRD `maxItems: 32`).
const MAX_POOL_STATUS_PARENTS: usize = 32;

/// The desired conditions, each keeping the transition time of the
/// existing condition of its type when its status did not change.
pub fn merge_conditions(existing: &[Condition], desired: &[Condition]) -> Vec<Condition> {
    desired
        .iter()
        .map(|d| match existing.iter().find(|e| e.type_ == d.type_) {
            Some(e) if e.status == d.status => Condition {
                last_transition_time: e.last_transition_time.clone(),
                ..d.clone()
            },
            _ => d.clone(),
        })
        .collect()
}

fn merge_listeners(existing: &[ListenerStatus], desired: &[ListenerStatus]) -> Vec<ListenerStatus> {
    desired
        .iter()
        .map(|d| {
            let old = existing
                .iter()
                .find(|e| e.name == d.name)
                .map_or(&[][..], |e| e.conditions.as_slice());
            ListenerStatus {
                conditions: merge_conditions(old, &d.conditions),
                ..d.clone()
            }
        })
        .collect()
}

/// The status to write to a GatewayClass, or `None` when it already has it.
pub fn gateway_class_status(
    current: Option<&GatewayClassStatus>,
    desired: &GatewayClassStatus,
) -> Option<GatewayClassStatus> {
    let old = current
        .and_then(|c| c.conditions.as_deref())
        .unwrap_or_default();
    // Like `addresses` on a Gateway, an empty desired list does not claim
    // the field: the merge patch omits it, so replacing what the class
    // reports with nothing would re-patch forever.
    let supported_features = if desired.supported_features.is_empty() {
        current
            .map(|c| c.supported_features.clone())
            .unwrap_or_default()
    } else {
        desired.supported_features.clone()
    };
    let merged = GatewayClassStatus {
        conditions: desired
            .conditions
            .as_deref()
            .map(|d| merge_conditions(old, d)),
        supported_features,
    };
    (current != Some(&merged)).then_some(merged)
}

/// The status to write to a Gateway, or `None` when it already has it.
///
/// `status.addresses` is managed only while the controller is configured
/// with addresses (`CompilerConfig::gateway_addresses`): `desired.addresses`
/// then carries them, and they replace whatever the Gateway reports. With
/// none configured, `desired.addresses` is `None` and the addresses the
/// Gateway already reports are kept, on purpose: a controller with no
/// addresses to report does not claim the field, so addresses written by
/// anyone else are left alone, and the merge patch (which omits a `None`
/// field rather than sending `null`) does not re-patch forever against
/// them. The cost is that addresses this controller reported under an
/// earlier configuration stay until removed by hand, e.g. with
/// `kubectl patch --subresource=status`.
pub fn gateway_status(
    current: Option<&GatewayStatus>,
    desired: &GatewayStatus,
) -> Option<GatewayStatus> {
    let old_conditions = current
        .and_then(|c| c.conditions.as_deref())
        .unwrap_or_default();
    let old_listeners = current
        .and_then(|c| c.listeners.as_deref())
        .unwrap_or_default();
    let merged = GatewayStatus {
        addresses: desired
            .addresses
            .clone()
            .or_else(|| current.and_then(|c| c.addresses.clone())),
        conditions: desired
            .conditions
            .as_deref()
            .map(|d| merge_conditions(old_conditions, d)),
        listeners: desired
            .listeners
            .as_deref()
            .map(|d| merge_listeners(old_listeners, d)),
        // The gateway attaches no ListenerSets; it leaves the count as found.
        attached_listener_sets: desired
            .attached_listener_sets
            .or_else(|| current.and_then(|c| c.attached_listener_sets)),
    };
    (current != Some(&merged)).then_some(merged)
}

fn route_parent_gateway(parent: &ParentReference, route_namespace: &str) -> Option<ObjectKey> {
    gateway_parent_key(
        parent.group.as_deref(),
        parent.kind.as_deref(),
        parent.namespace.as_deref(),
        &parent.name,
        route_namespace,
    )
}

fn pool_parent_gateway(
    parent: &InferencePoolParentReference,
    pool_namespace: &str,
) -> Option<ObjectKey> {
    gateway_parent_key(
        parent.group.as_deref(),
        parent.kind.as_deref(),
        parent.namespace.as_deref(),
        &parent.name,
        pool_namespace,
    )
}

/// Update owned entries in `old` in place while keeping every unowned entry
/// (from other controllers or other SMG instances serving different Gateways)
/// untouched in its existing position. Returns `None` when the resulting list
/// equals `old`, preventing multi-controller / multi-instance status patch
/// ping-pong.
fn merge_parent_statuses<T, K>(
    old: &[T],
    desired: &[T],
    max_entries: Option<usize>,
    is_ours: impl Fn(&T) -> bool,
    key_of: impl Fn(&T) -> &K,
    conditions_of: impl Fn(&T) -> &[Condition],
    merge_one: impl Fn(&[Condition], &T) -> T,
) -> (Option<Vec<T>>, Vec<T>)
where
    T: Clone + PartialEq,
    K: Eq + ?Sized,
{
    let ours_merged: Vec<T> = desired
        .iter()
        .map(|d| {
            let previous = old
                .iter()
                .find(|p| is_ours(p) && key_of(p) == key_of(d))
                .map_or(&[][..], &conditions_of);
            merge_one(previous, d)
        })
        .collect();

    let mut used = vec![false; ours_merged.len()];
    let mut parents = Vec::with_capacity(old.len().max(ours_merged.len()));
    for entry in old {
        if !is_ours(entry) {
            parents.push(entry.clone());
            continue;
        }
        if let Some((idx, want)) = ours_merged
            .iter()
            .enumerate()
            .find(|(idx, want)| !used[*idx] && key_of(want) == key_of(entry))
        {
            used[idx] = true;
            parents.push(want.clone());
        }
    }
    for (idx, want) in ours_merged.into_iter().enumerate() {
        if !used[idx] {
            parents.push(want);
        }
    }
    let overflowed = if let Some(limit) = max_entries {
        if parents.len() > limit {
            parents
                .split_off(limit)
                .into_iter()
                .filter(&is_ours)
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let updated = (parents.as_slice() != old).then_some(parents);
    (updated, overflowed)
}

/// The status to write to an HTTPRoute: entries owned by other controllers
/// (and, when `target_gateway` is `Some`, entries written by other SMG
/// instances sharing `controller` for different Gateways) are kept in place,
/// with owned `desired` entries updated in place or appended. `None` when
/// nothing changed.
pub fn http_route_status(
    current: Option<&HTTPRouteStatus>,
    controller: &str,
    route_namespace: &str,
    target_gateway: Option<&ObjectKey>,
    desired: &[RouteParentStatus],
) -> Option<HTTPRouteStatus> {
    let old = current.map_or(&[][..], |c| c.parents.as_slice());
    merge_parent_statuses(
        old,
        desired,
        None,
        |p| {
            p.controller_name == controller
                && target_gateway.is_none_or(|target| {
                    route_parent_gateway(&p.parent_ref, route_namespace).as_ref() == Some(target)
                })
        },
        |p| &p.parent_ref,
        |p| p.conditions.as_slice(),
        |prev, d| RouteParentStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    )
    .0
    .map(|parents| HTTPRouteStatus { parents })
}

/// The status to write to an InferencePool: entries owned by other controllers
/// (and, when `target_gateway` is `Some`, entries written by other SMG
/// instances sharing `controller` for different Gateways) are kept in place,
/// with owned `desired` entries updated in place or appended, capped at 32
/// entries. `None` when nothing changed.
pub fn inference_pool_status(
    current: Option<&InferencePoolStatus>,
    controller: &str,
    pool_namespace: &str,
    target_gateway: Option<&ObjectKey>,
    desired: &[InferencePoolParentStatus],
) -> Option<InferencePoolStatus> {
    let old = current
        .and_then(|c| c.parents.as_deref())
        .unwrap_or_default();
    merge_parent_statuses(
        old,
        desired,
        Some(MAX_POOL_STATUS_PARENTS),
        |p| {
            p.controller_name.as_deref() == Some(controller)
                && target_gateway.is_none_or(|target| {
                    pool_parent_gateway(&p.parent_ref, pool_namespace).as_ref() == Some(target)
                })
        },
        |p| &p.parent_ref,
        |p| p.conditions.as_slice(),
        |prev, d| InferencePoolParentStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    )
    .0
    .map(|parents| InferencePoolStatus {
        parents: Some(parents),
    })
}

/// Result of merging `BackendTLSPolicy` ancestor statuses.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyStatusMerge {
    /// Updated `PolicyStatus` to patch, or `None` when nothing changed.
    pub status: Option<PolicyStatus>,
    /// Owned ancestor references that could not fit within the Gateway API
    /// 16-entry `PolicyStatus.ancestors` limit (for example, because other
    /// controllers already occupy all 16 slots).
    pub overflowed_ancestors: Vec<ParentReference>,
}

/// Merge desired `BackendTLSPolicy` ancestor statuses with existing entries.
///
/// Ancestor entries owned by other controllers—and entries for Gateways outside
/// this controller's ownership scope (`target_gateway`, or `watch_namespace`
/// when namespace-scoped without an explicit Gateway target)—are kept in place.
/// Any owned entry that does not fit within the 16-ancestor API limit is
/// returned in [`PolicyStatusMerge::overflowed_ancestors`] so reconciliation
/// can surface the overflow instead of dropping it silently.
pub fn backend_tls_policy_status(
    current: Option<&PolicyStatus>,
    controller: &str,
    policy_namespace: &str,
    watch_namespace: Option<&str>,
    target_gateway: Option<&ObjectKey>,
    desired: &[PolicyAncestorStatus],
) -> PolicyStatusMerge {
    let old = current.map_or(&[][..], |c| c.ancestors.as_slice());
    let (ancestors, overflowed) = merge_parent_statuses(
        old,
        desired,
        Some(MAX_POLICY_STATUS_ANCESTORS),
        |a| {
            if a.controller_name != controller {
                return false;
            }
            if let Some(target) = target_gateway {
                return route_parent_gateway(&a.ancestor_ref, policy_namespace).as_ref()
                    == Some(target);
            }
            if let Some(watch_ns) = watch_namespace {
                return route_parent_gateway(&a.ancestor_ref, policy_namespace)
                    .is_some_and(|gw| gw.namespace == watch_ns);
            }
            true
        },
        |a| &a.ancestor_ref,
        |a| a.conditions.as_slice(),
        |prev, d| PolicyAncestorStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    );
    PolicyStatusMerge {
        status: ancestors.map(|ancestors| PolicyStatus { ancestors }),
        overflowed_ancestors: overflowed.into_iter().map(|a| a.ancestor_ref).collect(),
    }
}

#[cfg(test)]
mod tests {
    use k8s_openapi::{
        apimachinery::pkg::apis::meta::v1::{Condition, Time},
        jiff::Timestamp,
    };

    use super::*;
    use crate::crds::{
        GatewayStatusAddress, InferencePoolParentReference, ParentReference, SupportedFeature,
    };

    fn at(second: i64) -> Time {
        Time(Timestamp::from_second(second).unwrap())
    }

    fn cond(type_: &str, status: &str, reason: &str, second: i64) -> Condition {
        Condition {
            type_: type_.to_owned(),
            status: status.to_owned(),
            reason: reason.to_owned(),
            message: String::new(),
            observed_generation: Some(1),
            last_transition_time: at(second),
        }
    }

    fn route_parent(
        controller: &str,
        gateway: &str,
        conditions: Vec<Condition>,
    ) -> RouteParentStatus {
        RouteParentStatus {
            parent_ref: ParentReference {
                name: gateway.to_owned(),
                ..Default::default()
            },
            controller_name: controller.to_owned(),
            conditions,
        }
    }

    #[test]
    fn unchanged_conditions_keep_their_transition_time() {
        let existing = [
            cond("Accepted", "True", "Accepted", 10),
            cond("Programmed", "False", "Invalid", 10),
        ];
        let desired = [
            cond("Accepted", "True", "Accepted", 99),
            cond("Programmed", "True", "Programmed", 99),
        ];
        let merged = merge_conditions(&existing, &desired);
        assert_eq!(merged[0].last_transition_time, at(10));
        assert_eq!(merged[1].last_transition_time, at(99));
        assert_eq!(merged[1].reason, "Programmed");
    }

    #[test]
    fn a_recompile_with_nothing_new_writes_nothing() {
        let current = GatewayClassStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 10)]),
            ..Default::default()
        };
        let desired = GatewayClassStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 50)]),
            ..Default::default()
        };
        assert_eq!(gateway_class_status(Some(&current), &desired), None);
        let written = gateway_class_status(None, &desired).unwrap();
        assert_eq!(written.conditions.unwrap()[0].last_transition_time, at(50));

        let gateway = GatewayStatus {
            addresses: None,
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 10)]),
            listeners: Some(vec![ListenerStatus {
                name: "http".to_owned(),
                supported_kinds: Vec::new(),
                attached_routes: 1,
                conditions: vec![cond("Programmed", "True", "Programmed", 10)],
            }]),
            ..Default::default()
        };
        let mut desired = gateway.clone();
        desired.conditions = Some(vec![cond("Accepted", "True", "Accepted", 60)]);
        desired.listeners.as_mut().unwrap()[0].conditions =
            vec![cond("Programmed", "True", "Programmed", 60)];
        assert_eq!(gateway_status(Some(&gateway), &desired), None);
        desired.listeners.as_mut().unwrap()[0].attached_routes = 2;
        let written = gateway_status(Some(&gateway), &desired).unwrap();
        assert_eq!(
            written.listeners.unwrap()[0].conditions[0].last_transition_time,
            at(10)
        );
    }

    #[test]
    fn fields_the_gateway_does_not_manage_are_left_as_found() {
        let current = GatewayClassStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 10)]),
            supported_features: vec![SupportedFeature {
                name: "HTTPRoute".to_owned(),
            }],
        };
        let desired = GatewayClassStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 50)]),
            ..Default::default()
        };
        assert_eq!(gateway_class_status(Some(&current), &desired), None);

        let current = GatewayStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 10)]),
            listeners: Some(Vec::new()),
            attached_listener_sets: Some(2),
            ..Default::default()
        };
        let desired = GatewayStatus {
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 50)]),
            listeners: Some(Vec::new()),
            ..Default::default()
        };
        assert_eq!(gateway_status(Some(&current), &desired), None);
    }

    #[test]
    fn route_entries_of_other_controllers_are_kept() {
        let ours = "smg.ai/gateway-controller";
        let current = HTTPRouteStatus {
            parents: vec![
                route_parent(
                    "example.net/other",
                    "theirs",
                    vec![cond("Accepted", "True", "Accepted", 5)],
                ),
                route_parent(ours, "stale", vec![cond("Accepted", "True", "Accepted", 5)]),
                route_parent(ours, "gw", vec![cond("Accepted", "True", "Accepted", 5)]),
            ],
        };
        let desired = [route_parent(
            ours,
            "gw",
            vec![cond("Accepted", "True", "Accepted", 70)],
        )];
        let written = http_route_status(Some(&current), ours, "ml", None, &desired).unwrap();
        let names: Vec<&str> = written
            .parents
            .iter()
            .map(|p| p.parent_ref.name.as_str())
            .collect();
        assert_eq!(names, vec!["theirs", "gw"]);
        assert_eq!(written.parents[1].conditions[0].last_transition_time, at(5));
        assert_eq!(
            http_route_status(Some(&written), ours, "ml", None, &desired),
            None
        );

        // A route no longer attached loses only this controller's entries.
        let cleared = http_route_status(Some(&written), ours, "ml", None, &[]).unwrap();
        assert_eq!(cleared.parents.len(), 1);
        assert_eq!(http_route_status(None, ours, "ml", None, &[]), None);
    }

    #[test]
    fn pool_entries_of_other_controllers_are_kept() {
        let ours = "smg.ai/gateway-controller";
        let entry = |controller: Option<&str>, gateway: &str| InferencePoolParentStatus {
            parent_ref: InferencePoolParentReference {
                name: gateway.to_owned(),
                ..Default::default()
            },
            controller_name: controller.map(str::to_owned),
            conditions: vec![cond("Accepted", "True", "Accepted", 5)],
        };
        let current = InferencePoolStatus {
            parents: Some(vec![entry(None, "theirs"), entry(Some(ours), "gw")]),
        };
        assert_eq!(
            inference_pool_status(Some(&current), ours, "ml", None, &[entry(Some(ours), "gw")]),
            None
        );
        let written = inference_pool_status(Some(&current), ours, "ml", None, &[]).unwrap();
        assert_eq!(written.parents.unwrap().len(), 1);
        assert_eq!(inference_pool_status(None, ours, "ml", None, &[]), None);
    }

    #[test]
    fn gateway_status_preserves_existing_addresses_when_desired_is_none() {
        let addr = GatewayStatusAddress {
            type_: Some("IPAddress".to_owned()),
            value: "10.0.0.5".to_owned(),
        };
        let current = GatewayStatus {
            addresses: Some(vec![addr.clone()]),
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 10)]),
            listeners: Some(Vec::new()),
            ..Default::default()
        };
        let desired_none = GatewayStatus {
            addresses: None,
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 50)]),
            listeners: Some(Vec::new()),
            ..Default::default()
        };
        assert_eq!(gateway_status(Some(&current), &desired_none), None);

        // When another field changes, existing addresses remain intact.
        let mut desired_changed = desired_none;
        desired_changed.conditions = Some(vec![cond("Accepted", "False", "Invalid", 50)]);
        let written = gateway_status(Some(&current), &desired_changed).unwrap();
        assert_eq!(written.addresses, Some(vec![addr]));

        // Explicit desired addresses replace existing addresses.
        let replacement = GatewayStatusAddress {
            type_: Some("IPAddress".to_owned()),
            value: "10.0.0.9".to_owned(),
        };
        let desired_explicit = GatewayStatus {
            addresses: Some(vec![replacement.clone()]),
            conditions: Some(vec![cond("Accepted", "True", "Accepted", 50)]),
            listeners: Some(Vec::new()),
            ..Default::default()
        };
        let written = gateway_status(Some(&current), &desired_explicit).unwrap();
        assert_eq!(written.addresses, Some(vec![replacement]));
    }

    #[test]
    fn multi_controller_parent_order_does_not_cause_noop_patches() {
        let ours = "smg.ai/gateway-controller";
        let theirs = "example.net/other";

        // HTTPRoute with `[ours, theirs]` order: unchanged -> None, changed -> updated in place.
        let route_current = HTTPRouteStatus {
            parents: vec![
                route_parent(ours, "gw", vec![cond("Accepted", "True", "Accepted", 5)]),
                route_parent(
                    theirs,
                    "other-gw",
                    vec![cond("Accepted", "True", "Accepted", 5)],
                ),
            ],
        };
        let route_desired_same = [route_parent(
            ours,
            "gw",
            vec![cond("Accepted", "True", "Accepted", 80)],
        )];
        assert_eq!(
            http_route_status(Some(&route_current), ours, "ml", None, &route_desired_same),
            None
        );

        let route_desired_changed = [route_parent(
            ours,
            "gw",
            vec![cond("Accepted", "False", "NotAllowedByListeners", 80)],
        )];
        let route_updated = http_route_status(
            Some(&route_current),
            ours,
            "ml",
            None,
            &route_desired_changed,
        )
        .unwrap();
        let controllers: Vec<&str> = route_updated
            .parents
            .iter()
            .map(|p| p.controller_name.as_str())
            .collect();
        assert_eq!(controllers, vec![ours, theirs]);
        assert_eq!(
            http_route_status(
                Some(&route_updated),
                ours,
                "ml",
                None,
                &route_desired_changed
            ),
            None
        );

        // InferencePool with `[ours, theirs]` order: unchanged -> None, changed -> updated in place.
        let pool_entry =
            |controller: &str, gateway: &str, status: &str, ts: i64| InferencePoolParentStatus {
                parent_ref: InferencePoolParentReference {
                    name: gateway.to_owned(),
                    ..Default::default()
                },
                controller_name: Some(controller.to_owned()),
                conditions: vec![cond("Accepted", status, "Accepted", ts)],
            };
        let pool_current = InferencePoolStatus {
            parents: Some(vec![
                pool_entry(ours, "gw", "True", 5),
                pool_entry(theirs, "other-gw", "True", 5),
            ]),
        };
        assert_eq!(
            inference_pool_status(
                Some(&pool_current),
                ours,
                "ml",
                None,
                &[pool_entry(ours, "gw", "True", 80)]
            ),
            None
        );
        let pool_updated = inference_pool_status(
            Some(&pool_current),
            ours,
            "ml",
            None,
            &[pool_entry(ours, "gw", "False", 80)],
        )
        .unwrap();
        let parents = pool_updated.parents.as_ref().unwrap();
        assert_eq!(parents[0].controller_name.as_deref(), Some(ours));
        assert_eq!(parents[1].controller_name.as_deref(), Some(theirs));
        assert_eq!(
            inference_pool_status(
                Some(&pool_updated),
                ours,
                "ml",
                None,
                &[pool_entry(ours, "gw", "False", 90)],
            ),
            None
        );

        // BackendTLSPolicy with `[ours, theirs]` order: unchanged -> None, changed -> updated in place.
        let policy_entry =
            |controller: &str, gateway: &str, status: &str, ts: i64| PolicyAncestorStatus {
                ancestor_ref: ParentReference {
                    name: gateway.to_owned(),
                    ..Default::default()
                },
                controller_name: controller.to_owned(),
                conditions: vec![cond("Accepted", status, "Accepted", ts)],
            };
        let policy_current = PolicyStatus {
            ancestors: vec![
                policy_entry(ours, "gw", "True", 5),
                policy_entry(theirs, "other-gw", "True", 5),
            ],
        };
        assert_eq!(
            backend_tls_policy_status(
                Some(&policy_current),
                ours,
                "ml",
                None,
                None,
                &[policy_entry(ours, "gw", "True", 80)],
            ),
            PolicyStatusMerge::default()
        );
        let policy_updated = backend_tls_policy_status(
            Some(&policy_current),
            ours,
            "ml",
            None,
            None,
            &[policy_entry(ours, "gw", "False", 80)],
        )
        .status
        .unwrap();
        assert_eq!(policy_updated.ancestors[0].controller_name, ours);
        assert_eq!(policy_updated.ancestors[1].controller_name, theirs);
        assert_eq!(
            backend_tls_policy_status(
                Some(&policy_updated),
                ours,
                "ml",
                None,
                None,
                &[policy_entry(ours, "gw", "False", 90)],
            ),
            PolicyStatusMerge::default()
        );
        let policy_cleared =
            backend_tls_policy_status(Some(&policy_updated), ours, "ml", None, None, &[])
                .status
                .unwrap();
        assert_eq!(policy_cleared.ancestors.len(), 1);
        assert_eq!(
            backend_tls_policy_status(None, ours, "ml", None, None, &[]),
            PolicyStatusMerge::default()
        );
    }

    #[test]
    fn scoped_gateway_instances_preserve_each_others_route_and_pool_statuses() {
        let controller = "smg.ai/gateway-controller";
        let gw_a = ObjectKey::new("ml", "gw-a");
        let gw_b = ObjectKey::new("ml", "gw-b");

        let route_current = HTTPRouteStatus {
            parents: vec![
                route_parent(
                    controller,
                    "gw-a",
                    vec![cond("Accepted", "True", "Accepted", 5)],
                ),
                route_parent(
                    controller,
                    "gw-b",
                    vec![cond("Accepted", "True", "Accepted", 5)],
                ),
            ],
        };
        // Instance A sees only gw-a: unchanged -> None, updated -> gw-b untouched.
        assert_eq!(
            http_route_status(
                Some(&route_current),
                controller,
                "ml",
                Some(&gw_a),
                &[route_parent(
                    controller,
                    "gw-a",
                    vec![cond("Accepted", "True", "Accepted", 40)],
                )],
            ),
            None
        );
        let updated_a = http_route_status(
            Some(&route_current),
            controller,
            "ml",
            Some(&gw_a),
            &[route_parent(
                controller,
                "gw-a",
                vec![cond("Accepted", "False", "NotAllowedByListeners", 40)],
            )],
        )
        .unwrap();
        assert_eq!(updated_a.parents.len(), 2);
        assert_eq!(updated_a.parents[0].parent_ref.name, "gw-a");
        assert_eq!(updated_a.parents[0].conditions[0].status, "False");
        assert_eq!(updated_a.parents[1].parent_ref.name, "gw-b");
        assert_eq!(updated_a.parents[1].conditions[0].status, "True");

        // Route owned only by gw-b: instance A with empty desired writes nothing.
        let only_b = HTTPRouteStatus {
            parents: vec![route_parent(
                controller,
                "gw-b",
                vec![cond("Accepted", "True", "Accepted", 5)],
            )],
        };
        assert_eq!(
            http_route_status(Some(&only_b), controller, "ml", Some(&gw_a), &[]),
            None
        );

        // InferencePool entries follow the same per-Gateway ownership boundary.
        let pool_entry = |gw: &str, status: &str, ts: i64| InferencePoolParentStatus {
            parent_ref: InferencePoolParentReference {
                name: gw.to_owned(),
                ..Default::default()
            },
            controller_name: Some(controller.to_owned()),
            conditions: vec![cond("Accepted", status, "Accepted", ts)],
        };
        let pool_current = InferencePoolStatus {
            parents: Some(vec![
                pool_entry("gw-a", "True", 5),
                pool_entry("gw-b", "True", 5),
            ]),
        };
        assert_eq!(
            inference_pool_status(
                Some(&pool_current),
                controller,
                "ml",
                Some(&gw_b),
                &[pool_entry("gw-b", "True", 40)],
            ),
            None
        );
        let pool_cleared_a =
            inference_pool_status(Some(&pool_current), controller, "ml", Some(&gw_a), &[]).unwrap();
        let remaining = pool_cleared_a.parents.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].parent_ref.name, "gw-b");

        // BackendTLSPolicy ancestors follow the same per-Gateway ownership boundary.
        let policy_entry = |gw: &str, status: &str, ts: i64| PolicyAncestorStatus {
            ancestor_ref: ParentReference {
                name: gw.to_owned(),
                ..Default::default()
            },
            controller_name: controller.to_owned(),
            conditions: vec![cond("Accepted", status, "Accepted", ts)],
        };
        let policy_current = PolicyStatus {
            ancestors: vec![
                policy_entry("gw-a", "True", 5),
                policy_entry("gw-b", "True", 5),
            ],
        };
        assert_eq!(
            backend_tls_policy_status(
                Some(&policy_current),
                controller,
                "ml",
                None,
                Some(&gw_b),
                &[policy_entry("gw-b", "True", 40)],
            ),
            PolicyStatusMerge::default()
        );
        let policy_cleared_a = backend_tls_policy_status(
            Some(&policy_current),
            controller,
            "ml",
            None,
            Some(&gw_a),
            &[],
        )
        .status
        .unwrap();
        assert_eq!(policy_cleared_a.ancestors.len(), 1);
        assert_eq!(policy_cleared_a.ancestors[0].ancestor_ref.name, "gw-b");

        // Namespace-scoped controller (`watch_namespace = Some("ml")`, no target
        // Gateway) preserves cross-namespace ancestors written by a cluster-scoped
        // instance sharing `controller` while still cleaning up stale `ml/*` entries.
        let cross_ns_entry = |ns: &str, gw: &str| PolicyAncestorStatus {
            ancestor_ref: ParentReference {
                namespace: Some(ns.to_owned()),
                name: gw.to_owned(),
                ..Default::default()
            },
            controller_name: controller.to_owned(),
            conditions: vec![cond("Accepted", "True", "Accepted", 5)],
        };
        let mixed_ns = PolicyStatus {
            ancestors: vec![
                cross_ns_entry("edge", "gw-edge"),
                cross_ns_entry("ml", "gw-stale"),
            ],
        };
        let ns_cleared =
            backend_tls_policy_status(Some(&mixed_ns), controller, "ml", Some("ml"), None, &[])
                .status
                .unwrap();
        assert_eq!(ns_cleared.ancestors.len(), 1);
        assert_eq!(
            ns_cleared.ancestors[0].ancestor_ref.namespace.as_deref(),
            Some("edge")
        );
        assert_eq!(ns_cleared.ancestors[0].ancestor_ref.name, "gw-edge");

        // When 16 other-controller entries already occupy all PolicyStatus.ancestors
        // slots, overflowed_ancestors surfaces our dropped ancestor without patch-looping.
        let full_other = PolicyStatus {
            ancestors: (0..MAX_POLICY_STATUS_ANCESTORS)
                .map(|i| PolicyAncestorStatus {
                    ancestor_ref: ParentReference {
                        name: format!("other-{i}"),
                        ..Default::default()
                    },
                    controller_name: "example.net/other".to_owned(),
                    conditions: vec![cond("Accepted", "True", "Accepted", 5)],
                })
                .collect(),
        };
        let overflow = backend_tls_policy_status(
            Some(&full_other),
            controller,
            "ml",
            None,
            Some(&gw_a),
            &[policy_entry("gw-a", "True", 40)],
        );
        assert_eq!(overflow.status, None);
        assert_eq!(overflow.overflowed_ancestors.len(), 1);
        assert_eq!(overflow.overflowed_ancestors[0].name, "gw-a");
    }

    #[test]
    fn pool_status_respects_max_parents_without_repatching() {
        let ours = "smg.ai/gateway-controller";
        let theirs = "example.net/other";
        let entry =
            |controller: &str, name: String, status: &str, ts: i64| InferencePoolParentStatus {
                parent_ref: InferencePoolParentReference {
                    name,
                    ..Default::default()
                },
                controller_name: Some(controller.to_owned()),
                conditions: vec![cond("Accepted", status, "Accepted", ts)],
            };

        // Already at 32 entries owned by other controllers: appending our entry
        // truncates back to the same 32 entries, returning None (no patch loop).
        let full_other = InferencePoolStatus {
            parents: Some(
                (0..MAX_POOL_STATUS_PARENTS)
                    .map(|i| entry(theirs, format!("other-{i}"), "True", 5))
                    .collect(),
            ),
        };
        assert_eq!(
            inference_pool_status(
                Some(&full_other),
                ours,
                "ml",
                None,
                &[entry(ours, "gw-a".to_owned(), "True", 40)],
            ),
            None
        );

        // 31 other entries + 2 desired ours -> capped at 32 total entries, and
        // steady-state re-evaluation returns None.
        let thirty_one_other = InferencePoolStatus {
            parents: Some(
                (0..MAX_POOL_STATUS_PARENTS - 1)
                    .map(|i| entry(theirs, format!("other-{i}"), "True", 5))
                    .collect(),
            ),
        };
        let desired_two = [
            entry(ours, "gw-a".to_owned(), "True", 40),
            entry(ours, "gw-b".to_owned(), "True", 40),
        ];
        let written =
            inference_pool_status(Some(&thirty_one_other), ours, "ml", None, &desired_two).unwrap();
        let parents = written.parents.as_ref().unwrap();
        assert_eq!(parents.len(), MAX_POOL_STATUS_PARENTS);
        assert_eq!(parents.last().unwrap().parent_ref.name, "gw-a");
        assert_eq!(
            inference_pool_status(Some(&written), ours, "ml", None, &desired_two),
            None
        );
    }
}
