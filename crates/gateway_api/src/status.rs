//! The merge of compiled status into the status an object already has.
//!
//! A condition that did not change keeps its `lastTransitionTime`, so a
//! recompile that finds nothing new writes nothing. Route and pool parent
//! entries written by other controllers are kept as they are.

use k8s_openapi::apimachinery::pkg::apis::meta::v1::Condition;

use crate::crds::{
    GatewayClassStatus, GatewayStatus, HTTPRouteStatus, InferencePoolParentStatus,
    InferencePoolStatus, ListenerStatus, PolicyAncestorStatus, PolicyStatus, RouteParentStatus,
};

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

/// Update this controller's entries in `old` in place while keeping every
/// other controller's entries untouched in their existing positions. Returns
/// `None` when the resulting list equals `old`, preventing multi-controller
/// status patch ping-pong.
fn merge_parent_statuses<T, K>(
    old: &[T],
    desired: &[T],
    is_ours: impl Fn(&T) -> bool,
    key_of: impl Fn(&T) -> &K,
    conditions_of: impl Fn(&T) -> &[Condition],
    merge_one: impl Fn(&[Condition], &T) -> T,
) -> Option<Vec<T>>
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
    (parents.as_slice() != old).then_some(parents)
}

/// The status to write to an HTTPRoute: its entries from other controllers
/// kept in place, with this controller's `desired` entries updated in place or
/// appended. `None` when nothing changed.
pub fn http_route_status(
    current: Option<&HTTPRouteStatus>,
    controller: &str,
    desired: &[RouteParentStatus],
) -> Option<HTTPRouteStatus> {
    let old = current.map_or(&[][..], |c| c.parents.as_slice());
    merge_parent_statuses(
        old,
        desired,
        |p| p.controller_name == controller,
        |p| &p.parent_ref,
        |p| p.conditions.as_slice(),
        |prev, d| RouteParentStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    )
    .map(|parents| HTTPRouteStatus { parents })
}

/// The status to write to an InferencePool: its entries from other controllers
/// kept in place, with this controller's `desired` entries updated in place or
/// appended. `None` when nothing changed.
pub fn inference_pool_status(
    current: Option<&InferencePoolStatus>,
    controller: &str,
    desired: &[InferencePoolParentStatus],
) -> Option<InferencePoolStatus> {
    let old = current
        .and_then(|c| c.parents.as_deref())
        .unwrap_or_default();
    merge_parent_statuses(
        old,
        desired,
        |p| p.controller_name.as_deref() == Some(controller),
        |p| &p.parent_ref,
        |p| p.conditions.as_slice(),
        |prev, d| InferencePoolParentStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    )
    .map(|parents| InferencePoolStatus {
        parents: Some(parents),
    })
}

/// The status to write to a `BackendTLSPolicy`: its ancestor entries from
/// other controllers kept in place, with this controller's `desired` entries
/// updated in place or appended. `None` when nothing changed.
pub fn backend_tls_policy_status(
    current: Option<&PolicyStatus>,
    controller: &str,
    desired: &[PolicyAncestorStatus],
) -> Option<PolicyStatus> {
    let old = current.map_or(&[][..], |c| c.ancestors.as_slice());
    merge_parent_statuses(
        old,
        desired,
        |a| a.controller_name == controller,
        |a| &a.ancestor_ref,
        |a| a.conditions.as_slice(),
        |prev, d| PolicyAncestorStatus {
            conditions: merge_conditions(prev, &d.conditions),
            ..d.clone()
        },
    )
    .map(|ancestors| PolicyStatus { ancestors })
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
        let written = http_route_status(Some(&current), ours, &desired).unwrap();
        let names: Vec<&str> = written
            .parents
            .iter()
            .map(|p| p.parent_ref.name.as_str())
            .collect();
        assert_eq!(names, vec!["theirs", "gw"]);
        assert_eq!(written.parents[1].conditions[0].last_transition_time, at(5));
        assert_eq!(http_route_status(Some(&written), ours, &desired), None);

        // A route no longer attached loses only this controller's entries.
        let cleared = http_route_status(Some(&written), ours, &[]).unwrap();
        assert_eq!(cleared.parents.len(), 1);
        assert_eq!(http_route_status(None, ours, &[]), None);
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
            inference_pool_status(Some(&current), ours, &[entry(Some(ours), "gw")]),
            None
        );
        let written = inference_pool_status(Some(&current), ours, &[]).unwrap();
        assert_eq!(written.parents.unwrap().len(), 1);
        assert_eq!(inference_pool_status(None, ours, &[]), None);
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
            http_route_status(Some(&route_current), ours, &route_desired_same),
            None
        );

        let route_desired_changed = [route_parent(
            ours,
            "gw",
            vec![cond("Accepted", "False", "NotAllowedByListeners", 80)],
        )];
        let route_updated =
            http_route_status(Some(&route_current), ours, &route_desired_changed).unwrap();
        let controllers: Vec<&str> = route_updated
            .parents
            .iter()
            .map(|p| p.controller_name.as_str())
            .collect();
        assert_eq!(controllers, vec![ours, theirs]);
        assert_eq!(
            http_route_status(Some(&route_updated), ours, &route_desired_changed),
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
                &[pool_entry(ours, "gw", "True", 80)]
            ),
            None
        );
        let pool_updated = inference_pool_status(
            Some(&pool_current),
            ours,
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
                &[policy_entry(ours, "gw", "True", 80)],
            ),
            None
        );
        let policy_updated = backend_tls_policy_status(
            Some(&policy_current),
            ours,
            &[policy_entry(ours, "gw", "False", 80)],
        )
        .unwrap();
        assert_eq!(policy_updated.ancestors[0].controller_name, ours);
        assert_eq!(policy_updated.ancestors[1].controller_name, theirs);
        assert_eq!(
            backend_tls_policy_status(
                Some(&policy_updated),
                ours,
                &[policy_entry(ours, "gw", "False", 90)],
            ),
            None
        );
        let policy_cleared = backend_tls_policy_status(Some(&policy_updated), ours, &[]).unwrap();
        assert_eq!(policy_cleared.ancestors.len(), 1);
        assert_eq!(backend_tls_policy_status(None, ours, &[]), None);
    }
}
