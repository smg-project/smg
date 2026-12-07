//! Cross-namespace reference authorization backed by `ReferenceGrant`
//! (`gateway.networking.k8s.io/v1beta1`).
//!
//! Same-namespace references are always permitted. Cross-namespace references
//! fail closed unless a `ReferenceGrant` in the target namespace explicitly
//! permits both the referrer `(group, kind, namespace)` and the target
//! `(group, kind, name)`.

use std::{collections::BTreeMap, sync::Arc};

use kube::ResourceExt;

use crate::crds::ReferenceGrant;

/// Indexed `ReferenceGrant`s grouped by their target namespace.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReferenceGrantIndex {
    by_namespace: BTreeMap<String, Vec<Arc<ReferenceGrant>>>,
}

impl ReferenceGrantIndex {
    /// Index the given `ReferenceGrant`s by namespace. Grants without a
    /// namespace are ignored (fail-closed).
    pub(crate) fn new(grants: &[Arc<ReferenceGrant>]) -> Self {
        let mut by_namespace: BTreeMap<String, Vec<Arc<ReferenceGrant>>> = BTreeMap::new();
        for grant in grants {
            let Some(ns) = grant.namespace().filter(|ns| !ns.is_empty()) else {
                continue;
            };
            by_namespace.entry(ns).or_default().push(grant.clone());
        }
        Self { by_namespace }
    }

    /// Whether referrer `from = (group, kind, namespace)` may reference
    /// target `to = (group, kind, namespace, name)`.
    pub(crate) fn is_allowed(
        &self,
        from: (&str, &str, &str),
        to: (&str, &str, &str, &str),
    ) -> bool {
        let (from_group, from_kind, from_namespace) = from;
        let (to_group, to_kind, to_namespace, to_name) = to;
        if from_namespace == to_namespace {
            return true;
        }
        let Some(grants) = self.by_namespace.get(to_namespace) else {
            return false;
        };
        grants.iter().any(|grant| {
            let from_ok = grant.spec.from.iter().any(|f| {
                f.group == from_group && f.kind == from_kind && f.namespace == from_namespace
            });
            let to_ok = grant.spec.to.iter().any(|t| {
                t.group == to_group
                    && t.kind == to_kind
                    && t.name
                        .as_deref()
                        .is_none_or(|n| n.is_empty() || n == to_name)
            });
            from_ok && to_ok
        })
    }
}
