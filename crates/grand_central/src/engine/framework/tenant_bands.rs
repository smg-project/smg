//! A tenant's highest priority band, as a document's `tenants` states it.
//!
//! The engine over worker lists cuts the band that a request states to its
//! tenant's highest, once, where the request enters a decision. Every
//! reader behind that reads the cut band: an admission's range and its
//! counts, a plugin's view. A binding's match cuts the band it reads by
//! itself, of whatever facts it is asked (`ByModel::walked`). The table
//! is one document's: the engine of a document with no such section holds
//! none, and a request under it pays one test.

use std::{collections::BTreeMap, sync::Arc};

use super::{Engine, Tenant};
use crate::{
    document::spec::{TenantSpec, EVERY_OTHER_TENANT},
    engine::view::Identity,
};

impl Engine {
    /// Takes the highest bands that the document's `tenants` states: the
    /// engine over worker lists cuts each request's band by them. A
    /// section with no entry leaves the engine with no table. Called ahead
    /// of [`Self::match_requests`], which hands the table to the walk of
    /// the bindings.
    pub(crate) fn bound_tenants(&mut self, tenants: &BTreeMap<String, TenantSpec>) {
        self.tenant_bands = TenantBands::of(tenants);
    }

    /// Whether the document states a tenant's highest band (`tenants`): the
    /// engine over worker lists then cuts each request's band by its
    /// tenant.
    #[inline]
    pub(crate) fn cuts_bands(&self) -> bool {
        self.tenant_bands.is_some()
    }

    /// The band that a request of `tenant` is decided in where it states
    /// `band` ([`TenantBands::cut`]): `band` itself under a document that
    /// writes no `tenants`.
    #[inline]
    pub(crate) fn cut_band(&self, tenant: Identity<'_>, band: i32) -> i32 {
        let bands = self.tenant_bands.as_deref();
        bands.map_or(band, |bands| bands.cut(tenant, band))
    }
}

/// The highest band of each tenant that a document's `tenants` names, and
/// of every other request (the key `"*"`).
#[derive(Debug)]
pub(crate) struct TenantBands {
    /// The tenants named, each with its highest band, in the order of
    /// their fingerprints. Two ids of one fingerprint stand side by side.
    /// An entry that states no band bounds nothing.
    named: Box<[(Tenant, Option<i32>)]>,
    /// The highest band of a request that no id names, one of no tenant
    /// too: a caller lifts no bound by leaving its tenant out.
    others: Option<i32>,
}

impl TenantBands {
    /// The table of `tenants`: `None` where the section writes no entry.
    fn of(tenants: &BTreeMap<String, TenantSpec>) -> Option<Arc<Self>> {
        let others = tenants.get(EVERY_OTHER_TENANT);
        let others = others.and_then(|entry| entry.max_priority);
        let named = tenants.iter().filter(|(id, _)| *id != EVERY_OTHER_TENANT);
        let named = named.map(|(id, entry)| (Tenant::of(id), entry.max_priority));
        let mut named: Box<[_]> = named.collect();
        named.sort_by_key(|(tenant, _)| tenant.hash);
        (!tenants.is_empty()).then(|| Arc::new(Self { named, others }))
    }

    /// The band that a request of `tenant` is decided in where it states
    /// `band`: the lower of `band` and its tenant's highest. An id the
    /// section names is found by its fingerprint, and by its text, byte
    /// for byte, where the request holds the text ([`Tenant::is`]). Every
    /// other request reads the band of `"*"`. One search of the
    /// fingerprints, whatever the count of ids.
    pub(crate) fn cut(&self, tenant: Identity<'_>, band: i32) -> i32 {
        let from = self.named.partition_point(|(id, _)| id.hash < tenant.hash);
        let alike = self.named[from..].iter();
        let mut alike = alike.take_while(|(named, _)| named.hash == tenant.hash);
        let named = alike.find(|(named, _)| named.is(tenant));
        let highest = named.map_or(self.others, |(_, highest)| *highest);
        highest.map_or(band, |highest| band.min(highest))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/tenant_bands/tests.rs"]
mod tests;
