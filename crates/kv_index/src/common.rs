//! Common types shared between radix tree implementations.

use std::sync::Arc;

use dashmap::DashMap;
use once_cell::sync::Lazy;
use rustc_hash::FxBuildHasher;

/// Interned tenant identifier: `Arc<str>` gives O(1) cloning and pointer-based equality checks.
pub type TenantId = Arc<str>;

static TENANT_INTERN_POOL: Lazy<DashMap<Arc<str>, (), FxBuildHasher>> =
    Lazy::new(|| DashMap::with_hasher(FxBuildHasher));

#[inline]
pub(super) fn intern_tenant(tenant: &str) -> TenantId {
    if let Some(entry) = TENANT_INTERN_POOL.get(tenant) {
        return Arc::clone(entry.key());
    }
    // A miss goes through the entry so racing callers both get the key the pool holds.
    let entry = TENANT_INTERN_POOL.entry(Arc::from(tenant)).or_insert(());
    Arc::clone(entry.key())
}

#[cfg(test)]
thread_local! {
    pub(super) static TENANT_ROW_WRITES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[inline]
pub(super) fn ensure_tenant_row<V: Default>(
    rows: &DashMap<TenantId, V, FxBuildHasher>,
    tenant: &TenantId,
) {
    if !rows.contains_key(tenant.as_ref()) {
        #[cfg(test)]
        TENANT_ROW_WRITES.with(|writes| writes.set(writes.get() + 1));
        rows.entry(Arc::clone(tenant)).or_default();
    }
}

/// Prefix match results of both the string-based and the token-based radix tree.
pub trait MatchResult {
    /// Get the tenant that owns the matched prefix.
    fn tenant(&self) -> &TenantId;

    /// Get the number of units (chars or tokens) that matched.
    fn matched_count(&self) -> usize;

    /// Get the total number of units in the input.
    fn input_count(&self) -> usize;

    /// Cache hit ratio (matched / input): 0.0 if the input is empty, otherwise in [0.0, 1.0].
    fn hit_ratio(&self) -> f64 {
        let input = self.input_count();
        if input == 0 {
            0.0
        } else {
            self.matched_count() as f64 / input as f64
        }
    }
}

/// Candidate cap for a match result's `matched_tenants`: enough for pressure selection to
/// discriminate, small enough to bound the per-match allocation.
pub const MATCHED_TENANTS_CAP: usize = 8;
