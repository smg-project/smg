//! Common types shared between radix tree implementations.

use std::sync::Arc;

use dashmap::DashMap;
use once_cell::sync::Lazy;
use rustc_hash::FxBuildHasher;

/// Interned tenant identifier for efficient comparison and storage.
///
/// Using `Arc<str>` allows O(1) cloning and pointer-based equality checks
/// for frequently accessed tenant identifiers.
pub type TenantId = Arc<str>;

/// The tenant string intern pool both trees share: one `Arc<str>` per tenant
/// name, whichever tree saw it first.
static TENANT_INTERN_POOL: Lazy<DashMap<Arc<str>, (), FxBuildHasher>> =
    Lazy::new(|| DashMap::with_hasher(FxBuildHasher));

/// The interned `TenantId` for `tenant`: the pooled `Arc<str>` when the name
/// was seen before, otherwise the one the pool holds after this call entered
/// it (one `Arc` per name even when two callers race on it).
#[inline]
pub(super) fn intern_tenant(tenant: &str) -> TenantId {
    if let Some(entry) = TENANT_INTERN_POOL.get(tenant) {
        return Arc::clone(entry.key());
    }
    // A miss goes through the entry: when two callers race on a new name,
    // both get the key the pool holds and the loser's allocation is dropped.
    let entry = TENANT_INTERN_POOL.entry(Arc::from(tenant)).or_insert(());
    Arc::clone(entry.key())
}

#[cfg(test)]
thread_local! {
    /// Tenant rows the trees wrote on this thread: the count the read-first
    /// cases of both trees read.
    pub(super) static TENANT_ROW_WRITES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Ensure `tenant` holds a row in `rows`, leaving a row that stands untouched:
/// read first, and take the write-locked entry with its clone of the handle
/// only when the row is missing. Every insert of both trees ensures the two
/// root rows of its tenant, so a tenant that holds them costs two shared reads
/// and no write to the map or to the count of the handle.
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

/// Trait for prefix match results.
///
/// This trait provides a common interface for accessing match results
/// from both string-based and token-based radix trees.
pub trait MatchResult {
    /// Get the tenant that owns the matched prefix.
    fn tenant(&self) -> &TenantId;

    /// Get the number of units (chars or tokens) that matched.
    fn matched_count(&self) -> usize;

    /// Get the total number of units in the input.
    fn input_count(&self) -> usize;

    /// Calculate the cache hit ratio (matched / input).
    ///
    /// Returns 0.0 if input is empty, otherwise returns a value in [0.0, 1.0].
    fn hit_ratio(&self) -> f64 {
        let input = self.input_count();
        if input == 0 {
            0.0
        } else {
            self.matched_count() as f64 / input as f64
        }
    }
}

/// Candidate cap for a match result's `matched_tenants`: enough for
/// pressure selection to discriminate, small enough to bound the per-match
/// allocation.
pub const MATCHED_TENANTS_CAP: usize = 8;

/// Re-iterable candidate URL visitor passed to ancestor-probing lookups.
/// Returning `false` from the inner callback stops iteration early.
pub(super) type CandidateVisitor<'a> = dyn FnMut(&mut dyn FnMut(&str) -> bool) + 'a;

/// Up to `MATCHED_TENANTS_CAP` tenants of a node drawn from `visit_candidates`,
/// probing `tenants` directly per candidate URL and stopping once the cap
/// (or node tenant count) is reached. Taking a visitor closure lets callers
/// walk up ancestors without allocating or cloning candidate slices.
pub(super) fn matched_tenants_for_candidates(
    tenants: &DashMap<TenantId, u64, FxBuildHasher>,
    visit_candidates: &mut CandidateVisitor<'_>,
) -> Vec<TenantId> {
    let cap = MATCHED_TENANTS_CAP.min(tenants.len());
    if cap == 0 {
        return Vec::new();
    }
    let mut out: Vec<TenantId> = Vec::new();
    visit_candidates(&mut |url| {
        if out.len() >= cap {
            return false;
        }
        if let Some(entry) = tenants.get(url) {
            let tenant = Arc::clone(entry.key());
            drop(entry);
            if !out
                .iter()
                .any(|existing| existing.as_ref() == tenant.as_ref())
            {
                if out.is_empty() {
                    out.reserve(cap);
                }
                out.push(tenant);
                if out.len() >= cap {
                    return false;
                }
            }
        }
        true
    });
    out
}
