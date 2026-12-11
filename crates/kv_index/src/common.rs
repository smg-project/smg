//! Common types shared between radix tree implementations.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Weak,
};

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
/// How often an eviction asks its `keep_going`: every this many nodes walked
/// or entries taken off its heap, so a stop lands within a fraction of a pass
/// (a pass over a memory-sized tree walks for seconds). The value may change
/// between releases.
pub const CANCEL_CHECK_EVERY: usize = 4096;

/// Drop the `hashed` records of nodes that are gone: the backstop for a
/// record whose node left without passing `forget_hash`.
pub(super) fn sweep_hashed_nodes<N>(hashed: &DashMap<u64, Weak<N>, FxBuildHasher>) {
    hashed.retain(|_, node| node.strong_count() > 0);
}

/// An eviction that ran to its end: sweep, and clear any debt a stopped one
/// left.
pub(super) fn sweep_after_eviction<N>(
    hashed: &DashMap<u64, Weak<N>, FxBuildHasher>,
    owed: &AtomicBool,
) {
    owed.store(false, Ordering::Relaxed);
    sweep_hashed_nodes(hashed);
}

/// A stopped eviction: defer the sweep (a pass over the whole map) so the
/// stop lands at once when no debt stands, and pay the debt when one does.
/// One compare-exchange claims the debt, so two stopped evictions running at
/// once cannot both read the same debt as owed and sweep beside each other;
/// the loser of the exchange decides again from the value it found.
pub(super) fn defer_or_pay_sweep<N>(
    hashed: &DashMap<u64, Weak<N>, FxBuildHasher>,
    owed: &AtomicBool,
) {
    loop {
        if owed
            .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        if owed
            .compare_exchange(true, false, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            sweep_hashed_nodes(hashed);
            return;
        }
    }
}

/// Pay a debt an earlier stopped eviction left, if one stands. An eviction
/// call that finds the tree under budget pays it too, so a debt waits for at
/// most the next eviction call, not for the next over-budget one.
pub(super) fn pay_owed_sweep<N>(hashed: &DashMap<u64, Weak<N>, FxBuildHasher>, owed: &AtomicBool) {
    if owed
        .compare_exchange(true, false, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        sweep_hashed_nodes(hashed);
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
