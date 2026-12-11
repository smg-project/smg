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

/// Passes in a row a bounded eviction runs that evict nothing (every entry
/// they kept went stale under a concurrent insert) before it gives up until
/// the next eviction.
pub(crate) const MAX_IDLE_PASSES: usize = 2;

/// What a bounded eviction did (`evict_tenant_by_size_bounded` on either
/// tree): its passes, the (tenant, leaf) entries it evicted, its longest
/// pass, and whether `keep_going` stopped it before the budget was met.
///
/// An eviction ends in one of three ways: the tree is at or under budget;
/// `keep_going` stopped it (`cancelled`); or it stopped over budget without
/// `cancelled`, because its passes reached the limit its first walk set,
/// because passes in a row evicted nothing (each kept entry had gone stale
/// under concurrent inserts), or because a pass that left no leaf out ran
/// out of entries while concurrent inserts kept the tree over budget. On the
/// token tree that last one can also happen single-threaded: an evicted node
/// another tenant keeps does not take up its parent in that pass (see the
/// token tree's `evict_tenant_by_size_bounded`). The next eviction carries
/// on from there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BoundedEviction {
    pub passes: usize,
    pub evicted: usize,
    pub longest_pass: std::time::Duration,
    pub cancelled: bool,
}

/// What one pass of a bounded eviction did.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Pass {
    /// (tenant, leaf) entries it evicted (freeing chars or tokens).
    pub evicted: usize,
    /// Kept entries a concurrent change had left no longer a leaf.
    pub stale: usize,
    /// (tenant, node) pairs its walk saw: every entry the tree could evict,
    /// promoted parents included.
    pub pairs: usize,
    /// Whether its walk left leaves out, past `max_entries`.
    pub truncated: bool,
    /// Whether `keep_going` stopped it.
    pub cancelled: bool,
}

/// The pass loop of `evict_tenant_by_size_bounded`, the same on both trees.
/// `keep_going` is asked before every pass; another pass runs only after one
/// that left leaves out, left the tree over budget and made progress
/// (evicted, or found entries a concurrent insert had moved), and at most
/// [`MAX_IDLE_PASSES`] in a row evict nothing. The passes are also limited
/// to what the first walk saw: its (tenant, node) pairs in `max_entries`
/// steps, plus the final pass and one for concurrent change, so a caller
/// whose `keep_going` never stops it still ends under sustained inserts.
/// Each pass is a whole walk, so the limit bounds the passes, not the time:
/// `keep_going` remains the caller's time bound. `max_entries` is at least 1
/// (the trees' wrappers clamp it).
pub(crate) fn evict_in_passes(
    max_entries: usize,
    keep_going: &dyn Fn() -> bool,
    over_budget: impl Fn() -> bool,
    mut pass: impl FnMut() -> Pass,
) -> BoundedEviction {
    let mut done = BoundedEviction::default();
    let mut limit = usize::MAX;
    let mut idle = 0;
    loop {
        if !keep_going() {
            done.cancelled = true;
            break;
        }
        let started = std::time::Instant::now();
        let this = pass();
        done.passes += 1;
        done.evicted += this.evicted;
        done.longest_pass = done.longest_pass.max(started.elapsed());
        if this.cancelled {
            done.cancelled = true;
            break;
        }
        if done.passes == 1 {
            limit = this.pairs.div_ceil(max_entries).saturating_add(2);
        }
        idle = if this.evicted == 0 { idle + 1 } else { 0 };
        let again = this.truncated && over_budget() && (this.evicted > 0 || this.stale > 0);
        if !again || idle >= MAX_IDLE_PASSES || done.passes >= limit {
            break;
        }
    }
    done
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

#[cfg(test)]
#[path = "../tests/unit/common/tests.rs"]
mod tests;
