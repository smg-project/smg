//! Common types shared between radix tree implementations.

use std::{
    borrow::Borrow,
    fmt,
    hash::{BuildHasher, BuildHasherDefault, Hash, Hasher},
    ops::Deref,
    sync::Arc,
};

use dashmap::DashMap;
use once_cell::sync::Lazy;
use rustc_hash::{FxBuildHasher, FxHasher};

/// Interned tenant identifier: `Arc<str>` gives O(1) cloning and pointer-based equality checks.
pub type TenantId = Arc<str>;

/// Pool entry for a tenant name; `align(64)` isolates it on its own cache line.
#[repr(align(64))]
struct InternedTenant {
    id: TenantId,
    name_hash: u64,
}

/// Static reference to a pool entry; `Hash` passes through the stored name hash and `Eq` compares
/// addresses. Valid only in maps using [`TenantHashBuilder`] (`TenantMap`, `SizeMap`).
/// Clone/drop write no refcount; [`From`] clones the handle once when converting to [`TenantId`].
#[derive(Clone)]
pub(super) struct TenantKey(&'static InternedTenant);

impl Deref for TenantKey {
    type Target = TenantId;

    #[inline]
    fn deref(&self) -> &TenantId {
        &self.0.id
    }
}

impl From<TenantKey> for TenantId {
    #[inline]
    fn from(key: TenantKey) -> Self {
        Arc::clone(&key.0.id)
    }
}

impl PartialEq for TenantKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for TenantKey {}

impl Hash for TenantKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.name_hash);
    }
}

impl Borrow<str> for TenantKey {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0.id
    }
}

impl Borrow<TenantId> for TenantKey {
    #[inline]
    fn borrow(&self) -> &TenantId {
        &self.0.id
    }
}

impl fmt::Debug for TenantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0.id, f)
    }
}

impl fmt::Display for TenantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.id, f)
    }
}

/// Passes [`TenantKey`]'s stored hash through; hashes names with [`FxHasher`].
#[derive(Default)]
pub(super) struct TenantHasher {
    name: FxHasher,
    key: Option<u64>,
}

impl Hasher for TenantHasher {
    #[inline]
    fn finish(&self) -> u64 {
        match self.key {
            Some(hash) => hash,
            None => self.name.finish(),
        }
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.name.write(bytes);
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.name.write_u8(byte);
    }

    #[inline]
    fn write_u64(&mut self, hash: u64) {
        self.key = Some(hash);
    }
}

pub(super) type TenantHashBuilder = BuildHasherDefault<TenantHasher>;

/// Per-tenant map keyed by [`TenantKey`].
pub(super) type TenantMap<V> = DashMap<TenantKey, V, TenantHashBuilder>;

/// Size-map key storing [`TenantId`] beside [`TenantKey`] so borrowed lookups compare directly.
pub(super) struct SizeKey {
    key: TenantKey,
    id: TenantId,
}

impl From<TenantKey> for SizeKey {
    #[inline]
    fn from(key: TenantKey) -> Self {
        Self {
            id: Arc::clone(&key),
            key,
        }
    }
}

impl PartialEq for SizeKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for SizeKey {}

impl Hash for SizeKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

impl Borrow<TenantKey> for SizeKey {
    #[inline]
    fn borrow(&self) -> &TenantKey {
        &self.key
    }
}

impl Borrow<str> for SizeKey {
    #[inline]
    fn borrow(&self) -> &str {
        &self.id
    }
}

impl Borrow<TenantId> for SizeKey {
    #[inline]
    fn borrow(&self) -> &TenantId {
        &self.id
    }
}

impl fmt::Debug for SizeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.id, f)
    }
}

impl fmt::Display for SizeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.id, f)
    }
}

/// Per-tenant size rows keyed by [`SizeKey`].
pub(super) type SizeMap = DashMap<SizeKey, usize, TenantHashBuilder>;

/// Shared intern pool mapping tenant names to their one [`TenantKey`].
static TENANT_INTERN_POOL: Lazy<DashMap<Arc<str>, TenantKey, FxBuildHasher>> =
    Lazy::new(|| DashMap::with_hasher(FxBuildHasher));

/// Return the pooled [`TenantKey`] for `tenant`, inserting one on first sight.
#[inline]
pub(super) fn intern_tenant(tenant: &str) -> TenantKey {
    if let Some(entry) = TENANT_INTERN_POOL.get(tenant) {
        return TenantKey::clone(entry.value());
    }
    // Entry lock serializes concurrent first-sights: only the winner leaks an InternedTenant.
    let id: TenantId = Arc::from(tenant);
    let entry = TENANT_INTERN_POOL
        .entry(Arc::clone(&id))
        .or_insert_with(|| {
            let name_hash = TenantHashBuilder::default().hash_one(tenant);
            TenantKey(Box::leak(Box::new(InternedTenant { id, name_hash })))
        });
    TenantKey::clone(entry.value())
}

#[cfg(test)]
thread_local! {
    /// Tenant rows the trees wrote on this thread: the count the read-first
    /// cases of both trees read.
    pub(super) static TENANT_ROW_WRITES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Ensure `tenant` has a row in `rows`, reading first to avoid write locks on hits.
#[inline]
pub(super) fn ensure_tenant_row<K, V>(rows: &DashMap<K, V, TenantHashBuilder>, tenant: &TenantKey)
where
    K: Eq + Hash + Borrow<TenantKey> + From<TenantKey>,
    V: Default,
{
    if !rows.contains_key(tenant) {
        #[cfg(test)]
        TENANT_ROW_WRITES.with(|writes| writes.set(writes.get() + 1));
        rows.entry(K::from(TenantKey::clone(tenant))).or_default();
    }
}

/// Credit `amount` to `tenant`'s size row in place, taking an entry only when missing.
#[inline]
pub(super) fn credit_size_row(rows: &SizeMap, tenant: &TenantKey, amount: usize) {
    if let Some(mut size) = rows.get_mut(tenant) {
        *size += amount;
        return;
    }
    rows.entry(SizeKey::from(TenantKey::clone(tenant)))
        .and_modify(|size| *size += amount)
        .or_insert(amount);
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

#[cfg(test)]
#[path = "../tests/unit/common/tests.rs"]
mod tests;
