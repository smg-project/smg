//! Common types shared between radix tree implementations.

use std::{
    borrow::Borrow,
    fmt,
    hash::{BuildHasher, BuildHasherDefault, Hash, Hasher},
    mem::ManuallyDrop,
    ops::Deref,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use dashmap::{
    mapref::{
        entry::Entry,
        one::{Ref, RefMut},
    },
    DashMap,
};
use once_cell::sync::Lazy;
use rustc_hash::{FxBuildHasher, FxHasher};

/// Interned tenant identifier: `Arc<str>` gives O(1) cloning and pointer-based equality checks.
pub type TenantId = Arc<str>;

/// Pool entry for a tenant name; `align(64)` isolates it on its own cache line.
#[repr(align(64))]
struct InternedTenant {
    id: TenantId,
    name_hash: u64,
    slot: u32,
}

/// Saturates to `u32::MAX` (out of bitset range, falling back to map probes) rather than wrapping.
static NEXT_TENANT_SLOT: AtomicU64 = AtomicU64::new(0);

/// Static reference to a pool entry; `Hash` passes through the stored name hash and `Eq` compares
/// addresses. Valid only in maps using [`TenantHashBuilder`] (`TenantMap`, `SizeMap`).
/// Clone/drop write no refcount; [`From`] clones the handle once when converting to [`TenantId`].
#[derive(Clone)]
pub(super) struct TenantKey(&'static InternedTenant);

impl TenantKey {
    #[inline]
    pub(super) fn slot(&self) -> u32 {
        self.0.slot
    }
}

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

pub(super) type TenantMap<V> = DashMap<TenantKey, V, TenantHashBuilder>;

/// Size-map key storing [`TenantId`] beside [`TenantKey`] so borrowed lookups compare directly.
pub(super) struct SizeKey {
    key: TenantKey,
    id: TenantId,
}

impl SizeKey {
    #[inline]
    pub(super) fn slot(&self) -> u32 {
        self.key.slot()
    }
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

pub(super) type SizeMap = DashMap<SizeKey, usize, TenantHashBuilder>;

/// Append-only: removing and re-interning a name gives a new address and breaks `TenantKey` `Eq`.
static TENANT_INTERN_POOL: Lazy<DashMap<Arc<str>, TenantKey, FxBuildHasher>> =
    Lazy::new(|| DashMap::with_hasher(FxBuildHasher));

#[inline]
pub(super) fn intern_tenant(tenant: &str) -> TenantKey {
    if let Some(entry) = TENANT_INTERN_POOL.get(tenant) {
        return TenantKey::clone(entry.value());
    }
    intern_tenant_cold(tenant)
}

#[cold]
#[inline(never)]
fn intern_tenant_cold(tenant: &str) -> TenantKey {
    // Entry lock serializes concurrent first-sights: only the winner assigns a slot and leaks an InternedTenant.
    let id: TenantId = Arc::from(tenant);
    let entry = TENANT_INTERN_POOL
        .entry(Arc::clone(&id))
        .or_insert_with(|| {
            let name_hash = TenantHashBuilder::default().hash_one(tenant);
            let slot =
                u32::try_from(NEXT_TENANT_SLOT.fetch_add(1, Ordering::Relaxed)).unwrap_or(u32::MAX);
            TenantKey(Box::leak(Box::new(InternedTenant {
                id,
                name_hash,
                slot,
            })))
        });
    TenantKey::clone(entry.value())
}

const BITSET_INLINE_SLOTS: u32 = 64;
const BITSET_OVERFLOW_CHUNK_WORDS: usize = 16;
const BITSET_OVERFLOW_DIR: usize = 64;

type OverflowChunk = Box<[AtomicU64; BITSET_OVERFLOW_CHUNK_WORDS]>;

struct OverflowDir {
    active: AtomicU64,
    chunks: [OnceLock<OverflowChunk>; BITSET_OVERFLOW_DIR],
}

/// Lock-free atomic bitset keyed by [`TenantKey::slot`]: one inline word for slots `0..64` and a
/// lazy two-level `OnceLock` overflow directory; out-of-range slots read false and fall back.
pub(super) struct TenantBitset {
    inline: AtomicU64,
    overflow: OnceLock<Box<OverflowDir>>,
}

impl fmt::Debug for TenantBitset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TenantBitset").finish_non_exhaustive()
    }
}

impl TenantBitset {
    pub(super) fn new() -> Self {
        Self {
            inline: AtomicU64::new(0),
            overflow: OnceLock::new(),
        }
    }

    #[inline]
    fn overflow_word_read(&self, slot: u32) -> Option<&AtomicU64> {
        let rel = ((slot as usize) >> 6) - 1;
        let dir = self.overflow.get()?;
        let chunk = dir.chunks.get(rel / BITSET_OVERFLOW_CHUNK_WORDS)?.get()?;
        Some(&chunk[rel % BITSET_OVERFLOW_CHUNK_WORDS])
    }

    #[cold]
    #[inline(never)]
    fn overflow_word_write(&self, slot: u32) -> Option<&AtomicU64> {
        let rel = ((slot as usize) >> 6) - 1;
        let chunk_idx = rel / BITSET_OVERFLOW_CHUNK_WORDS;
        if chunk_idx >= BITSET_OVERFLOW_DIR {
            return None;
        }
        let dir = self.overflow.get_or_init(|| {
            Box::new(OverflowDir {
                active: AtomicU64::new(0),
                chunks: [const { OnceLock::new() }; BITSET_OVERFLOW_DIR],
            })
        });
        let chunk = dir.chunks[chunk_idx]
            .get_or_init(|| Box::new([const { AtomicU64::new(0) }; BITSET_OVERFLOW_CHUNK_WORDS]));
        dir.active.fetch_or(1u64 << chunk_idx, Ordering::Release);
        Some(&chunk[rel % BITSET_OVERFLOW_CHUNK_WORDS])
    }

    #[inline]
    pub(super) fn contains(&self, slot: u32) -> bool {
        if slot < BITSET_INLINE_SLOTS {
            return (self.inline.load(Ordering::Acquire) & (1u64 << slot)) != 0;
        }
        self.contains_overflow(slot)
    }

    #[cold]
    #[inline(never)]
    fn contains_overflow(&self, slot: u32) -> bool {
        let bit = 1u64 << (slot & 63);
        self.overflow_word_read(slot)
            .is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
    }

    #[inline]
    pub(super) fn insert(&self, slot: u32) {
        let bit = 1u64 << (slot & 63);
        if slot < BITSET_INLINE_SLOTS {
            self.inline.fetch_or(bit, Ordering::Release);
            return;
        }
        if let Some(w) = self.overflow_word_write(slot) {
            w.fetch_or(bit, Ordering::Release);
        }
    }

    #[inline]
    pub(super) fn remove(&self, slot: u32) {
        let bit = 1u64 << (slot & 63);
        if slot < BITSET_INLINE_SLOTS {
            self.inline.fetch_and(!bit, Ordering::AcqRel);
            return;
        }
        if let Some(w) = self.overflow_word_read(slot) {
            w.fetch_and(!bit, Ordering::AcqRel);
        }
    }

    pub(super) fn clear(&self) {
        self.inline.store(0, Ordering::Release);
        if let Some(dir) = self.overflow.get() {
            let active = dir.active.load(Ordering::Acquire);
            if active != 0 {
                let limit = (u64::BITS - active.leading_zeros()) as usize;
                for slot in &dir.chunks[..limit] {
                    if let Some(chunk) = slot.get() {
                        for w in chunk.as_ref() {
                            w.store(0, Ordering::Release);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static TENANT_ROW_WRITES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Ensures `tenant` has rows in `root_map` and `counts`, gated by `root_tenants`.
/// The cold path holds `counts` then `root_map` guards while setting the bit; removals clear the
/// bit under each map's shard write lock so a set bit cannot outlive a removed row.
#[inline]
pub(super) fn ensure_root_rows(
    root_tenants: &TenantBitset,
    root_map: &TenantMap<u64>,
    counts: &SizeMap,
    tenant: &TenantKey,
) {
    if !root_tenants.contains(tenant.slot()) {
        ensure_root_rows_cold(root_tenants, root_map, counts, tenant);
    }
}

type RowGuard<'a, K, V> = (Option<Ref<'a, K, V>>, Option<RefMut<'a, K, V>>);

fn ensure_row_guard<'a, K, V>(
    rows: &'a DashMap<K, V, TenantHashBuilder>,
    tenant: &TenantKey,
) -> RowGuard<'a, K, V>
where
    K: Eq + Hash + Borrow<TenantKey> + From<TenantKey>,
    V: Default,
{
    if let Some(existing) = rows.get(tenant) {
        return (Some(existing), None);
    }
    let guard = match rows.entry(K::from(TenantKey::clone(tenant))) {
        Entry::Occupied(entry) => entry.into_ref(),
        Entry::Vacant(entry) => {
            #[cfg(test)]
            TENANT_ROW_WRITES.with(|writes| writes.set(writes.get() + 1));
            entry.insert(V::default())
        }
    };
    (None, Some(guard))
}

#[cold]
#[inline(never)]
fn ensure_root_rows_cold(
    root_tenants: &TenantBitset,
    root_map: &TenantMap<u64>,
    counts: &SizeMap,
    tenant: &TenantKey,
) {
    let _count_guard = ensure_row_guard(counts, tenant);
    let _root_guard = ensure_row_guard(root_map, tenant);
    root_tenants.insert(tenant.slot());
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

pub(super) const WALK_PATH_INLINE: usize = 8;

/// Stack-backed walk path for fused match-and-insert: holds `WALK_PATH_INLINE` steps inline and
/// spills deeper walks to a heap `Vec` starting at capacity `WALK_PATH_INLINE`.
pub(super) struct WalkPath<T> {
    inline: ManuallyDrop<[Option<T>; WALK_PATH_INLINE]>,
    inline_len: usize,
    overflow: ManuallyDrop<Option<Vec<T>>>,
}

pub(super) struct WalkPathIter<'a, T> {
    inline: std::slice::Iter<'a, Option<T>>,
    overflow: std::slice::Iter<'a, T>,
}

impl<'a, T> Iterator for WalkPathIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(slot) = self.inline.next() {
            return slot.as_ref();
        }
        self.overflow.next()
    }
}

impl<T> WalkPath<T> {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            inline: ManuallyDrop::new([const { None }; WALK_PATH_INLINE]),
            inline_len: 0,
            overflow: ManuallyDrop::new(None),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.inline_len + self.overflow.as_ref().map_or(0, Vec::len)
    }

    #[inline]
    pub(super) fn push(&mut self, step: T) {
        if let Some(slot) = self.inline.get_mut(self.inline_len) {
            *slot = Some(step);
            self.inline_len += 1;
        } else {
            self.push_overflow(step);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_overflow(&mut self, step: T) {
        let overflow = self
            .overflow
            .get_or_insert_with(|| Vec::with_capacity(WALK_PATH_INLINE));
        overflow.push(step);
    }

    #[inline]
    pub(super) fn get(&self, index: usize) -> Option<&T> {
        if index < self.inline_len {
            self.inline.get(index).and_then(Option::as_ref)
        } else {
            self.overflow
                .as_deref()?
                .get(index.checked_sub(WALK_PATH_INLINE)?)
        }
    }

    #[inline]
    pub(super) fn last(&self) -> Option<&T> {
        if let Some(step) = self.overflow.as_deref().and_then(|v| v.last()) {
            return Some(step);
        }
        let idx = self.inline_len.checked_sub(1)?;
        self.inline.get(idx).and_then(Option::as_ref)
    }

    #[inline]
    pub(super) fn pop(&mut self) -> Option<T> {
        if let Some(step) = self.overflow.as_mut().and_then(Vec::pop) {
            return Some(step);
        }
        let idx = self.inline_len.checked_sub(1)?;
        self.inline_len = idx;
        self.inline.get_mut(idx).and_then(Option::take)
    }

    #[inline]
    pub(super) fn iter(&self) -> WalkPathIter<'_, T> {
        let len = self.inline_len.min(WALK_PATH_INLINE);
        WalkPathIter {
            inline: self.inline[..len].iter(),
            overflow: self.overflow.as_deref().unwrap_or(&[]).iter(),
        }
    }
}

impl<T> Drop for WalkPath<T> {
    #[inline]
    fn drop(&mut self) {
        let len = self.inline_len.min(WALK_PATH_INLINE);
        for slot in &mut self.inline[..len] {
            *slot = None;
        }
        if let Some(overflow) = self.overflow.take() {
            drop(overflow);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/common/tests.rs"]
mod tests;
