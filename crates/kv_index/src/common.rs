//! Common types shared between radix tree implementations.

use std::{
    borrow::Borrow,
    collections::HashMap,
    fmt,
    hash::{BuildHasher, BuildHasherDefault, Hash, Hasher},
    ops::Deref,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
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
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use rustc_hash::{FxBuildHasher, FxHasher};

/// Interned tenant identifier: `Arc<str>` gives O(1) cloning and pointer-based equality checks.
pub type TenantId = Arc<str>;

/// Where the access counters start. A lower stamp is a peer's use before this gateway's start, by
/// the seconds (any `u32`) before it, or, just below, one after it that no eviction pass dates.
/// 0 marks a node on the way to a prompt, which no use of its own ends at.
pub(super) const FIRST_STAMP: u64 = 1 << 33;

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
/// addresses. Valid only with [`TenantHashBuilder`] (`NodeTenants`, `SizeMap`).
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

const TENANT_MAP_INITIAL_CAPACITY: usize = 4;
const TENANT_MAP_MIN_SHRINK_CAPACITY: usize = 14;

pub(super) struct InlineEntry {
    key: TenantKey,
    timestamp: AtomicU64,
}

/// Invariant: `Many` always holds at least two entries (`remove_if` demotes singletons back to
/// `Inline`), so `is_empty` checks only `Inline(None)`.
pub(super) enum TenantEntries {
    Inline(Option<InlineEntry>),
    Many(HashMap<TenantKey, AtomicU64, TenantHashBuilder>),
}

impl TenantEntries {
    #[inline]
    pub(super) fn get<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<&AtomicU64>
    where
        TenantKey: Borrow<Q>,
    {
        match self {
            Self::Inline(Some(entry)) if entry.key.borrow() == key => Some(&entry.timestamp),
            Self::Inline(_) => None,
            Self::Many(map) => map.get(key),
        }
    }

    fn first(&self) -> Option<(&TenantKey, &AtomicU64)> {
        match self {
            Self::Inline(slot) => slot.as_ref().map(|entry| (&entry.key, &entry.timestamp)),
            Self::Many(map) => map.iter().next(),
        }
    }

    fn upsert_locked(
        &mut self,
        key: &TenantKey,
        initial: u64,
        on_existing: impl FnOnce(&AtomicU64),
    ) -> bool {
        if let Some(stamp) = self.get(key) {
            on_existing(stamp);
            return false;
        }
        let entry = InlineEntry {
            key: key.clone(),
            timestamp: AtomicU64::new(initial),
        };
        match self {
            Self::Inline(slot @ None) => *slot = Some(entry),
            Self::Inline(slot) => {
                let mut map = HashMap::with_capacity_and_hasher(
                    TENANT_MAP_INITIAL_CAPACITY,
                    TenantHashBuilder::default(),
                );
                if let Some(existing) = slot.take() {
                    map.insert(existing.key, existing.timestamp);
                }
                map.insert(entry.key, entry.timestamp);
                *self = Self::Many(map);
            }
            Self::Many(map) => {
                map.insert(entry.key, entry.timestamp);
            }
        }
        true
    }
}

pub(super) struct TenantEntry {
    pub(super) key: TenantKey,
    pub(super) timestamp: u64,
}

impl TenantEntry {
    pub(super) fn key(&self) -> &TenantKey {
        &self.key
    }

    pub(super) fn value(&self) -> &u64 {
        &self.timestamp
    }
}

pub(super) type TenantsIter =
    std::iter::Chain<std::option::IntoIter<TenantEntry>, std::vec::IntoIter<TenantEntry>>;

impl IntoIterator for &NodeTenants {
    type Item = TenantEntry;
    type IntoIter = TenantsIter;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Per-node tenant stamp map with inline single-tenant storage and shared-lock atomic stamps.
/// `align(64)` isolates the lock and inline slot from adjacent `Node` fields to avoid false
/// sharing. All timestamp atomics use `Ordering::Relaxed`: stamps are scalar LRU hints
/// synchronizing no other memory, while structural transitions are synchronized by `RwLock`.
#[repr(align(64))]
pub(super) struct NodeTenants {
    entries: RwLock<TenantEntries>,
}

impl Clone for NodeTenants {
    fn clone(&self) -> Self {
        let clone_stamp = |stamp: &AtomicU64| AtomicU64::new(stamp.load(Ordering::Relaxed));
        let entries = match &*self.entries.read() {
            TenantEntries::Inline(slot) => {
                TenantEntries::Inline(slot.as_ref().map(|entry| InlineEntry {
                    key: entry.key.clone(),
                    timestamp: clone_stamp(&entry.timestamp),
                }))
            }
            TenantEntries::Many(map) => TenantEntries::Many(
                map.iter()
                    .map(|(key, stamp)| (key.clone(), clone_stamp(stamp)))
                    .collect(),
            ),
        };
        Self {
            entries: RwLock::new(entries),
        }
    }
}

/// [`NodeTenants::tenants_of_hit`] for many: the walks have no registers left for its loops.
#[inline(never)]
fn holders_of_hit(
    map: &HashMap<TenantKey, AtomicU64, TenantHashBuilder>,
    named: &mut TenantKey,
) -> Vec<TenantId> {
    let before = named.clone();
    let mut listed = [&before; MATCHED_TENANTS_CAP];
    for (slot, key) in listed.iter_mut().zip(map.keys()) {
        *slot = key;
    }
    let listed = &listed[..map.len().min(MATCHED_TENANTS_CAP)];
    if !listed.contains(&&before) && !map.contains_key(&before) {
        named.clone_from(listed[0]);
    }
    listed.iter().map(|key| Arc::clone(key)).collect()
}

/// Held read guard on [`NodeTenants`] for inspecting multiple path nodes at one instant.
pub(super) struct TenantsReadGuard<'a>(RwLockReadGuard<'a, TenantEntries>);

impl TenantsReadGuard<'_> {
    pub(super) fn is_empty(&self) -> bool {
        matches!(*self.0, TenantEntries::Inline(None))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn tenants_of_hit(&self, named: &mut TenantKey) -> Vec<TenantId> {
        match &*self.0 {
            TenantEntries::Inline(None) => Vec::new(),
            TenantEntries::Inline(Some(entry)) => {
                *named = entry.key.clone();
                vec![Arc::clone(&entry.key)]
            }
            TenantEntries::Many(map) => holders_of_hit(map, named),
        }
    }
}

impl NodeTenants {
    pub(super) fn new() -> Self {
        Self {
            entries: RwLock::new(TenantEntries::Inline(None)),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(*self.entries.read(), TenantEntries::Inline(None))
    }

    #[inline]
    pub(super) fn contains_key<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> bool
    where
        TenantKey: Borrow<Q>,
    {
        self.entries.read().get(key).is_some()
    }

    #[inline]
    pub(super) fn get<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<u64>
    where
        TenantKey: Borrow<Q>,
    {
        Some(self.entries.read().get(key)?.load(Ordering::Relaxed))
    }

    #[inline]
    pub(super) fn touch_existing(&self, key: &TenantKey, timestamp: u64) -> bool {
        if let Some(stamp) = self.entries.read().get(key) {
            stamp.fetch_max(timestamp, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// [`Self::restamp`] whose first draw is an `epoch` drawn before. Inlines the uncontended case.
    /// False only if `key` is not here at first. Else, by when the lock goes, its stamp is `epoch`
    /// or a newer one: a removal that takes it after that wins.
    #[inline(always)]
    pub(super) fn restamp_drawn(
        &self,
        key: &TenantKey,
        epoch: u64,
        next: impl Fn() -> u64,
    ) -> bool {
        let entries = self.entries.read();
        let Some(stamp) = entries.get(key) else {
            return false;
        };
        let seen = stamp.load(Ordering::Relaxed);
        #[cfg(test)]
        tests::touch_order_tests::before_exchange();
        if seen <= epoch
            && stamp
                .compare_exchange(seen, epoch, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            return true;
        }
        self.restamp_contended(entries, key, seen, epoch, next);
        true
    }

    /// A stamp that moved after it was `seen` may still be an old one: the lock goes only where a
    /// newer one stands.
    #[cold]
    #[inline(never)]
    fn restamp_contended(
        &self,
        entries: RwLockReadGuard<'_, TenantEntries>,
        key: &TenantKey,
        seen: u64,
        epoch: u64,
        next: impl Fn() -> u64,
    ) {
        let raised = |stamp: &AtomicU64| stamp.fetch_max(epoch, Ordering::Relaxed) <= epoch;
        if seen <= epoch && entries.get(key).is_some_and(raised) {
            return;
        }
        drop(entries);
        #[cfg(test)]
        tests::touch_order_tests::before_second_look();
        let mut drawn = Some(epoch);
        self.restamp(key, || drawn.take().unwrap_or_else(&next));
    }

    /// Stamps `key` with `next` under the read lock; drops to the write lock only to lower a
    /// foreign stamp ahead of the local clock. When `seen > draw`, a second `next()` distinguishes
    /// a foreign stamp (`seen >= second`) from a concurrent local writer (`seen < second`);
    /// drawing again under `write()` prevents ABA and stale-epoch regressions.
    /// Every local stamp is older than that draw, so `fetch_min` lowers only a foreign one.
    pub(super) fn restamp(&self, key: &TenantKey, mut next: impl FnMut() -> u64) {
        let is_foreign = self.entries.read().get(key).is_some_and(|stamp| {
            let draw = next();
            let seen = stamp.fetch_max(draw, Ordering::Relaxed);
            seen > draw && seen >= next()
        });
        if is_foreign {
            if let Some(stamp) = self.entries.write().get(key) {
                stamp.fetch_min(next(), Ordering::Relaxed);
            }
        }
    }

    pub(super) fn insert(&self, key: TenantKey, value: u64) -> Option<u64> {
        let mut previous = None;
        self.upsert(&key, value, |stamp| {
            previous = Some(stamp.swap(value, Ordering::Relaxed));
        });
        previous
    }

    #[inline]
    pub(super) fn upsert_max(&self, key: &TenantKey, timestamp: u64) -> bool {
        self.upsert(key, timestamp, |stamp| {
            stamp.fetch_max(timestamp, Ordering::Relaxed);
        })
    }

    #[inline]
    pub(super) fn upsert(
        &self,
        key: &TenantKey,
        initial: u64,
        on_existing: impl FnOnce(&AtomicU64),
    ) -> bool {
        if let Some(stamp) = self.entries.read().get(key) {
            on_existing(stamp);
            return false;
        }
        self.upsert_slow(key, initial, on_existing)
    }

    #[cold]
    #[inline(never)]
    fn upsert_slow(
        &self,
        key: &TenantKey,
        initial: u64,
        on_existing: impl FnOnce(&AtomicU64),
    ) -> bool {
        self.entries
            .write()
            .upsert_locked(key, initial, on_existing)
    }

    pub(super) fn remove<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<(TenantKey, u64)>
    where
        TenantKey: Borrow<Q>,
    {
        self.remove_if(key, |_, _| true)
    }

    pub(super) fn remove_if<Q: Hash + Eq + ?Sized>(
        &self,
        key: &Q,
        predicate: impl FnOnce(&TenantKey, &u64) -> bool,
    ) -> Option<(TenantKey, u64)>
    where
        TenantKey: Borrow<Q>,
    {
        let mut guard = self.entries.write();
        let (removed_key, removed_stamp) = match &mut *guard {
            TenantEntries::Inline(slot) => {
                let entry = slot.take_if(|entry| {
                    entry.key.borrow() == key && predicate(&entry.key, entry.timestamp.get_mut())
                })?;
                (entry.key, entry.timestamp)
            }
            TenantEntries::Many(map) => {
                let (existing_key, existing_stamp) = map.get_key_value(key)?;
                if !predicate(existing_key, &existing_stamp.load(Ordering::Relaxed)) {
                    return None;
                }
                let removed = map.remove_entry(key)?;
                if map.len() == 1 {
                    let surviving = std::mem::take(map).into_iter().next().map(
                        |(surviving_key, surviving_stamp)| InlineEntry {
                            key: surviving_key,
                            timestamp: surviving_stamp,
                        },
                    );
                    *guard = TenantEntries::Inline(surviving);
                } else {
                    // Halves a table under 25% load. `shrink_to` compares bucket counts, whereas
                    // `capacity()` leaves out the slots that removals turned into tombstones.
                    map.shrink_to((2 * (map.len() + 1)).max(TENANT_MAP_MIN_SHRINK_CAPACITY));
                }
                removed
            }
        };
        Some((removed_key, removed_stamp.into_inner()))
    }

    pub(super) fn clear(&self) {
        *self.entries.write() = TenantEntries::Inline(None);
    }

    #[inline]
    pub(super) fn matched_tenants(&self) -> Vec<TenantId> {
        match &*self.entries.read() {
            TenantEntries::Inline(None) => Vec::new(),
            TenantEntries::Inline(Some(entry)) => vec![Arc::clone(&entry.key)],
            TenantEntries::Many(map) => map
                .keys()
                .take(MATCHED_TENANTS_CAP)
                .map(|key| Arc::clone(key))
                .collect(),
        }
    }

    pub(super) fn read_guard(&self) -> TenantsReadGuard<'_> {
        TenantsReadGuard(self.entries.read())
    }

    /// The tenants a hit lists and, by `named`, the one it names, as of one moment: `named` changes
    /// where it does not hold the node and another tenant does. Empty where nobody is left.
    #[inline(always)]
    pub(super) fn tenants_of_hit(&self, named: &mut TenantKey) -> Vec<TenantId> {
        match &*self.entries.read() {
            TenantEntries::Inline(None) => Vec::new(),
            TenantEntries::Inline(Some(entry)) => {
                *named = entry.key.clone();
                vec![Arc::clone(&entry.key)]
            }
            TenantEntries::Many(map) => holders_of_hit(map, named),
        }
    }

    /// Like [`Self::tenants_of_hit`], writing holder keys into a stack buffer with no heap
    /// allocation or `Arc` clones. Returns the number of keys written (`0` when unowned).
    #[cold]
    #[inline(never)]
    pub(super) fn capture_hit_keys(
        &self,
        named: &mut TenantKey,
        out: &mut [Option<TenantKey>; MATCHED_TENANTS_CAP],
    ) -> usize {
        match &*self.entries.read() {
            TenantEntries::Inline(None) => 0,
            TenantEntries::Inline(Some(entry)) => {
                *named = entry.key.clone();
                out[0] = Some(entry.key.clone());
                1
            }
            TenantEntries::Many(map) => {
                let mut len = 0;
                for key in map.keys().take(MATCHED_TENANTS_CAP) {
                    out[len] = Some(key.clone());
                    len += 1;
                }
                if !map.contains_key(named) {
                    if let Some(first) = out[0].as_ref() {
                        named.clone_from(first);
                    }
                }
                len
            }
        }
    }

    pub(super) fn first_key(&self) -> Option<TenantKey> {
        self.entries.read().first().map(|(key, _)| key.clone())
    }

    pub(super) fn touch_first(&self, timestamp: u64) -> Option<TenantKey> {
        let guard = self.entries.read();
        let (key, stamp) = guard.first()?;
        stamp.fetch_max(timestamp, Ordering::Relaxed);
        Some(key.clone())
    }

    /// Snapshots all entries while holding the read guard and drops the lock before returning, so
    /// callers may probe children or size maps freely. Only fallback path snapshots hold multiple
    /// `NodeTenants` read guards via [`Self::read_guard`], strictly root-down after edge guards.
    pub(super) fn iter(&self) -> TenantsIter {
        let snapshot = |key: &TenantKey, stamp: &AtomicU64| TenantEntry {
            key: key.clone(),
            timestamp: stamp.load(Ordering::Relaxed),
        };
        let (single, many) = match &*self.entries.read() {
            TenantEntries::Inline(slot) => (
                slot.as_ref()
                    .map(|entry| snapshot(&entry.key, &entry.timestamp)),
                Vec::new(),
            ),
            TenantEntries::Many(map) => (
                None,
                map.iter()
                    .map(|(key, stamp)| snapshot(key, stamp))
                    .collect(),
            ),
        };
        single.into_iter().chain(many)
    }

    /// Every stamp by tenant name, in one buffer sorted in place after the lock is released.
    pub(super) fn snapshot_sorted(&self) -> Vec<(TenantId, u64)> {
        let mut entries = match &*self.entries.read() {
            TenantEntries::Inline(None) => Vec::new(),
            TenantEntries::Inline(Some(entry)) => vec![(
                Arc::clone(&entry.key),
                entry.timestamp.load(Ordering::Relaxed),
            )],
            TenantEntries::Many(map) => map
                .iter()
                .map(|(key, stamp)| (Arc::clone(key), stamp.load(Ordering::Relaxed)))
                .collect(),
        };
        entries.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        entries
    }

    pub(super) fn for_each_key_mut(&mut self, mut visit: impl FnMut(&TenantKey)) {
        match self.entries.get_mut() {
            TenantEntries::Inline(slot) => {
                if let Some(entry) = slot {
                    visit(&entry.key);
                }
            }
            TenantEntries::Many(map) => {
                for key in map.keys() {
                    visit(key);
                }
            }
        }
    }

    /// Ensures `key` has a row and returns a read guard. Downgrading the write lock in place keeps
    /// concurrent `remove_if` calls out while the caller sets `root_tenants`, preventing a stale
    /// bit from outliving a removed row.
    pub(super) fn ensure_zero_guard(&self, key: &TenantKey) -> RwLockReadGuard<'_, TenantEntries> {
        let read = self.entries.read();
        if read.get(key).is_some() {
            return read;
        }
        drop(read);
        let mut write = self.entries.write();
        if write.upsert_locked(key, 0, |_| {}) {
            #[cfg(test)]
            TENANT_ROW_WRITES.with(|writes| writes.set(writes.get() + 1));
        }
        RwLockWriteGuard::downgrade(write)
    }

    #[cfg(test)]
    pub(super) fn read_lock(&self) -> RwLockReadGuard<'_, TenantEntries> {
        self.entries.read()
    }

    #[cfg(test)]
    pub(super) fn write_lock(&self) -> RwLockWriteGuard<'_, TenantEntries> {
        self.entries.write()
    }

    #[cfg(test)]
    pub(super) fn is_write_locked(&self) -> bool {
        self.entries.try_read().is_none()
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        match &*self.entries.read() {
            TenantEntries::Inline(_) => 0,
            TenantEntries::Many(map) => map.capacity(),
        }
    }
}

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
/// Holds `counts` then `root_map`'s read guard while setting the bit; removals clear the bit
/// under `counts`'s shard write lock or `root_map`'s node write lock so no bit outlives its row.
#[inline]
pub(super) fn ensure_root_rows(
    root_tenants: &TenantBitset,
    root_map: &NodeTenants,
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
    root_map: &NodeTenants,
    counts: &SizeMap,
    tenant: &TenantKey,
) {
    let _count_guard = ensure_row_guard(counts, tenant);
    let _root_guard = root_map.ensure_zero_guard(tenant);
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

pub(super) const LEAF_EVICTING: u32 = 1 << 31;

#[cold]
#[inline(never)]
pub(super) fn lock_leaf_state(state: &AtomicU32, step: impl Fn(u32) -> Option<u32>) -> u32 {
    let mut spins = 0u32;
    loop {
        if let Ok(prev) = state.try_update(Ordering::Acquire, Ordering::Relaxed, &step) {
            return prev;
        }
        if spins < 16 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

#[inline]
pub(super) fn acquire_leaf_state(state: &AtomicU32) {
    let cas = state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed);
    if cas.is_err() {
        lock_leaf_state(state, |s| (s < !LEAF_EVICTING).then_some(s + 1));
    }
}

/// Exclusive leaf-eviction guard; never lock a parent's `children` shard while held.
pub(super) struct EvictGuard<'a>(&'a AtomicU32);
impl<'a> EvictGuard<'a> {
    pub(super) fn lock(state: &'a AtomicU32) -> Self {
        let prev = lock_leaf_state(state, |s| (s < LEAF_EVICTING).then_some(s | LEAF_EVICTING));
        let guard = Self(state);
        if prev != 0 {
            lock_leaf_state(state, |s| (s == LEAF_EVICTING).then_some(s));
        }
        guard
    }
}
impl Drop for EvictGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_and(!LEAF_EVICTING, Ordering::Release);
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

/// Optimistic retry attempts before a hit falls back to its final pass.
pub(super) const MAX_HIT_RETRIES: usize = 64;

#[cfg(test)]
#[path = "../tests/unit/common/tests.rs"]
pub(super) mod tests;
