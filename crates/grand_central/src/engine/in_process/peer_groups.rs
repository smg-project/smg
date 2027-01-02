//! Which workers of a host's index of cache events read from each other. The host keeps it as it
//! numbers them, so a lookup reads one set by its key.

use std::{
    borrow::Borrow,
    hash::{Hash, Hasher},
    ptr,
    sync::{Arc, Weak},
};

use arc_swap::{ArcSwap, ArcSwapOption, Guard};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    inference_pool::{is_inference_pool_spec, INFERENCE_POOL_LABEL},
    labels::SHADOW_LABEL,
    load::state::{LoadKey, LoadSnapshot},
    worker::{WorkerSpec, WorkerStatus},
};

use super::overlap::{is_set, set, unset, NUMBERS};
use crate::document::spec::{AppliedSpec, Digest, PeerReadSpec};

/// Four quarter-ceiling KV bands split into unqueued (`2 * b`) and queued (`2 * b + 1`).
pub(super) const TIERS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PeerDomain<S = String> {
    Default,
    Pairing(S),
    Label(S, S),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Group<I, S> {
    pub(super) identity: I,
    pub(super) inference_pool: Option<S>,
    pub(super) domain: PeerDomain<S>,
    pub(super) side: Side,
    pub(super) shadow_set: Option<S>,
}

/// Workers that read from each other: one identity, one `InferencePool`, one domain,
/// one side of a `shadow` and one set of shadow workers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerGroup(
    pub(super) Group<Arc<str>, String>,
    pub(super) Vec<Option<String>>,
);

pub(super) trait PeerGroupKey {
    fn as_key(&self) -> Group<&str, &str>;
}

impl<I: AsRef<str>, S: AsRef<str>> PeerGroupKey for Group<I, S> {
    fn as_key(&self) -> Group<&str, &str> {
        Group {
            identity: self.identity.as_ref(),
            inference_pool: self.inference_pool.as_ref().map(AsRef::as_ref),
            domain: match &self.domain {
                PeerDomain::Default => PeerDomain::Default,
                PeerDomain::Pairing(p) => PeerDomain::Pairing(p.as_ref()),
                PeerDomain::Label(k, v) => PeerDomain::Label(k.as_ref(), v.as_ref()),
            },
            side: self.side,
            shadow_set: self.shadow_set.as_ref().map(AsRef::as_ref),
        }
    }
}

impl<'a> Borrow<dyn PeerGroupKey + 'a> for Group<Arc<str>, String> {
    fn borrow(&self) -> &(dyn PeerGroupKey + 'a) {
        self
    }
}

impl PartialEq for dyn PeerGroupKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.as_key() == other.as_key()
    }
}

impl Eq for dyn PeerGroupKey + '_ {}

impl Hash for dyn PeerGroupKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_key().hash(state);
    }
}

/// The digest of the sets that a spec's `shadow`s name, and whether the worker is of one.
type Side = Option<(Digest, bool)>;

/// A worker's address, its labels as it joined (held, so no later ones get their place), side,
/// load key, and worker data address.
type Joined = (Arc<str>, Weak<WorkerSpec>, Side, LoadKey, usize);

pub(super) struct BandMasks {
    pub(super) saturated: Vec<u64>,
    pub(super) tiers: [Vec<u64>; TIERS],
}

impl BandMasks {
    pub(super) fn tier_of(&self, number: u32) -> usize {
        self.tiers
            .iter()
            .position(|t| is_set(t, number as usize))
            .unwrap_or(0)
    }
}

struct CachedMasks(u64, Weak<LoadSnapshot>, Vec<(u16, Arc<BandMasks>)>);

/// The groups of an index's workers, each a set of the index's numbers.
#[derive(Default)]
pub struct PeerGroups {
    rows: ArcSwap<PeerRows>,
    writes: Mutex<()>,
    masks: ArcSwapOption<CachedMasks>,
    mask_writes: Mutex<()>,
}

#[derive(Clone, Default)]
pub(super) struct PeerRows {
    version: u64,
    joined: FxHashMap<u32, Joined>,
    groups: FxHashMap<Group<Arc<str>, String>, Vec<u64>>,
    localities: FxHashMap<String, FxHashMap<String, Vec<u64>>>,
}

impl PeerGroups {
    /// Puts `worker` into the groups that `of` answers and into no other, or into none while it is
    /// down. `number` and `of` are asked behind every join and leave before it: a number that was
    /// taken back is not written, and the groups of the last spec in force stand.
    pub fn join(
        &self,
        worker: &dyn Worker,
        number: impl FnOnce() -> Option<u32>,
        of: impl FnOnce() -> Vec<PeerGroup>,
    ) {
        let alone = self.writes.lock();
        let Some(number) = number() else {
            return;
        };
        let joins = is_up(worker) && (number as usize) < NUMBERS;
        let groups = if joins { of() } else { Vec::new() };
        let labels = &worker.metadata().spec;
        let addr = worker as *const dyn Worker as *const () as usize;
        let row = |g: &PeerGroup| {
            let key = LoadKey::for_url(worker.url());
            (
                worker.url().into(),
                Arc::downgrade(labels),
                g.0.side,
                key,
                addr,
            )
        };
        let mut locs = Vec::new();
        for label in groups.iter().flat_map(|g| &g.1) {
            if let Some(v) = locality_value(label.as_deref(), worker) {
                let pair = (label.clone().unwrap_or_default(), v.to_owned());
                if !locs.contains(&pair) {
                    locs.push(pair);
                }
            }
        }
        self.write(&alone, number, groups.first().map(row), (groups, locs));
    }

    /// Takes out the worker behind `number`, and lets `take_back` free the number ahead of any join.
    pub fn leave(&self, number: u32, take_back: impl FnOnce()) {
        let alone = self.writes.lock();
        self.write(&alone, number, None, (Vec::new(), Vec::new()));
        take_back();
    }

    fn write(
        &self,
        _: &MutexGuard<()>,
        number: u32,
        row: Option<Joined>,
        (groups, locs): (Vec<PeerGroup>, Vec<(String, String)>),
    ) {
        let rows = self.rows.load();
        if row.is_none() && !rows.joined.contains_key(&number) {
            return;
        }
        let mut rows = PeerRows::clone(&rows);
        rows.version = rows.version.wrapping_add(1);
        rows.groups.retain(|_, numbers| {
            unset(numbers, number as usize);
            numbers.iter().any(|&word| word != 0)
        });
        rows.localities.retain(|_, by_val| {
            by_val.retain(|_, n| {
                unset(n, number as usize);
                n.iter().any(|&w| w != 0)
            });
            !by_val.is_empty()
        });
        rows.joined.remove(&number);
        rows.joined.extend(row.map(|row| (number, row)));
        for group in groups {
            let numbers = rows.groups.entry(group.0).or_default();
            numbers.resize(numbers.len().max(number as usize / 64 + 1), 0);
            set(numbers, number as usize);
        }
        for (k, v) in locs {
            let n = rows.localities.entry(k).or_default().entry(v).or_default();
            n.resize(n.len().max(number as usize / 64 + 1), 0);
            set(n, number as usize);
        }
        if rows.joined.is_empty() {
            self.masks.store(None);
        }
        self.rows.store(Arc::new(rows));
    }

    pub(super) fn read(&self) -> Guard<Arc<PeerRows>> {
        self.rows.load()
    }

    /// Derived saturation and KV/queue tier bitsets built once per `(rows, snap, ceiling)`.
    pub(super) fn masks_for(
        &self,
        rows: &PeerRows,
        snap: &Arc<LoadSnapshot>,
        ceiling: u16,
    ) -> Arc<BandMasks> {
        let same =
            |c: &CachedMasks| c.0 == rows.version && ptr::eq(c.1.as_ptr(), Arc::as_ptr(snap));
        let find = |g: &Guard<Option<Arc<CachedMasks>>>| {
            let c = g.as_deref().filter(|c| same(c))?;
            c.2.iter()
                .find(|&&(k, _)| k == ceiling)
                .map(|(_, b)| Arc::clone(b))
        };
        if let Some(found) = find(&self.masks.load()) {
            return found;
        }
        let _alone = self.mask_writes.lock();
        let hit = self.masks.load();
        if let Some(found) = find(&hit) {
            return found;
        }
        let built = Arc::new(build_band_masks(rows, snap, ceiling));
        let mut by = hit
            .as_deref()
            .filter(|c| same(c))
            .map_or_else(Vec::new, |c| c.2.clone());
        by.push((ceiling, Arc::clone(&built)));
        let next = CachedMasks(rows.version, Arc::downgrade(snap), by);
        self.masks.store(Some(Arc::new(next)));
        built
    }
}

fn build_band_masks(rows: &PeerRows, snap: &LoadSnapshot, ceiling: u16) -> BandMasks {
    let table = snap.scored_rows();
    let (mut saturated, mut tiers): (Vec<u64>, [Vec<u64>; TIERS]) = Default::default();
    let ceil = u32::from(ceiling.max(1));
    for (&number, (_, labels, _, key, addr)) in &rows.joined {
        let row = (labels.strong_count() > 0)
            .then(|| table.get_by_source(key, *addr))
            .flatten();
        let target = match row {
            Some(r) if r.summary.active_kv_permille >= ceiling => &mut saturated,
            Some(r) => {
                let band = (u32::from(r.summary.active_kv_permille) * 4 / ceil) as usize;
                &mut tiers[band * 2 + usize::from(r.summary.queued > 0)]
            }
            None => &mut tiers[0],
        };
        target.resize(target.len().max(number as usize / 64 + 1), 0);
        set(target, number as usize);
    }
    BandMasks { saturated, tiers }
}

impl PeerRows {
    pub(super) fn numbers(&self, group: &dyn PeerGroupKey) -> Option<&[u64]> {
        self.groups.get(group).map(Vec::as_slice)
    }

    pub(super) fn locality_numbers(&self, label: Option<&str>, value: &str) -> Option<&[u64]> {
        self.localities
            .get(label.unwrap_or(""))?
            .get(value)
            .map(Vec::as_slice)
    }

    pub(super) fn address(&self, number: u32) -> Option<&str> {
        self.joined.get(&number).map(|(address, ..)| &**address)
    }

    /// The side `worker` joined on, unless its labels changed since.
    pub(super) fn side(&self, number: u32, worker: &dyn Worker) -> Side {
        let (_, labels, side, ..) = self.joined.get(&number)?;
        side.filter(|_| labels.as_ptr() == Arc::as_ptr(&worker.metadata().spec))
    }
}

impl AppliedSpec {
    /// The groups `worker` reads in and is read in: one for each way the settings of its models tell
    /// its peers apart, and none where it takes no part.
    #[must_use]
    pub fn peer_groups(&self, worker: &dyn Worker) -> Vec<PeerGroup> {
        let mut groups = Vec::new();
        let side = self.side_of(worker);
        let mut add = |model: &str| {
            let group = group_of(self.peer_reads_for(model), worker, side);
            if let Some(group) = group.filter(|group| !groups.contains(group)) {
                groups.push(group);
            }
        };
        add(worker.model_id());
        worker.any_model(&mut |card| {
            add(&card.id);
            false
        });
        let locs_for = |group: &Group<Arc<str>, String>| {
            let mut locs = Vec::new();
            for r in self.peer_reads_all() {
                if key_of(r, worker, side).is_some_and(|g| g.as_key() == group.as_key())
                    && !locs.contains(&r.locality_label)
                {
                    locs.push(r.locality_label.clone());
                }
            }
            locs
        };
        groups
            .into_iter()
            .map(|g| {
                let l = locs_for(&g);
                PeerGroup(g, l)
            })
            .collect()
    }
}

/// A worker that drains takes no request and still answers a read.
pub(super) fn is_up(worker: &dyn Worker) -> bool {
    matches!(
        worker.status(),
        WorkerStatus::Ready | WorkerStatus::Draining
    )
}

/// `None` where `worker` states no peer endpoint or lacks `domain_label`, or reads are off.
/// Unset `domain_label` groups by `pairing_protocol` when stated, else one shared default group.
/// The workers of an `InferencePool` read from each other alone, as its requests stay in it.
pub(super) fn key_of<'a>(
    reads: &'a PeerReadSpec,
    worker: &'a dyn Worker,
    side: Side,
) -> Option<Group<&'a Arc<str>, &'a str>> {
    let (peer, spec) = (&worker.metadata().peer_prefix, &worker.metadata().spec);
    let peer = peer.as_ref().filter(|_| reads.enabled)?;
    let label = |key: &str| spec.labels.get(key).map(String::as_str);
    let explicit = worker.pd_pairing().explicit();
    let domain = match reads.domain_label.as_deref() {
        Some(key) => PeerDomain::Label(key, label(key)?),
        None => explicit.map_or(PeerDomain::Default, PeerDomain::Pairing),
    };
    let pooled = is_inference_pool_spec(spec).then_some(INFERENCE_POOL_LABEL);
    Some(Group {
        identity: &peer.identity,
        inference_pool: pooled.and_then(label),
        domain,
        side,
        shadow_set: label(SHADOW_LABEL),
    })
}

pub(super) fn locality_value<'a>(label: Option<&str>, worker: &'a dyn Worker) -> Option<&'a str> {
    let raw = match label {
        Some(key) => worker.metadata().spec.labels.get(key).map(String::as_str)?,
        None => worker.bootstrap_host(),
    };
    (!raw.is_empty()).then_some(raw)
}

fn group_of(
    reads: &PeerReadSpec,
    worker: &dyn Worker,
    side: Side,
) -> Option<Group<Arc<str>, String>> {
    let g = key_of(reads, worker, side)?;
    Some(Group {
        identity: Arc::clone(g.identity),
        inference_pool: g.inference_pool.map(str::to_owned),
        domain: match g.domain {
            PeerDomain::Default => PeerDomain::Default,
            PeerDomain::Pairing(p) => PeerDomain::Pairing(p.to_owned()),
            PeerDomain::Label(k, v) => PeerDomain::Label(k.to_owned(), v.to_owned()),
        },
        side: g.side,
        shadow_set: g.shadow_set.map(str::to_owned),
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_groups/tests.rs"]
mod tests;
