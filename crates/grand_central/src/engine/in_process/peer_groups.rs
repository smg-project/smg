//! Which workers of a host's index of cache events read from each other. The host keeps it as it
//! numbers them, so a lookup reads one set by its key.

use std::{
    borrow::Borrow,
    hash::{Hash, Hasher},
    sync::{Arc, Weak},
};

use arc_swap::{ArcSwap, Guard};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    inference_pool::{is_inference_pool_spec, INFERENCE_POOL_LABEL},
    labels::SHADOW_LABEL,
    worker::{WorkerSpec, WorkerStatus},
};

use super::overlap::{set, unset, NUMBERS};
use crate::document::spec::{AppliedSpec, Digest, PeerReadSpec};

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
    pub(super) Option<String>,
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

/// A worker's address, its labels as it joined (held, so no later ones get their place) and side.
type Joined = (Arc<str>, Weak<WorkerSpec>, Side);

/// The groups of an index's workers, each a set of the index's numbers.
#[derive(Default)]
pub struct PeerGroups {
    rows: ArcSwap<PeerRows>,
    writes: Mutex<()>,
}

#[derive(Clone, Default)]
pub(super) struct PeerRows {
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
        let row = |group: &PeerGroup| (worker.url().into(), Arc::downgrade(labels), group.0.side);
        let locs: Vec<_> = groups
            .iter()
            .filter_map(|g| {
                locality_value(g.1.as_deref(), worker)
                    .map(|v| (g.1.clone().unwrap_or_default(), v.to_owned()))
            })
            .collect();
        self.write(&alone, number, groups.first().map(row), groups, locs);
    }

    /// Takes out the worker behind `number`, and lets `take_back` free the number ahead of any join.
    pub fn leave(&self, number: u32, take_back: impl FnOnce()) {
        let alone = self.writes.lock();
        self.write(&alone, number, None, Vec::new(), Vec::new());
        take_back();
    }

    fn write(
        &self,
        _: &MutexGuard<()>,
        number: u32,
        row: Option<Joined>,
        groups: Vec<PeerGroup>,
        locs: Vec<(String, String)>,
    ) {
        let rows = self.rows.load();
        if row.is_none() && !rows.joined.contains_key(&number) {
            return;
        }
        let mut rows = PeerRows::clone(&rows);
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
        self.rows.store(Arc::new(rows));
    }

    pub(super) fn read(&self) -> Guard<Arc<PeerRows>> {
        self.rows.load()
    }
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
        let (_, labels, side) = self.joined.get(&number)?;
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
        groups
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

fn group_of(reads: &PeerReadSpec, worker: &dyn Worker, side: Side) -> Option<PeerGroup> {
    let g = key_of(reads, worker, side)?;
    Some(PeerGroup(
        Group {
            identity: Arc::clone(g.identity),
            inference_pool: g.inference_pool.map(str::to_owned),
            domain: match g.domain {
                PeerDomain::Default => PeerDomain::Default,
                PeerDomain::Pairing(p) => PeerDomain::Pairing(p.to_owned()),
                PeerDomain::Label(k, v) => PeerDomain::Label(k.to_owned(), v.to_owned()),
            },
            side: g.side,
            shadow_set: g.shadow_set.map(str::to_owned),
        },
        reads.locality_label.clone(),
    ))
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_groups/tests.rs"]
mod tests;
