//! Which workers of a host's index of cache events read from each other. The host keeps it as it
//! numbers them, so a lookup reads one set by its key.

use std::sync::{Arc, Weak};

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

/// Workers that read from each other: one identity, one `InferencePool`, one value of the label,
/// one side of a `shadow` and one set of shadow workers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerGroup {
    pub(super) identity: Arc<str>,
    pub(super) inference_pool: Option<String>,
    pub(super) domain: Option<(String, String)>,
    pub(super) side: Side,
    pub(super) shadow_set: Option<String>,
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
    groups: FxHashMap<PeerGroup, Vec<u64>>,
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
        let row = |group: &PeerGroup| (worker.url().into(), Arc::downgrade(labels), group.side);
        self.write(&alone, number, groups.first().map(row), groups);
    }

    /// Takes out the worker behind `number`, and lets `take_back` free the number ahead of any join.
    pub fn leave(&self, number: u32, take_back: impl FnOnce()) {
        let alone = self.writes.lock();
        self.write(&alone, number, None, Vec::new());
        take_back();
    }

    fn write(&self, _: &MutexGuard<()>, number: u32, row: Option<Joined>, groups: Vec<PeerGroup>) {
        let rows = self.rows.load();
        if row.is_none() && !rows.joined.contains_key(&number) {
            return;
        }
        let mut rows = PeerRows::clone(&rows);
        rows.groups.retain(|_, numbers| {
            unset(numbers, number as usize);
            numbers.iter().any(|&word| word != 0)
        });
        rows.joined.remove(&number);
        rows.joined.extend(row.map(|row| (number, row)));
        for group in groups {
            let numbers = rows.groups.entry(group).or_default();
            numbers.resize(numbers.len().max(number as usize / 64 + 1), 0);
            set(numbers, number as usize);
        }
        self.rows.store(Arc::new(rows));
    }

    pub(super) fn read(&self) -> Guard<Arc<PeerRows>> {
        self.rows.load()
    }
}

impl PeerRows {
    pub(super) fn numbers(&self, group: &PeerGroup) -> Option<&[u64]> {
        self.groups.get(group).map(Vec::as_slice)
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

/// `None` where `worker` states no peer endpoint or lacks the domain's label, and where reads are
/// off. The workers of an `InferencePool` read from each other alone, as its requests stay in it.
pub(super) fn group_of(reads: &PeerReadSpec, worker: &dyn Worker, side: Side) -> Option<PeerGroup> {
    let (peer, spec) = (&worker.metadata().peer_prefix, &worker.metadata().spec);
    let peer = peer.as_ref().filter(|_| reads.enabled)?;
    let domain = match &reads.domain_label {
        Some(key) => Some((key.clone(), spec.labels.get(key)?.clone())),
        None => None,
    };
    let pooled = is_inference_pool_spec(spec).then_some(INFERENCE_POOL_LABEL);
    Some(PeerGroup {
        identity: Arc::clone(&peer.identity),
        inference_pool: pooled.and_then(|key| spec.labels.get(key)).cloned(),
        domain,
        side,
        shadow_set: spec.labels.get(SHADOW_LABEL).cloned(),
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_groups/tests.rs"]
mod tests;
