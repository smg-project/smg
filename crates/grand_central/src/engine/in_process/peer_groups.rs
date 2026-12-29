//! Which workers of a host's index of cache events read from each other. The host keeps it as it
//! numbers them, so a lookup reads one set by its key.

use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    inference_pool::{is_inference_pool_spec, INFERENCE_POOL_LABEL},
    worker::WorkerStatus,
};

use super::overlap::{set, unset, NUMBERS};
use crate::document::spec::{AppliedSpec, PeerReadSpec};

/// Workers that read from each other: one identity, one `InferencePool`, one value of the label and
/// one side of a `shadow`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeerGroup {
    pub(super) identity: Arc<str>,
    pub(super) inference_pool: Option<String>,
    pub(super) domain: Option<(String, String)>,
    pub(super) copies: bool,
}

/// The groups of an index's workers, each a set of the index's numbers.
#[derive(Default)]
pub struct PeerGroups {
    rows: ArcSwap<PeerRows>,
    writes: Mutex<()>,
}

#[derive(Clone, Default)]
pub(super) struct PeerRows {
    addresses: FxHashMap<u32, Arc<str>>,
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
        self.write(&alone, number, worker.url(), groups);
    }

    /// Takes out the worker behind `number`, and lets `take_back` free the number ahead of any join.
    pub fn leave(&self, number: u32, take_back: impl FnOnce()) {
        let alone = self.writes.lock();
        self.write(&alone, number, "", Vec::new());
        take_back();
    }

    fn write(&self, _: &MutexGuard<()>, number: u32, address: &str, groups: Vec<PeerGroup>) {
        let rows = self.rows.load();
        if groups.is_empty() && !rows.addresses.contains_key(&number) {
            return;
        }
        let mut rows = PeerRows::clone(&rows);
        rows.groups.retain(|_, numbers| {
            unset(numbers, number as usize);
            numbers.iter().any(|&word| word != 0)
        });
        rows.addresses.remove(&number);
        if !groups.is_empty() {
            rows.addresses.insert(number, address.into());
        }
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
        self.addresses.get(&number).map(|address| &**address)
    }
}

impl AppliedSpec {
    /// The groups `worker` reads in and is read in: one for each way the settings of its models tell
    /// its peers apart, and none where it takes no part.
    #[must_use]
    pub fn peer_groups(&self, worker: &dyn Worker) -> Vec<PeerGroup> {
        let mut groups = Vec::new();
        let mut add = |model: &str| {
            let group = group_of(self, self.peer_reads_for(model), worker);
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
pub(super) fn group_of(
    document: &AppliedSpec,
    reads: &PeerReadSpec,
    worker: &dyn Worker,
) -> Option<PeerGroup> {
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
        copies: document.gets_copies(worker),
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_groups/tests.rs"]
mod tests;
