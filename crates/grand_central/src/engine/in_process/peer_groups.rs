//! Which workers of a host's index of cache events read from each other. The host keeps it as it
//! numbers them, so a lookup reads one set by its key.

use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::{
    identity::basic::Worker,
    inference_pool::{is_inference_pool_spec, INFERENCE_POOL_LABEL},
};

use super::overlap::{set, unset};
use crate::document::spec::{AppliedSpec, PeerReadSpec};

/// The groups of an index's workers, each a set of the index's numbers.
#[derive(Default)]
pub struct PeerGroups {
    rows: ArcSwap<PeerRows>,
    writes: Mutex<()>,
}

#[derive(Clone, Default)]
pub(super) struct PeerRows {
    addresses: FxHashMap<u32, Arc<str>>,
    groups: FxHashMap<String, Vec<u64>>,
}

impl PeerGroups {
    /// Puts the worker behind `number` into the groups that `of` answers, and into no other. `of`
    /// runs behind every join before it, so the groups of the last spec in force stand.
    pub fn join(&self, number: u32, address: &str, of: impl FnOnce() -> Vec<String>) {
        let _alone = self.writes.lock();
        let groups = of();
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

    /// Takes out the worker behind `number`, ahead of the index taking the number back.
    pub fn leave(&self, number: u32) {
        self.join(number, "", Vec::new);
    }

    pub(super) fn read(&self) -> Guard<Arc<PeerRows>> {
        self.rows.load()
    }
}

impl PeerRows {
    pub(super) fn numbers(&self, group: &str) -> Option<&[u64]> {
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
    pub fn peer_groups(&self, worker: &dyn Worker) -> Vec<String> {
        let mut groups = Vec::new();
        let mut add = |model: &str| {
            let group = group_of(self.peer_reads_for(model), worker);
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

/// `None` where `worker` states no peer endpoint or lacks the domain's label, and where reads are
/// off. The workers of an `InferencePool` read from each other alone, as its requests stay in it.
pub(super) fn group_of(reads: &PeerReadSpec, worker: &dyn Worker) -> Option<String> {
    let (peer, spec) = (&worker.metadata().peer_prefix, &worker.metadata().spec);
    let peer = peer.as_ref().filter(|_| reads.enabled)?;
    let mut group = peer.identity.to_string();
    let pooled = is_inference_pool_spec(spec).then_some(INFERENCE_POOL_LABEL);
    if let Some(pool) = pooled.and_then(|key| spec.labels.get(key)) {
        group = format!("{group} pool={pool}");
    }
    if let Some(key) = &reads.domain_label {
        group = format!("{group} {key}={}", spec.labels.get(key)?);
    }
    Some(group)
}
