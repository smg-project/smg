//! A list's rows by worker address and by worker id, built once a list and shared by its tables.

use std::{
    hash::BuildHasher,
    ops::Range,
    sync::{Arc, OnceLock},
};

use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::identity::basic::Worker;

use super::rows_by_id;
use crate::engine::view::WorkerId;

#[derive(Debug, Default)]
pub(super) struct ListRows {
    by_address: OnceLock<RowsByAddress>,
    by_id: OnceLock<RowsById>,
}

impl ListRows {
    pub(super) fn by_address(&self, workers: &[Arc<dyn Worker>]) -> RowsByAddress {
        let built = || RowsByAddress::of(workers);
        self.by_address.get_or_init(built).clone()
    }

    pub(super) fn by_id(&self, ids: &[WorkerId]) -> RowsById {
        let built = || RowsById(Some(Arc::new(rows_by_id(ids))));
        self.by_id.get_or_init(built).clone()
    }
}

/// A list's rows by worker id ([`rows_by_id`]); empty where the list keeps no record.
#[derive(Clone, Debug, Default)]
pub(super) struct RowsById(Option<Arc<FxHashMap<WorkerId, u32>>>);

impl RowsById {
    pub(super) fn row(&self, id: WorkerId) -> Option<u32> {
        self.0.as_ref()?.get(&id).copied()
    }

    #[cfg(test)]
    pub(super) fn is(&self, other: &Self) -> bool {
        one_built(self.0.as_ref(), other.0.as_ref())
    }
}

/// The hash a table finds an address by ([`RowsByAddress::rows_at`]): the crate's map hash, which
/// reads sixteen bytes a step where a key's `fingerprint` reads one. It never leaves the process's
/// table: a row it finds is checked against the address, rows at one address keep their order under
/// any hash, and no answer, trace row, kept record or wire field holds it.
fn address_word(address: &str) -> u64 {
    FxBuildHasher.hash_one(address)
}

/// A list's rows ascending by address hash and then by row, with the run of them at each hash;
/// empty where the host lends no tree and no placement map.
#[derive(Clone, Debug, Default)]
pub(super) struct RowsByAddress(Option<Arc<AddressRuns>>);

#[derive(Debug)]
struct AddressRuns {
    rows: Box<[u32]>,
    runs: FxHashMap<u64, Range<u32>>,
}

impl RowsByAddress {
    fn of(workers: &[Arc<dyn Worker>]) -> Self {
        let word = |worker: &Arc<dyn Worker>| address_word(worker.url());
        let mut by_word: Vec<(u64, u32)> = workers.iter().map(word).zip(0u32..).collect();
        by_word.sort_unstable();
        let mut runs = FxHashMap::with_capacity_and_hasher(by_word.len(), FxBuildHasher);
        for (&(word, _), at) in by_word.iter().zip(0u32..) {
            runs.entry(word).or_insert(at..at).end = at + 1;
        }
        let rows = by_word.iter().map(|&(_, row)| row).collect();
        Self(Some(Arc::new(AddressRuns { rows, runs })))
    }

    /// Calls `each` with every row at `address`, ascending and checked against the address.
    pub(super) fn rows_at(
        &self,
        workers: &[Arc<dyn Worker>],
        address: &str,
        mut each: impl FnMut(u32),
    ) {
        let Some(index) = &self.0 else {
            return;
        };
        let Some(run) = index.runs.get(&address_word(address)) else {
            return;
        };
        let run = index.rows.get(run.start as usize..run.end as usize);
        for &row in run.unwrap_or_default() {
            let worker = workers.get(row as usize);
            if worker.is_some_and(|worker| worker.url() == address) {
                each(row);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn is(&self, other: &Self) -> bool {
        one_built(self.0.as_ref(), other.0.as_ref())
    }
}

#[cfg(test)]
fn one_built<T>(one: Option<&Arc<T>>, other: Option<&Arc<T>>) -> bool {
    matches!((one, other), (Some(one), Some(other)) if Arc::ptr_eq(one, other))
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/overlap/list_rows/tests.rs"]
mod tests;
