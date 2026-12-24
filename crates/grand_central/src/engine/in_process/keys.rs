use std::sync::Arc;

use smg_worker::identity::basic::Worker;

use super::{loaded::Loaded, made::Made};
use crate::engine::{
    decision::Decision,
    framework::{Engine, PoolRows, Scorer},
    records::{Live, PoolRecords},
    view::{Candidate, Constraints, RequestFacts, WorkerId},
};

struct ListRows<'a> {
    records: &'a PoolRecords,
    workers: &'a [Arc<dyn Worker>],
    live: &'a Live<'a>,
}

impl PoolRows for ListRows<'_> {
    fn len(&self) -> usize {
        self.records.len()
    }

    fn read(&self, place: u32) -> Option<Candidate> {
        self.records.read(self.workers, self.live, place)
    }

    fn place_of(&self, id: WorkerId) -> Option<u32> {
        self.records.place_of(id)
    }

    fn generation(&self) -> u64 {
        self.records.generation()
    }
}

/// Pass the list that produced `records`; on `None`, ask [`crate::engine::records::decide`] for the
/// whole decision with the same `facts`.
#[inline]
pub(super) fn decide(
    own: Loaded<'_, '_>,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    late: Option<&Made<'_, '_>>,
) -> Option<Decision> {
    let engine = own.document.spec.engine();
    facts.now_micros = live.now_micros();
    let rows = ListRows {
        records,
        workers,
        live,
    };
    let first_alone = move || live.is_unread() && late.is_some_and(Made::names_first_target_alone);
    let own_ring = |p, s: &dyn Scorer| records.ring_for(p, s, own.lists.get().is_none());
    engine.decide_keyed_among(facts, &rows, cx, own_ring, records.regular(), first_alone)
}

#[inline]
pub(super) fn decide_pin(
    engine: &Engine,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
) -> Option<Decision> {
    facts.now_micros = live.now_micros();
    let rows = ListRows {
        records,
        workers,
        live,
    };
    engine.decide_pin_among(facts, &rows, cx)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/keys/tests.rs"]
mod tests;
