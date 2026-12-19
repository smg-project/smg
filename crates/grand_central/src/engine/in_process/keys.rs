//! For keyed requests on the single plan, [`PoolRecords::read`] builds gateway rows
//! on demand. A session pin needs one row. A walk needs only the rows the key reaches
//! on the caller's lent ring.

use std::sync::Arc;

use smg_worker::identity::basic::Worker;

use super::made::Made;
use crate::engine::{
    decision::Decision,
    framework::{Engine, PoolRows},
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

/// Pass the list that produced `records`. This sets [`RequestFacts::now_micros`] to
/// the instant of `live`. On `None`, ask [`crate::engine::records::decide`] for the whole
/// decision with the same `facts`.
///
/// Pass the request the call made as `late`, if any. Shorten a ring walk to its first
/// target only when the call reads no other target and nobody reads the trace's best
/// rows. Ask [`Made::names_first_target_alone`] only when the walk is reached.
///
/// Allow inlining across crates because the host compiles the decision for its maker.
#[inline]
pub(super) fn decide(
    engine: &Engine,
    records: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    live: &Live<'_>,
    facts: &mut RequestFacts<'_>,
    cx: &Constraints<'_>,
    late: Option<&Made<'_, '_>>,
) -> Option<Decision> {
    facts.now_micros = live.now_micros();
    let rows = ListRows {
        records,
        workers,
        live,
    };
    let first_alone = move || live.is_unread() && late.is_some_and(Made::names_first_target_alone);
    engine.decide_keyed_among(facts, &rows, cx, records.regular(), first_alone)
}

/// Try only the indexed sticky-pin path over `records` without walking a ring.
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
