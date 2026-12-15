//! Gateways raise their floor from replicas' `Leader` replies. A floor above the leading term
//! can reveal a missed loss of leadership or a wiped lease. Refuse the gateway frame or
//! standby hello reporting a higher term whether or not the election hears about it.
//!
//! Both sources share one notifier, range, budget and reach. Forward only floors above
//! the highest sent and within those limits. The election remembers the floor on receipt,
//! so the next take must exceed it. A replica still leading below it tries to release
//! the lease. Even with no budget left, the fence stops a replica that lost leadership.
//!
//! Lone leaders and those using a Kubernetes Lease without a second term record refuse
//! to forward a floor until the clock passes it. Losing the record could otherwise let
//! a later leader repeat a term, and a future floor could block all gateways.

use std::sync::OnceLock;

use parking_lot::Mutex;

use super::replication::election::{ElectionNotifier, FloorDelivery};
use crate::service::elector::{term_said, TERM_CEILING};

/// With clock-based terms, a gap over 65,536 seconds (about 18 hours) may mean a fault or
/// a later leader whose fence ends this one. Refusing a gateway's claim affects it alone.
pub(crate) const FLOOR_BELIEVED: u64 = 1 << 16;

/// For a floor above `term`, return a field error if the gap exceeds [`FLOOR_BELIEVED`] or
/// the successor reaches or exceeds the ceiling. Refuse that floor without notifying the election.
pub(crate) fn unbelieved(floor: u64, term: u64) -> Option<String> {
    if floor.saturating_sub(term) > FLOOR_BELIEVED {
        return Some(format!(
            "term_floor is {floor}: a floor is believed up to {FLOOR_BELIEVED} above this controller's term {term}"
        ));
    }
    term_said(Some(floor)).is_err().then(|| {
        format!("term_floor is {floor}: its next term is not below the election's ceiling")
    })
}

/// A fault may cost a floor or two. Limit advances from floors to 1/2048 of the term
/// space per process so repeated claims cannot consume all remaining terms in one run.
pub(crate) const FLOORS_SPENT_MAX: u64 = 16 * FLOOR_BELIEVED;

/// The budget resets on restart but the lease keeps its term. Reserve the upper half
/// for handovers across process lifetimes.
pub(crate) const FLOOR_REACH: u64 = TERM_CEILING / 2;

// A floor under the reach always leaves a term to take.
const _: () = assert!(FLOOR_REACH < TERM_CEILING - 1);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Told {
    /// The step-down request was sent. Only this outcome spends budget.
    Said,
    /// A floor no higher than the last sent, no running election, or a delivery error.
    Kept,
    /// The clock hasn't passed the floor. Retry at `floor + 1` seconds since 2026-01-01 UTC.
    /// Only a new high among these refusals sets `first` and warrants a warning.
    Ahead { first: bool, retry_second: u64 },
    /// Too little process budget for this floor. `first` marks the first budget refusal.
    Spent { first: bool },
    /// The next take would exceed the reach. `first` marks the first such refusal.
    Past { first: bool },
}

#[derive(Default)]
struct Words {
    /// Highest floor sent to the election, initially zero.
    said: u64,
    spent: u64,
    out: bool,
    past: bool,
    highest_refused: u64,
}

#[derive(Default)]
pub(crate) struct Floors {
    /// Before the election opens, floors are discarded. The gateway repeats its floor next frame.
    door: OnceLock<ElectionNotifier>,
    /// Only a believed floor above the leading term takes this lock.
    words: Mutex<Words>,
}

impl Floors {
    /// Only the first call sets the election notifier.
    pub(crate) fn open(&self, door: ElectionNotifier) {
        let _ = self.door.set(door);
    }

    /// Pass only floors above `term` for which [`unbelieved`] returned `None`.
    /// Charge the gap to `floor + 1` from the higher of `term` and the last floor sent.
    /// This excludes advances in `term` due to clock jumps.
    pub(crate) fn say(&self, floor: u64, term: u64) -> Told {
        let Some(door) = self.door.get() else {
            return Told::Kept;
        };
        let mut words = self.words.lock();
        if words.said >= floor {
            return Told::Kept;
        }
        if floor >= FLOOR_REACH {
            let first = !words.past;
            words.past = true;
            return Told::Past { first };
        }
        let moved = floor - words.said.max(term) + 1;
        if words.spent + moved > FLOORS_SPENT_MAX {
            let first = !words.out;
            words.out = true;
            return Told::Spent { first };
        }
        match door.saw(floor) {
            Ok(FloorDelivery::Sent) => {}
            Ok(FloorDelivery::Ahead { retry_second }) => {
                let first = floor > words.highest_refused;
                words.highest_refused = words.highest_refused.max(floor);
                return Told::Ahead {
                    first,
                    retry_second,
                };
            }
            Ok(FloorDelivery::Stopped) | Err(_) => return Told::Kept,
        }
        words.spent += moved;
        words.said = floor;
        Told::Said
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/floor/tests.rs"]
mod tests;
