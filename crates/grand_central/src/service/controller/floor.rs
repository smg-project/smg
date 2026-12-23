use std::sync::OnceLock;

use parking_lot::Mutex;

use super::replication::election::{ElectionNotifier, FloorDelivery};
use crate::service::elector::{term_said, TERM_CEILING};

/// With clock-based terms, a gap over 65,536 seconds (about 18 hours) may mean a fault or
/// a later leader whose fence ends this one. Refusing a gateway's claim affects it alone.
pub(crate) const FLOOR_BELIEVED: u64 = 1 << 16;

/// A returned error means refuse that floor without notifying the election.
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

pub(crate) const FLOORS_SPENT_MAX: u64 = 16 * FLOOR_BELIEVED;

pub(crate) const FLOOR_REACH: u64 = TERM_CEILING / 2;

const _: () = assert!(FLOOR_REACH < TERM_CEILING - 1);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Told {
    /// The step-down request was sent. Only this outcome spends budget.
    Said,
    /// A floor no higher than the last sent, no running election, or a delivery error.
    Kept,
    /// Retry at `floor + 1` seconds since 2026-01-01 UTC.
    Ahead { first: bool, retry_second: u64 },
    /// Too little process budget for this floor. `first` marks the first budget refusal.
    Spent { first: bool },
    /// The next take would exceed the reach. `first` marks the first such refusal.
    Past { first: bool },
}

#[derive(Default)]
struct Words {
    said: u64,
    spent: u64,
    out: bool,
    past: bool,
    highest_refused: u64,
}

#[derive(Default)]
pub(crate) struct Floors {
    door: OnceLock<ElectionNotifier>,
    words: Mutex<Words>,
}

impl Floors {
    pub(crate) fn open(&self, door: ElectionNotifier) {
        let _ = self.door.set(door);
    }

    /// Pass only floors above `term` for which [`unbelieved`] returned `None`; the gap is charged
    /// from the higher of `term` and the last floor sent.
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
