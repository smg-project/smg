//! A gateway's term floor above the term this replica leads under.
//! Gateways learn terms from every replica's `Leader` answer and raise
//! their floor. A leader shown a floor above its own term has not
//! noticed that it lost, or leads under a lease that was wiped beside a
//! gateway that remembers. Its session refuses the frame. A floor the
//! election accepts makes the leader give up the lease and take above it.
//! Lone and Kubernetes leaders refuse a floor until its second passes,
//! so a future floor cannot block every gateway.
//!
//! A floor is believed as told, within a range. One further above the term
//! than [`FLOOR_BELIEVED`], or one whose next term the election cannot
//! take, is refused by its field's name and says nothing.
//!
//! A gateway's word is a lever on the terms, and the terms end
//! ([`crate::service::elector::TERM_CEILING`]). So the floors one process says
//! move the lease up a budget of terms and no more
//! ([`FLOORS_SPENT_MAX`]): past it a floor above the term is refused as
//! before and says nothing. A budget is one process's and the lease
//! outlives every process, so no floor moves the lease past a mark either
//! ([`FLOOR_REACH`]): the terms above it are kept for hand-overs, whatever
//! any process said before.
//!
//! A standby's hello that states a term above the leader's is one more such
//! word. It is said through the same door, within the same range, budget and
//! reach, and its answer to the standby stays the refusal it was.

use std::sync::OnceLock;

use parking_lot::Mutex;

use super::replication::election::{ElectionNotifier, FloorDelivery};
use crate::service::elector::{term_said, TERM_CEILING};

/// How far above the term a gateway's floor is believed. A process starts
/// at a term of the clock's seconds, so a floor more than 65,536 seconds
/// (about 18 hours) above a process's own term is not believed: a fault's
/// (a flipped bit, a gateway moved from another fleet), or the floor of a
/// leader that started that much later than this one, whose fence ends this
/// one anyway. Either costs its own gateway alone.
pub(crate) const FLOOR_BELIEVED: u64 = 1 << 16;

/// Why a floor above `term` is not believed, in the refusal's words; `None`
/// when it is.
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

/// How many terms the floors one process says move the lease up, in all:
/// sixteen times the believed range, a 2,048th of the terms an election
/// can take. Each believed floor spends terms for good, and words
/// alone could spend them all. Nothing honest comes near the budget: a
/// fault costs a floor or two. Past it a floor above the term moves
/// nothing until the process starts again; the fence still ends a leader
/// that lost.
pub(crate) const FLOORS_SPENT_MAX: u64 = 16 * FLOOR_BELIEVED;

/// The highest term a floor's word moves the lease to, in every process:
/// half the terms an election can take. A budget renews when its process
/// starts again and the lease keeps the term, so the budgets of 2,048
/// process lifetimes would spend every term, and no replica could take the
/// lease after that. The terms above the reach are kept for hand-overs. A
/// floor whose take would land past it is refused as before and moves
/// nothing.
pub(crate) const FLOOR_REACH: u64 = TERM_CEILING / 2;

// A floor under the reach always leaves a term to take.
const _: () = assert!(FLOOR_REACH < TERM_CEILING - 1);

/// What became of a believed floor above the term ([`Floors::say`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Told {
    /// Said to the election.
    Said,
    /// A duplicate or lower floor, or no election.
    Kept,
    /// The leader's clock has not passed this floor. Only a new high warrants a warning.
    Ahead { first: bool, retry_second: u64 },
    /// Not said: the budget has too few terms left for it. `first` at the
    /// first floor it could not hold.
    Spent { first: bool },
    /// Not said: its take would land past the reach. `first` at the first
    /// such floor.
    Past { first: bool },
}

/// What the floors said so far come to.
#[derive(Default)]
struct Words {
    /// The highest floor said; zero before the first.
    said: u64,
    /// The terms the floors said moved the lease up, in all.
    spent: u64,
    /// Whether a floor was refused its word for the budget.
    out: bool,
    /// Whether a floor was refused its word for the reach.
    past: bool,
    highest_refused: u64,
}

/// The floors said to the election. The election keeps a term it was told,
/// so a floor is said once: the highest one said is remembered, and only a
/// higher one is said after it.
#[derive(Default)]
pub(crate) struct Floors {
    /// The election's door, set once the election runs. A floor that comes
    /// before it is remembered nowhere: the gateway's next frame says it.
    door: OnceLock<ElectionNotifier>,
    /// What was said. Locked by a floor above the term alone: a frame at
    /// or under the term never comes here.
    words: Mutex<Words>,
}

impl Floors {
    /// The election runs: `door` is its door. A second call changes
    /// nothing.
    pub(crate) fn open(&self, door: ElectionNotifier) {
        let _ = self.door.set(door);
    }

    /// Charge an accepted floor up to one above it, starting from the higher
    /// of the leading term and the last accepted floor. A clock jump costs no budget.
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
