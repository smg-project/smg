//! Who can dial each worker of one list.
//!
//! A worker a controller registers states two facts that no request
//! changes: the wires it speaks, and whether every gateway dials it or one
//! gateway alone holds its host-local socket
//! ([`WorkerFacts::wire_modes`](crate::store::WorkerFacts::wire_modes),
//! [`WorkerFacts::reachable_from`](crate::store::WorkerFacts::reachable_from)).
//! A worker object speaks one wire of the stated set, so the object alone
//! cannot say which gateways dial its worker.
//!
//! [`ListReach`] holds the two facts for one list of worker objects, in
//! the list's order, with what holds for the list as a whole. It is made
//! once a list, and read by each decision over the list for the places its
//! asking gateway may take. A holder cuts one with each list it lends, by
//! the pass that cuts the list ([`Objects::reach`](super::Objects::reach)).
//!
//! What one gateway may take of one worker is one rule, written here once
//! (`Reach::taken_by`). A controller's places read it, and so does a
//! gateway that asks which workers its own veto would leave it.
//!
//! **A list's reach is as of its generation.** The wires a worker states do
//! not move within its life: a registration that states others starts
//! another life (`WorkerFacts::compare_to_standing`), and a holder lays
//! another life's object, which the registry publishes. Who dials a worker
//! moves within its life. The holder lays a new object at each move of a
//! row, so the registry publishes a generation and the list's reach is
//! made again.

use super::remainder::RowRemainder;
#[cfg(any(test, feature = "follower", feature = "controller"))]
use crate::store::GatewayId;
use crate::{engine::view::WireModes, store::Reachability};

/// One worker's reach: the wires it states, and who dials it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reach {
    pub(crate) wires: WireModes,
    pub(crate) from: Reachability,
}

/// What one gateway may take of one worker, for one frame of its own
/// ([`Reach::taken_by`]).
#[cfg(any(test, feature = "follower", feature = "controller"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Take {
    /// The gateway does not dial the worker: another gateway alone holds
    /// its host-local socket.
    Unreached,
    /// The gateway dials the worker, and its frame states wires of which
    /// the worker states none.
    Unshared,
    /// A place of the frame.
    Place,
}

impl Reach {
    /// The reach a worker's row states, read where the holder keeps what
    /// the row's object does not hold as stated.
    pub(crate) const fn of(row: &RowRemainder) -> Self {
        Self {
            wires: row.wire_modes,
            from: row.reachable_from,
        }
    }

    /// What `gateway` may take of this worker for a frame that states
    /// `wires`, `None` where it states none. It is the one rule of a
    /// gateway's own view of a worker, by the two facts no request
    /// changes. A controller's places ask it of each worker of a list. A
    /// gateway asks it of the workers its own veto would leave it
    /// (`stands_in_for`). So the two cannot read a worker apart.
    ///
    /// A worker one gateway alone dials is that gateway's. A gateway that
    /// states wires takes the workers that state one of them, and a worker
    /// that states none shares none. A gateway that states none is held to
    /// none.
    #[cfg(any(test, feature = "follower", feature = "controller"))]
    fn taken_by(self, gateway: GatewayId, wires: Option<WireModes>) -> Take {
        let dials = match self.from {
            Reachability::Any => true,
            Reachability::Gateway(only) => only == gateway,
        };
        if dials {
            let shares = wires.is_none_or(|wires| self.wires.intersects(wires));
            if shares {
                Take::Place
            } else {
                Take::Unshared
            }
        } else {
            Take::Unreached
        }
    }

    /// Whether this worker is a place of `gateway` for every frame of it
    /// that takes `other`: whether it stands in for `other` while the
    /// gateway's own veto holds `other` back. A veto outlives the frame it
    /// was said behind, so the frame at hand is not what is asked.
    ///
    /// A frame that states no wire takes whomever its gateway dials. One
    /// that states wires takes `other` by a wire the two share, and the
    /// narrowest such frame states that wire alone. So the rule
    /// ([`Self::taken_by`]) is asked of a frame that states none, and of
    /// one frame for each wire `other` states. In all: the gateway dials
    /// this worker, and this worker states every wire `other` states.
    #[cfg(any(test, feature = "follower"))]
    pub(crate) fn stands_in_for(self, other: Self, gateway: GatewayId) -> bool {
        let place = |wires: Option<WireModes>| self.taken_by(gateway, wires) == Take::Place;
        let stated = |wire: &WireModes| other.wires.intersects(*wire);
        let alone = (0..WIRE_SETS.trailing_zeros()).map(|bit| WireModes::from_bits(1 << bit));
        place(None) && alone.filter(stated).all(|wire| place(Some(wire)))
    }
}

/// How many sets of wires a gateway can state: one for each value the
/// wire set's bits take. [`ListReach`] keeps one bit of a byte for each.
const WIRE_SETS: u8 = WireModes::from_bits(u8::MAX).bits() + 1;
const _: () = assert!(WIRE_SETS <= 8, "one bit of a byte for each set of wires");

/// The reach of every worker of one list, in the list's order, with two
/// facts of the whole list that answer most decisions at two tests
/// ([`Self::whole`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ListReach {
    workers: Box<[Reach]>,
    /// Whether a worker of the list is host-local: one gateway alone dials
    /// it, so another gateway's places leave it out.
    locals: bool,
    /// For each set of wires a gateway can state, by its bits, whether
    /// every worker of the list shares a wire with it.
    dialed_whole: u8,
}

impl ListReach {
    /// The reach of a list whose workers state `workers`, in the list's
    /// order. Its cost grows with the list, once a list.
    pub(crate) fn new(workers: impl IntoIterator<Item = Reach>) -> Self {
        let workers: Box<[Reach]> = workers.into_iter().collect();
        let locals = workers
            .iter()
            .any(|worker| worker.from != Reachability::Any);
        let dialed_whole = (0..WIRE_SETS)
            .filter(|&stated| {
                let wires = WireModes::from_bits(stated);
                workers.iter().all(|worker| worker.wires.intersects(wires))
            })
            .fold(0, |whole, stated| whole | (1 << stated));
        Self {
            workers,
            locals,
            dialed_whole,
        }
    }

    /// Whether a gateway that states `wires` may take every place of the
    /// list, whichever gateway it is: every gateway dials every worker,
    /// and each worker shares a wire with it. A gateway that states no
    /// wires is held to none.
    #[cfg_attr(
        all(not(test), not(feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's deciding thread reads it, and no other build has one"
        )
    )]
    pub(crate) fn whole(&self, wires: Option<WireModes>) -> bool {
        !self.locals && wires.is_none_or(|wires| self.dialed_whole & (1 << wires.bits()) != 0)
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Returns the number of workers the gateway dials, including those sharing no wire.
    #[cfg(feature = "controller")]
    pub(crate) fn append_places(
        &self,
        gateway: GatewayId,
        wires: Option<WireModes>,
        places: &mut Vec<u32>,
    ) -> usize {
        let mut dialed = 0;
        for (place, worker) in (0_u32..).zip(self.workers.iter()) {
            match worker.taken_by(gateway, wires) {
                Take::Unreached => {}
                Take::Unshared => dialed += 1,
                Take::Place => {
                    dialed += 1;
                    places.push(place);
                }
            }
        }
        dialed
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/reach/tests.rs"]
mod tests;
