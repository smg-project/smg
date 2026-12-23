//! The lifecycle frames of a `Session`: `Dispatched`, `Completed` and `Released`, a gateway's
//! report of each request it sent to a worker.

use std::{
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;
use smg_worker::{
    health::circuit_breaker::CircuitBreaker,
    identity::basic::{BasicWorker, Worker},
    load::state::LoadReceiver,
    registry::WorkerId as ObjectId,
};
use tonic::Status;
use tracing::{debug, error};

use super::lease_words;
use crate::{
    engine::{
        decision_slot::DecisionSlot,
        view::{Role, WorkerId},
    },
    service::proto::{
        self,
        completed::Class,
        released::{Reason, What},
    },
    store::{GatewayId, Hand, MemoryStore, Sides, StoreSnapshot},
    tracking::lease::{Dispatch, LeaseId, Outcome, ReleaseReason, Said, Side, TransportClass},
    worker_host::{Members, Objects},
};

pub(crate) fn dispatched(
    store: &MemoryStore,
    hand: &Hand,
    frame: &proto::Dispatched,
    now: Instant,
) -> Result<(), Status> {
    let (lease, dispatch) = dispatch(frame)?;
    if !own(lease) {
        store.hand(hand, lease, Said::Dispatched(dispatch, now));
    }
    Ok(())
}

pub(crate) fn completed(
    store: &MemoryStore,
    hand: &Hand,
    objects: &Objects<Members>,
    said: &mut OwnFailed,
    frame: &proto::Completed,
) -> Result<Option<WorkerId>, Status> {
    let (lease, outcome) = outcome(frame)?;
    if own(lease) {
        return Ok(ended_own(objects, said, &outcome));
    }
    store.hand(hand, lease, Said::Completed(outcome));
    Ok(None)
}

/// A `Released` frame: the gateway gives its lease up, on one side or on every side. Under a
/// gateway's own id the frame is handed to no file ([`own`]).
///
/// A ticket holds no lease, so no file is handed it: the engine's file of tickets ends it here, at
/// the word of the hand's gateway. A turn it held frees what it booked, and the tickets behind it
/// move up. A ticket that another gateway holds stands. One on file no more is no error.
///
/// # Errors
///
/// The frame names neither a lease nor a ticket, no reason, or a side
/// this version does not know.
pub(crate) fn released(
    store: &MemoryStore,
    hand: &Hand,
    frame: &proto::Released,
) -> Result<(), Status> {
    let (lease, side, reason) = release(frame)?;
    match lease {
        Some(lease) if own(lease) => {}
        Some(lease) => store.hand(hand, lease, Said::Released(side, reason)),
        None => {
            if let Some(What::Ticket(ticket)) = frame.what {
                ticket_given_up(store, hand.gateway(), ticket, reason);
            }
        }
    }
    Ok(())
}

/// Gives up `ticket` in the engine's file at the word of `gateway`: its `Released` names the
/// ticket, or the answer that minted it did not leave. Such an answer tells its gateway no number,
/// so nobody holds the ticket; it would keep its place to its turn, and that turn's booking to the
/// dispatch deadline. `reason` is the frame's, and abandoned for such an answer: an expired ticket
/// is counted as `waited`, and any other as `client`.
pub(crate) fn ticket_given_up(
    store: &MemoryStore,
    gateway: GatewayId,
    ticket: u64,
    reason: ReleaseReason,
) {
    store.with_snapshot(|world| world.front().given_up_by(gateway, ticket, reason));
}

/// Whether `lease` is a gateway's own id ([`LeaseId::OWN`]).
/// A frame under such an id is handed to no file: each would take a slot of a file's ring, where a
/// full ring holds its hand.
pub(super) const fn own(lease: LeaseId) -> bool {
    lease.0 & LeaseId::OWN != 0
}

/// Give it before the deciders start; the first word a store is given stays, the answer says
/// whether this one was kept, and a replica's own must be.
pub(crate) fn tells(
    store: &MemoryStore,
    objects: &Arc<Objects<Members>>,
    loads: LoadReceiver,
) -> bool {
    let objects = Arc::clone(objects);
    store.tell_through(move |store, world, found, said, by| {
        if let Said::Completed(outcome) = &said {
            super::frame_loads::completed(store, world, (&objects, &loads), (found, outcome));
        }
        told(store, world, found, said, by, |id, rank| {
            objects.lists_rank(id, rank)
        });
        if let Said::Completed(outcome) = said {
            ended(&objects, found, &outcome);
        }
    })
}

/// Every gRPC code is below it.
const HTTP_STATUS_MIN: u16 = 100;

/// The side must be live where the frame finds it; [`Sides::with_held_pair`] asks the same and the
/// rules move together. Its caller holds a turn of the leases' files.
fn ended(objects: &Objects<Members>, found: &Sides, outcome: &Outcome) {
    let Some(status) = recorded_as(outcome) else {
        return;
    };
    let live = found.side(outcome.side).filter(|(_, was)| was.is_live());
    let booked = live.map(|(lease, _)| lease.booked);
    if booked != Some(outcome.served) {
        return;
    }
    if let Some(worker) = objects.object_of(outcome.served) {
        worker.record_outcome(status);
    }
}

fn ended_own(
    objects: &Objects<Members>,
    said: &mut OwnFailed,
    outcome: &Outcome,
) -> Option<WorkerId> {
    let status = recorded_as(outcome)?;
    let role = recorded_role(outcome.side)?;
    let served = objects.object_and_id_of(outcome.served);
    let Some((object, worker)) = served.filter(|(_, w)| Role::from(*w.worker_type()) == role)
    else {
        debug!(
            worker = outcome.served.0,
            side = ?outcome.side,
            "an end under a gateway's own id names no worker of its side's role: not recorded"
        );
        return None;
    };
    said.record_held(objects, &*worker, outcome.served, &object, status)
}

#[derive(Debug, Default)]
pub(crate) struct OwnFailed {
    in_a_row: FxHashMap<WorkerId, Row>,
    reached: bool,
}

#[derive(Debug)]
struct Row {
    object: ObjectId,
    /// The breaker the ends were recorded on, not that of a worker back under its id. Weak: it
    /// holds the allocation and not the breaker, so no later breaker stands at this one's address.
    breaker: Weak<CircuitBreaker>,
    failed: u32,
}

impl Row {
    fn of_another_living(&self, object: &ObjectId, breaker: &Arc<CircuitBreaker>) -> bool {
        self.object == *object
            && !ptr::eq(self.breaker.as_ptr(), Arc::as_ptr(breaker))
            && self.breaker.strong_count() > 0
    }
}

impl OwnFailed {
    fn record_held(
        &mut self,
        objects: &Objects<Members>,
        worker: &dyn Worker,
        id: WorkerId,
        object: &ObjectId,
        status: u16,
    ) -> Option<WorkerId> {
        let rows = self.in_a_row.len();
        let named = self.record(worker, id, object, status);
        if self.in_a_row.len() > rows {
            self.held_to(objects);
        }
        named
    }

    /// The answer is `id` at the first failed end the bound keeps from a breaker, once a session.
    /// Failed ends record to one short of the breaker's `failure_threshold`; a breaker not closed
    /// takes none.
    fn record(
        &mut self,
        worker: &dyn Worker,
        id: WorkerId,
        object: &ObjectId,
        status: u16,
    ) -> Option<WorkerId> {
        let Some(stated) = worker.as_any().downcast_ref::<BasicWorker>() else {
            debug!(
                worker = id.0,
                "an end under a gateway's own id finds an object that states no breaker: not recorded"
            );
            return None;
        };
        let breaker = stated.circuit_breaker.load();
        self.record_on(stated, &breaker, id, object, status)
    }

    /// The row is held against `breaker` and the outcome recorded on it: a count kept for one
    /// breaker beside a record on another would let the session's ends past its bound.
    fn record_on(
        &mut self,
        worker: &BasicWorker,
        breaker: &Arc<CircuitBreaker>,
        id: WorkerId,
        object: &ObjectId,
        status: u16,
    ) -> Option<WorkerId> {
        if worker.is_breaker_failure(status) {
            let most = breaker.config().failure_threshold.saturating_sub(1);
            let row = self.in_a_row.get_mut(&id);
            if row
                .as_ref()
                .is_some_and(|row| row.of_another_living(object, breaker))
            {
                debug!(
                    worker = id.0,
                    "a failed end under a gateway's own id finds a second breaker beside the one its session counted on: not recorded"
                );
                return None;
            }
            let row = row.filter(|row| ptr::eq(row.breaker.as_ptr(), Arc::as_ptr(breaker)));
            let stood = row.as_ref().map_or(0, |row| row.failed);
            if stood >= most {
                debug!(
                    worker = id.0,
                    most,
                    "a failed end under a gateway's own id is past its session's bound: not recorded"
                );
                return (!mem::replace(&mut self.reached, true)).then_some(id);
            }
            if worker.record_outcome_while_closed(breaker, false) {
                if let Some(row) = row {
                    row.failed = stood + 1;
                } else {
                    let row = Row {
                        object: object.clone(),
                        breaker: Arc::downgrade(breaker),
                        failed: 1,
                    };
                    self.in_a_row.insert(id, row);
                }
                return None;
            }
        } else if worker.resilience().capacity_status_codes.contains(&status) {
            return None;
        } else if worker.record_outcome_while_closed(breaker, true) {
            let row = self.in_a_row.get(&id);
            if row.is_some_and(|row| !row.of_another_living(object, breaker)) {
                self.in_a_row.remove(&id);
            }
            return None;
        }
        debug!(
            worker = id.0,
            "an end under a gateway's own id finds its worker's breaker not closed: not recorded"
        );
        None
    }

    fn held_to(&mut self, objects: &Objects<Members>) {
        if self.in_a_row.len() > objects.len() {
            self.in_a_row
                .retain(|row, _| objects.object_of(*row).is_some());
        }
    }
}

const fn recorded_role(side: Side) -> Option<Role> {
    match side {
        Side::Single => Some(Role::Single),
        Side::Prefill => Some(Role::Prefill),
        Side::Decode => Some(Role::Decode),
        Side::Encode => None,
    }
}

/// `None` for a cancel and a failed connect: a fact of one gateway's path. A status below
/// [`HTTP_STATUS_MIN`] (none, or a gRPC code) is read by the class.
fn recorded_as(outcome: &Outcome) -> Option<u16> {
    let by_class = match outcome.class {
        TransportClass::ConnectFailed | TransportClass::Cancelled => return None,
        TransportClass::ServerError => 500,
        TransportClass::Timeout => 504,
        TransportClass::Ok | TransportClass::ClientError => 200,
    };
    Some(if outcome.status >= HTTP_STATUS_MIN {
        outcome.status
    } else {
        by_class
    })
}

fn told(
    store: &MemoryStore,
    world: &StoreSnapshot,
    found: &Sides,
    said: Said,
    by: Option<DecisionSlot>,
    listed: impl Fn(WorkerId, u16) -> bool,
) {
    if lease_words::told(store, world, found, said, by, listed) {
        error!(
            lease = found.record.lease.id.0,
            "a lease's lifecycle call panicked: held, and the lease's event stands as applied"
        );
    }
}

fn dispatch(frame: &proto::Dispatched) -> Result<(LeaseId, Dispatch), Status> {
    Ok((
        LeaseId(frame.lease_id),
        Dispatch {
            target_index: u8::try_from(frame.target_index).map_err(|_| {
                past(
                    "Dispatched.target_index",
                    frame.target_index,
                    u8::MAX.into(),
                )
            })?,
            side: side("Dispatched.side", frame.side)?,
            since_decision_micros: frame.since_decision_micros,
        },
    ))
}

fn outcome(frame: &proto::Completed) -> Result<(LeaseId, Outcome), Status> {
    Ok((
        LeaseId(frame.lease_id),
        Outcome {
            side: side("Completed.side", frame.side)?,
            served: WorkerId(frame.served),
            status: u16::try_from(frame.status)
                .map_err(|_| past("Completed.status", frame.status, u16::MAX.into()))?,
            class: class(frame.class)?,
            ttft_micros: frame.ttft_micros,
            tokens_in: frame.tokens_in,
            tokens_out: frame.tokens_out,
            duration_micros: frame.duration_micros,
            // A gateway built before the field states none: zero, so all the input counts as
            // uncached.
            tokens_cached: frame.tokens_cached,
        },
    ))
}

fn release(
    frame: &proto::Released,
) -> Result<(Option<LeaseId>, Option<Side>, ReleaseReason), Status> {
    let lease = match frame.what {
        Some(What::LeaseId(lease)) => Some(LeaseId(lease)),
        Some(What::Ticket(_)) => None,
        None => {
            return Err(Status::invalid_argument(
                "Released.what names neither a lease nor a ticket",
            ));
        }
    };
    let side = if frame.side == i32::from(proto::Side::Unspecified) {
        None
    } else {
        Some(side("Released.side", frame.side)?)
    };
    Ok((lease, side, reason(frame.reason)?))
}

fn side(field: &'static str, number: i32) -> Result<Side, Status> {
    match proto::Side::try_from(number) {
        Ok(proto::Side::Single) => Ok(Side::Single),
        Ok(proto::Side::Prefill) => Ok(Side::Prefill),
        Ok(proto::Side::Decode) => Ok(Side::Decode),
        Ok(proto::Side::Encode) => Ok(Side::Encode),
        Ok(proto::Side::Unspecified) | Err(_) => Err(none(field, number)),
    }
}

fn class(number: i32) -> Result<TransportClass, Status> {
    match Class::try_from(number) {
        Ok(Class::Ok) => Ok(TransportClass::Ok),
        Ok(Class::ClientError) => Ok(TransportClass::ClientError),
        Ok(Class::ServerError) => Ok(TransportClass::ServerError),
        Ok(Class::ConnectFailed) => Ok(TransportClass::ConnectFailed),
        Ok(Class::Timeout) => Ok(TransportClass::Timeout),
        Ok(Class::Cancelled) => Ok(TransportClass::Cancelled),
        Ok(Class::Unspecified) | Err(_) => Err(none("Completed.class", number)),
    }
}

fn reason(number: i32) -> Result<ReleaseReason, Status> {
    match Reason::try_from(number) {
        Ok(Reason::Abandoned) => Ok(ReleaseReason::Abandoned),
        Ok(Reason::LateDecision) => Ok(ReleaseReason::LateDecision),
        Ok(Reason::ClientGone) => Ok(ReleaseReason::ClientGone),
        Ok(Reason::CommitFailed) => Ok(ReleaseReason::CommitFailed),
        Ok(Reason::Expired) => Ok(ReleaseReason::Expired),
        Ok(Reason::WorkerRemoved) => Ok(ReleaseReason::WorkerRemoved),
        Ok(Reason::Preempted) => Ok(ReleaseReason::Preempted),
        Ok(Reason::Unspecified) | Err(_) => Err(none("Released.reason", number)),
    }
}

fn none(field: &'static str, number: i32) -> Status {
    Status::invalid_argument(format!(
        "{field} is {number}, which names none this version knows"
    ))
}

fn past(field: &'static str, number: u32, most: u32) -> Status {
    Status::invalid_argument(format!("{field} is {number}: {most} is the most it holds"))
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/lifecycle/tests/mod.rs"]
pub(crate) mod tests;
