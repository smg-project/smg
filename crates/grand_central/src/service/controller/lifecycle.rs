//! The lifecycle frames of a `Session` (`docs/design-controller.md`, "On main, call by
//! call"): `Dispatched`, `Completed` and `Released`, a gateway's report of each request it sent
//! to a worker.
//!
//! The gateway is the stream's principal: no field of a frame names one, and a lease is keyed by
//! its gateway, so a gateway reaches no lease of another. What a frame says of a lease is handed to
//! the lease's file, never written by its session ([`MemoryStore::hand`]), and applied in the
//! order the frames were read. Where the lease is on file, whoever applies the frame notifies the
//! engine that issued it ([`lease_words::told`]) and records a completion on the served worker's
//! circuit breaker ([`ended`]). A controller serves no request, so a gateway's report is the one
//! outcome that breaker hears; a decision reads it in place, so a worker whose requests keep
//! failing is held back for every gateway.
//!
//! A frame under a gateway's own id ([`own`]) is handed to no file. Only its completion may be
//! recorded, inside its session's bound ([`ended_own`], [`OwnFailed`]); its dispatch and release
//! say nothing a controller counts. The two paths keep no order between them: a good end under a
//! lease can be counted behind a failed end the gateway sent later under its own id.
//!
//! # Invariants
//!
//! - A frame is read whole before its first write; one that reads wrong is refused by its field's
//!   name and writes nothing.
//! - A lease or a ticket no longer on file is no error. A late `Dispatched` files again a lease
//!   its file still remembers (`store::memory::remembered`); `Completed` and `Released` find none.
//! - A frame on a pair moves and notifies only the side it names (a `Released` naming none: every
//!   side that stood); one on a side not held, or ended, writes and notifies nothing.
//! - A single's lease reads no side.
//! - A `Dispatched` on a pair's encode side moves no side or count and no stage hears it; while the
//!   prefill waits, it keeps the lease past its dispatch deadline to the prefill's `Dispatched`, a
//!   `Released` or the gateway's end.

use std::{
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;
use smg_worker::{
    health::circuit_breaker::CircuitBreaker,
    identity::basic::{BasicWorker, Worker},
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

/// A `Dispatched` frame: the gateway's lease moves to dispatched at `now`.
/// Under a gateway's own id the frame is handed to no file ([`own`]).
///
/// # Errors
///
/// The frame names no side, or a target index past a byte.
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

/// A `Completed` frame: the lease's side ends with its outcome. Under a
/// gateway's own id the frame is handed to no file ([`own`]): the end is
/// recorded here, on `objects`, the replica's worker objects, inside the
/// bound `said` keeps for the frame's session ([`ended_own`]).
///
/// The answer names a worker once a session: the one whose failed end is
/// the first that bound keeps from a breaker. The session writes its one
/// warning of it.
///
/// # Errors
///
/// The frame names no side or no class, or a status past sixteen bits.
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

/// A `Released` frame: the gateway gives its lease up, on one side or on
/// every side. Under a gateway's own id the frame is handed to no file
/// ([`own`]).
///
/// A ticket holds no lease, so no file is handed it: the engine's file of
/// tickets ends it here, at the word of the hand's gateway. A turn it held
/// frees what it booked, and the tickets behind it move up. A ticket that
/// another gateway holds stands. One on file no more is no error. The
/// frame's reason says how the end is counted ([`ticket_given_up`]).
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
        // No lease: the frame names a ticket.
        None => {
            if let Some(What::Ticket(ticket)) = frame.what {
                ticket_given_up(store, hand.gateway(), ticket, reason);
            }
        }
    }
    Ok(())
}

/// Gives up `ticket` in the engine's file at the word of `gateway`: its
/// `Released` names the ticket, or the answer that minted it did not
/// leave. Such an answer tells its gateway no number, so nobody holds the
/// ticket. It would keep its place to its turn, and that turn's booking
/// to the dispatch deadline. `reason` is the frame's, and abandoned for
/// such an answer: an expired ticket is counted as `waited`, and any
/// other as `client`.
pub(crate) fn ticket_given_up(
    store: &MemoryStore,
    gateway: GatewayId,
    ticket: u64,
    reason: ReleaseReason,
) {
    store.with_snapshot(|world| world.front().given_up_by(gateway, ticket, reason));
}

/// Whether `lease` is a gateway's own id ([`LeaseId::OWN`]): one the
/// gateway's own engine minted, for a request the gateway placed itself. A
/// controller's id never carries the bit, so no lease on file stands under
/// such an id. A frame under one is handed to no file: none could find a
/// lease, and each would take a slot of a file's ring, where a full ring
/// holds its hand.
pub(super) const fn own(lease: LeaseId) -> bool {
    lease.0 & LeaseId::OWN != 0
}

/// Gives the store the word to the engine of a frame applied to a lease:
/// whoever applies the frame tells with it. The word holds `objects`, the
/// replica's worker objects, and asks them whether the worker a dispatch
/// names stands at its rank ([`Objects::lists_rank`]). A completion is
/// recorded on the served worker's object behind its word ([`ended`]).
///
/// A replica gives it where its shared state is built, ahead of its
/// deciders' start and so before a session or a `Decide` stream opens a
/// hand. The first word a store is given stays, and the answer says
/// whether this one was kept: a replica's own must be.
pub(crate) fn tells(store: &MemoryStore, objects: &Arc<Objects<Members>>) -> bool {
    let objects = Arc::clone(objects);
    store.tell_through(move |store, world, found, said, by| {
        told(store, world, found, said, by, |id, rank| {
            objects.lists_rank(id, rank)
        });
        if let Said::Completed(outcome) = said {
            ended(&objects, found, &outcome);
        }
    })
}

/// The lowest HTTP status. A frame states the HTTP status or the gRPC code
/// its request ended with, and every gRPC code is below it.
const HTTP_STATUS_MIN: u16 = 100;

/// Records a leased request's end on the served worker's circuit breaker: the class first
/// ([`recorded_as`]), then the worker's own rule
/// ([`record_outcome`](smg_worker::identity::basic::Worker::record_outcome)).
///
/// # Invariants
///
/// - Only the worker the lease books on the frame's side is recorded on: a breaker holds its
///   worker back for every gateway.
/// - The side must be live where the frame finds it: a resend, or a frame behind the side's
///   release, is no second end. [`Sides::with_held_pair`] asks the same; the rules move together.
/// - Its caller holds a turn of the leases' files. The holder's table ([`Objects::object_of`]) is
///   let go before the breaker is written, a write that takes no store lock.
/// - Where that write opens or closes the breaker, it takes the object's own locks for its
///   published state, each a leaf.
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

/// Records an end under a gateway's own id ([`own`]) on the served worker's breaker: the class
/// first ([`recorded_as`]), then the worker's own rule, inside the session's bound in `said`
/// ([`OwnFailed::record`], whose answer this is). With no lease, it records only where the replica
/// holds an object for the served worker whose role is the frame's side ([`recorded_role`]). Its
/// caller holds no file's turn; the holder's table is let go before the breaker is written.
fn ended_own(
    objects: &Objects<Members>,
    said: &mut OwnFailed,
    outcome: &Outcome,
) -> Option<WorkerId> {
    let status = recorded_as(outcome)?;
    let role = recorded_role(outcome.side)?;
    let served = objects.object_of(outcome.served);
    let Some(worker) = served.filter(|worker| Role::from(*worker.worker_type()) == role) else {
        // A row that left, or a worker of another role than the side. A
        // host that tells in another id space than this holder's rows
        // lands here every time, and nothing refuses its frame.
        debug!(
            worker = outcome.served.0,
            side = ?outcome.side,
            "an end under a gateway's own id names no worker of its side's role: not recorded"
        );
        return None;
    };
    said.record_held(objects, &*worker, outcome.served, status)
}

/// What one session recorded of its gateway's failed ends under own ids
/// ([`ended_own`]): for each worker, how many in a row. It stands in the
/// place of a lease's count.
///
/// It is the session's own: no lock holds it and no store keeps it. A
/// gateway whose session ends and starts again counts from nothing, so
/// two lives of one gateway can say the failures one life may not.
#[derive(Debug, Default)]
pub(crate) struct OwnFailed {
    /// Each worker's failed ends in a row, made at a recorded one. A row leaves at the session's
    /// good end of that worker, and once its worker left the holder ([`Self::held_to`]).
    in_a_row: FxHashMap<WorkerId, Row>,
    /// Whether a failed end of the session met its bound before: the
    /// warning of it is written once a session.
    reached: bool,
}

/// One worker's row of the count ([`OwnFailed`]): the failed ends in a row
/// that its session recorded on one breaker.
#[derive(Debug)]
struct Row {
    /// The breaker the ends were recorded on, not that of a worker back under its id. Weak: it
    /// holds the allocation and not the breaker, so no later breaker stands at this one's address.
    breaker: Weak<CircuitBreaker>,
    /// How many in a row.
    failed: u32,
}

impl Row {
    /// Whether the row counts for another breaker than `breaker` that still lives, and so may be
    /// the worker's again: an object laid in a standing one's place has its own breaker until it
    /// takes its predecessor's over. An end said in between is not this row's to count and starts
    /// no count again: the session records no failed end of the worker on a second breaker while
    /// the first lives.
    fn of_another_living(&self, breaker: &Arc<CircuitBreaker>) -> bool {
        !ptr::eq(self.breaker.as_ptr(), Arc::as_ptr(breaker)) && self.breaker.strong_count() > 0
    }
}

impl OwnFailed {
    /// Records an end under an own id ([`Self::record`]), and holds the
    /// count to the rows of `objects` behind an end that added a row
    /// ([`Self::held_to`]). The answer is the record's.
    fn record_held(
        &mut self,
        objects: &Objects<Members>,
        worker: &dyn Worker,
        id: WorkerId,
        status: u16,
    ) -> Option<WorkerId> {
        let rows = self.in_a_row.len();
        let named = self.record(worker, id, status);
        if self.in_a_row.len() > rows {
            self.held_to(objects);
        }
        named
    }

    /// Records an end under an own id on the breaker of `worker`, the object of row `id`, inside
    /// the session's bound. The answer is `id` at the first failed end the bound keeps from a
    /// breaker, once a session. An object that is not a [`BasicWorker`] states no breaker and
    /// records nothing. A row counts for one breaker ([`Row::of_another_living`]).
    ///
    /// # Invariants
    ///
    /// - Failed ends in a row record to one short of the breaker's `failure_threshold`, then none
    ///   until the session's good end of the worker or that breaker is gone: it alone opens none.
    /// - The count errs low: capacity pushback moves no count, a good end under a lease restarts
    ///   none, and it keeps no window where the breaker's own row restarts behind a quiet spell.
    /// - Left open: a good end under an own id restarts a closed breaker's row, however many one
    ///   gateway says; with no side to be live, a resent frame counts twice, inside the bound.
    /// - A breaker that is not closed takes no own-id end, failed or good: one gateway alone would
    ///   hold a worker back at each trial or hand a failing one back to all.
    /// - The closed check is the record's own ([`BasicWorker::record_outcome_while_closed`]): no
    ///   read ahead of it another hand could move, and such an end puts no open breaker on trial.
    fn record(&mut self, worker: &dyn Worker, id: WorkerId, status: u16) -> Option<WorkerId> {
        let Some(stated) = worker.as_any().downcast_ref::<BasicWorker>() else {
            debug!(
                worker = id.0,
                "an end under a gateway's own id finds an object that states no breaker: not recorded"
            );
            return None;
        };
        let breaker = stated.circuit_breaker.load();
        self.record_on(stated, &breaker, id, status)
    }

    /// [`Self::record`] on `breaker`, the one read of `worker`'s breaker
    /// that the end takes. The row is held against that breaker and the
    /// outcome is recorded on it, whichever breaker the worker shows by
    /// then. A count kept for one breaker beside a record on another would
    /// let the session's ends past its bound.
    fn record_on(
        &mut self,
        worker: &BasicWorker,
        breaker: &Arc<CircuitBreaker>,
        id: WorkerId,
        status: u16,
    ) -> Option<WorkerId> {
        if worker.is_breaker_failure(status) {
            let most = breaker.config().failure_threshold.saturating_sub(1);
            let row = self.in_a_row.get_mut(&id);
            if row
                .as_ref()
                .is_some_and(|row| row.of_another_living(breaker))
            {
                debug!(
                    worker = id.0,
                    "a failed end under a gateway's own id finds a second breaker beside the one its session counted on: not recorded"
                );
                return None;
            }
            // A row of a breaker that is gone is of the id's earlier life.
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
                    let breaker = Arc::downgrade(breaker);
                    self.in_a_row.insert(id, Row { breaker, failed: 1 });
                }
                return None;
            }
        } else if worker.resilience().capacity_status_codes.contains(&status) {
            // Capacity pushback records nothing, as under a lease.
            return None;
        } else if worker.record_outcome_while_closed(breaker, true) {
            // A good end: the session's row starts again, as the breaker's.
            // A row of another breaker that still lives stays: this end
            // started no row of that breaker again.
            let row = self.in_a_row.get(&id);
            if row.is_some_and(|row| !row.of_another_living(breaker)) {
                self.in_a_row.remove(&id);
            }
            return None;
        }
        // The breaker took nothing of the end, and the session counts
        // nothing.
        debug!(
            worker = id.0,
            "an end under a gateway's own id finds its worker's breaker not closed: not recorded"
        );
        None
    }

    /// Called behind an end that added a row: where the count holds more rows than `objects` holds
    /// objects, lets go the rows of workers that left. So the count never holds more rows than the
    /// holder held objects when its last row was added, and is walked at no other time. The
    /// holder's table is read behind the breaker's write: its number, then one lookup a row, each
    /// a leaf.
    fn held_to(&mut self, objects: &Objects<Members>) {
        if self.in_a_row.len() > objects.len() {
            self.in_a_row
                .retain(|row, _| objects.object_of(*row).is_some());
        }
    }
}

/// The role of the worker a side's end is recorded on, under a gateway's
/// own id ([`ended_own`]); `None` for the encode side. No lease books an
/// encoder on a side of its own, so no encoder's end is recorded under a
/// lease, and none is here.
const fn recorded_role(side: Side) -> Option<Role> {
    match side {
        Side::Single => Some(Role::Single),
        Side::Prefill => Some(Role::Prefill),
        Side::Decode => Some(Role::Decode),
        Side::Encode => None,
    }
}

/// The status an end is recorded under on its worker's breaker. `None`, whatever status the gateway
/// answered, for a cancel (the client's) and a failed connect: a fact of one gateway's path, whose
/// veto holds the worker back for it alone, while the controller's probe finds a worker that is
/// down. A status below [`HTTP_STATUS_MIN`] (none, or a gRPC code) is read by the class.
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

/// Tells the engine what a frame said of a lease, whoever applies the
/// frame: the lease's own word ([`lease_words::told`]), which holds a
/// stage's call that panics and counts it on the store
/// ([`MemoryStore::lifecycle_faults`]). A streak of faults writes one line
/// here. `listed` says whether a worker stands at a rank.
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

/// What a `Dispatched` frame says, read whole.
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

/// What a `Completed` frame says, read whole.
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
            // A gateway built before the field states none: zero, and the
            // input counts as uncached, whole.
            tokens_cached: frame.tokens_cached,
        },
    ))
}

/// What a `Released` frame says, read whole: the lease (`None` is a
/// ticket), the side given up (`None` is the frame's unspecified side,
/// every side) and the reason.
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

/// The side a frame names.
fn side(field: &'static str, number: i32) -> Result<Side, Status> {
    match proto::Side::try_from(number) {
        Ok(proto::Side::Single) => Ok(Side::Single),
        Ok(proto::Side::Prefill) => Ok(Side::Prefill),
        Ok(proto::Side::Decode) => Ok(Side::Decode),
        Ok(proto::Side::Encode) => Ok(Side::Encode),
        Ok(proto::Side::Unspecified) | Err(_) => Err(none(field, number)),
    }
}

/// The transport class a `Completed` names.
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

/// The reason a `Released` names.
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

/// The refusal of a field whose number names none of its kind in this
/// version.
fn none(field: &'static str, number: i32) -> Status {
    Status::invalid_argument(format!(
        "{field} is {number}, which names none this version knows"
    ))
}

/// The refusal of a number past its field's range.
fn past(field: &'static str, number: u32, most: u32) -> Status {
    Status::invalid_argument(format!("{field} is {number}: {most} is the most it holds"))
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/lifecycle/tests/mod.rs"]
pub(crate) mod tests;
