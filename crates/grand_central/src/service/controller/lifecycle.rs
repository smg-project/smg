//! The lifecycle frames of a `Session` (`docs/design-controller.md`, "On
//! main, call by call"): `Dispatched`,
//! `Completed` and `Released`, a gateway's report of each request it sent
//! to a worker.
//!
//! The gateway reports every request on every worker, so no arm asks a
//! worker's row what else reports for it. The gateway is the stream's
//! principal: no field of a frame names one, and a lease is keyed by its
//! gateway, so a gateway reaches no lease of another.
//!
//! A frame is read whole before its first write. One that reads wrong is
//! refused by its field's name and writes nothing. A lease the store does
//! not hold is no error: its dispatch deadline may have ended it. Nor is a
//! ticket the engine's file holds no more. A ticket a `Released` names is
//! given up there, where its gateway still holds it ([`released`]).
//!
//! A `Dispatched` said behind that deadline's end is not lost while the
//! lease's file remembers the lease: for 120 seconds from that end, and
//! the last 4,096 such leases of the file at most. The file holds the
//! lease again, each side that waited booked, and the engine hears each
//! side's issue again ahead of the dispatch ([`lease_words`]). A
//! `Completed` or a `Released` that names a remembered lease finds none.
//!
//! A `Dispatched` that names the encode side of a pair's lease dispatches
//! no side: it says that the request's encode is out ahead of its pair.
//! Met while the pair's prefill waits, it keeps the lease past its
//! dispatch deadline until the prefill's own `Dispatched`, a `Released`,
//! or the end of its gateway. It books nothing more, and no stage hears
//! it. A gateway built on this crate's client says it where it places an
//! encode request by its controller's answer.
//!
//! What a frame says of a lease is handed to the leases' file, never
//! written by its session ([`MemoryStore::hand`]): the file's decider
//! applies it where it is at work or keeps its watch over the file, and
//! the session itself where it does neither, in the order the frames
//! were read. A `Decide` stream hands the release of a decision it stops
//! at its send through a hand of its own.
//!
//! A frame whose lease is on file tells the engine that issued it, the
//! generation's own, what became of the decision: its dispatch, its
//! completion or its release. Behind a later generation's start the
//! stages that one kept are told, and no stage it built new: such a stage
//! never saw the issue. A dispatch
//! alone goes further: it feeds the standing generation's counts of
//! sends, whichever generation issued the lease, where the replica's
//! worker objects still list the worker at the rank the dispatch names.
//!
//! A completion goes further too: it is recorded on the circuit breaker
//! of the worker that served it, on the replica's worker object
//! ([`ended`]). A controller serves no request, so a gateway's report is
//! the one outcome that breaker hears. A decision reads the breaker in
//! place, so a worker whose requests keep failing is held back for every
//! gateway.
//!
//! A frame under a gateway's own id goes another road ([`own`]). Such an
//! id is one the gateway's own engine minted, for a request the gateway
//! placed itself: no lease on file stands under it. The frame is read
//! whole, as any, and handed to no file. A completion under such an id is
//! recorded on the served worker's breaker where its session reads it
//! ([`ended_own`]): the worker has an object here, of the role the frame's
//! side names. Its session bounds what such ends record ([`OwnFailed`]):
//! one gateway's failed ends alone open no breaker, and none moves a
//! breaker that is not closed. A dispatch and a release under such an id
//! say nothing a controller counts.
//!
//! The two roads keep no order between them. An end under a lease is
//! recorded where its file applies it, and an end under an own id where
//! its session reads it. So a gateway's good end under a lease can be
//! counted behind a failed end it sent later under its own id.
//!
//! A pair's lease stands under one id: its record is the prefill side,
//! and its decode side is filed beside the record. A frame moves the
//! side it names: the engine is told of that side alone,
//! with that side's lease and on that side's worker, and a `Released`
//! that names no side tells every side that stood. A frame on a side the
//! pair's lease does not hold, or on a side that ended, writes nothing
//! and tells nothing. A single's lease reads no side.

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
/// another gateway holds stands. One on file no more is no error.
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
                ticket_given_up(store, hand.gateway(), ticket);
            }
        }
    }
    Ok(())
}

/// Gives up `ticket` in the engine's file at the word of `gateway`: its
/// `Released` names the ticket, or the answer that minted it did not
/// leave. Such an answer tells its gateway no number, so nobody holds the
/// ticket. It would keep its place to its turn, and that turn's booking
/// to the dispatch deadline.
pub(crate) fn ticket_given_up(store: &MemoryStore, gateway: GatewayId, ticket: u64) {
    store.with_snapshot(|world| world.front().given_up_by(gateway, ticket));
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

/// Records a request's end on the circuit breaker of the worker that
/// served it: the replica's worker object, which a decision reads in
/// place. The record goes by the worker's own rule
/// ([`record_outcome`](smg_worker::identity::basic::Worker::record_outcome)):
/// a status the worker counts as capacity pushback records nothing, and
/// its failures in a row open the breaker as they do on a host that sends
/// its own requests.
///
/// The frame's class is read first ([`recorded_as`]): a failed connect and
/// a cancel record nothing. And the worker the frame says served must be
/// the one the lease books on the frame's side. A breaker closes its
/// worker for every gateway, so one gateway's word of a worker its lease
/// does not book moves none.
///
/// The side must be live where the frame finds it, too. A pair's file
/// answers a frame for a side that ended before while its other side
/// lives, with the sides as it found them. Such a frame, a resend or one
/// behind the side's release, is no second end of the request. The
/// engine's word of an end asks the same of the side
/// ([`Sides::with_held_pair`]): the two rules move together.
///
/// Its caller holds a turn of the leases' files. The holder's table is
/// read for the lookup alone ([`Objects::object_of`]) and is let go before
/// the breaker is written. That write takes no lock of the store. Where
/// it opens or closes the breaker it takes the object's own locks for its
/// published state, each a leaf.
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

/// Records the end of a request its gateway placed itself on the circuit
/// breaker of the worker that served it: an end under a gateway's own id
/// ([`own`]). The record goes by the rules of a leased end ([`ended`]): the
/// frame's class is read first ([`recorded_as`]), then the worker's own
/// rule.
///
/// No lease stands under such an id, so the controller did not pick the
/// worker and books it nowhere. Two things it knows of the worker stand in
/// the lease's place. The replica's holder has an object for the worker
/// the frame says served: a row that left records nothing. And that
/// object's role is the frame's side ([`recorded_role`]): a host that
/// places over the holder's lists says a prefill side of a prefill worker
/// alone. A frame that fails either records nothing, and is not refused.
///
/// The session's count stands in the place of the lease's (`said`): what
/// such an end records is bounded there ([`OwnFailed::record`]), and the
/// answer is that call's. An end that added a row to the count holds the
/// count to the holder's rows behind it ([`OwnFailed::held_to`]). The
/// count does both in one call ([`OwnFailed::record_held`]).
///
/// Its caller is the session that read the frame, and holds no file's
/// turn. The holder's table is read for the lookup alone and is let go
/// before the breaker is written, as for a leased end.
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
    /// A worker's failed ends in a row. A row is made where one is
    /// recorded, so only for a worker with an object here. It leaves at
    /// the session's good end of that worker, and once its worker left the
    /// holder ([`Self::held_to`]).
    in_a_row: FxHashMap<WorkerId, Row>,
    /// Whether a failed end of the session met its bound before: the
    /// warning of it is written once a session.
    reached: bool,
}

/// One worker's row of the count ([`OwnFailed`]): the failed ends in a row
/// that its session recorded on one breaker.
#[derive(Debug)]
struct Row {
    /// The breaker the ends were recorded on. A worker that left and came
    /// back under its id is another object with a breaker of its own, and
    /// this row says nothing of that one. The handle is weak: it holds the
    /// breaker's allocation and not the breaker, so no later breaker
    /// stands at this one's address.
    breaker: Weak<CircuitBreaker>,
    /// How many in a row.
    failed: u32,
}

impl Row {
    /// Whether the row counts for another breaker than `breaker`, and that
    /// one still lives: the session's failures stand on a breaker that may
    /// be the worker's again. An object laid in a standing one's place
    /// stands with a breaker of its own until it takes its predecessor's
    /// over. An end said in between is not this row's to count, and it
    /// starts no count again: the session records no failed end of the
    /// worker on a second breaker while the first lives.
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

    /// Records an end under an own id on the breaker of `worker`, the
    /// object of the row `id`, under the status `status`, inside the
    /// session's bound.
    ///
    /// Under a lease one gateway says as many ends of a worker as the
    /// controller sent it there. Under its own ids its failed ends in a row
    /// are recorded one short of what opens the worker's breaker: four,
    /// where five open it. That number is the breaker's own setting, read
    /// on the object and stated nowhere here. The next is read whole and
    /// recorded nowhere, until a good end of this session for the worker
    /// starts its count again. So one session's ends alone open no breaker:
    /// of the failures in a row that open one, one at least comes under a
    /// lease, or from another gateway's session. It need not be the last.
    ///
    /// The count is of what this session recorded. A status the worker
    /// reads as capacity pushback records nothing and moves no count. A
    /// good end under a lease starts no count again: it is applied at its
    /// file, away from the session. And the count keeps no window, where
    /// the breaker's own row starts again behind a quiet minute. Each of
    /// the three errs to the side of recording less.
    ///
    /// A row counts for the breaker its ends were recorded on ([`Row`]). A
    /// worker that left the holder and came back under its id stands with
    /// another breaker, and counts from nothing once the first is gone.
    /// While the first lives, no failed end of the worker is recorded on a
    /// second, and no good end said there starts the count again
    /// ([`Row::of_another_living`]): an object laid in a standing one's
    /// place takes that one's breaker over a moment after it is seen.
    ///
    /// The worker's breaker is read once an end, and the row and the record
    /// are of the one read ([`Self::record_on`]). An object that takes its
    /// predecessor's breaker over across the end moves neither to the other
    /// breaker.
    ///
    /// A breaker that is not closed hears no end under an own id, failed
    /// or good. One failure opens a half-open breaker again, and two good
    /// ends close it: by its own word alone one gateway would hold a worker
    /// back at every trial, or hand a worker that fails back to all. The
    /// way out of open is the controller's own placements'.
    ///
    /// So the end is told by the breaker's own record for a closed state
    /// ([`record_outcome_while_closed`](BasicWorker::record_outcome_while_closed)),
    /// in one step. No read of the state stands here ahead of it, behind
    /// which another hand could open the breaker or put it on trial. A
    /// breaker that is not closed takes nothing of the end, and the
    /// session counts nothing. That record reads the state as it is
    /// stored: such an end puts no open breaker on trial either.
    ///
    /// An object of another kind than the worker crate's own states no
    /// breaker, and no end under an own id is recorded on it.
    ///
    /// The status is read once, by the worker's own two words: whether it
    /// is a failure, and whether it is capacity pushback. The breaker is
    /// then told the outcome itself:
    /// [`record_outcome`](smg_worker::identity::basic::Worker::record_outcome)
    /// would read the status a second time, to the same end.
    ///
    /// Two things stay open. A good end under an own id starts a closed
    /// breaker's row of failures again, and nothing bounds how many one
    /// gateway says. And no side is there to be live, so a frame sent twice
    /// is counted twice, inside the bound.
    ///
    /// The answer is `id` at the first failed end the bound keeps from a
    /// breaker, once a session: its session writes one warning of it.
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

    /// Holds the count to the holder's rows, behind an end that added a
    /// row: where the count holds more rows than `objects` holds objects,
    /// the rows of workers that left are let go. So the count never holds
    /// more rows than the holder held objects where its last row was
    /// added, however many workers come and go under one session.
    ///
    /// No frame walks the count otherwise: an end that adds no row reads
    /// nothing here, and one that adds a row reads the holder's number
    /// alone while the count is no larger. A worker that stays keeps its
    /// row, and with it what the session may still record of it.
    ///
    /// The holder's table is read again here, behind the breaker's write:
    /// its number, then one lookup a row, each a leaf.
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

/// The status a request's end is recorded under on its worker's breaker;
/// `None` for an end that says nothing of the worker.
///
/// The class is read first. A failed connect is a fact of one gateway's
/// path and a cancel is a fact of the client, whatever status the gateway
/// answered its client: neither is recorded. The controller's own probe
/// finds a worker that is down, and the gateway's veto holds a worker back
/// for that gateway alone.
///
/// Any other end is recorded under its HTTP status. A frame that states
/// none, or a gRPC code, is read by its class: a server's error as 500, a
/// timeout as 504 and an end the worker answered as 200.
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
