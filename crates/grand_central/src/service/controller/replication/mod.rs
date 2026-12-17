//! The replication scope's call on the leader: `Replicate`,
//! the log served to a standby from the place it stands at and, where the
//! log does not continue the standby, the snapshot it is restored from, in
//! parts on the same stream, then the log from the snapshot's place.
//!
//! One invariant: a standby is sent only the history it stands in, by the
//! replica the fence calls leader, and a write never waits for a standby.
//! The log judges the first ([`Log::holds`] at the hello, [`Log::first`]
//! for a standby that applied nothing, and [`Log::read`] at every batch,
//! each from the standby's place with its term). The fence judges the
//! second, at the hello and at every poll. The stream's shape gives the
//! third: no task and no channel stand between the log and the socket, so a
//! write of the store waits for the copy of one batch under the log's lock
//! and for nothing else. A snapshot is one cut of the replica's rows, taken
//! from its worker objects in their holder's turn and held by the stream
//! while it sends ([`Parts`]). Snapshots and split samples share [`RESTORES`]
//! slots. A stream that takes no frame for [`STALLED`] loses its slot even
//! if the transport stops polling it.
//!
//! A stream ends where the fence closes. Behind a leave to a successor a
//! `StepDown` named, that end waits for the election's answer and names
//! the successor ([`Leave`]). The release is in the record by then, or its
//! write failed.
//!
//! No load row is journaled or sent ([`journaled`]): a replica polls
//! its engines itself from the take that makes it the leader. A controller
//! that leads itself over a lease in its own process can have no standby,
//! and the call is refused by that state of its configuration.

pub(crate) mod election;
mod rate_limits;
pub(super) mod standby;

use std::{
    collections::{hash_map::RandomState, VecDeque},
    fmt,
    future::{self, Future},
    hash::BuildHasher,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use parking_lot::{Mutex, MutexGuard};
use prost::{encoding::string, Message as _};
use tokio::{
    sync::{oneshot, watch, Notify},
    time::{interval, MissedTickBehavior, Sleep},
};
use tonic::{
    codegen::tokio_stream::Stream,
    metadata::{AsciiMetadataValue, BinaryMetadataValue},
    Code, Request, Response, Status, Streaming,
};
use tracing::{info, warn};

use self::{
    election::LeasePlace,
    rate_limits::{Pages, Samples},
};
use super::{
    floor::{unbelieved, Floors, Told, FLOORS_SPENT_MAX, FLOOR_REACH},
    policy::generations::Generations,
    principal::ReplicaIdentity,
    service::{names_successor, not_leader, STEP_DOWN_WAIT},
    settings::Mismatch,
    workers::{watch_workers, worker_wire},
};
use crate::{
    service::{
        elector::{Fence, Take},
        proto::{self, replica_frame::Frame, replication_event::Event as Sent},
        replication::{Entry, Event as Written, Log, NotLeading},
    },
    store::{Journal, MemoryStore, Position, StoreCheckpoint},
    worker_host::{Members, Objects},
};

/// The watched kinds' ring: the membership and status events a watcher or a
/// standby may be behind by and still continue.
pub(crate) const WATCHED_EVENTS: usize = 4_096;

/// How often a stream whose end waits for the election's answer looks
/// again ([`Leave`]), and a `StepDown`'s wait asks the standbys' marks.
const RECHECK: Duration = Duration::from_millis(20);

/// How long an idle stream stays silent. After it the leader says where its
/// head stands with an empty batch, so a standby reads its lag from the age
/// of the stream's last frame.
pub(crate) const BEAT: Duration = Duration::from_secs(1);

/// A stream whose samples fail ends after this silence, inside its standby's quiet bound.
const UNSAMPLED: Duration = BEAT.saturating_mul(standby::QUIET_BEATS - 1);

/// The most bytes of one message a client reads, by the transport's own
/// bound: a batch of events stops under it, and a snapshot's part under half
/// of it ([`watch_workers::PAGE_BYTES`]).
const MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// An older leader ignores the hello option. Its stream needs no baseline.
const RATE_LIMIT_COPIES: &str = "x-smg-rate-limit-copies";

/// Big-endian u64s giving the generation then each installed prefix in policy order.
const RATE_LIMIT_THROUGH: &str = "x-smg-rate-limit-through-bin";

fn stream_now() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// A store, the log it journals to and that log's feed, for a lease at
/// `place`, built in one place ([`journaled_at`]). A watched write wakes the
/// feed's one task. The log carries the watched kinds alone wherever the
/// lease lives: a load write tells nothing and wakes nobody, and a standby
/// is sent none. Where the lease is shared a replica added to a running
/// leader follows it with no restart; where the lease lives in this process
/// the log is told that no standby can follow it ([`Log::kept_alone`]).
///
/// The log's places start after a number drawn once a run, wherever the
/// lease lives. A later run can take a term again: at each start where the
/// lease lives in the process, and where a shared lease's record was lost
/// with no replica of the run before left to take. A place and its term
/// would then name the writes of two runs alike: a reader that resumed at a
/// place of the run before would be held, and never told this run's first
/// writes. After a draw that place is outside this run's log, and its
/// reader is told to start again. A standby that applied nothing names no
/// place of any run: the standby's feed joins it at the drawn start
/// ([`Feed::join`]).
pub(crate) fn journaled(
    place: &LeasePlace,
    deciders: usize,
) -> (Arc<MemoryStore>, Arc<Log>, watch_workers::Feed) {
    let first = RandomState::new().hash_one(0u8) % FIRST_PLACES;
    journaled_at(place, first, deciders)
}

/// The store, its log and that log's feed with the log's places starting
/// after `first`, the store with a file of leases a decider, `deciders` of
/// them ([`MemoryStore::with_decision_slots`]): the one place the three are
/// built. The log is handed beside its feed: what is built over the log
/// takes it from here, and the feed lends it to nobody. The log tells one
/// listener, and that listener is made here: one callback that wakes the
/// feed's one task, and that task tells each standby's stream. The callback
/// runs on the writer's thread once the store has let the write's locks go:
/// it wakes and does no work.
pub(super) fn journaled_at(
    place: &LeasePlace,
    first: u64,
    deciders: usize,
) -> (Arc<MemoryStore>, Arc<Log>, watch_workers::Feed) {
    let landed = Arc::new(Notify::new());
    let log = {
        let landed = Arc::clone(&landed);
        Log::new(WATCHED_EVENTS)
            .starting_after(first)
            .on_watched(move || landed.notify_one())
    };
    let log = if place.is_shared() {
        log
    } else {
        log.kept_alone()
    };
    let log = Arc::new(log);
    let feed = watch_workers::Feed::of(Arc::clone(&log), landed);
    let journal: Arc<dyn Journal> = Arc::<Log>::clone(&log);
    let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(deciders));
    let source = Arc::downgrade(&store);
    log.track_limits(move |number| {
        source.upgrade().is_some_and(|store| {
            store.with_snapshot(|world| {
                let spec = world.spec();
                spec.generation() == number
                    && spec.engine().admitted().is_some_and(|on| on.has_limits())
            })
        })
    });
    (store, log, feed)
}

/// The places a run's log may start after: below 2^48, drawn once a run.
pub(super) const FIRST_PLACES: u64 = 1 << 48;

/// The replication scope's call over one store and its log. A clone is the
/// same store, log and kept cut: a stream holds one to cut its snapshots.
#[derive(Clone)]
pub(crate) struct Replication {
    store: Arc<MemoryStore>,
    /// The holder of the replica's worker objects: a standby's first
    /// copy is cut from them.
    objects: Arc<Objects<Members>>,
    log: Arc<Log>,
    fence: Arc<Fence>,
    cuts: Arc<Kept>,
    samples: Arc<Mutex<Option<Arc<Samples>>>>,
    /// The door whose documents a stream joins to the generations it sends
    /// ([`Replication::telling`]).
    documents: Option<Arc<Generations>>,
    /// What the standby of each standing stream said it holds: what a
    /// `StepDown` that waits reads ([`Replication::synced_standby`]).
    standing: Arc<Standing>,
    /// The successor a `StepDown` named for the leave of one term: what
    /// the end of a standby's stream says ([`Replication::names`]).
    leave: Arc<Leave>,
    wakes: Wakes,
}

impl Replication {
    pub(crate) fn new(
        store: Arc<MemoryStore>,
        log: Arc<Log>,
        fence: Arc<Fence>,
        objects: Arc<Objects<Members>>,
        wakes: Wakes,
    ) -> Self {
        Self {
            store,
            objects,
            log,
            fence,
            cuts: Arc::default(),
            samples: Arc::default(),
            documents: None,
            standing: Arc::default(),
            leave: Arc::default(),
            wakes,
        }
    }

    /// Waits, `most` at the longest, until the standby of a stream that
    /// stands under `term`, the term this replica leads, has said it holds
    /// the log's head: the head as this call reads it, once, at its start.
    /// `Ok` where one has. The writes of the wait's own time are not
    /// covered, and the answer says that the standby held that head, not
    /// that it takes the lease. A standby that said so and left is no
    /// standby here, and neither is one whose stream was opened under an
    /// earlier term. The marks are asked every [`RECHECK`]: an
    /// acknowledgement wakes nobody. The wait ends unmet where the fence
    /// no longer says this replica leads `term`: a lead that is over, by
    /// a stop too, has nothing to hand over. A log no standby can follow
    /// waits for none.
    ///
    /// Any standby meets the wait where `named` is empty, else the standby
    /// of that name alone. An unmet wait says what its last look found.
    pub(crate) async fn synced_standby(
        &self,
        term: u64,
        named: &str,
        most: Duration,
    ) -> Result<(), Unsynced> {
        if self.log.alone() {
            return Err(Unsynced::NotJoined);
        }
        let head = self.log.head().seq;
        let until = tokio::time::Instant::now() + most;
        loop {
            let said = self.standing.said(term, named, head);
            if said == Some(true) {
                return Ok(());
            }
            let now = tokio::time::Instant::now();
            if now >= until || self.fence.leader_term(Instant::now()) != Some(term) {
                return Err(said.map_or(Unsynced::NotJoined, |_| Unsynced::Behind));
            }
            tokio::time::sleep_until(until.min(now + RECHECK)).await;
        }
    }

    /// Names `successor` for the leave of the lease held under `term`, and
    /// says the word that asks that leave of the election, both under one
    /// hold of the cell. `say` says it, with the sender of the election's
    /// answer ([`self::election::ElectionNotifier::hand_over_told`]). Each
    /// stream that stands under `term` ends behind that answer and names
    /// the successor ([`Leave`]).
    ///
    /// A second name under one term changes nothing and says no word: the
    /// first stands, and its word is said. Kept in one step and said in a
    /// second, the word of a later call could reach the election first.
    /// The election would answer that word to nobody and drop the first
    /// untold, and no stream would name a successor.
    pub(crate) fn names(
        &self,
        term: u64,
        successor: String,
        say: impl FnOnce(oneshot::Sender<()>),
    ) {
        let mut named = self.leave.0.lock();
        if named.as_ref().is_none_or(|first| first.term != term) {
            let (left, answer) = oneshot::channel();
            *named = Some(Named {
                term,
                successor,
                owed: Some(answer),
            });
            say(left);
        }
    }

    /// The same, its streams telling `documents`: the log holds a
    /// generation by its number, and a stream sends it with the document
    /// that door still holds for it ([`Generations::sent`]), and a
    /// snapshot's first part with the standing one. With no door a
    /// generation crosses by its number alone, and a standby journals its
    /// place.
    #[must_use]
    pub(crate) fn telling(mut self, documents: Arc<Generations>) -> Self {
        self.documents = Some(documents);
        self
    }

    /// Refuses a controller no standby can follow, and a leader whose store
    /// does not lead `term`: the log's one read ([`Log::leads`]), made again
    /// in this call's turn behind the service's guard. That read has three
    /// refusals: the moment between a take and the take's own write; a
    /// lead whose log followed a term at or above the take, which the
    /// election leaves in the take's step, or keeps where no term is left
    /// to take; and a call admitted under a take the store has since
    /// passed.
    fn serves(&self, term: u64) -> Result<(), Status> {
        if self.log.alone() {
            return Err(Status::failed_precondition(
                "this controller's lease lives in its own process: no standby follows it",
            ));
        }
        match self.log.leads(term) {
            Ok(()) => Ok(()),
            Err(NotLeading::NotYet) => Err(Status::unavailable(format!(
                "this replica has not yet written under term {term}"
            ))),
            Err(NotLeading::Follows(followed)) => Err(Status::unavailable(format!(
                "this replica took term {term} and its log followed term {followed}: its writes stand under no term until a later take"
            ))),
            Err(NotLeading::Past(stored)) => Err(Status::unavailable(format!(
                "this replica's store is under term {stored}, a later take than term {term}"
            ))),
        }
    }

    /// `Replicate`, admitted under `term` from the principal `standby`: the
    /// standby's hello, then its stream. A hello that names another replica
    /// is `UNAUTHENTICATED`: the principal is the transport's, never a
    /// field a peer fills in. The wait for the hello has no bound, so the
    /// fence is read again once it is in: a replica deposed meanwhile is
    /// `ABORTED`. A hello whose place the log does not hold under its term
    /// is answered one `resync_required` batch, then the snapshot in parts
    /// and the log from its place, on the same stream. A frame out of the
    /// stream's order (a first frame that is not the hello, a second hello)
    /// is `FAILED_PRECONDITION`; a frame of no kind is `INVALID_ARGUMENT`.
    /// A hello that states a term above `term` is refused, and its term is
    /// said to the election through `floors` ([`said`]).
    pub(super) async fn replicate(
        &self,
        floors: &Floors,
        term: u64,
        standby: &ReplicaIdentity,
        request: Request<Streaming<proto::ReplicaFrame>>,
        compare: impl FnOnce(&proto::ReplicaHello) -> Option<Mismatch>,
    ) -> Result<Response<Batches>, Status> {
        self.serves(term)?;
        let (headers, _, mut inbound) = request.into_parts();
        let hello = match inbound.message().await?.map(|first| first.frame) {
            Some(Some(Frame::Hello(hello))) => hello,
            Some(None) => return Err(no_kind()),
            Some(Some(Frame::Ack(_))) | None => {
                return Err(Status::failed_precondition(
                    "the first frame of Replicate is the standby's hello",
                ));
            }
        };
        let feed = self.joins(
            floors,
            term,
            standby,
            &hello,
            headers.get_bin(RATE_LIMIT_THROUGH),
            stream_now,
        )?;
        // Seen ahead of the stream's first look: a write that look misses
        // wakes the stream.
        let woken = Box::pin(self.wakes.seen().next());
        let mut response = Response::new(Batches {
            mismatch: compare(&hello),
            feed,
            inbound,
            clock: Box::pin(tokio::time::sleep(BEAT)),
            woken,
            room: None,
            closed: false,
        });
        if hello.rate_limit_copies {
            response
                .metadata_mut()
                .insert(RATE_LIMIT_COPIES, AsciiMetadataValue::from_static("1"));
        }
        Ok(response)
    }

    /// The feed `hello` opens on a call admitted under `term`
    /// from the principal `standby`.
    fn joins(
        &self,
        floors: &Floors,
        term: u64,
        standby: &ReplicaIdentity,
        hello: &proto::ReplicaHello,
        reported: Option<&BinaryMetadataValue>,
        clock: impl Fn() -> Instant,
    ) -> Result<Feed, Status> {
        if !standby.matches(&hello.replica_id) {
            return Err(Status::unauthenticated(
                "the hello's replica_id is not the principal the call is from",
            ));
        }
        let standby = hello.replica_id.as_str();
        // The call was admitted before its hello was awaited: a replica
        // deposed inside that wait joins no feed and restores no standby.
        let now = clock();
        let take = leads(&self.fence, term, now)?;
        // The floor the hello states, never under its place's term: a place
        // applied under a later term was seen under it.
        let seen = hello.term_seen.max(hello.last_applied_term);
        if seen > term {
            // The standby knows a later term. Either this replica is
            // deposed and has not learned it: its next step reads the
            // record. Or the standby's store is ahead of the lease's
            // history, and no record says so: the term is said to the
            // election. No leader is named: this replica knows none. No
            // re-sync is offered: a replica under a lower term restores no
            // standby.
            said(floors, standby, seen, term);
            return Err(not_leader(
                Code::FailedPrecondition,
                format!("the standby has seen term {seen}, above this replica's {term}"),
                String::new(),
            ));
        }
        // The hello can only acknowledge positions that predate its own sample.
        let mut feed = Feed::join(self, standby, term, take, hello, now);
        if hello.rate_limit_copies {
            let set = self.sample(term, now, true, clock)?;
            let installed = reported.and_then(|report| set.coverage(feed.place, report));
            feed.takes_copies(set.positions(), installed.as_deref().unwrap_or_default());
        }
        Ok(feed)
    }

    /// The cut a standby is restored from, admitted under `term`: the rows
    /// and the log's place, read as one, shared with every stream restored
    /// at that place ([`Kept`]). The place is `term`'s own:
    /// where the term moved between the admission and the read, the stream
    /// ends `UNAVAILABLE`.
    pub(super) fn cut(&self, term: u64) -> Result<Arc<StoreCheckpoint>, Status> {
        self.serves(term)?;
        let cut = self.cuts.at_head(&self.objects, &self.store, &self.log);
        // A take, or another leader's event, can land between the admission
        // and the cut, whose place is then that write's.
        if cut.at.term != term {
            return Err(Status::unavailable(format!(
                "the snapshot's place is under term {}, not term {term}: this replica's term moved inside the read",
                cut.at.term
            )));
        }
        Ok(cut)
    }

    /// A restore admitted under `term`: the parts of
    /// the cut at the head ([`Replication::cut`]), held for its stream
    /// ([`Hold`]), beside the cut itself for the caller's word of it. `None`
    /// where this leader holds [`RESTORES`] already: the restore waits for
    /// one to end. The holds that ended leave first, and the ones whose
    /// streams took no part for [`STALLED`]. The room is counted under the
    /// holds' lock and the cut is made with that lock let go: a cut at a
    /// new head copies the store.
    fn restore(
        &self,
        term: u64,
        clock: impl Fn() -> Instant,
        copies: bool,
    ) -> Result<Option<(Parts, Arc<StoreCheckpoint>)>, Status> {
        self.restore_between(term, clock, copies, || {})
    }

    /// [`Replication::restore`], with `between` run after each cut and
    /// before the policy reads that follow it: where a test lands an apply.
    fn restore_between(
        &self,
        term: u64,
        clock: impl Fn() -> Instant,
        copies: bool,
        mut between: impl FnMut(),
    ) -> Result<Option<(Parts, Arc<StoreCheckpoint>)>, Status> {
        let now = clock();
        let Some(room) = self.cuts.reserve(now, Held::Room) else {
            // Refused as its cut would be, where the term is not served.
            return self.serves(term).map(|()| None);
        };
        // The sample, the cut, the policy's number and the document are
        // taken under one policy: an apply between them takes them all
        // again, so a cut never goes out under limits other than its own.
        // The set the parts copy follows the policy in force: a cut that
        // found it behind a policy apply waits for no other stream's look.
        // A transient sampling failure leaves the last set while it counts
        // the policy, and else refuses the restore. The number is read before the
        // document, as an apply holds the door's lock across the store's
        // entry and the swap: a number seen here means the document read
        // below waits for that swap. A cut that is refused gives the room
        // back: the reservation leaves its room where it is dropped.
        // A standby that takes no copies is sent the document at send time
        // ([`Feed::part`]): its cut is one, under whatever policy.
        if !copies {
            let cut = self.cut(term)?;
            between();
            return Ok(Some((
                room.fill(Arc::clone(&cut), now, Pages::default()),
                cut,
            )));
        }
        let (cut, pages) = one_policy(
            || self.store.snapshot().spec().generation(),
            || {
                let failed = match self.sample(term, now, false, &clock) {
                    Ok(_) => None,
                    Err(status) if status.code() == Code::Unavailable => Some(status),
                    Err(status) => return Err(status),
                };
                let published = self.samples.lock();
                let cut = self.cut(term)?;
                between();
                let number = self.store.snapshot().spec().generation();
                let document = self
                    .documents
                    .as_ref()
                    .and_then(|door| door.standing_sent());
                let Some(pages) = Pages::new(document, published.as_ref().cloned(), number) else {
                    return Err(failed.unwrap_or_else(|| {
                        Status::unavailable("no sample counts the policy the cut runs")
                    }));
                };
                Ok((cut, pages))
            },
        )?;
        Ok(Some((room.fill(Arc::clone(&cut), now, pages), cut)))
    }

    /// Expire transfers without waiting for a poll or a scan of the tenant tables.
    pub(crate) async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut tick = interval(BEAT);
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                at = tick.tick() => {
                    self.cuts.sweep(at.into_std());
                    self.release_old_samples();
                }
                _ = stop.wait_for(|stop| *stop) => break,
            }
        }
    }
}

/// What wakes an idle stream besides its clock: a watched write, the role's word.
#[derive(Clone, Debug)]
pub(crate) struct Wakes {
    moved: watch::Receiver<()>,
    role: watch::Receiver<Option<u64>>,
}

impl Wakes {
    pub(crate) const fn new(
        moved: watch::Receiver<()>,
        role: watch::Receiver<Option<u64>>,
    ) -> Self {
        Self { moved, role }
    }

    /// Run ahead of the look it guards: a word told after that look wakes the stream.
    fn seen(&self) -> Self {
        let mut wakes = self.clone();
        wakes.moved.mark_unchanged();
        wakes.role.mark_unchanged();
        wakes
    }

    async fn next(mut self) -> Self {
        tokio::select! {
            () = next_change(&mut self.moved) => {}
            () = next_change(&mut self.role) => {}
        }
        self
    }
}

/// A closed sender never resolves: resolved, it would spin the stream's poll.
async fn next_change<T>(receiver: &mut watch::Receiver<T>) {
    if receiver.changed().await.is_err() {
        future::pending::<()>().await;
    }
}

/// The place the standby of each standing stream said it holds: the place
/// of a hello the log held, then the standby's own acknowledgements, and
/// never a place this replica sent and heard nothing of. A mark is its
/// stream's and goes with it: a standby that acknowledged a place and
/// left holds none here. A stream writes its mark with one atomic write,
/// under no lock: the lock is a stream's open's and a reader's.
///
/// A mark stands beside the term its stream was opened under, and a place
/// is read under that term alone. A stream that no poll has ended can
/// outlive its replica's lead. The log can be restored at a lower place
/// under a later leader, and lead again from there: a place of the
/// earlier term is no place of that history.
///
/// A mark stands beside its standby's name too: the principal its hello
/// was admitted from. A `StepDown` that names a successor reads that
/// standby's marks alone.
#[derive(Default)]
struct Standing(Mutex<Vec<Mark>>);

/// One standing stream's mark: the term its stream was opened under, its
/// standby's name, and the place that standby said. The place is the
/// stream's own, and gone with it.
struct Mark {
    term: u64,
    standby: Box<str>,
    said: Weak<AtomicU64>,
}

impl Standing {
    /// The mark of a new stream of `standby` opened under `term`, at
    /// `said`. The marks of the streams that are gone are let go here.
    fn stand(&self, term: u64, standby: &str, said: u64) -> Arc<AtomicU64> {
        let said = Arc::new(AtomicU64::new(said));
        let mut marks = self.0.lock();
        marks.retain(|mark| mark.said.strong_count() != 0);
        marks.push(Mark {
            term,
            standby: standby.into(),
            said: Arc::downgrade(&said),
        });
        said
    }

    /// Whether a standby said it holds `seq`, on the streams that stand
    /// under `term`: any standby's where `named` is empty, else the ones
    /// of the standby of that name. `None` where no such stream stands.
    fn said(&self, term: u64, named: &str, seq: u64) -> Option<bool> {
        let marks = self.0.lock();
        let asked = marks
            .iter()
            .filter(|mark| mark.term == term && (named.is_empty() || *mark.standby == *named));
        let standing = asked.filter_map(|mark| mark.said.upgrade());
        let said = standing.map(|said| said.load(Ordering::Relaxed) >= seq);
        said.reduce(|any, one| any || one)
    }
}

/// What an unmet wait for a synced standby found at its last look
/// ([`Replication::synced_standby`]). Its text ends the sentence a refusal
/// begins with the standby's name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Unsynced {
    /// No stream of such a standby stands under the term.
    NotJoined,
    /// A stream stands, and its standby has not said it holds the head.
    Behind,
}

impl fmt::Display for Unsynced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotJoined => "has no stream standing at this leader",
            Self::Behind => "has not said that it holds this leader's head",
        })
    }
}

/// The successor one `StepDown` named for the leave of one term
/// ([`Replication::names`]), and the election's answer to that leave. A
/// stream that stood under the term ends behind the answer, and its end
/// names the successor. The release is written by then, or its write
/// failed: a standby that steps at the name reads the record the leave
/// left.
///
/// An answer dropped untold names nobody: the election left no lease at
/// the word, and the stream ends as any other. A standby leaves a stream
/// that says nothing for its quiet bound, so no end waits longer.
#[derive(Default)]
struct Leave(Mutex<Option<Named>>);

/// One named leave.
struct Named {
    term: u64,
    successor: String,
    /// The election's answer, while it is owed.
    owed: Option<oneshot::Receiver<()>>,
}

impl Leave {
    /// The successor that the end of a stream under `term` names: empty
    /// where none is named for that term, or where the election left no
    /// lease at the word. `None` while the election's answer is owed: the
    /// stream's end waits for it.
    fn successor(&self, term: u64) -> Option<String> {
        let mut named = self.0.lock();
        let Some(named) = named.as_mut().filter(|named| named.term == term) else {
            return Some(String::new());
        };
        if let Some(owed) = &mut named.owed {
            match owed.try_recv() {
                Err(oneshot::error::TryRecvError::Empty) => return None,
                Ok(()) => {}
                Err(oneshot::error::TryRecvError::Closed) => named.successor.clear(),
            }
            named.owed = None;
        }
        Some(named.successor.clone())
    }
}

/// The watched kinds' cut at one place of the log: taken by the first stream
/// that is restored there, from the worker objects in their holder's turn
/// ([`Objects::checkpoint`]), and shared by every stream restored at that
/// place while one still sends it. A cut is a place's, never a standby's,
/// as a watch's is ([`watch_workers::Source`]): standbys that lose their
/// place together hold the rows' writers once. Nothing is kept past the
/// last stream that holds it.
///
/// The same bound covers replay that keeps a sample between batches.
#[derive(Debug, Default)]
struct Kept {
    /// The cut at the log's head, while a stream still sends it.
    head: Mutex<Weak<StoreCheckpoint>>,
    holds: Mutex<Vec<Arc<Hold>>>,
    /// Told where a restore's room is freed: a stream that waits for it wakes.
    freed: watch::Sender<()>,
}

/// A snapshot may hold the whole store and either transfer may hold all counters.
const RESTORES: usize = 4;

/// A stream taking no frame of at most [`MESSAGE_BYTES`] in this time
/// moves under a megabit a second or has stopped.
const STALLED: Duration = Duration::from_secs(60);

/// The leader can release a stream's data while the stream still holds its slot handle.
#[derive(Debug)]
struct Hold {
    held: Mutex<Held>,
    freed: watch::Sender<()>,
}

#[derive(Debug, Default)]
enum Held {
    #[default]
    Room,
    Cut(Arc<StoreCheckpoint>, Instant, Pages),
    Replay(Arc<Samples>, Instant),
    Gone,
}

impl Hold {
    /// The cut for one more part, taken at `now`; `None` once it was let
    /// go.
    fn take(
        &self,
        now: Instant,
        part: &mut proto::ReplicationSnapshot,
    ) -> Option<(Arc<StoreCheckpoint>, bool)> {
        match &mut *self.active(now)? {
            Held::Cut(cut, taken, pages) => {
                *taken = now;
                Some((Arc::clone(cut), pages.take(part, now)))
            }
            Held::Room | Held::Replay(..) | Held::Gone => None,
        }
    }

    fn end(&self) {
        self.let_go(self.held.lock());
    }

    fn keeps(&self, now: Instant) -> bool {
        self.active(now).is_some()
    }

    fn active(&self, now: Instant) -> Option<MutexGuard<'_, Held>> {
        let held = self.held.lock();
        match &*held {
            Held::Cut(_, taken, _) | Held::Replay(_, taken)
                if now.saturating_duration_since(*taken) >= STALLED =>
            {
                self.let_go(held);
                None
            }
            Held::Gone => None,
            Held::Room | Held::Cut(..) | Held::Replay(..) => Some(held),
        }
    }

    /// Ends `held` once, and tells the room freed with the lock let go.
    fn let_go(&self, mut held: MutexGuard<'_, Held>) {
        if !matches!(*held, Held::Gone) {
            *held = Held::Gone;
            drop(held);
            self.freed.send_replace(());
        }
    }
}

impl Kept {
    /// Lets go, at `now`, of the holds whose streams took no part for
    /// [`STALLED`], and forgets the ones that ended.
    fn sweep(&self, now: Instant) {
        self.holds.lock().retain(|hold| hold.keeps(now));
    }

    /// Count and reserve under one lock, after releasing stalled transfers.
    fn reserve(&self, now: Instant, held: Held) -> Option<Reservation> {
        let mut holds = self.holds.lock();
        holds.retain(|hold| hold.keeps(now));
        if holds.len() >= RESTORES {
            return None;
        }
        let hold = Arc::new(Hold {
            held: Mutex::new(held),
            freed: self.freed.clone(),
        });
        holds.push(Arc::clone(&hold));
        Some(Reservation(hold))
    }

    fn at_head(
        &self,
        objects: &Objects<Members>,
        store: &MemoryStore,
        log: &Log,
    ) -> Arc<StoreCheckpoint> {
        let mut kept = self.head.lock();
        let head = log.head();
        if let Some(cut) = kept.upgrade().filter(|cut| cut.at == head) {
            return cut;
        }
        let cut = Arc::new(objects.checkpoint(store));
        *kept = Arc::downgrade(&cut);
        cut
    }
}

/// Dropping the stream or failing to fill a reservation returns its room.
#[derive(Debug)]
struct Reservation(Arc<Hold>);

impl Drop for Reservation {
    fn drop(&mut self) {
        self.0.end();
    }
}

impl Reservation {
    fn fill(self, cut: Arc<StoreCheckpoint>, now: Instant, pages: Pages) -> Parts {
        *self.0.held.lock() = Held::Cut(cut, now, pages);
        Parts::held(self)
    }

    fn samples(&self, now: Instant, can_send: bool) -> Option<Arc<Samples>> {
        let mut held = self.0.active(now)?;
        let Held::Replay(set, taken) = &mut *held else {
            return None;
        };
        if can_send {
            *taken = now;
        }
        Some(Arc::clone(set))
    }
}

/// A snapshot on its way to one standby: the cut it is restored from, and
/// how much of it the parts sent so far hold. The rows' parts are paged as
/// a watch's snapshot is ([`watch_workers::fill`]). The part that ends them
/// is marked the last, and an empty store is one empty part. The stream
/// holds the cut while it sends ([`Hold`]), and no lock.
#[derive(Debug)]
struct Parts {
    hold: Reservation,
    /// The rows sent.
    rows: usize,
    /// The next part's number.
    part: u32,
}

impl Parts {
    const fn held(hold: Reservation) -> Self {
        Self {
            hold,
            rows: 0,
            part: 0,
        }
    }

    /// The next part as sent at `now`, and the snapshot's place where the
    /// part is the last. Every part says that place as a heartbeat says
    /// the head: the position after it, under its term. A row's admission
    /// crosses as its age at `now`. `None` where the leader let the cut go
    /// ([`Hold`]).
    fn next(&mut self, now: Instant) -> Option<(proto::ReplicationBatch, Option<Position>)> {
        let mut part = proto::ReplicationSnapshot {
            part: self.part,
            ..proto::ReplicationSnapshot::default()
        };
        let (cut, more) = self.hold.0.take(now, &mut part)?;
        part.membership_epoch = cut.epoch;
        if !more && part.rate_limits.is_none() && self.rows < cut.rows.len() {
            part.workers = watch_workers::fill(&cut.rows[self.rows..], |row| proto::WorkerRow {
                admitted_age_ms: age_ms(now, row.admitted_at),
                ..worker_wire::row(row)
            });
            self.rows += part.workers.len();
        }
        let last = !more && self.rows == cut.rows.len();
        part.last = last;
        self.part += 1;
        let batch = proto::ReplicationBatch {
            first_seq: cut.at.seq + 1,
            term: cut.at.term,
            snapshot: Some(part),
            ..proto::ReplicationBatch::default()
        };
        if last {
            self.hold.0.end();
        }
        Some((batch, last.then_some(cut.at)))
    }
}

/// An instant's age at `now`, in milliseconds: what crosses in its place.
pub(super) fn age_ms(now: Instant, then: Instant) -> u64 {
    u64::try_from(now.saturating_duration_since(then).as_millis()).unwrap_or(u64::MAX)
}

/// A term a standby's hello states above `term`, the term this replica
/// leads under, said to the election as a gateway's floor is: through the
/// floors' one door, within their believed range, their budget and their
/// reach ([`unbelieved`], [`Floors::say`]). The leader gives the lease up,
/// and the next take is above the term. A term past a bound says nothing.
fn said(floors: &Floors, standby: &str, seen: u64, term: u64) {
    if unbelieved(seen, term).is_some() {
        return;
    }
    match floors.say(seen, term) {
        Told::Said => warn!(
            standby,
            seen,
            term,
            "a standby has seen a term above this controller's term; the election is told to leave the lease"
        ),
        Told::Spent { first: true } => warn!(
            standby,
            seen,
            term,
            budget = FLOORS_SPENT_MAX,
            "this process has too few terms left for the term a standby has seen; a term past what is left moves nothing until the process starts again"
        ),
        Told::Past { first: true } => warn!(
            standby,
            seen,
            term,
            reach = FLOOR_REACH,
            "the term a standby has seen is past the terms a word may move the lease to; it moves nothing, also after a restart"
        ),
        Told::Ahead { first: true, retry_second } => warn!(
            standby,
            seen,
            term,
            retry_second,
            "the controller's clock has not passed the standby's term"
        ),
        Told::Kept
        | Told::Spent { first: false }
        | Told::Past { first: false }
        | Told::Ahead { first: false, .. } => {}
    }
}

/// The take this replica leads `term` under at `now`, by one read of the
/// fence; `ABORTED` where it does not lead it.
fn leads(fence: &Fence, term: u64, now: Instant) -> Result<Take, Status> {
    fence
        .take_under(term, now)
        .ok_or_else(|| no_longer_leads(term))
}

fn no_longer_leads(term: u64) -> Status {
    Status::aborted(format!("this replica no longer leads term {term}"))
}

/// Reads in `read` made again, failed or not, until the store's generation
/// stands the same before and after them. Policy applies are an operator's,
/// so a few tries meet one; a store that moves under each of them refuses
/// the restore, which its standby asks for again.
fn one_policy<T>(
    mut generation: impl FnMut() -> u64,
    mut read: impl FnMut() -> Result<T, Status>,
) -> Result<T, Status> {
    for _ in 0..POLICY_READS {
        let before = generation();
        let found = read();
        if generation() == before {
            return found;
        }
    }
    Err(Status::unavailable(format!(
        "the policy changed under each of {POLICY_READS} reads of the restore's limits"
    )))
}

/// How many times a restore reads its limits and document before it
/// gives up on a policy that keeps changing ([`one_policy`]).
const POLICY_READS: usize = 4;

/// Why a standby starts again from a snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Why {
    /// The log does not hold the standby's place under its term: the place
    /// its hello named, or one the ring let go since.
    Place(Position),
    /// The standby held its whole backlog unacknowledged for a second.
    Backlog(u64),
    /// The events after the standby's place were written under no term: no
    /// standby adopts them.
    NoTerm,
    Sample,
    /// The standby's report lacks a copy the log placed at or before its place.
    Uncovered,
    /// An event after the standby's place copies spending of an earlier
    /// term or policy, which this leader keeps no sample of.
    Superseded,
    /// A frame was built while the lead lapsed and dropped, with the place it moved.
    Dropped,
}

impl fmt::Display for Why {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Place(place) => write!(
                f,
                "position {} is not held under term {}",
                place.seq, place.term
            ),
            Self::Backlog(events) => write!(
                f,
                "the standby held {events} events unacknowledged for a second"
            ),
            Self::NoTerm => f.write_str("the next events were written under no term"),
            Self::Sample => f.write_str("the leader could not keep the rest of a split sample"),
            Self::Uncovered => f.write_str("the standby lacks a copy placed before its position"),
            Self::Superseded => {
                f.write_str("the next events copy spending of an earlier term or policy")
            }
            Self::Dropped => f.write_str("a frame was dropped as the lead lapsed"),
        }
    }
}

/// What the feed found at one look.
#[derive(Debug)]
enum Step {
    /// The stream's next batch: the standby's next events, the heartbeat (a
    /// batch of no events), the word to re-sync or a part of a snapshot.
    Batch(proto::ReplicationBatch),
    /// Nothing follows the standby's place yet.
    Idle,
    /// The stream ends with the status.
    Close(Status),
}

/// Where a feed stands in a restore of its standby.
#[derive(Debug)]
enum Restore {
    /// The standby follows the log.
    No,
    /// The log does not continue the standby: the word to re-sync is owed.
    Word(Why),
    /// The word was said: the snapshot's cut is owed.
    Cut(Why),
    /// The snapshot's next part is owed.
    Parts(Parts),
}

/// One standby's place in the leader's log, its acknowledgements and the
/// unfinished sample or snapshot that must survive between frames.
struct Feed {
    /// The term this replica led under at the hello.
    term: u64,
    /// The take led under `term`, which every frame states.
    take: Take,
    /// The standby's place: the last event sent, or where its hello stood.
    place: Position,
    /// The last position the standby acknowledged.
    acked: u64,
    /// How many events the standby may hold sent and not acknowledged.
    backlog: u64,
    /// When a look first found that backlog full, while no look since found
    /// room in it.
    full: Option<Instant>,
    /// When the stream's last frame was made: the hello's instant, then
    /// each sent batch's and each sent heartbeat's.
    beat: Instant,
    next_look: Instant,
    /// After a failed sample, when the next look may sample again.
    sample_again_at: Option<Instant>,
    /// Subscribed ahead of a restore that found no room: a slot freed after
    /// that check wakes the stream.
    room: Option<watch::Receiver<()>>,
    entries: Vec<Entry>,
    rate_limit_copies: bool,
    /// Only while a frame has left copies to send from this sample.
    copying: Option<Reservation>,
    /// The log the feed reads and the fence it reads before every frame,
    /// with what a snapshot of the standby is cut from.
    source: Replication,
    /// The standby's name as its hello said it.
    standby: String,
    /// Where the feed stands in a restore of its standby.
    restore: Restore,
    /// When the last part of the stream's last snapshot was made: a
    /// restore that follows it on the stream waits a beat from there.
    restored: Option<Instant>,
    /// The cut of each restore of the last [`STEP_DOWN_WAIT`], with when
    /// its last part was made.
    cuts: VecDeque<(u64, Instant)>,
    /// The last acknowledged place whose spending also landed ([`Standing`]).
    said: Arc<AtomicU64>,
    /// Places sent and not yet shown to land, as (from, through). A copy
    /// sent as a pointer owes from its own place to its replacement's, and
    /// a debt moves on to each replacement of the place it waits for: one
    /// debt per replacement, from the earliest place that waits for it. A
    /// reconnect owes from each limit's first uncovered position. A restore
    /// owes from the place after the last one sent before it, or the
    /// earliest place of a debt whose replacement its cut carries, which it
    /// takes in. A debt lands with an acknowledgement of its own `through`
    /// or later, never with an older one; the mark stops before the lowest
    /// `from` still owed. Debts merge only at a restore's end, and only
    /// those no waiting `StepDown` can ask about ([`Feed::fold_aged`]).
    owed: Vec<(u64, u64)>,
    /// Whether `place` is one this log held when the stream stood there:
    /// false from a hello whose place the log does not hold, until a
    /// restore's last part. Acknowledgements up to a place never held vouch
    /// for nothing the restore did not send.
    vouched: bool,
}

impl Feed {
    /// A standby's feed from the place its hello names: it follows the log
    /// where the log holds the place under its term, else its first look
    /// says the word to re-sync. A standby that applied nothing names the
    /// place before every write: it stands at the log's first place, the
    /// number the run drew, while the log retains every write since. A
    /// bound of zero is the log's own, and no bound is above it. Every
    /// frame states `take`, the take the admission read with the term.
    fn join(
        source: &Replication,
        standby: &str,
        term: u64,
        take: Take,
        hello: &proto::ReplicaHello,
        now: Instant,
    ) -> Self {
        let place = Position {
            seq: hello.last_applied_seq,
            term: hello.last_applied_term,
        };
        let ring = WATCHED_EVENTS as u64;
        let backlog = match hello.max_backlog {
            0 => ring,
            most => u64::from(most).min(ring),
        };
        let log = &source.log;
        let (place, held) = match log.first() {
            Some(first) if place == Position::default() => (first, true),
            _ => (place, log.holds(place)),
        };
        let restore = if held {
            Restore::No
        } else {
            Restore::Word(Why::Place(place))
        };
        Self {
            term,
            take,
            place,
            acked: place.seq,
            backlog,
            full: None,
            beat: now,
            next_look: now + BEAT,
            sample_again_at: None,
            room: None,
            entries: Vec::with_capacity(Log::BATCH),
            rate_limit_copies: false,
            copying: None,
            source: source.clone(),
            standby: standby.to_owned(),
            restore,
            restored: None,
            cuts: VecDeque::new(),
            // A standby that takes copies stands at nothing until the
            // join's sample says what it is owed.
            said: source.standing.stand(
                term,
                standby,
                if held && !hello.rate_limit_copies {
                    place.seq
                } else {
                    0
                },
            ),
            owed: Vec::new(),
            vouched: held,
        }
    }

    fn takes_copies(&mut self, copies: impl Iterator<Item = u64> + Clone, installed: &[u64]) {
        self.rate_limit_copies = true;
        let behind = self.place.seq;
        let lacks = copies
            .clone()
            .zip(installed)
            .any(|(copy, &through)| copy <= behind && through < copy);
        if lacks && matches!(self.restore, Restore::No) {
            // Replay never sends a copy at or behind the place, and the
            // place vouches for nothing the report says it lacks.
            self.restore = Restore::Word(Why::Uncovered);
            self.vouched = false;
        }
        self.baseline(1, copies, installed, false);
        self.ack(behind);
    }

    /// Whether a standby that installs policy `told` at `seq` runs what the leader ran there:
    /// `told` carries its document, and `set` counted that policy or no limit ran from `seq` on.
    fn lands_at_its_place(&self, told: &proto::GenerationEvent, seq: u64, set: &Samples) -> bool {
        let unlimited_on = || self.source.log.limited_through().is_none_or(|at| at < seq);
        told.document
            .as_ref()
            .is_some_and(|document| set.current(document.generation) || unlimited_on())
    }

    /// A handoff waits for each missing copy. With no limits left, it waits for the latest
    /// policy only where the standby may still run removed ones: `held` is true only for a
    /// policy that lands at its place ([`Self::lands_at_its_place`]). Reconnects keep each
    /// installed prefix and worker writes never extend the wait.
    fn baseline(
        &mut self,
        from: u64,
        copies: impl Iterator<Item = u64>,
        installed: &[u64],
        held: bool,
    ) {
        let mut copies = copies.peekable();
        let boundary = if copies.peek().is_none() && !held {
            self.source.log.spending_through().filter(|&at| at > from)
        } else {
            None
        };
        let place = self.place.seq;
        let debts = copies
            .chain(boundary)
            .enumerate()
            .filter(|&(_, copy)| copy > place)
            .filter_map(|(limit, copy)| {
                let start = match installed.get(limit) {
                    Some(&0) | None => from,
                    Some(&through) if through == place => return None,
                    Some(&through) => through + 1,
                };
                Some((start, copy))
            });
        self.owe(from, debts);
    }

    /// Spending sent at `at` lands only at the `through` of each debt, owed
    /// from its `from`. Debts that waited for `at` wait for each, from their
    /// earliest place; with no debt they stay. Debts that wait for one
    /// replacement are one, so a chain of pointers holds one debt.
    fn owe(&mut self, at: u64, debts: impl IntoIterator<Item = (u64, u64)>) {
        let mut debts = debts.into_iter().peekable();
        if debts.peek().is_none() {
            return;
        }
        let mut waited = u64::MAX;
        self.owed.retain(|&(from, through)| {
            let moves = through == at;
            if moves {
                waited = waited.min(from);
            }
            !moves
        });
        for (start, through) in debts {
            let mut from = start.min(waited);
            self.owed.retain(|&(earlier, end)| {
                let joins = end == through;
                if joins {
                    from = from.min(earlier);
                }
                !joins
            });
            self.owed.push((from, through));
        }
    }

    /// The standby's place after a restore's last part, made at `now`: the
    /// cut's place `at`. The places the restore carries land with the
    /// standby's acknowledgement of it, as does a debt whose replacement
    /// the cut carries instead, which folds into the restore's own. A debt
    /// sent before it keeps its own `through`.
    fn restored_to(&mut self, at: Position, now: Instant) {
        let place = self.place.seq;
        let mut from = if self.vouched { place + 1 } else { 1 };
        self.owed.retain(|&(start, through)| {
            let carried = place < through && through <= at.seq;
            if carried {
                from = from.min(start);
            }
            !carried
        });
        self.owed.push((from, at.seq));
        self.place = at;
        self.acked = at.seq;
        self.vouched = true;
        self.restored = Some(now);
        self.cuts.push_back((at.seq, now));
        self.fold_aged(now);
    }

    /// Folds into one the debts at or before the cut of a restore that
    /// ended [`STEP_DOWN_WAIT`] or more before `now`. Each was sent, so no
    /// pointer moves it on, and a `StepDown` still waiting began after that
    /// end: it asks for a head at or past them all, whose acknowledgement
    /// clears them, folded or not. Replay needs no fold: it owes within the
    /// standby's backlog and the log's ring.
    fn fold_aged(&mut self, now: Instant) {
        let mut aged = None;
        while let Some(&(cut, ended)) = self.cuts.front() {
            if now.saturating_duration_since(ended) < STEP_DOWN_WAIT {
                break;
            }
            aged = Some(cut);
            self.cuts.pop_front();
        }
        let Some(aged) = aged else {
            return;
        };
        let mut folded = None;
        self.owed.retain(|&(from, through)| {
            if through > aged {
                return true;
            }
            let (first, last) = folded.unwrap_or((from, through));
            folded = Some((first.min(from), last.max(through)));
            false
        });
        self.owed.extend(folded);
    }

    const fn idle_until(&mut self, at: Instant) -> Step {
        self.next_look = at;
        Step::Idle
    }

    /// A look whose sample failed with `status` sends nothing, and no look
    /// samples again before its clock: a watched write or a freed room does
    /// not hurry it. After [`UNSAMPLED`] of silence the stream ends with `status`.
    fn unsampled(&mut self, status: Status, now: Instant) -> Step {
        let ends = self.beat + UNSAMPLED;
        if now >= ends {
            return Step::Close(status);
        }
        let again = (now + BEAT).min(ends);
        self.sample_again_at = Some(again);
        self.idle_until(again)
    }

    /// During a restore the last place sent still counts. An unheld hello never does.
    fn ack(&mut self, seq: u64) {
        if !self.vouched {
            return;
        }
        let seq = seq.min(self.place.seq);
        self.acked = self.acked.max(seq);
        // The backlog restarts at a cut, but only the ack's own position settles spending.
        let mut landed = seq;
        self.owed.retain(|&(from, through)| {
            if through <= seq {
                return false;
            }
            landed = landed.min(from - 1);
            true
        });
        self.said.fetch_max(landed, Ordering::Relaxed);
    }

    /// The word to re-sync, for `why`: a batch that says it and nothing
    /// else. The standby starts again from a snapshot, whose cut the next
    /// look takes. The word is a frame of the stream, made at `now`: the
    /// beat counts from it.
    fn resync(&mut self, why: Why, now: Instant) -> Step {
        self.copying = None;
        self.restore = Restore::Cut(why);
        self.beat = now;
        Step::Batch(proto::ReplicationBatch {
            resync_required: true,
            head_seq: self.head(),
            ..proto::ReplicationBatch::default()
        })
    }

    /// The log's head as a frame states it: one read of the log, after
    /// whatever events the frame carries were read.
    fn head(&self) -> u64 {
        self.source.log.head().seq
    }

    /// The snapshot's cut and its first part at `now`, or the stream's end
    /// where this replica cuts nothing under the feed's term. The
    /// stream's first restore is cut at once. One that follows a restore
    /// waits a beat from that one's last part: where writes outrun a
    /// snapshot's send, the leader copies its store for the stream once a
    /// beat at most, and its writers have the time between.
    fn cut(&mut self, why: Why, now: Instant, clock: impl Fn() -> Instant) -> Step {
        if let Some(last) = self
            .restored
            .filter(|last| now.saturating_duration_since(*last) < BEAT)
        {
            self.restore = Restore::Cut(why);
            return self.idle_until(last + BEAT);
        }
        let freed = self.source.cuts.freed.subscribe();
        match self
            .source
            .restore(self.term, &clock, self.rate_limit_copies)
        {
            Ok(Some((parts, cut))) => {
                info!(
                    standby = %self.standby,
                    seq = cut.at.seq,
                    term = cut.at.term,
                    rows = cut.rows.len(),
                    why = %why,
                    "restoring a standby from a snapshot"
                );
                // The hold alone keeps the cut from here.
                drop(cut);
                self.part(parts, clock())
            }
            // The leader holds as many restores as it may, and the cut
            // waits for one of them to end. The word is said again a beat
            // after the stream's last frame: a standby ends a stream that
            // is silent for its quiet bound, and no part was sent, so the
            // word starts nothing over.
            Ok(None) if now.saturating_duration_since(self.beat) >= BEAT => self.resync(why, now),
            Ok(None) => {
                self.restore = Restore::Cut(why);
                self.room = Some(freed);
                self.idle_until(self.beat + BEAT)
            }
            // The cut stays owed: a stream that idles through a lapse sends it
            // where the fence reopens.
            Err(status) => {
                self.restore = Restore::Cut(why);
                Step::Close(status)
            }
        }
    }

    /// The snapshot's next part at `now`. After the last the standby stands
    /// at the snapshot's place: the next look reads the log from there, and
    /// the places the restore sent land with its acknowledgement. A stream whose cut the leader let go
    /// ([`Hold`]) ends `DEADLINE_EXCEEDED`: its standby asks again.
    fn part(&mut self, mut parts: Parts, now: Instant) -> Step {
        let Some((mut batch, ends)) = parts.next(now) else {
            return Step::Close(Status::deadline_exceeded(format!(
                "this standby took no part of its snapshot for {} s: the leader let the cut go",
                STALLED.as_secs()
            )));
        };
        batch.head_seq = self.head();
        // Without spending, part zero still carries the document at send time.
        let first = batch
            .snapshot
            .as_mut()
            .filter(|part| part.part == 0 && !self.rate_limit_copies);
        if let (Some(part), Some(documents)) = (first, &self.source.documents) {
            part.generation = documents.standing_sent().map(Box::new);
        }
        if let Some(at) = ends {
            self.restored_to(at, now);
        } else {
            self.restore = Restore::Parts(parts);
        }
        self.beat = now;
        Step::Batch(batch)
    }

    /// One look at the fence, the room the standby's backlog leaves,
    /// then the log from the standby's place, no further than that room. A
    /// look that found events moves the place past the ones its batch
    /// holds, so the next look reads on with no wait between. A backlog
    /// left full for a second is answered the word to re-sync, as a place
    /// the log no longer holds is. The looks after the word send the
    /// snapshot: the cut's first part, then a part each, the fence read
    /// before every one. A stream silent for a second is sent the
    /// heartbeat: an empty batch at the position after the head. Every
    /// frame states the log's head as its look found it: the standby reads
    /// there whether the frame left it at the head. Every frame states the
    /// feed's take too, stamped here on what [`Self::unstamped`] builds.
    ///
    /// A closed fence ends the stream. Behind a leave to a named successor
    /// that end waits for the election's answer and names the successor
    /// ([`Leave`]): the looks until then find nothing to send. An end found
    /// inside a sample or a cut while the fence is closed is that same end. A frame built
    /// before the fence closed is dropped unsent, the beat left at the last frame sent, and
    /// one that moved state owes the word to re-sync where the fence reopens.
    fn look_with(&mut self, clock: impl Fn() -> Instant + Copy) -> Step {
        let last_sent = self.beat;
        match self.unstamped(clock) {
            Step::Batch(mut batch) => {
                batch.acquired_at_micros = self.take.stamp;
                batch.acquired_by.clone_from(&self.take.holder);
                batch.acquired_term = self.term;
                if batch.encoded_len() > MESSAGE_BYTES {
                    return Step::Close(Status::resource_exhausted(
                        "replication frame exceeds 4 MiB",
                    ));
                }
                // A heartbeat moves nothing, so dropping it owes no word.
                let moved =
                    !batch.events.is_empty() || batch.resync_required || batch.snapshot.is_some();
                let Some(step) = self.left(clock(), moved) else {
                    return Step::Batch(batch);
                };
                self.beat = last_sent;
                step
            }
            Step::Close(status) => self.left(clock(), false).unwrap_or(Step::Close(status)),
            Step::Idle => Step::Idle,
        }
    }

    /// The leave's step where this replica no longer leads the feed's term. A `built` frame
    /// moved state (events, the word or a part) and is dropped with it: the stream re-syncs
    /// where the fence reopens.
    fn left(&mut self, now: Instant, built: bool) -> Option<Step> {
        if self.source.fence.leader_term(now) == Some(self.term) {
            return None;
        }
        let status = no_longer_leads(self.term);
        Some(match self.source.leave.successor(self.term) {
            None => {
                if built {
                    self.restore = Restore::Word(Why::Dropped);
                }
                self.idle_until(now + RECHECK)
            }
            Some(successor) if successor.is_empty() => Step::Close(status),
            Some(successor) => {
                let left = Some((&self.take, self.term));
                Step::Close(names_successor(&status, successor, left))
            }
        })
    }

    /// The step of [`Self::look_with`], its batch not yet stating the take.
    fn unstamped(&mut self, clock: impl Fn() -> Instant + Copy) -> Step {
        let now = clock();
        // The term alone is read: a look copies no take.
        if self.source.fence.leader_term(now) != Some(self.term) {
            return Step::Close(no_longer_leads(self.term));
        }
        let heartbeat = self.beat + BEAT;
        // A page can belong to an older set. Its age includes this scan too.
        let (wake, now) = if self.rate_limit_copies {
            if let Some(again) = self.sample_again_at.filter(|&again| now < again) {
                return self.idle_until(again);
            }
            match self.source.sample(self.term, now, false, clock) {
                Ok(samples) => (samples.wake(heartbeat), clock()),
                // The word and an announced snapshot's parts need no new sample.
                Err(status)
                    if status.code() == Code::Unavailable
                        && matches!(self.restore, Restore::Word(_) | Restore::Parts(_)) =>
                {
                    (heartbeat, clock())
                }
                Err(status) if status.code() == Code::Unavailable => {
                    return self.unsampled(status, clock());
                }
                Err(status) => return Step::Close(status),
            }
        } else {
            (heartbeat, now)
        };
        match std::mem::replace(&mut self.restore, Restore::No) {
            Restore::No => self.replay(now, wake, clock),
            Restore::Word(why) => self.resync(why, now),
            Restore::Cut(why) => self.cut(why, now, clock),
            Restore::Parts(parts) => self.part(parts, now),
        }
    }

    fn replay(&mut self, now: Instant, wake: Instant, clock: impl Fn() -> Instant) -> Step {
        let documents = self.source.documents.as_deref();
        let place = self.place.seq;
        let room = self
            .backlog
            .saturating_sub(place.saturating_sub(self.acked));
        // Finish the same policy's split sample before a newer one. An expired
        // hold needs a snapshot even if the last batch still awaits its ack.
        let copying = if let Some(held) = &self.copying {
            let Some(set) = held.samples(now, room != 0) else {
                return self.resync(Why::Sample, now);
            };
            if documents.is_some_and(|door| !set.current(door.generation())) {
                self.copying = None;
                None
            } else {
                Some(set)
            }
        } else {
            None
        };
        if room == 0 {
            let since = *self.full.get_or_insert(now);
            if now.saturating_duration_since(since) < BEAT {
                return self.idle_until(since + BEAT);
            }
            return self.resync(Why::Backlog(self.backlog), now);
        }
        self.full = None;
        let through = copying
            .as_ref()
            .map_or(u64::MAX, |set| set.last_seq() - place);
        let most =
            usize::try_from(room.min(through)).map_or(Log::BATCH, |room| room.min(Log::BATCH));
        if self
            .source
            .log
            .read(self.place, most, &mut self.entries)
            .is_err()
        {
            return self.resync(Why::Place(self.place), now);
        }
        let Some(first) = self.entries.first().map(|entry| entry.at) else {
            if now.saturating_duration_since(self.beat) < BEAT {
                return self.idle_until(wake);
            }
            // Nothing followed the place at the read. The head is read
            // after it, as for every frame: the standby's place unless a
            // write came since.
            self.beat = now;
            return Step::Batch(proto::ReplicationBatch {
                first_seq: self.place.seq + 1,
                term: self.place.term,
                events: Vec::new(),
                resync_required: false,
                snapshot: None,
                head_seq: self.head(),
                acquired_at_micros: 0,
                acquired_by: String::new(),
                acquired_term: 0,
            });
        };
        if first.term == 0 {
            // Written before any term: no standby adopts it. The standby
            // re-syncs from a snapshot, which stands under a term.
            return self.resync(Why::NoTerm, now);
        }
        // A batch on the wire names its first position alone: its events
        // stand at the positions after the place, one each, or the place is
        // no longer the log's.
        if !follows(self.place, &self.entries) {
            return self.resync(Why::Place(self.place), now);
        }
        // Another stream can publish between our sample and the log read.
        // Read values after their positions, then the head covering any replacement.
        let samples = if self.rate_limit_copies {
            copying.or_else(|| self.source.samples.lock().clone())
        } else {
            None
        };
        // A policy's entry and a limit's entry go out with the sample that
        // counts them: sent bare, they would credit a hand-off.
        if self.rate_limit_copies
            && samples.is_none()
            && self.entries.iter().any(|entry| {
                matches!(
                    entry.event,
                    Written::Generation { .. } | Written::RateLimits { .. }
                )
            })
        {
            return self.idle_until(now + RECHECK);
        }
        let head = self.head();
        // The take's holder is stamped on the batch after it is made.
        let holder = string::encoded_len(8, &self.take.holder);
        let bound = MESSAGE_BYTES.saturating_sub(holder);
        let copies = samples.as_deref().map(|set| (set, clock()));
        let Some((events, last)) = fitting(first, head, &self.entries, bound, documents, copies)
        else {
            return self.resync(Why::Superseded, now);
        };
        if let (Some(set), Some(documents)) = (&samples, documents) {
            if !set.current(documents.generation()) {
                return self.idle_until(now + RECHECK);
            }
        }
        if let Some(set) = samples {
            if last.seq >= set.last_seq() {
                self.copying = None;
            } else if self.copying.is_none()
                && events
                    .iter()
                    .any(|row| matches!(row.event, Some(Sent::RateLimits(_))))
            {
                let Some(room) = self
                    .source
                    .cuts
                    .reserve(now, Held::Replay(Arc::clone(&set), now))
                else {
                    return self.resync(Why::Sample, now);
                };
                self.copying = Some(room);
            }
            for (event, seq) in events.iter().zip(first.seq..) {
                match &event.event {
                    Some(Sent::Generation(told)) => {
                        let held = self.lands_at_its_place(told, seq, &set);
                        self.baseline(seq, set.positions(), &[], held);
                    }
                    Some(Sent::RateLimits(copy)) if copy.replacement_seq != 0 => {
                        self.owe(seq, [(seq, copy.replacement_seq)]);
                    }
                    _ => {}
                }
            }
        }
        self.place = last;
        self.beat = now;
        Step::Batch(proto::ReplicationBatch {
            first_seq: first.seq,
            term: first.term,
            events,
            resync_required: false,
            snapshot: None,
            head_seq: head,
            acquired_at_micros: 0,
            acquired_by: String::new(),
            acquired_term: 0,
        })
    }
}

/// Whether `entries` stand at the positions after `place`, one each: what a
/// batch on the wire says of them by its first position alone. A reader
/// with no store of its own has no other check: its place moves forward at
/// every batch, or its stream ends as lost.
fn follows(place: Position, entries: &[Entry]) -> bool {
    entries
        .iter()
        .zip(place.seq + 1..)
        .all(|(entry, seq)| entry.at.seq == seq)
}

/// The events one batch from `first` holds of `entries`, and the position
/// of the last: each in order while the batch stays within `bound` bytes on
/// the wire, and the first whatever it weighs, so a batch always moves the
/// place. `None` where an event copies spending of a sample no longer kept.
fn fitting(
    first: Position,
    head: u64,
    entries: &[Entry],
    bound: usize,
    documents: Option<&Generations>,
    copies: Option<(&Samples, Instant)>,
) -> Option<(Vec<proto::ReplicationEvent>, Position)> {
    // The batch's own fields: its position, its term, the head it states
    // and the take, at its widest.
    let mut bytes = proto::ReplicationBatch {
        first_seq: first.seq,
        term: first.term,
        head_seq: head,
        acquired_at_micros: u64::MAX,
        acquired_by: String::new(),
        acquired_term: u64::MAX,
        ..proto::ReplicationBatch::default()
    }
    .encoded_len();
    let mut events = Vec::with_capacity(entries.len());
    let mut last = first;
    for entry in entries {
        let mut event = worker_wire::replication(entry);
        // A generation's entry is its number: the document is its door's.
        if let (Written::Generation { generation }, Some(documents)) = (&entry.event, documents) {
            event.event = Some(Sent::Generation(documents.sent(*generation)));
        }
        if let (Written::RateLimits { generation, limit }, Some((set, now))) =
            (&entry.event, copies)
        {
            let copy = set.event(*generation, *limit, entry.at, now)?;
            event.event = Some(Sent::RateLimits(copy));
        }
        let len = event.encoded_len();
        // An event in a batch: one byte of key, its length, its bytes.
        bytes += 1 + prost::length_delimiter_len(len) + len;
        if bytes > bound && !events.is_empty() {
            break;
        }
        last = entry.at;
        events.push(event);
    }
    Some((events, last))
}

/// One standby's stream of batches, polled by the transport: each poll
/// looks at the log from the standby's place and returns what it found, so
/// the stream is as fast as the socket takes it. Only an idle stream waits,
/// for a [`Wakes`] word, a frame of its standby, its clock, or the freed
/// restore slot it waits for.
///
/// No wake is lost. The stream sees the words told so far before it looks
/// (at its open, and where a word wakes it). A write the look misses is
/// appended under the log's lock after that read, and told after its
/// store let go of its locks, so after the look: the word is unseen, and
/// wakes the poll that waits on it.
///
/// A standby the log does not continue is told so in one batch and then
/// restored on the same stream: the looks that follow send one cut of the
/// store a part each, then the log from the cut's place, so no gap stands
/// between a snapshot and what follows it ([`Feed::look_with`]).
pub(crate) struct Batches {
    mismatch: Option<Mismatch>,
    feed: Feed,
    inbound: Streaming<proto::ReplicaFrame>,
    clock: Pin<Box<Sleep>>,
    woken: Pin<Box<dyn Future<Output = Wakes> + Send>>,
    room: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    /// Whether the stream ended: nothing follows a status, nor the end of
    /// the standby's half.
    closed: bool,
}

type Item = Result<proto::ReplicationBatch, Status>;

impl Batches {
    fn finish(&mut self) {
        self.closed = true;
        self.mismatch = None;
    }

    /// `status` now, and nothing after it.
    fn close(&mut self, status: Status) -> Poll<Option<Item>> {
        self.finish();
        Poll::Ready(Some(Err(status)))
    }
}

/// A frame with no case set: malformed in itself, wherever it arrives.
fn no_kind() -> Status {
    Status::invalid_argument("a Replicate frame of no kind")
}

impl Stream for Batches {
    type Item = Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Item>> {
        let this = &mut *self;
        if this.closed {
            return Poll::Ready(None);
        }
        // The standby's frames: an ack moves its backlog, and the end of its
        // half ends the stream.
        loop {
            match Pin::new(&mut this.inbound).poll_next(cx) {
                Poll::Ready(Some(Ok(frame))) => match frame.frame {
                    Some(Frame::Ack(ack)) => this.feed.ack(ack.seq),
                    Some(Frame::Hello(_)) => {
                        return this.close(Status::failed_precondition(
                            "a second hello on one Replicate stream",
                        ));
                    }
                    None => return this.close(no_kind()),
                },
                // A frame the transport could not read: the stream ends
                // under that status, as a frame of no kind does.
                Poll::Ready(Some(Err(status))) => return this.close(status),
                // The standby closed its half.
                Poll::Ready(None) => {
                    this.finish();
                    return Poll::Ready(None);
                }
                Poll::Pending => break,
            }
        }
        loop {
            match this.feed.look_with(stream_now) {
                Step::Batch(batch) => {
                    this.room = None;
                    return Poll::Ready(Some(Ok(batch)));
                }
                Step::Close(status) => return this.close(status),
                Step::Idle => {}
            }
            if let Some(mut freed) = this.feed.room.take() {
                this.room = Some(Box::pin(async move { next_change(&mut freed).await }));
            }
            if let Some(room) = this.room.as_mut() {
                if room.as_mut().poll(cx).is_ready() {
                    this.room = None;
                    continue;
                }
            }
            if let Poll::Ready(wakes) = this.woken.as_mut().poll(cx) {
                this.woken = Box::pin(wakes.next());
                continue;
            }
            let at = tokio::time::Instant::from_std(this.feed.next_look);
            this.clock.as_mut().reset(at);
            if this.clock.as_mut().poll(cx).is_pending() {
                return Poll::Pending;
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/replication/tests.rs"]
pub(super) mod tests;
