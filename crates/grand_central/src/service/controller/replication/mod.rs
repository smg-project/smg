//! The leader's `Replicate` call: it serves the log to a standby, first sending a snapshot in parts
//! on the same stream where the log does not continue it; a write never waits for a standby.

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
    rate_limits::{table_changed, Miss, Pages, Samples},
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
        replication::{Entry, Event as Written, JoinPlace, Log, NotLeading},
    },
    store::{Journal, MemoryStore, Position, StoreCheckpoint, StoreSnapshot},
    worker_host::{Members, Objects},
};

pub(crate) const WATCHED_EVENTS: usize = 4_096;

const RECHECK: Duration = Duration::from_millis(20);

pub(crate) const BEAT: Duration = Duration::from_secs(1);

const UNSAMPLED: Duration = BEAT.saturating_mul(standby::QUIET_BEATS - 1);

/// The most bytes of one message a client reads, by the transport's own bound: a batch of events
/// stops under it, and a snapshot's part under half of it ([`watch_workers::PAGE_BYTES`]).
const MESSAGE_BYTES: usize = 4 * 1024 * 1024;

const RATE_LIMIT_COPIES: &str = "x-smg-rate-limit-copies";
const RATE_LIMIT_DELTAS: &str = "x-smg-rate-limit-deltas";
const RATE_LIMIT_FALLBACKS: &str = "x-smg-rate-limit-fallbacks";
const SNAPSHOT_GENERATION: &str = "x-smg-snapshot-generation";
const TAKE_VERIFIED: &str = "x-smg-take-verified";

/// Big-endian u64s giving the generation then each installed prefix in policy order.
const RATE_LIMIT_THROUGH: &str = "x-smg-rate-limit-through-bin";

fn stream_now() -> Instant {
    tokio::time::Instant::now().into_std()
}

/// A later run can take a term again, so a run's log places start after a number drawn once a run;
/// a reader resuming at a place of the run before is then told to start again.
pub(crate) fn journaled(
    place: &LeasePlace,
    deciders: usize,
) -> (Arc<MemoryStore>, Arc<Log>, watch_workers::Feed) {
    let first = RandomState::new().hash_one(0u8) % FIRST_PLACES;
    journaled_at(place, first, deciders)
}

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

pub(super) const FIRST_PLACES: u64 = 1 << 48;

#[derive(Clone)]
pub(crate) struct Replication {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<Members>>,
    log: Arc<Log>,
    fence: Arc<Fence>,
    cuts: Arc<Kept>,
    samples: Arc<Mutex<Option<Arc<Samples>>>>,
    documents: Option<Arc<Generations>>,
    standing: Arc<Standing>,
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

    /// The name is kept and the word said under one hold of the cell: in two steps a later call's
    /// word could reach the election first, and no stream would name a successor.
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

    #[must_use]
    pub(crate) fn telling(mut self, documents: Arc<Generations>) -> Self {
        self.documents = Some(documents);
        self
    }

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
        let one = AsciiMetadataValue::from_static("1");
        let deltas = hello.rate_limit_copies && headers.get(RATE_LIMIT_DELTAS) == Some(&one);
        let fallbacks = headers.get(RATE_LIMIT_FALLBACKS) == Some(&one);
        let mut feed = self.joins(
            floors,
            term,
            standby,
            &hello,
            headers.get_bin(RATE_LIMIT_THROUGH),
            stream_now,
        )?;
        feed.deltas = deltas.then_some((0, Vec::new()));
        feed.rate_limit_fallbacks = hello.rate_limit_copies && fallbacks;
        feed.snapshot_generation = headers.get(SNAPSHOT_GENERATION).is_some_and(|v| v == "1");
        // Seen ahead of the stream's first look: a write that look misses wakes the stream.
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
            if deltas {
                response.metadata_mut().insert(RATE_LIMIT_DELTAS, one);
            }
        }
        if hello.last_applied_seq != 0 && matches!(response.get_ref().feed.restore, Restore::No) {
            let one = AsciiMetadataValue::from_static("1");
            response.metadata_mut().insert(TAKE_VERIFIED, one);
        }
        Ok(response)
    }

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
        // Never under its place's term: a place applied under a later term was seen under it.
        let seen = hello.term_seen.max(hello.last_applied_term);
        if seen > term {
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

    pub(super) fn cut(&self, term: u64) -> Result<Arc<StoreCheckpoint>, Status> {
        self.serves(term)?;
        let cut = self.cuts.at_head(&self.objects, &self.store, &self.log);
        if cut.at.term != term {
            return Err(Status::unavailable(format!(
                "the snapshot's place is under term {}, not term {term}: this replica's term moved inside the read",
                cut.at.term
            )));
        }
        Ok(cut)
    }

    fn restore(
        &self,
        term: u64,
        clock: impl Fn() -> Instant,
        copies: bool,
    ) -> Result<Option<(Parts, Arc<StoreCheckpoint>)>, Status> {
        self.restore_between(term, clock, copies, || {})
    }

    fn restore_between(
        &self,
        term: u64,
        clock: impl Fn() -> Instant,
        copies: bool,
        mut between: impl FnMut(),
    ) -> Result<Option<(Parts, Arc<StoreCheckpoint>)>, Status> {
        let now = clock();
        let Some(room) = self.cuts.reserve(now, Held::Room) else {
            return self.serves(term).map(|()| None);
        };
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
                let set = published.clone();
                drop(published);
                between();
                // The number is read before the document, as an apply holds the door's lock
                // across the store's entry and the swap.
                let number = self.store.snapshot().spec().generation();
                let document = self.documents.as_deref().map(Generations::standing_sent);
                let full = set
                    .map(|s| self.full_for(&s, term, &clock))
                    .transpose()?
                    .flatten();
                let Some(pages) = Pages::new(document, full, number) else {
                    return Err(failed.unwrap_or_else(|| {
                        Status::unavailable("no sample counts the policy the cut runs")
                    }));
                };
                Ok((cut, pages))
            },
        )?;
        Ok(Some((room.fill(Arc::clone(&cut), now, pages), cut)))
    }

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

/// A mark is read under its stream's term alone: the log can be restored at a lower place under a
/// later leader, and a place of an earlier term is no place of that history.
#[derive(Default)]
struct Standing(Mutex<Vec<Mark>>);

struct Mark {
    term: u64,
    standby: Box<str>,
    said: Weak<AtomicU64>,
}

impl Standing {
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

    /// `None` where no such stream stands.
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Unsynced {
    NotJoined,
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

#[derive(Default)]
struct Leave(Mutex<Option<Named>>);

struct Named {
    term: u64,
    successor: String,
    owed: Option<oneshot::Receiver<()>>,
}

impl Leave {
    /// `None` while the election's answer is owed; empty where no successor is named for `term` or
    /// the election left no lease at the word.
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

#[derive(Debug, Default)]
struct Kept {
    head: Mutex<(u64, Weak<StoreCheckpoint>)>,
    holds: Mutex<Vec<Arc<Hold>>>,
    freed: watch::Sender<()>,
}

const RESTORES: usize = 4;

const STALLED: Duration = Duration::from_secs(60);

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

    fn let_go(&self, mut held: MutexGuard<'_, Held>) {
        if !matches!(*held, Held::Gone) {
            *held = Held::Gone;
            drop(held);
            self.freed.send_replace(());
        }
    }
}

impl Kept {
    fn sweep(&self, now: Instant) {
        self.holds.lock().retain(|hold| hold.keeps(now));
    }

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
        let head = log.head_and_restarts();
        if let Some(cut) = kept.1.upgrade().filter(|cut| (cut.at, kept.0) == head) {
            return cut;
        }
        let (restarts, cut) = log.cut_at(|| objects.checkpoint(store));
        *kept = (restarts, Arc::downgrade(&cut));
        cut
    }
}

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

#[derive(Debug)]
struct Parts {
    hold: Reservation,
    rows: usize,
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

pub(super) fn age_ms(now: Instant, then: Instant) -> u64 {
    u64::try_from(now.saturating_duration_since(then).as_millis()).unwrap_or(u64::MAX)
}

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

fn leads(fence: &Fence, term: u64, now: Instant) -> Result<Take, Status> {
    fence
        .take_under(term, now)
        .ok_or_else(|| no_longer_leads(term))
}

fn no_longer_leads(term: u64) -> Status {
    Status::aborted(format!("this replica no longer leads term {term}"))
}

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

const POLICY_READS: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Why {
    Place(Position),
    Take(Position),
    NoTake(Position),
    UnstatedTerm(u64),
    Backlog(u64),
    NoTerm,
    Sample,
    Uncovered,
    Superseded,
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
            Self::Take(Position { seq, term }) => write!(
                f,
                "position {seq} under term {term} was written by another take"
            ),
            Self::NoTake(Position { seq, term }) => write!(
                f,
                "position {seq} under term {term} names no take this leader can match"
            ),
            Self::UnstatedTerm(term) => write!(f, "term {term} carries no worker event for take"),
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

#[derive(Debug)]
enum Step {
    Batch(proto::ReplicationBatch),
    Idle,
    Close(Status),
}

#[derive(Debug)]
enum Restore {
    No,
    Word(Why),
    Cut(Why),
    Parts(Parts),
}

type Installed = (u64, Vec<u64>);
struct Feed {
    term: u64,
    take: Take,
    place: Position,
    acked: u64,
    backlog: u64,
    full: Option<Instant>,
    beat: Instant,
    next_look: Instant,
    sample_again_at: Option<Instant>,
    room: Option<watch::Receiver<()>>,
    entries: Vec<Entry>,
    rate_limit_copies: bool,
    deltas: Option<Installed>,
    rate_limit_fallbacks: bool,
    snapshot_generation: bool,
    copying: Option<Reservation>,
    source: Replication,
    standby: String,
    restore: Restore,
    restored: Option<Instant>,
    cuts: VecDeque<(u64, Instant)>,
    said: Arc<AtomicU64>,
    owed: Vec<(u64, u64)>,
    vouched: bool,
    restoring_spec: Option<u64>,
    spec_sent: Option<(u64, u64)>,
}

impl Feed {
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
        let by = hello.last_applied_acquired_by.clone();
        let stated =
            Take::stated(by, hello.last_applied_acquired_at_micros, place.term).map(|(t, _)| t);
        let (place, held, restore) = match source.log.join_at(place, term, &take, stated.as_ref()) {
            JoinPlace::Held(place) => (place, true, Restore::No),
            JoinPlace::Missing => (place, false, Restore::Word(Why::Place(place))),
            JoinPlace::OtherTake => (place, false, Restore::Word(Why::Take(place))),
            JoinPlace::Unvouched => (place, false, Restore::Word(Why::NoTake(place))),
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
            deltas: None,
            rate_limit_fallbacks: false,
            snapshot_generation: false,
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
            restoring_spec: None,
            spec_sent: None,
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
            self.restore = Restore::Word(Why::Uncovered);
            self.vouched = false;
        }
        self.baseline(1, copies, installed, false);
        self.ack(behind);
    }

    fn lands_at_its_place(&self, told: &proto::GenerationEvent, seq: u64, set: &Samples) -> bool {
        let unlimited_on = || self.source.log.limited_through().is_none_or(|at| at < seq);
        told.document
            .as_ref()
            .is_some_and(|document| set.current(document.generation) || unlimited_on())
    }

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

    fn unsampled(&mut self, status: Status, now: Instant, delay: Duration) -> Step {
        let ends = self.beat + UNSAMPLED;
        if now >= ends {
            return Step::Close(status);
        }
        let again = (now + delay).min(ends);
        self.sample_again_at = Some(again);
        self.idle_until(again)
    }

    fn ack(&mut self, seq: u64) {
        if !self.vouched {
            return;
        }
        let seq = seq.min(self.place.seq);
        self.acked = self.acked.max(seq);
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

    fn take_spec_converged(&mut self, ack_seq: u64) -> bool {
        if !self.vouched {
            return false;
        }
        let seq = ack_seq.min(self.place.seq);
        let Some((sent_seq, sent_generation)) = self.spec_sent else {
            return false;
        };
        let converged = seq >= sent_seq
            && sent_generation != 0
            && self
                .source
                .documents
                .as_ref()
                .is_some_and(|documents| documents.generation() == sent_generation);
        if converged {
            self.spec_sent = None;
        }
        converged
    }

    fn resync(&mut self, why: Why, now: Instant) -> Step {
        self.copying = None;
        self.deltas = self.deltas.is_some().then_some((0, Vec::new()));
        self.restoring_spec = None;
        self.spec_sent = None;
        self.restore = Restore::Cut(why);
        self.beat = now;
        Step::Batch(proto::ReplicationBatch {
            resync_required: true,
            head_seq: self.head(),
            ..proto::ReplicationBatch::default()
        })
    }

    /// Read after the frame's events: a frame never states a head behind them.
    fn head(&self) -> u64 {
        self.source.log.head().seq
    }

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
                drop(cut);
                self.part(parts, clock())
            }
            // The word is said again a beat after the stream's last frame: a standby ends a stream
            // that is silent for its quiet bound.
            Ok(None) if now.saturating_duration_since(self.beat) >= BEAT => self.resync(why, now),
            Ok(None) => {
                self.restore = Restore::Cut(why);
                self.room = Some(freed);
                self.idle_until(self.beat + BEAT)
            }
            Err(status) => {
                self.restore = Restore::Cut(why);
                Step::Close(status)
            }
        }
    }

    fn part(&mut self, mut parts: Parts, now: Instant) -> Step {
        let Some((mut batch, ends)) = parts.next(now) else {
            return Step::Close(Status::deadline_exceeded(format!(
                "this standby took no part of its snapshot for {} s: the leader let the cut go",
                STALLED.as_secs()
            )));
        };
        batch.head_seq = self.head();
        if let Some(part) = batch.snapshot.as_mut().filter(|part| part.part == 0) {
            if !self.rate_limit_copies {
                if let Some(documents) = &self.source.documents {
                    part.generation = Some(Box::new(documents.standing_sent()));
                }
            }
            part.generation
                .take_if(|event| !self.snapshot_generation && event.document.is_none());
            self.restoring_spec = part
                .generation
                .as_ref()
                .and_then(|event| event.document.as_ref())
                .map(|document| document.generation);
        }
        if let Some(at) = ends {
            self.restored_to(at, now);
            if let Some(generation) = self.restoring_spec.take() {
                self.spec_sent = Some((at.seq, generation));
            }
        } else {
            self.restore = Restore::Parts(parts);
        }
        self.beat = now;
        Step::Batch(batch)
    }

    fn look_with(&mut self, clock: impl Fn() -> Instant + Copy) -> Step {
        let last_sent = self.beat;
        match self.unstamped(clock) {
            Step::Batch(mut batch) => {
                if !self.rate_limit_fallbacks {
                    strip_fallbacks(&mut batch);
                }
                batch.acquired_at_micros = self.take.stamp;
                batch.acquired_by.clone_from(&self.take.holder);
                batch.acquired_term = self.term;
                if batch.encoded_len() > MESSAGE_BYTES {
                    return Step::Close(Status::resource_exhausted(
                        "replication frame exceeds 4 MiB",
                    ));
                }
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

    fn unstamped(&mut self, clock: impl Fn() -> Instant + Copy) -> Step {
        let now = clock();
        if self.source.fence.leader_term(now) != Some(self.term) {
            return Step::Close(no_longer_leads(self.term));
        }
        let heartbeat = self.beat + BEAT;
        let (wake, now) = if self.rate_limit_copies {
            if let Some(again) = self.sample_again_at.filter(|&again| now < again) {
                return self.idle_until(again);
            }
            match self.source.sample(self.term, now, false, clock) {
                Ok(samples) => (samples.wake(heartbeat), clock()),
                Err(status)
                    if status.code() == Code::Unavailable
                        && matches!(self.restore, Restore::Word(_) | Restore::Parts(_)) =>
                {
                    (heartbeat, clock())
                }
                Err(status) if status.code() == Code::Unavailable => {
                    return self.unsampled(status, clock(), BEAT);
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
        let restarts = self.source.log.head_and_restarts().1;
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
            return self.resync(Why::NoTerm, now);
        }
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
        let (world, d) = (self.source.store.snapshot(), self.deltas.as_ref());
        let copies = samples.as_deref().map(|s| (s, clock(), &*world, d));
        let Some(writer) = self.source.log.writer(restarts, first.term, None) else {
            return self.resync(Why::Place(self.place), now);
        };
        let w = writer.as_ref();
        let fit = fitting(first, head, &self.entries, bound, documents, copies, w);
        let (events, last) = match fit {
            Ok(fit) => fit,
            Err(Miss::TableChanged) => {
                return self.unsampled(table_changed(), clock(), RECHECK);
            }
            Err(Miss::Superseded) => return self.resync(Why::Superseded, now),
        };
        let m = |e: &proto::ReplicationEvent| matches!(e.event, Some(Sent::Membership(_)));
        let stale = first.term != self.term && self.place.term != first.term && w.is_some();
        if stale && !events.iter().any(m) {
            return self.resync(Why::UnstatedTerm(first.term), now);
        }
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
            for (i, (event, seq)) in events.iter().zip(first.seq..).enumerate() {
                match &event.event {
                    Some(Sent::Generation(told)) => {
                        let held = self.lands_at_its_place(told, seq, &set);
                        self.baseline(seq, set.positions(), &[], held);
                    }
                    Some(Sent::RateLimits(copy)) if copy.replacement_seq != 0 => {
                        self.owe(seq, [(seq, copy.replacement_seq)]);
                    }
                    Some(Sent::RateLimits(copy)) => {
                        if let (Some((cur, seqs)), Written::RateLimits { limit, .. }) =
                            (&mut self.deltas, &self.entries[i].event)
                        {
                            if *cur != copy.generation {
                                (*cur, *seqs) = (copy.generation, Vec::new());
                            }
                            seqs.resize(seqs.len().max(*limit + 1), 0);
                            seqs[*limit] = copy.source_seq;
                        }
                    }
                    _ => {}
                }
            }
        }
        for (event, seq) in events.iter().zip(first.seq..) {
            if let Some(Sent::Generation(told)) = &event.event {
                if let Some(document) = &told.document {
                    self.spec_sent = Some((seq, document.generation));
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

fn strip_fallbacks(batch: &mut proto::ReplicationBatch) {
    use proto::rate_limit_copy::By;
    let snap = batch
        .snapshot
        .as_mut()
        .and_then(|s| s.rate_limits.as_deref_mut());
    let live = batch.events.iter_mut().filter_map(|e| match &mut e.event {
        Some(Sent::RateLimits(copy)) => Some(copy),
        _ => None,
    });
    for copy in live.chain(snap) {
        if copy.by() == By::Tenant {
            let keep = copy.tenant_fingerprints.len() * copy.amount_mask.count_ones() as usize;
            copy.spent.truncate(keep);
        }
    }
}

fn follows(place: Position, entries: &[Entry]) -> bool {
    entries
        .iter()
        .zip(place.seq + 1..)
        .all(|(entry, seq)| entry.at.seq == seq)
}

fn fitting(
    first: Position,
    head: u64,
    entries: &[Entry],
    bound: usize,
    documents: Option<&Generations>,
    copies: Option<(&Samples, Instant, &StoreSnapshot, Option<&Installed>)>,
    writer: Option<&Take>,
) -> Result<(Vec<proto::ReplicationEvent>, Position), Miss> {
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
        if let Some(Sent::Membership(told)) = &mut event.event {
            worker_wire::stamp(told, writer);
        }
        if let (Written::Generation { generation }, Some(documents)) = (&entry.event, documents) {
            event.event = Some(Sent::Generation(documents.sent(*generation)));
        }
        if let (Written::RateLimits { generation, limit }, Some((set, now, world, installed))) =
            (&entry.event, copies)
        {
            let base = installed
                .and_then(|(g, s)| (g == generation).then(|| s.get(*limit).copied())?)
                .unwrap_or(0);
            let copy = set.event(*generation, *limit, entry.at, now, base, world)?;
            event.event = Some(Sent::RateLimits(copy));
        }
        let len = event.encoded_len();
        bytes += 1 + prost::length_delimiter_len(len) + len;
        if bytes > bound && !events.is_empty() {
            break;
        }
        last = entry.at;
        events.push(event);
    }
    Ok((events, last))
}

pub(crate) struct Batches {
    mismatch: Option<Mismatch>,
    feed: Feed,
    inbound: Streaming<proto::ReplicaFrame>,
    clock: Pin<Box<Sleep>>,
    woken: Pin<Box<dyn Future<Output = Wakes> + Send>>,
    room: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
    closed: bool,
}

type Item = Result<proto::ReplicationBatch, Status>;

impl Batches {
    fn finish(&mut self) {
        self.closed = true;
        self.mismatch = None;
    }

    fn close(&mut self, status: Status) -> Poll<Option<Item>> {
        self.finish();
        Poll::Ready(Some(Err(status)))
    }
}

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
        loop {
            match Pin::new(&mut this.inbound).poll_next(cx) {
                Poll::Ready(Some(Ok(frame))) => match frame.frame {
                    Some(Frame::Ack(ack)) => {
                        this.feed.ack(ack.seq);
                        if this.mismatch.is_some() && this.feed.take_spec_converged(ack.seq) {
                            Mismatch::clear_on_convergence(&mut this.mismatch);
                        }
                    }
                    Some(Frame::Hello(_)) => {
                        return this.close(Status::failed_precondition(
                            "a second hello on one Replicate stream",
                        ));
                    }
                    None => return this.close(no_kind()),
                },
                Poll::Ready(Some(Err(status))) => return this.close(status),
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
