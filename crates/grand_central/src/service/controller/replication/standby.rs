//! A replica that does not lead follows its leader: it applies `Replicate` batches and, where the
//! leader's log does not continue its own, is restored from the leader's snapshot.

use std::{
    error::Error as _,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::{
    sync::watch,
    time::{sleep_until, timeout},
};
use tokio_stream::{once, wrappers::WatchStream, Stream, StreamExt as _};
use tonic::{
    metadata::{AsciiMetadataValue, MetadataMap},
    transport::{Channel, ClientTlsConfig, Endpoint, Error as DialError},
    Code, Request, Status,
};
use tracing::{info, warn};

use super::{
    super::{
        policy::generations::Generations,
        principal::ENTRY,
        service::Shared,
        workers::worker_wire::{self, Refused},
    },
    election::{identity, ElectionObservation, Leader},
    rate_limits::{Incoming, Progress},
    stream_now, BEAT, RATE_LIMIT_COPIES, RATE_LIMIT_DELTAS, RATE_LIMIT_FALLBACKS,
    RATE_LIMIT_THROUGH, SNAPSHOT_GENERATION, TAKE_VERIFIED,
};
use crate::{
    document::spec::AppliedSpec,
    engine::view::fingerprint,
    service::{
        elector::{Elector, Fence, Take},
        proto::{
            self, grand_central_client::GrandCentralClient, replica_frame::Frame,
            replication_event::Event as Sent,
        },
        replication::{Log, LogPositionLost},
        with_sources,
    },
    store::{MemoryStore, Position, RestoredSpec, StoreCheckpoint, WorkerRow},
    worker_host::{Members, Objects},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Halt {
    Lost(Position),
    Unread(Refused),
    DeltaBase { installed: u64, claimed: u64 },
}

const UNAPPLIED: Refused = Refused {
    path: "batch.events",
    why: "an event this build does not apply",
};

const PART_BESIDE_THE_WORD: Refused = Refused {
    path: "batch.snapshot",
    why: "a part in a batch that says resync_required",
};

const EVENTS_BESIDE_THE_WORD: Refused = Refused {
    path: "batch.events",
    why: "an event in a batch that says resync_required",
};

const A_PART_OF_A_TAKE: Refused = Refused {
    path: "batch.acquired_by",
    why: "a part of a take, where holder, stamp and term come whole or not at all",
};

const CHANGED_TAKE: Refused = Refused {
    path: "batch.acquired_by",
    why: "a different take from the stream's first batch",
};

const MISSING_SNAPSHOT: Refused = Refused {
    path: "batch.resync_required",
    why: "no snapshot in answer to a restore request",
};

pub(crate) struct Follower {
    store: Arc<MemoryStore>,
    log: Arc<Log>,
    objects: Arc<Objects<Members>>,
    generations: Option<Arc<Generations>>,
    spending: Mutex<Option<Progress>>,
    lag: Option<Arc<Lag>>,
    fence: Option<Arc<Fence>>,
}

impl Follower {
    pub(crate) fn new(
        store: Arc<MemoryStore>,
        log: Arc<Log>,
        objects: Arc<Objects<Members>>,
    ) -> Self {
        Self {
            store,
            log,
            objects,
            generations: None,
            spending: Mutex::default(),
            lag: None,
            fence: None,
        }
    }

    #[must_use]
    pub(crate) fn through(mut self, generations: Arc<Generations>) -> Self {
        self.generations = Some(generations);
        self
    }

    #[must_use]
    pub(crate) fn withdrawing(mut self, lag: &LagWriter) -> Self {
        self.lag = Some(Arc::clone(&lag.lag));
        self
    }

    pub(crate) fn expect_copies(&self, enabled: bool) {
        let mut progress = self.spending.lock();
        if enabled {
            progress.get_or_insert_with(Progress::default).deltas = false;
        } else {
            *progress = None;
        }
    }

    pub(crate) fn expect_deltas(&self, enabled: bool) {
        if let Some(progress) = self.spending.lock().as_mut() {
            progress.deltas = enabled;
        }
    }

    pub(super) fn report_spending(&self, place: Position, headers: &mut MetadataMap) {
        headers.insert(RATE_LIMIT_FALLBACKS, AsciiMetadataValue::from_static("1"));
        headers.insert(SNAPSHOT_GENERATION, AsciiMetadataValue::from_static("1"));
        let spending = self.spending.lock();
        if let Some(installed) = spending
            .as_ref()
            .and_then(|progress| progress.installed(place))
        {
            headers.insert_bin(RATE_LIMIT_THROUGH, installed);
        }
    }

    pub(crate) fn staging(&self) -> Staged {
        Staged {
            spending: self.spending.lock().as_ref().map(|_| Incoming::default()),
            ..Staged::default()
        }
    }

    /// A standby that applied nothing names zero for both: its log stands at the place its own run
    /// drew.
    pub(crate) fn place(&self) -> Position {
        let head = self.log.head();
        if self.log.first() == Some(head) {
            Position::default()
        } else {
            head
        }
    }

    /// Under term 0 no log holds the position, so the leader answers the snapshot. The number is
    /// past zero because zero under no term means a standby that applied nothing.
    pub(crate) fn asking(&self) -> Position {
        Position {
            seq: self.log.head().seq.max(1),
            term: 0,
        }
    }

    /// `Ok(false)` if the log refuses the cut, old decisions or refunds can still change the
    /// counts, or a take beats installation.
    pub(crate) fn restore(
        &self,
        cut: StoreCheckpoint,
        told: Option<&proto::GenerationEvent>,
        incoming: Incoming,
    ) -> Result<bool, Refused> {
        let mut spending = self.spending.lock();
        let mut following = match (told, &self.generations) {
            (Some(told), Some(generations)) => Some(generations.following_snapshot(told)?),
            _ => None,
        };
        let at = cut.at;
        let without_policy = Refused {
            path: "batch.snapshot.rate_limits",
            why: "a copy without the policy it counts",
        };
        let has_document = told.is_some_and(|event| event.document.is_some());
        let prepared = {
            let world = self.store.snapshot();
            let standing = world.spec();
            let spec = following
                .as_ref()
                .map_or(standing, |next| next.spec(standing));
            let owed = spending.is_some() && (has_document || !incoming.is_empty());
            incoming.prepare(spec, &world, owed)?
        };
        if prepared.is_some() && told.is_some() && following.is_none() {
            return Err(without_policy);
        }
        let retired = self.fence.as_ref().is_some_and(|f| {
            self.log
                .retire_lead(at.term, || f.state(Instant::now()) == (None, at.term, true))
        });
        let restored =
            self.objects
                .restore_from_with(&self.store, cut, |store, cut, dropped| {
                    if let Some(following) = &mut following {
                        following.restore_handed(store, cut, dropped)
                    } else {
                        Ok(store
                            .restore_handed(cut, dropped, RestoredSpec::None, || {
                                if let Some(generations) = &self.generations {
                                    generations.restored_without_generation(at.term);
                                }
                            })
                            .unwrap_or(false))
                    }
                })?;
        if !restored {
            return Ok(false);
        }
        if let Some(generations) = self.generations.as_deref().filter(|_| retired) {
            generations.lead_replaced(at.term);
        }
        if let Some(following) = following {
            following.finish_restored(|needs_ring| {
                if needs_ring {
                    self.objects.warm_rings();
                }
            });
        }
        let Some(progress) = spending.as_mut() else {
            return Ok(true);
        };
        let world = self.store.snapshot();
        let Some(prepared) = prepared else {
            return Ok(self
                .log
                .restore_limits(at, || progress.restored(at, world.spec(), 0)));
        };
        if !progress.can_install(&self.store, &self.log) {
            return Ok(false);
        }
        Ok(self
            .log
            .restore_limits(at, || prepared.install(&world, at, progress)))
    }

    /// Runs before the event takes effect.
    fn withdraw_unless_complete(&self, after: &Progress, term: u64, spec: &AppliedSpec) {
        if let Some(lag) = self.lag.as_ref().filter(|_| !after.complete(term, spec)) {
            lag.withdraw();
        }
    }

    fn awaiting_spending(&self, term: u64) -> bool {
        self.spending.lock().as_ref().is_some_and(|progress| {
            self.store
                .with_snapshot(|world| !progress.complete(term, world.spec()))
        })
    }

    /// The term's write is sequenced before the frame's `Release` store, so a reader whose
    /// `Acquire` load saw the frame sees a term at least that new.
    pub(crate) fn at_head(&self, lag: &LagWriter, term: u64, now: Instant) {
        if self.awaiting_spending(term) {
            lag.forget();
            return;
        }
        let generations = self.generations.as_deref();
        generations.inspect(|generations| generations.streams_under(term));
        lag.applied(now);
    }

    pub(crate) fn short_of_head(&self, lag: &LagWriter, term: u64, first: bool) {
        if first || self.awaiting_spending(term) {
            lag.forget();
        }
    }

    /// An unsolicited copy invalidates the entire batch; otherwise the first event that fails
    /// leaves earlier events in place.
    pub(crate) fn apply(&self, batch: &proto::ReplicationBatch, now: Instant) -> Result<(), Halt> {
        let stated =
            |by: &str, at| (at != 0).then(|| Take::stated(by.to_owned(), at, batch.term))?;
        let take = if batch.events.is_empty() {
            None
        } else if batch.acquired_term == batch.term {
            stated(&batch.acquired_by, batch.acquired_at_micros)
        } else {
            batch.events.iter().find_map(|e| match &e.event {
                Some(Sent::Membership(m)) => stated(&m.acquired_by, m.acquired_at_micros),
                _ => None,
            })
        };
        self.log
            .restoring_as(take.as_ref(), || self.apply_events(batch, now))
    }

    fn apply_events(&self, batch: &proto::ReplicationBatch, now: Instant) -> Result<(), Halt> {
        // No leader of this build sends a part with no word before it: the wire's guard alone.
        if batch.snapshot.is_some() {
            return Err(Halt::Unread(Refused {
                path: "batch.snapshot",
                why: "a part of a snapshot the leader did not announce",
            }));
        }
        let mut spending = self.spending.lock();
        if spending.is_none()
            && batch
                .events
                .iter()
                .any(|event| matches!(event.event, Some(Sent::RateLimits(_))))
        {
            return Err(Halt::Unread(UNAPPLIED));
        }
        for (event, seq) in batch.events.iter().zip(batch.first_seq..) {
            let at = Position {
                seq,
                term: batch.term,
            };
            let adopting = match self.log.adopt(at) {
                Ok(adopting) => adopting,
                // A standby that applied nothing joins the log at its leader's term start first:
                // told the term with no place to journal it at, it would start a lead of the
                // store's own.
                Err(LogPositionLost) if matches!(event.event, Some(Sent::TermStart(_))) => {
                    self.log
                        .join(at)
                        .map_err(|LogPositionLost| Halt::Lost(at))?;
                    self.store.follow_term(at);
                    continue;
                }
                Err(LogPositionLost) => return Err(Halt::Lost(at)),
            };
            match &event.event {
                Some(Sent::Membership(told)) => {
                    let (epoch, change, row) =
                        worker_wire::told_change(told, now).map_err(Halt::Unread)?;
                    self.objects.follow_at(&self.store, at, epoch, change, row);
                }
                // A leader of this build sends no load row, so this one is an older leader's. The
                // store keeps no load row: the place alone is journaled.
                Some(Sent::Load(_)) => adopting.mark(),
                Some(Sent::TermStart(_)) => self.store.follow_term(at),
                Some(Sent::RateLimits(copy)) if self.generations.is_some() => {
                    let world = self.store.snapshot();
                    let progress = spending.as_mut().ok_or(Halt::Unread(UNAPPLIED))?;
                    if !progress.can_install(&self.store, &self.log) {
                        return Err(Halt::Lost(at));
                    }
                    let checked = progress.check(copy, at, batch.head_seq, &world, now)?;
                    self.withdraw_unless_complete(checked.after(), at.term, world.spec());
                    if !checked.land(progress, &adopting) {
                        return Err(Halt::Lost(at));
                    }
                }
                Some(Sent::Generation(told)) => {
                    let Some(generations) = &self.generations else {
                        return Err(Halt::Unread(UNAPPLIED));
                    };
                    let following = generations.following(told).map_err(Halt::Unread)?;
                    let landed = spending.as_ref().map(Progress::landed);
                    if let Some(after) = &landed {
                        let world = self.store.snapshot();
                        self.withdraw_unless_complete(
                            after,
                            batch.term,
                            following.spec(world.spec()),
                        );
                    }
                    following.land(Some(at)).map_err(Halt::Unread)?;
                    *spending = landed;
                }
                Some(_) | None => return Err(Halt::Unread(UNAPPLIED)),
            }
            if !adopting.landed() {
                return Err(Halt::Lost(at));
            }
        }
        drop(spending);
        let place = self.place();
        if batch.head_seq == place.seq && self.awaiting_spending(batch.term) {
            return Err(Halt::Lost(place));
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(crate) struct Staged {
    at: Option<(Position, u64)>,
    part: u32,
    rows: Vec<WorkerRow>,
    generation: Option<proto::GenerationEvent>,
    spending: Option<Incoming>,
}

type Whole = (StoreCheckpoint, Option<proto::GenerationEvent>, Incoming);

impl Staged {
    pub(crate) fn take(
        &mut self,
        batch: &proto::ReplicationBatch,
        now: Instant,
    ) -> Result<Option<Whole>, Refused> {
        let refused = |path, why| Err(Refused { path, why });
        let Some(part) = &batch.snapshot else {
            return refused(
                "batch.snapshot",
                "no part of the snapshot the leader announced",
            );
        };
        if !batch.events.is_empty() {
            return refused("batch.events", "events in a part of a snapshot");
        }
        // A part says its snapshot's place as a heartbeat says the head.
        let Some(seq) = batch.first_seq.checked_sub(1) else {
            return refused("batch.first_seq", "a snapshot at no place");
        };
        let at = Position {
            seq,
            term: batch.term,
        };
        if *self.at.get_or_insert((at, part.membership_epoch)) != (at, part.membership_epoch) {
            return refused(
                "batch.first_seq",
                "a part at another place than its snapshot's",
            );
        }
        if part.part != self.part {
            return refused("batch.snapshot.part", "a part out of its snapshot's order");
        }
        if let Some(spending) = &mut self.spending {
            spending.take(part, at, now)?;
        } else if part.rate_limits.is_some() {
            return refused(
                "batch.snapshot.rate_limits",
                "an unsolicited rate-limit copy",
            );
        }
        match (part.part, &part.generation) {
            (0, stated) => self.generation = stated.as_deref().cloned(),
            (_, None) => {}
            (_, Some(_)) => {
                return refused(
                    "batch.snapshot.generation",
                    "a generation past its snapshot's first part",
                );
            }
        }
        self.part += 1;
        worker_wire::told_part(part, now, &mut self.rows)?;
        Ok(part.last.then(|| {
            let cut = StoreCheckpoint {
                at,
                epoch: part.membership_epoch,
                rows: std::mem::take(&mut self.rows),
            };
            (
                cut,
                self.generation.take(),
                self.spending.take().unwrap_or_default(),
            )
        }))
    }
}

enum StreamRead {
    Withdrawn,
    Changed,
}

#[derive(Debug, Default)]
struct Takes {
    stream: Option<(Take, u64)>,
    lease: Option<(Take, u64)>,
    unknown: bool,
    withdrawn: u64,
}

impl Takes {
    fn matches(&self) -> bool {
        self.stream
            .as_ref()
            .is_some_and(|stream| self.counts(stream))
    }

    fn counts(&self, stream: &(Take, u64)) -> bool {
        !self.unknown && self.recorded(stream)
    }

    fn recorded(&self, (source, term): &(Take, u64)) -> bool {
        self.lease
            .as_ref()
            .is_some_and(|(held, under)| term == under && source.counts_for(held))
    }
}

/// tonic gives a decode or size-bound status no source; a reset stream (`Internal` too) carries its
/// HTTP/2 error.
fn unread_message(status: &Status) -> bool {
    matches!(status.code(), Code::Internal | Code::OutOfRange) && status.source().is_none()
}

#[derive(Debug)]
pub(crate) struct Lag {
    origin: Instant,
    within: Duration,
    /// Microseconds past the origin plus one; zero means no frame.
    frame: AtomicU64,
    left: AtomicU64,
    follows: AtomicBool,
    takes: Mutex<Takes>,
    asked: AtomicU64,
    turns: watch::Sender<u64>,
    syncs: watch::Sender<u64>,
}

impl Lag {
    pub(crate) fn new(within: Duration) -> (LagWriter, Arc<Self>) {
        let lag = Arc::new(Self {
            origin: Instant::now(),
            within,
            frame: AtomicU64::new(0),
            left: AtomicU64::new(0),
            follows: AtomicBool::new(false),
            takes: Mutex::default(),
            asked: AtomicU64::new(0),
            turns: watch::Sender::new(0),
            syncs: watch::Sender::new(0),
        });
        let writer = LagWriter {
            lag: Arc::clone(&lag),
        };
        (writer, lag)
    }

    fn stream_term(&self, since: u64, stated: Option<&(Take, u64)>) -> Result<u64, StreamRead> {
        let takes = self.takes.lock();
        let first = match &takes.stream {
            Some(first) if takes.withdrawn == since => first,
            _ => return Err(StreamRead::Withdrawn),
        };
        let same = stated.map_or(first.0.stamp == 0, |take| take == first);
        if same {
            Ok(first.1)
        } else {
            Err(StreamRead::Changed)
        }
    }

    /// The lock is held through the read so the frame and both takes agree.
    pub(crate) fn read(&self, now: Instant) -> Option<(Duration, Lapse)> {
        let takes = self.takes.lock();
        if !takes.matches() {
            return None;
        }
        self.kept(now)
    }

    fn kept(&self, now: Instant) -> Option<(Duration, Lapse)> {
        let frame = self.frame.load(Ordering::Acquire).checked_sub(1)?;
        let applied = self.origin + Duration::from_micros(frame);
        let age = now.saturating_duration_since(applied);
        let lapse = match applied.checked_add(self.within) {
            Some(lapse) if now < lapse => Lapse::At(lapse),
            Some(_) => Lapse::Lapsed,
            None => Lapse::Never,
        };
        Some((age, lapse))
    }

    pub(crate) fn heard(&self) -> Option<Instant> {
        let frame = match self.frame.load(Ordering::Acquire) {
            0 => self.left.load(Ordering::Relaxed),
            frame => frame,
        };
        let frame = frame.checked_sub(1)?;
        Some(self.origin + Duration::from_micros(frame))
    }

    pub(crate) fn asks(&self) -> u64 {
        self.asked.load(Ordering::Relaxed)
    }

    pub(crate) fn follows(&self) -> bool {
        self.follows.load(Ordering::Relaxed)
    }

    pub(crate) fn unsynced_at(&self, at: Instant) -> bool {
        self.follows() && !self.read(at).is_some_and(|(_, lapse)| lapse.synced())
    }

    #[cfg(test)]
    pub(crate) fn tell(&self, lease: Option<(&Take, u64)>) {
        self.tell_at(lease, None);
    }

    pub(crate) fn tell_at(
        &self,
        lease: Option<(&Take, u64)>,
        synced_at: Option<Instant>,
    ) -> Option<bool> {
        let mut was_synced = None;
        self.turning(|takes| {
            was_synced = synced_at.and_then(|at| {
                self.follows().then(|| {
                    takes.matches() && self.kept(at).is_some_and(|(_, lapse)| lapse.synced())
                })
            });
            let Some((take, term)) = lease else {
                return !std::mem::replace(&mut takes.unknown, true);
            };
            let moved =
                takes.lease.as_ref().map(|(take, term)| (take, *term)) != Some((take, term));
            let changed = moved || takes.unknown;
            let matched = takes
                .stream
                .as_ref()
                .is_some_and(|stream| takes.recorded(stream));
            takes.lease = Some((take.clone(), term));
            takes.unknown = false;
            // Only a frame awaiting the first read of its own take can survive.
            if moved && (matched || !takes.matches()) {
                takes.stream = None;
                takes.withdrawn += 1;
                self.clear_frame();
            }
            changed
        });
        was_synced
    }

    fn withdraw(&self) {
        self.turning(|_| self.clear_frame());
    }

    /// Both writers hold the same lock. Save the probe seed before withdrawing the frame.
    fn clear_frame(&self) -> bool {
        let frame = self.frame.load(Ordering::Relaxed);
        if frame == 0 {
            return false;
        }
        self.left.store(frame, Ordering::Relaxed);
        self.frame.store(0, Ordering::Release);
        true
    }

    fn turning(&self, write: impl FnOnce(&mut Takes) -> bool) {
        let mut takes = self.takes.lock();
        let synced = |takes: &Takes| {
            takes.matches()
                && self
                    .kept(Instant::now())
                    .is_some_and(|(_, lapse)| lapse.synced())
        };
        let before = synced(&takes);
        let turn = write(&mut takes);
        let started = !before && synced(&takes);
        drop(takes);
        if started {
            self.syncs.send_modify(|syncs| *syncs += 1);
        }
        if turn {
            self.turns.send_modify(|turns| *turns += 1);
        }
    }

    pub(crate) fn syncs(&self) -> watch::Receiver<u64> {
        self.syncs.subscribe()
    }

    pub(crate) fn turns(&self) -> watch::Receiver<u64> {
        self.turns.subscribe()
    }
}

struct StreamSync<'a> {
    writer: &'a LagWriter,
    dialed: (Take, u64),
    since: u64,
    started: bool,
    stated: Option<(Take, u64)>,
}

impl StreamSync<'_> {
    fn accept(&mut self, batch: &mut proto::ReplicationBatch, landed: bool) -> Result<u64, Ended> {
        let withdrawn = Ended {
            next: Next::Turn,
            applied: landed,
            why: None,
        };
        let (at, term) = (batch.acquired_at_micros, batch.acquired_term);
        let stated = if batch.acquired_by.is_empty() && at == 0 && term == 0 {
            None
        } else {
            let take = Take::stated(batch.acquired_by.clone(), at, term);
            match take {
                Some(take) => Some(take),
                None => return Err(self.unread(A_PART_OF_A_TAKE, landed)),
            }
        };
        if !self.started {
            self.started = true;
            let (since, term) = self
                .writer
                .start(stated.clone(), self.dialed.clone(), self.since)
                .ok_or(withdrawn)?;
            self.stated = stated;
            self.since = since;
            return Ok(term);
        }
        match self.writer.lag.stream_term(self.since, stated.as_ref()) {
            Ok(term) => Ok(term),
            Err(StreamRead::Withdrawn) => Err(withdrawn),
            Err(StreamRead::Changed) => Err(self.unread(CHANGED_TAKE, landed)),
        }
    }

    fn matches_position(&self, place: Position, writer: Option<&Take>, verified: bool) -> bool {
        match (place.seq, self.stated.as_ref(), writer) {
            (0, _, _) => true,
            (_, Some((take, term)), Some(w)) if *term == place.term => take.stamp != 0 && take == w,
            _ => verified,
        }
    }

    fn unread(&self, refused: Refused, landed: bool) -> Ended {
        self.writer.forget();
        Ended::unread(refused, landed)
    }
}

fn as_dialed(leader: &Leader) -> (Take, u64) {
    let take = Take {
        holder: identity(&leader.controller_id, Some(&leader.address)),
        stamp: 0,
    };
    (take, leader.term)
}

pub(crate) struct LagWriter {
    lag: Arc<Lag>,
}

impl LagWriter {
    pub(crate) fn applied(&self, at: Instant) {
        self.applied_with(at, Instant::now);
    }

    fn applied_with(&self, at: Instant, clock: impl FnOnce() -> Instant) {
        self.lag.turning(|takes| {
            if takes.stream.is_none() {
                return false;
            }
            let before = self.store(at);
            // A frame dated before the lapse can be published after a reader saw it lapse.
            let wrote = clock();
            before.checked_sub(1).is_none_or(|before| {
                let last = self.lag.origin + Duration::from_micros(before);
                wrote.saturating_duration_since(last) >= self.lag.within
            })
        });
    }

    pub(crate) fn forget(&self) {
        self.lag.withdraw();
    }

    fn withdrawals(&self) -> u64 {
        self.lag.takes.lock().withdrawn
    }

    fn serves_lease(&self) -> bool {
        self.lag.takes.lock().matches()
    }

    fn serves_term(&self, term: u64) -> bool {
        self.lag
            .takes
            .lock()
            .stream
            .as_ref()
            .is_some_and(|(_, under)| *under == term)
    }

    fn start(
        &self,
        stated: Option<(Take, u64)>,
        dialed: (Take, u64),
        since: u64,
    ) -> Option<(u64, u64)> {
        let mut started = None;
        self.lag.turning(|takes| {
            let revoked = takes.withdrawn != since;
            let take = match stated {
                Some(take) if !revoked || takes.counts(&take) => take,
                None if !revoked => dialed,
                _ => return false,
            };
            started = Some((takes.withdrawn, take.1));
            if takes.stream.as_ref() == Some(&take) {
                return false;
            }
            takes.stream = Some(take);
            self.lag.clear_frame()
        });
        started
    }

    /// The count never exceeds how far `at` is past the origin, so origin plus it needs no check; a
    /// count of `u64::MAX` or more is kept as `u64::MAX - 1`.
    fn store(&self, at: Instant) -> u64 {
        let micros = at.saturating_duration_since(self.lag.origin).as_micros();
        let micros = u64::try_from(micros).unwrap_or(u64::MAX - 1);
        self.lag
            .frame
            .swap(micros.saturating_add(1), Ordering::Release)
    }

    pub(crate) fn asked(&self) {
        self.lag.asked.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn follow(&self) {
        self.lag.follows.store(true, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Lapse {
    Lapsed,
    At(Instant),
    Never,
}

impl Lapse {
    pub(crate) fn synced(self) -> bool {
        self != Self::Lapsed
    }

    pub(crate) fn instant(self) -> Option<Instant> {
        match self {
            Self::At(lapse) => Some(lapse),
            Self::Lapsed | Self::Never => None,
        }
    }
}

/// An idle stream brings a frame a heartbeat, so its lag reaches one of them by itself.
pub(crate) fn synced_within(load_poll_interval: Duration) -> Duration {
    load_poll_interval.max(2 * BEAT)
}

pub(crate) fn elect_synced_first(elector: &mut Elector, lag: &Arc<Lag>) {
    let (read, told) = (Arc::clone(lag), Arc::clone(lag));
    elector.unsynced_at(move |at| read.follows().then(|| read.unsynced_at(at)));
    elector.tells_take(move |lease, at| told.tell_at(lease, at));
}

const DIAL: Duration = Duration::from_secs(2);

const FIRST: Duration = Duration::from_millis(100);

const MOST: Duration = Duration::from_secs(5);

/// How many of the leader's heartbeats a stream may bring no frame for before it is left: a leader
/// that froze, or a host gone with no end of its connection, sends nothing and ends nothing.
pub(super) const QUIET_BEATS: u32 = 3;

/// A cut holds the leader's writers, and nothing else paces the ask.
const RESYNC: Duration = BEAT;

struct Pace {
    every: Duration,
    due: Mutex<Option<tokio::time::Instant>>,
}

impl Pace {
    fn new(every: Duration) -> Self {
        Self {
            every,
            due: Mutex::new(None),
        }
    }

    async fn wait(&self) {
        let due = {
            let mut due = self.due.lock();
            let now = tokio::time::Instant::now();
            let next = due.map_or(now, |last| (last + self.every).max(now));
            *due = Some(next);
            next
        };
        sleep_until(due).await;
    }
}

fn backoff(tries: u32, identity: &str) -> Duration {
    let whole = FIRST.saturating_mul(1 << tries.min(8)).min(MOST);
    let half = whole / 2;
    let millis = u64::try_from(half.as_millis()).unwrap_or(u64::MAX);
    let own = fingerprint(format!("{identity}/{tries}").as_bytes()) % (millis + 1);
    half + Duration::from_millis(own)
}

#[derive(Debug, Default)]
struct Streak {
    tries: u32,
    said: Option<String>,
}

impl Streak {
    fn ended(&mut self, applied: bool, why: Option<String>) -> Option<&str> {
        if applied {
            *self = Self::default();
        }
        let why = why.filter(|why| self.said.as_ref() != Some(why))?;
        self.said = Some(why);
        self.said.as_deref()
    }

    fn wait(&mut self, identity: &str) -> Duration {
        let wait = backoff(self.tries, identity);
        self.tries = self.tries.saturating_add(1);
        wait
    }
}

async fn pause(steps: &mut watch::Receiver<ElectionObservation>, lease: bool, wait: Duration) {
    let holder = steps.borrow_and_update().holder.clone();
    let moved = async {
        while steps.changed().await.is_ok() {
            if lease || steps.borrow().holder != holder {
                return;
            }
        }
        std::future::pending::<()>().await;
    };
    tokio::select! {
        () = moved => {}
        () = tokio::time::sleep(wait) => {}
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Next {
    Join,
    Turn,
    Wait,
    Lease,
}

struct Ended {
    next: Next,
    applied: bool,
    why: Option<String>,
}

pub(crate) struct Standby {
    shared: Arc<Shared>,
    follower: Follower,
    lag: LagWriter,
    /// The port of this replica's own replication listener: the leader is dialed at its advertised
    /// host under it, as replicas are configured alike.
    port: u16,
    tls: Option<ClientTlsConfig>,
    quiet: Duration,
    pace: Pace,
    asks: AtomicBool,
    fresh: AtomicBool,
}

impl Standby {
    pub(crate) fn new(
        shared: Arc<Shared>,
        port: u16,
        tls: Option<ClientTlsConfig>,
        lag: LagWriter,
    ) -> Self {
        lag.follow();
        let mut follower = shared
            .follower()
            .through(Arc::clone(&shared.generations))
            .withdrawing(&lag);
        follower.fence = Some(shared.lead.fence());
        Self {
            shared,
            follower,
            lag,
            port,
            tls,
            quiet: QUIET_BEATS * BEAT,
            pace: Pace::new(RESYNC),
            asks: AtomicBool::new(false),
            fresh: AtomicBool::new(false),
        }
    }

    pub(crate) async fn run(self, mut stop: watch::Receiver<bool>) {
        let mut steps = self.shared.steps();
        let mut streak = Streak::default();
        loop {
            let leader = self.shared.leader(Instant::now());
            let next = if leader.is_leader || leader.address.is_empty() {
                Next::Lease
            } else {
                let applied = AtomicBool::new(false);
                let ended = tokio::select! {
                    ended = self.stream(&leader, &applied) => ended,
                    next = self.turned(&mut steps, &leader) => Ended {
                        next,
                        applied: applied.load(Ordering::Relaxed),
                        why: None,
                    },
                    _ = stop.wait_for(|stop| *stop) => return,
                };
                if let Some(why) = streak.ended(ended.applied, ended.why) {
                    warn!(
                        controller_id = %self.shared.controller_id,
                        leader = %leader.controller_id,
                        address = %self.target(&leader.address),
                        why = %why,
                        "this standby does not follow its leader: it lost its stream"
                    );
                }
                ended.next
            };
            let wait = match next {
                Next::Join | Next::Turn => continue,
                Next::Lease => MOST,
                Next::Wait => streak.wait(self.shared.identity()),
            };
            tokio::select! {
                () = pause(&mut steps, next == Next::Lease, wait) => {}
                _ = stop.wait_for(|stop| *stop) => return,
            }
        }
    }

    async fn turned(
        &self,
        steps: &mut watch::Receiver<ElectionObservation>,
        leader: &Leader,
    ) -> Next {
        loop {
            if steps.changed().await.is_err() {
                return Next::Lease;
            }
            let named = self.shared.leader(Instant::now());
            // Nobody under the stream's own term, dialed or stated: its leader ends it.
            if named.controller_id.is_empty()
                && (named.term == leader.term || self.lag.serves_term(named.term))
            {
                continue;
            }
            let moved = named.controller_id != leader.controller_id
                || named.address != leader.address
                || named.term != leader.term;
            // The stream's first batch may state the take the lease now records.
            if moved && !self.lag.serves_lease() {
                return Next::Turn;
            }
        }
    }

    fn silent(&self, what: &str) -> String {
        format!("the leader {what} for {:?}", self.quiet)
    }

    fn target(&self, address: &str) -> String {
        let host = address.rsplit_once(':').map_or(address, |(host, _)| host);
        let scheme = if self.tls.is_some() { "https" } else { "http" };
        format!("{scheme}://{host}:{}", self.port)
    }

    async fn dial(&self, address: &str) -> Result<Channel, DialError> {
        let mut endpoint = Endpoint::from_shared(self.target(address))?;
        if let Some(tls) = &self.tls {
            let mut tls = tls.clone().timeout(DIAL);
            if let Some(host) = endpoint.uri().host() {
                tls = tls.domain_name(host.trim_matches(['[', ']']));
            }
            endpoint = endpoint.tls_config(tls)?;
        }
        endpoint
            .connect_timeout(DIAL)
            .tcp_nodelay(true)
            .connect()
            .await
    }

    fn request<T>(&self, message: T) -> Request<T> {
        let mut request = Request::new(message);
        if self.tls.is_some() {
            return request;
        }
        if let Ok(name) = self.shared.controller_id.parse() {
            request.metadata_mut().insert(ENTRY, name);
        }
        request
    }
}

/// Acknowledgements are cumulative. Keep the highest unsent position even if
/// the leader sends only heartbeats while the socket is full.
fn replica_frames(
    hello: proto::ReplicaHello,
) -> (impl Fn(u64), impl Stream<Item = proto::ReplicaFrame>) {
    let (latest, changes) = watch::channel(0_u64);
    let acknowledge = move |seq| {
        latest.send_modify(|held| *held = (*held).max(seq));
    };
    let acks =
        WatchStream::from_changes(changes).map(|seq| Frame::Ack(proto::ReplicationAck { seq }));
    let frames = once(Frame::Hello(hello))
        .chain(acks)
        .map(|frame| proto::ReplicaFrame { frame: Some(frame) });
    (acknowledge, frames)
}

impl Ended {
    /// A replica that is not the leader, one deposed and one fenced mid-stream send the standby
    /// back to its lease; any other is asked again.
    fn refused(status: &Status, applied: bool) -> Self {
        let next = match status.code() {
            Code::FailedPrecondition | Code::Aborted => Next::Lease,
            _ => Next::Wait,
        };
        let mut why = format!("{:?}: {}", status.code(), status.message());
        if let Some(cause) = status.source() {
            why.push_str(": ");
            why.push_str(&with_sources(cause));
        }
        Self {
            next,
            applied,
            why: Some(why),
        }
    }

    fn waits(applied: bool, why: String) -> Self {
        Self {
            next: Next::Wait,
            applied,
            why: Some(why),
        }
    }

    fn unread(refused: Refused, landed: bool) -> Ended {
        let why = format!(
            "the leader's {} is {}: this build does not follow that leader",
            refused.path, refused.why
        );
        Self::waits(landed, why)
    }

    fn delta_base(installed: u64, claimed: u64, landed: bool) -> Ended {
        let why = if installed == 0 {
            format!(
                "the leader's rate-limit delta claimed base_seq {claimed}, but this standby has no usable live delta base"
            )
        } else {
            format!(
                "the leader's rate-limit delta claimed base_seq {claimed}, but this standby has seq {installed} installed"
            )
        };
        Self::waits(landed, why)
    }

    const fn leads(applied: bool) -> Self {
        Self {
            next: Next::Lease,
            applied,
            why: None,
        }
    }

    fn unfollowed(at: Position, applied: bool) -> Self {
        Self {
            next: Next::Lease,
            applied,
            why: Some(format!(
                "the leader's snapshot stands at {} under term {}, which this replica's log does not follow",
                at.seq, at.term
            )),
        }
    }
}

impl Standby {
    async fn stream(&self, leader: &Leader, applied: &AtomicBool) -> Ended {
        // Counted before the first await, so a change of lease revokes even a delayed first frame.
        let mut sync = StreamSync {
            writer: &self.lag,
            dialed: as_dialed(leader),
            since: self.lag.withdrawals(),
            started: false,
            stated: None,
        };
        let mut asks = self.asks.load(Ordering::Relaxed);
        if asks {
            self.pace.wait().await;
            if self.shared.leading(Instant::now()).is_some() {
                return Ended::leads(false);
            }
        }
        let mut client = match self.dial(&leader.address).await {
            Ok(channel) => GrandCentralClient::new(channel),
            Err(error) => {
                let why = with_sources(&error);
                return Ended::waits(false, format!("the dial failed: {why}"));
            }
        };
        let (place, by) = if asks {
            (self.follower.asking(), None)
        } else {
            self.follower.log.place_with_take()
        };
        let hello = proto::ReplicaHello {
            replica_id: self.shared.controller_id.clone(),
            last_applied_seq: place.seq,
            // Never under the term the store stands under; a hello that asks to be restored names
            // its place under no term and states the floor all the same.
            term_seen: leader.term.max(self.shared.store_term()),
            max_backlog: 0,
            last_applied_term: place.term,
            settings_digest: self.shared.replica_digest(place.seq),
            rate_limit_copies: true,
            last_applied_acquired_at_micros: by.as_ref().map_or(0, |t| t.stamp),
            last_applied_acquired_by: by.as_ref().map_or_else(String::new, |t| t.holder.clone()),
        };
        let (acknowledge, frames) = replica_frames(hello);
        let mut request = self.request(frames);
        let meta = request.metadata_mut();
        meta.insert(RATE_LIMIT_DELTAS, AsciiMetadataValue::from_static("1"));
        self.follower.report_spending(place, request.metadata_mut());
        let opened = client.replicate(request);
        let (take_verified, mut batches) = match timeout(self.quiet, opened).await {
            Ok(Ok(opened)) => {
                self.follower.expect_copies(
                    opened
                        .metadata()
                        .get(RATE_LIMIT_COPIES)
                        .is_some_and(|value| value == "1"),
                );
                let m = opened.metadata().get(RATE_LIMIT_DELTAS);
                self.follower.expect_deltas(m.is_some_and(|v| v == "1"));
                let verified = opened.metadata().get(TAKE_VERIFIED);
                (verified.is_some_and(|v| v == "1"), opened.into_inner())
            }
            Ok(Err(status)) => return Ended::refused(&status, false),
            Err(_quiet) => return Ended::waits(false, self.silent("opened no stream")),
        };
        let mut staged: Option<Staged> = None;
        let mut head = 0u64;
        let mut first = true;
        loop {
            let landed = applied.load(Ordering::Relaxed);
            let mut batch = match timeout(self.quiet, batches.message()).await {
                Ok(Ok(Some(batch))) => batch,
                Ok(Ok(None)) => {
                    return Ended::waits(landed, "the leader ended the stream".to_owned())
                }
                Ok(Err(status)) => {
                    if unread_message(&status) {
                        self.lag.forget();
                    }
                    self.shared.stream_ended(&status, as_dialed(leader));
                    return Ended::refused(&status, landed);
                }
                Err(_quiet) => return Ended::waits(landed, self.silent("sent no frame")),
            };
            let now = stream_now();
            let term = match sync.accept(&mut batch, landed) {
                Ok(term) => term,
                Err(ended) => return ended,
            };
            head = head.max(batch.head_seq);
            if batch.resync_required {
                self.lag.forget();
                if batch.snapshot.is_some() {
                    return sync.unread(PART_BESIDE_THE_WORD, landed);
                }
                if !batch.events.is_empty() {
                    return sync.unread(EVENTS_BESIDE_THE_WORD, landed);
                }
                staged = Some(self.follower.staging());
                continue;
            }
            if let Some(staging) = staged.as_mut() {
                let (cut, generation, spending) = match staging.take(&batch, now) {
                    Ok(Some(whole)) => whole,
                    Ok(None) => continue,
                    Err(refused) => return sync.unread(refused, landed),
                };
                staged = None;
                let (at, rows) = (cut.at, cut.rows.len());
                match self.follower.log.restoring_as(sync.stated.as_ref(), || {
                    self.follower.restore(cut, generation.as_ref(), spending)
                }) {
                    Ok(true) => {}
                    // Snapshot did not install at this position; ask for a fresh snapshot on redial.
                    Ok(false) if self.follower.place() == at => {
                        let why = "snapshot did not install; asking for snapshot";
                        return self.lost(leader, at, landed, Some(why));
                    }
                    Ok(false) => return Ended::unfollowed(at, landed),
                    Err(refused) => {
                        self.asks.store(true, Ordering::Relaxed);
                        self.lag.asked();
                        return sync.unread(refused, landed);
                    }
                }
                info!(
                    controller_id = %self.shared.controller_id,
                    seq = at.seq,
                    term = at.term,
                    rows,
                    "restored from the leader's snapshot"
                );
                asks = false;
                self.asks.store(false, Ordering::Relaxed);
                self.fresh.store(true, Ordering::Relaxed);
                acknowledge(at.seq);
            } else {
                if asks {
                    return sync.unread(MISSING_SNAPSHOT, landed);
                }
                if first
                    && batch.snapshot.is_none()
                    && !sync.matches_position(place, by.as_ref(), take_verified)
                {
                    self.fresh.store(false, Ordering::Relaxed);
                    let why = "cannot verify leader take; asking for snapshot";
                    return self.lost(leader, place, landed, Some(why));
                }
                match self.follower.apply(&batch, now) {
                    Ok(()) => {}
                    Err(Halt::Lost(at)) => {
                        // The events of the batch ahead of that one landed and stand: an event
                        // followed the last restore.
                        let partly = at.seq > batch.first_seq;
                        if partly {
                            self.fresh.store(false, Ordering::Relaxed);
                        }
                        return self.lost(leader, at, landed || partly, None);
                    }
                    Err(Halt::Unread(refused)) => return sync.unread(refused, landed),
                    Err(Halt::DeltaBase { installed, claimed }) => {
                        self.lag.forget();
                        return Ended::delta_base(installed, claimed, landed);
                    }
                }
                if !landed {
                    let place = self.follower.place();
                    info!(
                        controller_id = %self.shared.controller_id,
                        leader = %leader.controller_id,
                        seq = place.seq,
                        term = place.term,
                        "following the leader's log"
                    );
                }
                if let Some(last) = batch.events.len().checked_sub(1) {
                    self.fresh.store(false, Ordering::Relaxed);
                    // A local take can advance the log past the batch we actually applied.
                    acknowledge(batch.first_seq + last as u64);
                }
            }
            applied.store(true, Ordering::Relaxed);
            // A heartbeat cannot shorten the tail the leader already stated.
            // Older leaders state no head. A local write stands under no term.
            let place = self.follower.place();
            if head == 0 || (place.term != 0 && head == place.seq) {
                head = 0;
                self.follower.at_head(&self.lag, term, now);
            } else {
                self.follower.short_of_head(&self.lag, term, first);
            }
            first = false;
        }
    }

    fn lost(&self, leader: &Leader, at: Position, landed: bool, why: Option<&str>) -> Ended {
        const LOST: &str =
            "an event of the leader's did not land on this standby; it asks to be restored from a snapshot";
        self.asks.store(true, Ordering::Relaxed);
        self.lag.asked();
        self.lag.forget();
        warn!(
            controller_id = %self.shared.controller_id,
            leader = %leader.controller_id,
            seq = at.seq,
            term = at.term,
            "{}", why.unwrap_or(LOST)
        );
        if self.fresh.load(Ordering::Relaxed) {
            let why = "restored twice with no event landed between".to_owned();
            return Ended::waits(false, why);
        }
        Ended {
            next: Next::Join,
            applied: landed,
            why: None,
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/replication/standby/tests/mod.rs"]
mod tests;
