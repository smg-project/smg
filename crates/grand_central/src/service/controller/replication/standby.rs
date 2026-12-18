//! A replica that does not lead follows: the standby's half of
//! the replication scope. It applies the batches of `Replicate` and, where
//! the leader's log does not continue its own, is restored from the
//! leader's snapshot, which arrives in parts on the same stream.
//!
//! One invariant: a standby's tables and log are its leader's at the place
//! its log stands at. Each event lands by one write of the store under the
//! log's guard of the event's position ([`Log::adopt`]), so the twin's log
//! holds the leader's positions and terms, and an event that does not land
//! stops the stream ([`Halt`]). The applier is the one writer of the
//! replicated tables while a replica follows.
//!
//! A membership event and a restore go through the holder of the replica's
//! worker objects, which lays each row's object and hands the store the
//! write: a standby's objects stand at the place its log stands at too.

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
    metadata::MetadataMap,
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
    stream_now, BEAT, RATE_LIMIT_COPIES, RATE_LIMIT_THROUGH,
};
use crate::{
    document::spec::AppliedSpec,
    engine::view::fingerprint,
    service::{
        elector::{Elector, Take},
        proto::{
            self, grand_central_client::GrandCentralClient, replica_frame::Frame,
            replication_event::Event as Sent,
        },
        replication::{Log, LogPositionLost},
        with_sources,
    },
    store::{MemoryStore, Position, StoreCheckpoint, WorkerRow},
    worker_host::{Members, Objects},
};

/// Why a standby stopped applying its leader's stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Halt {
    /// The standby does not stand where the stream continues: its log
    /// refused the place, or the event did not fit its tables. A snapshot
    /// puts it there.
    Lost(Position),
    /// A value this build cannot read, by its path: the leader runs a
    /// build this one does not follow, and no snapshot changes that.
    Unread(Refused),
}

/// An event's refusal where this build, or an applier with no door for
/// it, does not apply its kind.
const UNAPPLIED: Refused = Refused {
    path: "batch.events",
    why: "an event this build does not apply",
};

/// A part's refusal where its batch says the leader's word: the snapshot
/// follows the word, a part a batch.
const PART_BESIDE_THE_WORD: Refused = Refused {
    path: "batch.snapshot",
    why: "a part in a batch that says resync_required",
};

/// An event's refusal where its batch says the leader's word: the log
/// follows the snapshot the word announces.
const EVENTS_BESIDE_THE_WORD: Refused = Refused {
    path: "batch.events",
    why: "an event in a batch that says resync_required",
};

/// Each frame must identify the same take as the first.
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

/// The standby's applier over one store, the log it journals to and the
/// holder of the replica's worker objects.
pub(crate) struct Follower {
    store: Arc<MemoryStore>,
    log: Arc<Log>,
    /// What lays a told row's object and hands the store the write.
    objects: Arc<Objects<Members>>,
    /// The door a leader's generation is applied through
    /// ([`Follower::through`]).
    generations: Option<Arc<Generations>>,
    spending: Mutex<Option<Progress>>,
    /// The sync frame an event withdraws before it leaves a limit without its copy
    /// ([`Follower::withdrawing`]).
    lag: Option<Arc<Lag>>,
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
        }
    }

    /// The same, applying a leader's generations through `generations`, the
    /// replica's one door for a document: the log is that door's one writer
    /// while the replica follows. With no door a generation's event is one
    /// this applier does not apply, and the standby leaves the synced state
    /// at its place.
    #[must_use]
    pub(crate) fn through(mut self, generations: Arc<Generations>) -> Self {
        self.generations = Some(generations);
        self
    }

    /// The same, withdrawing the frame `lag` publishes before an event of a batch takes effect
    /// that leaves a limit without its installed copy: no election reads this replica synced then.
    #[must_use]
    pub(crate) fn withdrawing(mut self, lag: &LagWriter) -> Self {
        self.lag = Some(Arc::clone(&lag.lag));
        self
    }

    /// Keep outstanding replacements across a reconnect to the same leader.
    pub(crate) fn expect_copies(&self, enabled: bool) {
        let mut progress = self.spending.lock();
        if enabled {
            progress.get_or_insert_with(Progress::default);
        } else {
            *progress = None;
        }
    }

    pub(super) fn report_spending(&self, place: Position, headers: &mut MetadataMap) {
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

    /// Where the standby stands: the place its next hello names. A standby
    /// that applied nothing names no place of any run, zero for both: its
    /// log stands at the place its own run drew, and its leader continues
    /// it from the leader's first write.
    pub(crate) fn place(&self) -> Position {
        let head = self.log.head();
        if self.log.first() == Some(head) {
            Position::default()
        } else {
            head
        }
    }

    /// The place a standby that must be restored names in its hello: its
    /// head's number under no term. No log holds a position that names no
    /// term, so its leader answers the snapshot, whatever the leader's log
    /// holds at that number. The number is past zero: zero under no term
    /// is the place of a standby that applied nothing.
    pub(crate) fn asking(&self) -> Position {
        Position {
            seq: self.log.head().seq.max(1),
            term: 0,
        }
    }

    /// Restore the whole [`Staged`] snapshot at the leader's position `cut.at`.
    /// `false` if the log refuses the cut, old decisions or refunds can still
    /// change the counts, or a take beats installation. No copy lands on a leader.
    ///
    /// The restore runs in the turn of the holder of the worker objects
    /// ([`Objects::restore_from`]): the cut's rows have their objects when
    /// it returns.
    ///
    /// `told` is the leader's standing generation where the snapshot
    /// states one. Its document's pass comes first, under the door's lock,
    /// and the generation lands behind the restore under that lock still:
    /// a document this replica does not run leaves the store as it was, by
    /// its path. A snapshot stands at one place for all it holds, so the
    /// generation journals none. With no door the generation is not
    /// applied. Copies under no generation count this replica's, or the restore is refused.
    pub(crate) fn restore(
        &self,
        cut: StoreCheckpoint,
        told: Option<&proto::GenerationEvent>,
        incoming: Incoming,
    ) -> Result<bool, Refused> {
        let mut spending = self.spending.lock();
        let following = match (told, &self.generations) {
            (Some(told), Some(generations)) => Some(generations.following(told)?),
            _ => None,
        };
        let at = cut.at;
        let without_policy = Refused {
            path: "batch.snapshot.rate_limits",
            why: "a copy without the policy it counts",
        };
        let prepared = {
            let world = self.store.snapshot();
            let standing = world.spec();
            let spec = following
                .as_ref()
                .map_or(standing, |next| next.spec(standing));
            let owed = spending.is_some() && (told.is_some() || !incoming.is_empty());
            incoming.prepare(spec, &world, owed)?
        };
        if prepared.is_some()
            && told.is_some_and(|event| following.is_none() || event.document.is_none())
        {
            return Err(without_policy);
        }
        if !self.objects.restore_from(&self.store, cut) {
            return Ok(false);
        }
        match (following, &self.generations) {
            (Some(following), _) => following.land(None)?,
            (None, Some(generations)) => generations.restored_without_generation(at.term),
            (None, None) => {}
        }
        let Some(progress) = spending.as_mut() else {
            return Ok(true);
        };
        let world = self.store.snapshot();
        let Some(prepared) = prepared else {
            // A leader without copies owes nothing for local limits and confirms none of them.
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

    /// Withdraws the frame unless the spending `after` an event holds, under `term`, an installed
    /// copy of every limit of `spec`. Runs before the event takes effect.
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

    /// A frame of a stream under the leader's `term` left this replica at its leader's head; a sync
    /// that starts here is compared by [`Generations::compares_at_syncs`], as one the elector's
    /// read of the take starts. The term's write is sequenced before the frame's `Release`
    /// store, so a reader whose `Acquire` load saw the frame sees a term at least that new.
    pub(crate) fn at_head(&self, lag: &LagWriter, term: u64, now: Instant) {
        if self.awaiting_spending(term) {
            lag.forget();
            return;
        }
        let generations = self.generations.as_deref();
        generations.inspect(|generations| generations.streams_under(term));
        lag.applied(now);
    }

    /// A frame under the leader's `term` left this replica short of its head. The kept frame
    /// stands, unless this is a stream's `first`, which replays, or a limit lacks its copy.
    pub(crate) fn short_of_head(&self, lag: &LagWriter, term: u64, first: bool) {
        if first || self.awaiting_spending(term) {
            lag.forget();
        }
    }

    /// One batch applied at `now`: each event at its position under the
    /// batch's term, by the store's door for a followed write of its kind,
    /// which alone lands there: a write of the store's own that comes
    /// between takes no part in it, and the event does not land. A load row
    /// is an older leader's: the store keeps none, and its place alone is
    /// journaled. An unsolicited copy invalidates the entire batch.
    /// Otherwise the first event that fails leaves earlier events in place.
    /// A standby that applied nothing takes its leader's first position, a
    /// term's start, wherever the leader's run drew it ([`Log::join`]); no
    /// other event lands on it. A batch that carries a part of a snapshot
    /// is refused by its path: a part is read inside the snapshot its
    /// leader announced alone ([`Staged::take`]).
    pub(crate) fn apply(&self, batch: &proto::ReplicationBatch, now: Instant) -> Result<(), Halt> {
        // No leader of this build sends a part with no word before it: the
        // wire's guard alone.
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
                // A standby that applied nothing: its log stands at the
                // place its own run drew, and its leader's history starts
                // with a term's start, which writes no row. The log joins
                // there first: told the term with no place to journal it
                // at, it would start a lead of the store's own.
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
                    // Through the holder: the row's object is built, the
                    // store takes the write, and the object is put.
                    self.objects.follow_at(&self.store, at, epoch, change, row);
                }
                // A leader of this build sends no load row: this one is an
                // older leader's. The store keeps no load row, so the place
                // alone is journaled and the next event follows.
                Some(Sent::Load(_)) => adopting.mark(),
                Some(Sent::TermStart(_)) => self.store.follow_term(at),
                Some(Sent::RateLimits(copy)) if self.generations.is_some() => {
                    let world = self.store.snapshot();
                    let progress = spending.as_mut().ok_or(Halt::Unread(UNAPPLIED))?;
                    if !progress.can_install(&self.store, &self.log) {
                        return Err(Halt::Lost(at));
                    }
                    let checked = progress
                        .check(copy, at, batch.head_seq, &world, now)
                        .map_err(Halt::Unread)?;
                    self.withdraw_unless_complete(checked.after(), at.term, world.spec());
                    if !checked.land(progress, &adopting) {
                        return Err(Halt::Lost(at));
                    }
                }
                // Through the replica's door, which journals the place: the
                // document's pass runs here, on the applier's own task.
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
                // A kind this build does not apply, and one it does not know.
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

/// A leader's snapshot as its parts arrive: the rows, held apart from the
/// store until the last part. A part's load rows are an older leader's and
/// are read past. The store is restored
/// from all of them or from none: a stream that ends inside a snapshot
/// leaves it as it was.
#[derive(Debug, Default)]
pub(crate) struct Staged {
    /// The snapshot's place and membership epoch, as its first part said
    /// them: every part says the same.
    at: Option<(Position, u64)>,
    /// The next part's number.
    part: u32,
    rows: Vec<WorkerRow>,
    /// The leader's standing generation, as the snapshot's first part
    /// stated it: the last part hands it on with the cut.
    generation: Option<proto::GenerationEvent>,
    spending: Option<Incoming>,
}

type Whole = (StoreCheckpoint, Option<proto::GenerationEvent>, Incoming);

impl Staged {
    /// One batch of the stream inside a snapshot, read at `now`: the
    /// snapshot's next part, staged, and at the last part the snapshot
    /// whole, as [`Follower::restore`] takes it: the cut the store is
    /// restored from, and the leader's standing generation where the first
    /// part stated one. Parts must arrive in order at one position and epoch,
    /// without events. Copies travel in separate parts. Only the first may
    /// state a generation. A refusal leaves the store intact.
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
        // Behind the order's test the part's number is its snapshot's own:
        // the first part alone states the generation.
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

/// Why a batch reads no term of its stream ([`Lag::stream_term`]).
enum StreamRead {
    /// The election withdrew the stream.
    Withdrawn,
    /// The batch states another take than the stream's.
    Changed,
}

#[derive(Debug, Default)]
struct Takes {
    /// The take of the kept frame and of the stream that writes the next.
    stream: Option<(Take, u64)>,
    /// The take the lease was last read to record, kept through a failed read.
    lease: Option<(Take, u64)>,
    /// Whether the last read of the lease failed: no frame counts then.
    unknown: bool,
    /// How many times a lease that names another take withdrew `stream`.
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

    /// Whether `stream` counts for the take last read, whatever the reads since.
    fn recorded(&self, (source, term): &(Take, u64)) -> bool {
        self.lease
            .as_ref()
            .is_some_and(|(held, under)| term == under && source.counts_for(held))
    }
}

/// Whether `status` says a message did not decode or was over the size
/// bound, which leaves the standby behind. tonic gives such a status no
/// source; a reset stream (`Internal` too) carries its HTTP/2 error.
fn unread_message(status: &Status) -> bool {
    matches!(status.code(), Code::Internal | Code::OutOfRange) && status.source().is_none()
}

/// Readiness, follower reads and the election all check the same frame.
#[derive(Debug)]
pub(crate) struct Lag {
    origin: Instant,
    /// The lag this replica reads synced under ([`synced_within`]).
    within: Duration,
    /// The last frame at the head in microseconds past the origin plus one.
    /// Zero before any frame, and once the leader's word, an event that did
    /// not land, an unread value or message, a new stream's first batch
    /// behind the head, or another take shows the standby behind.
    frame: AtomicU64,
    /// The frame the last forget took, in the same word; `0` before any.
    /// The sync reads no such frame. Its one reader is the seed of this
    /// replica's probes at a take ([`Self::heard`]).
    left: AtomicU64,
    /// Whether the serve runs a standby that writes this lag.
    follows: AtomicBool,
    /// The stream and the election can change on different threads.
    takes: Mutex<Takes>,
    /// How many times the standby asked its leader to be restored.
    asked: AtomicU64,
    /// The turns a reader may have missed, which looks again at each: a
    /// frame written after no frame, or when the frame before was as old
    /// as the bound by the clock of the write, and a frame forgotten.
    turns: watch::Sender<u64>,
    /// The starts of the sync ([`Lag::syncs`]).
    syncs: watch::Sender<u64>,
}

impl Lag {
    /// A lag under the bound `within`, with its one writer. The writer is
    /// made here with its lag and is no `Clone`, and its field is private:
    /// no code outside this module makes a second writer of that lag.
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

    /// The term of the stream that the start counted `since` opened, under one hold of the takes:
    /// [`StreamRead::Withdrawn`] where the election withdrew it since, and [`StreamRead::Changed`]
    /// where `stated`, the take and term a batch states, is not its own. A batch that states no take
    /// matches a stream of none.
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

    /// The last frame at the head at `now`, by one read of it: its age, and
    /// when the sync lapses with no further such frame ([`Lapse`]). `None`
    /// where the lag holds no frame. A replica that follows is synced until
    /// its sync has lapsed: its `Leader` call's `synced` and, while it
    /// serves, its readiness are this read.
    ///
    /// Hold the lock through the read so the frame and both takes agree.
    pub(crate) fn read(&self, now: Instant) -> Option<(Duration, Lapse)> {
        let takes = self.takes.lock();
        if !takes.matches() {
            return None;
        }
        self.kept(now)
    }

    /// The last frame at the head at `now`, whatever its take.
    ///
    /// The sync lapses at the frame's instant as the lag keeps it, a whole
    /// microsecond, plus the bound. A bound the clock cannot add to that
    /// instant does not lapse on this clock ([`Lapse::Never`]).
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

    /// When this replica last heard a leader at its head: the instant of
    /// the last frame there, whether its sync stands or a forget took it
    /// ([`LagWriter::forget`]). `None` before any such frame.
    ///
    /// The seed of this replica's probes reads it at a take
    /// ([`Prober`](super::super::workers::worker_objects::Prober)), whether
    /// or not a forget took the frame first.
    pub(crate) fn heard(&self) -> Option<Instant> {
        let frame = match self.frame.load(Ordering::Acquire) {
            0 => self.left.load(Ordering::Relaxed),
            frame => frame,
        };
        let frame = frame.checked_sub(1)?;
        Some(self.origin + Duration::from_micros(frame))
    }

    /// How many times this replica asked to be restored since its start.
    pub(crate) fn asks(&self) -> u64 {
        self.asked.load(Ordering::Relaxed)
    }

    /// Whether the serve runs a standby that writes this lag.
    pub(crate) fn follows(&self) -> bool {
        self.follows.load(Ordering::Relaxed)
    }

    /// Whether this replica runs a standby that is not synced at `at`.
    pub(crate) fn unsynced_at(&self, at: Instant) -> bool {
        self.follows() && !self.read(at).is_some_and(|(_, lapse)| lapse.synced())
    }

    #[cfg(test)]
    pub(crate) fn tell(&self, lease: Option<(&Take, u64)>) {
        self.tell_at(lease, None);
    }

    /// The take the lease records now, as this replica's elector read it;
    /// a change tells a turn, and may start the sync ([`Lag::syncs`]). An
    /// unknown take (`None`) stops the frame counting and withdraws nothing;
    /// the next take read is compared with the one read before it. When
    /// `synced_at` is given, reports under the same lock whether this standby
    /// was synced at that instant before switching the lag to `lease`.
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

    /// Withdraws the frame and keeps the stream's take.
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

    /// The frame and its matching lease can arrive in either order. Only
    /// the second arrival announces the start of a sync.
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

    /// A reader's view of the starts of the sync: the spec file is compared
    /// at each ([`Generations::compares_at_syncs`]).
    pub(crate) fn syncs(&self) -> watch::Receiver<u64> {
        self.syncs.subscribe()
    }

    /// A reader's view of the turns: it changes when a frame ends a
    /// silence that had ended the sync.
    pub(crate) fn turns(&self) -> watch::Receiver<u64> {
        self.turns.subscribe()
    }
}

/// One stream's hold on the lag: the take its first batch states, which
/// every later batch must state again.
struct StreamSync<'a> {
    writer: &'a LagWriter,
    /// What stands for the take where the first batch states none.
    dialed: (Take, u64),
    /// The lag's withdrawals when this stream last stood ([`Takes::withdrawn`]).
    since: u64,
    started: bool,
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
            let take = Take::stated(std::mem::take(&mut batch.acquired_by), at, term);
            match take {
                Some(take) => Some(take),
                None => return Err(self.unread(A_PART_OF_A_TAKE, landed)),
            }
        };
        if !self.started {
            self.started = true;
            let (since, term) = self
                .writer
                .start(stated, self.dialed.clone(), self.since)
                .ok_or(withdrawn)?;
            self.since = since;
            return Ok(term);
        }
        match self.writer.lag.stream_term(self.since, stated.as_ref()) {
            Ok(term) => Ok(term),
            // The election withdrew the stream while a batch was in flight.
            Err(StreamRead::Withdrawn) => Err(withdrawn),
            Err(StreamRead::Changed) => Err(self.unread(CHANGED_TAKE, landed)),
        }
    }

    /// An unread value of the stream shows the standby behind its leader.
    fn unread(&self, refused: Refused, landed: bool) -> Ended {
        self.writer.forget();
        Ended::unread(refused, landed)
    }
}

/// What stands for the take of a leader of an older build, which states
/// none: the holder this replica dialed, with no stamp
/// ([`Take::counts_for`]), under the term it dialed at. The one place a
/// take is read from the dial.
fn as_dialed(leader: &Leader) -> (Take, u64) {
    let take = Take {
        holder: identity(&leader.controller_id, Some(&leader.address)),
        stamp: 0,
    };
    (take, leader.term)
}

/// Only the standby can publish a frame. Either the standby or the
/// election can withdraw it.
pub(crate) struct LagWriter {
    lag: Arc<Lag>,
}

impl LagWriter {
    /// A frame of the leader's stream, or the last part of its snapshot,
    /// left this replica at the head at `at`; it may start the sync
    /// ([`Lag::syncs`]).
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

    /// What shows the standby behind its leader withdraws the frame and
    /// keeps the stream's take.
    pub(crate) fn forget(&self) {
        self.lag.withdraw();
    }

    /// The withdrawals the lag has counted ([`Takes::withdrawn`]).
    fn withdrawals(&self) -> u64 {
        self.lag.takes.lock().withdrawn
    }

    /// Whether the take the lease records is the take of the stream.
    fn serves_lease(&self) -> bool {
        self.lag.takes.lock().matches()
    }

    /// Whether the stream's take stands under `term`.
    fn serves_term(&self, term: u64) -> bool {
        self.lag
            .takes
            .lock()
            .stream
            .as_ref()
            .is_some_and(|(_, under)| *under == term)
    }

    /// The first batch of a stream states `stated`, or `dialed` stands for
    /// it; a kept frame of another take is forgotten. After a withdrawal
    /// since `since`, only a stated take the lease records starts the
    /// stream. Returns the withdrawals and the stream's term, or `None`.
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

    /// Stores the frame's instant, and returns what the frame before left.
    /// What the lag keeps of it is whole microseconds past the origin, never
    /// more of them than `at` is past it. So the origin plus them is an
    /// instant the clock holds, and the two sums that make the kept instant
    /// again ([`Self::applied_with`], [`Lag::read`]) need no check.
    ///
    /// The word is that count plus one, `0` being no frame. A count of the
    /// most the word holds, or of more, is kept one under that most.
    fn store(&self, at: Instant) -> u64 {
        let micros = at.saturating_duration_since(self.lag.origin).as_micros();
        let micros = u64::try_from(micros).unwrap_or(u64::MAX - 1);
        self.lag
            .frame
            .swap(micros.saturating_add(1), Ordering::Release)
    }

    /// The standby asks its leader to be restored: an event of the
    /// leader's did not land on it.
    pub(crate) fn asked(&self) {
        self.lag.asked.fetch_add(1, Ordering::Relaxed);
    }

    /// A standby writes this lag from here, as its build says
    /// ([`Standby::new`]): this replica is ready as a follower only while
    /// it is synced.
    pub(crate) fn follow(&self) {
        self.lag.follows.store(true, Ordering::Relaxed);
    }
}

/// When a standby's sync lapses with no further frame at the head: the
/// second word of one read of its lag ([`Lag::read`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Lapse {
    /// The sync has lapsed: the clock has reached the instant the bound
    /// ends at.
    Lapsed,
    /// The sync lapses at this instant, which the clock has not reached.
    At(Instant),
    /// The sync does not lapse on this clock, which cannot hold the instant
    /// the bound ends at.
    Never,
}

impl Lapse {
    /// Whether a replica that follows is synced: its sync has not lapsed.
    pub(crate) fn synced(self) -> bool {
        self != Self::Lapsed
    }

    /// The instant the clock alone ends the sync at, where there is one.
    /// A readiness whose fence is closed at its sample says it as the next
    /// turn, or the fence's next turn where that is the earlier.
    pub(crate) fn instant(self) -> Option<Instant> {
        match self {
            Self::At(lapse) => Some(lapse),
            Self::Lapsed | Self::Never => None,
        }
    }
}

/// The lag a standby reads synced under: one load poll interval, and never
/// under two of the leader's heartbeats. An idle stream brings a frame a
/// heartbeat, so its lag reaches one of them by itself.
/// `synced` reads the lag alone: the ranks and the generation the sync
/// state names beside it are left at zero, and narrow nothing.
pub(crate) fn synced_within(load_poll_interval: Duration) -> Duration {
    load_poll_interval.max(2 * BEAT)
}

/// Hands `elector` the sync `lag` reads, so a synced standby takes first.
pub(crate) fn elect_synced_first(elector: &mut Elector, lag: &Arc<Lag>) {
    let (read, told) = (Arc::clone(lag), Arc::clone(lag));
    elector.unsynced_at(move |at| read.follows().then(|| read.unsynced_at(at)));
    elector.tells_take(move |lease, at| told.tell_at(lease, at));
}

/// How long a dial may take; a leader that does not accept within it is
/// asked again.
const DIAL: Duration = Duration::from_secs(2);

/// The wait after the first stream that applied nothing. It doubles a
/// stream, up to [`MOST`].
const FIRST: Duration = Duration::from_millis(100);

/// The longest wait between two streams.
const MOST: Duration = Duration::from_secs(5);

/// How many of the leader's heartbeats a stream may bring no frame for
/// before it is left. A leader that froze, or a host that is gone with no
/// end of its connection, sends nothing and ends nothing.
pub(super) const QUIET_BEATS: u32 = 3;

/// How often a standby asks its leader to be restored at most. A cut holds
/// the leader's writers for its length and nothing else paces the ask: a
/// standby on which its leader's events keep not landing asks one a beat.
const RESYNC: Duration = BEAT;

/// The pace of a standby's snapshots: when the next may be asked.
struct Pace {
    every: Duration,
    /// When the last snapshot was asked, or is to be.
    due: Mutex<Option<tokio::time::Instant>>,
}

impl Pace {
    fn new(every: Duration) -> Self {
        Self {
            every,
            due: Mutex::new(None),
        }
    }

    /// Resolves when a snapshot may be asked: at once where the last was
    /// asked `every` ago or longer, else when that long has passed since.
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

/// The wait before stream `tries` + 1 of a streak that applied nothing:
/// between half the doubled wait and all of it, the half a replica waits
/// being its identity's own, so the standbys of one leader do not ask it
/// together.
fn backoff(tries: u32, identity: &str) -> Duration {
    let whole = FIRST.saturating_mul(1 << tries.min(8)).min(MOST);
    let half = whole / 2;
    let millis = u64::try_from(half.as_millis()).unwrap_or(u64::MAX);
    let own = fingerprint(format!("{identity}/{tries}").as_bytes()) % (millis + 1);
    half + Duration::from_millis(own)
}

/// A streak of streams that applied nothing: how long it is, and the reason
/// said last.
#[derive(Debug, Default)]
struct Streak {
    tries: u32,
    said: Option<String>,
}

impl Streak {
    /// A stream ended, with `why` if it said one. A stream that applied
    /// ends the streak first, so its reason is said anew if it returns.
    /// The reason to say: `why`, unless it is the one said last.
    fn ended(&mut self, applied: bool, why: Option<String>) -> Option<&str> {
        if applied {
            *self = Self::default();
        }
        let why = why.filter(|why| self.said.as_ref() != Some(why))?;
        self.said = Some(why);
        self.said.as_deref()
    }

    /// The wait before the streak's next stream, longer a stream
    /// ([`backoff`]).
    fn wait(&mut self, identity: &str) -> Duration {
        let wait = backoff(self.tries, identity);
        self.tries = self.tries.saturating_add(1);
        wait
    }
}

/// Waits `wait` at most between two streams. A wait for the lease to be
/// read again (`lease`) ends at the election's next step; a streak's wait
/// ends at the step that names another holder.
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

/// What the loop does after a stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Next {
    /// An event did not land: the next stream opens at once, and asks to
    /// be restored.
    Join,
    /// The lease no longer names the stream's leader: the loop reads it
    /// again at once.
    Turn,
    /// The leader asked for patience, or could not be reached: the stream
    /// is tried again after the streak's wait.
    Wait,
    /// The replica asked is not the leader, or this one leads: the lease
    /// is read again at the election's next step.
    Lease,
}

/// How a stream ended: what the loop does next, whether a frame of it was
/// applied, and why it ended.
struct Ended {
    next: Next,
    applied: bool,
    /// Why it ended, where that is a failure to say.
    why: Option<String>,
}

/// A replica's standby loop: while the replica does not lead, it follows
/// the holder its lease names.
pub(crate) struct Standby {
    shared: Arc<Shared>,
    follower: Follower,
    /// The one writer of the lag `shared` reads, as the serve hands it in:
    /// the bind made the two together ([`Lag::new`]). The standby's writes
    /// of that lag go through it.
    lag: LagWriter,
    /// The port of this replica's own replication listener. The leader is
    /// dialed at its advertised host under this port: replicas are
    /// configured alike.
    port: u16,
    tls: Option<ClientTlsConfig>,
    /// How long a stream may bring no frame: [`QUIET_BEATS`] of the
    /// leader's heartbeats.
    quiet: Duration,
    /// When this replica may next ask to be restored ([`RESYNC`]).
    pace: Pace,
    /// Whether the next hello asks to be restored: an event of the leader's
    /// did not land, and no restore has landed since.
    asks: AtomicBool,
    /// Whether no event landed since the last restore.
    fresh: AtomicBool,
}

impl Standby {
    /// The standby of the replica `shared` stands for. `lag` is the one
    /// writer of the lag that state reads: the bind makes the two together.
    /// The build says through it that a standby writes that lag
    /// ([`LagWriter::follow`]): from here the replica is ready as a
    /// follower only while it is synced.
    pub(crate) fn new(
        shared: Arc<Shared>,
        port: u16,
        tls: Option<ClientTlsConfig>,
        lag: LagWriter,
    ) -> Self {
        lag.follow();
        let follower = shared
            .follower()
            .through(Arc::clone(&shared.generations))
            .withdrawing(&lag);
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

    /// Follows until `stop` reads `true`: one stream after another, each
    /// against the holder the lease names at that moment, and none while
    /// this replica leads or nobody is named. A streak of streams that
    /// applied nothing is said once, by its reason, and waits longer a
    /// stream ([`backoff`]); the lease naming another holder ends the wait,
    /// and the stream wherever it stands, the leader's answer not waited
    /// for. A stream that ends keeps its last frame for the sync bound;
    /// what shows the standby behind its leader forgets it.
    ///
    /// A lease that names nobody under a stream's own term ends no stream
    /// that stands: its leader does ([`Self::turned`]).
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

    /// Resolves when the stream against `leader` is to be left for the
    /// lease's sake: with [`Next::Turn`] once the lease names another
    /// holder, another term of the same one or this replica, unless it
    /// records the take the stream's first batch stated; with
    /// [`Next::Lease`] once the election is gone.
    ///
    /// A lease that names nobody under the stream's own term, dialed or
    /// stated, ends no stream: the end is its leader's to say. That leader released the
    /// lease, or its record is gone, or this replica's look failed or
    /// read a lower term. A leader that left for a named successor says
    /// the name at that end, behind its release's write
    /// ([`Self::stream`]), and a step of this replica's election can read
    /// the release first.
    ///
    /// The frames of a stream kept so are a leader's: it sends none once
    /// its fence closed, and it ends the stream at its next look. One
    /// that says nothing is left at the quiet bound. The election's steps
    /// wait for no stream.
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

    /// A streak's reason for a leader that says nothing within the bound.
    fn silent(&self, what: &str) -> String {
        format!("the leader {what} for {:?}", self.quiet)
    }

    /// Where the leader advertised at `address` is dialed: its host, at
    /// this replica's own replication port.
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
    /// A stream the leader refused or broke. The code says the wait: a
    /// replica that is not the leader, one deposed and one fenced mid-stream
    /// send the standby back to its lease; any other is asked again.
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

    /// A stream that ended for `why` and is tried again after a wait.
    fn waits(applied: bool, why: String) -> Self {
        Self {
            next: Next::Wait,
            applied,
            why: Some(why),
        }
    }

    /// An unread value ends the stream for a wait.
    fn unread(refused: Refused, landed: bool) -> Ended {
        let why = format!(
            "the leader's {} is {}: this build does not follow that leader",
            refused.path, refused.why
        );
        Self::waits(landed, why)
    }

    /// A stream this replica left because it leads: nothing to say.
    const fn leads(applied: bool) -> Self {
        Self {
            next: Next::Lease,
            applied,
            why: None,
        }
    }

    /// A stream whose snapshot this replica's log refused, at `at`: the
    /// lease is read again.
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
    /// After the dial and hello at the log's head, acknowledge the latest
    /// applied batch of events or complete restore. A heartbeat, a resync
    /// request and a partial snapshot earn no acknowledgement.
    /// If the leader's log cannot continue this one, `resync_required`
    /// starts a snapshot on the same stream. The parts follow one per
    /// batch. A part or an event beside the word is refused by its path.
    /// Only the last part restores the store. The log continues from
    /// that place. An interrupted snapshot leaves the store unchanged.
    ///
    /// An event that does not land, refused by the standby's log or its
    /// tables, ends the stream, and the next one asks to be restored
    /// ([`Standby::lost`]). An unread value ends it for a wait. Each, the
    /// leader's word, a message the transport cannot decode and a first
    /// batch behind the head end the sync until a frame leaves the standby
    /// at the head. A stream that only ends keeps its frame, and the next
    /// resumes from the standby's place.
    /// `applied` is set once a frame of the stream landed: the loop reads it
    /// where it leaves the stream itself. A leader that opens no stream, or
    /// sends no frame, within the quiet bound is left and asked again.
    ///
    /// A leader that left for a named successor says the name where it
    /// ends a stream that stood. The election is told whether the name is
    /// this replica's ([`Shared::stream_ended`]): its next step then comes
    /// at once, or one renew period later.
    async fn stream(&self, leader: &Leader, applied: &AtomicBool) -> Ended {
        // Counted before the first await, so a change of lease revokes
        // even a delayed first frame.
        let mut sync = StreamSync {
            writer: &self.lag,
            dialed: as_dialed(leader),
            since: self.lag.withdrawals(),
            started: false,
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
        let place = if asks {
            self.follower.asking()
        } else {
            self.follower.place()
        };
        let hello = proto::ReplicaHello {
            replica_id: self.shared.controller_id.clone(),
            last_applied_seq: place.seq,
            // The floor: the lease's term as this replica reads it, never
            // under the term its store stands under. A hello that asks to
            // be restored names its place under no term, and states the
            // floor all the same.
            term_seen: leader.term.max(self.shared.store_term()),
            max_backlog: 0,
            last_applied_term: place.term,
            settings_digest: self.shared.replica_digest(place.seq),
            rate_limit_copies: true,
        };
        let (acknowledge, frames) = replica_frames(hello);
        let mut request = self.request(frames);
        self.follower.report_spending(place, request.metadata_mut());
        let opened = client.replicate(request);
        let mut batches = match timeout(self.quiet, opened).await {
            Ok(Ok(opened)) => {
                self.follower.expect_copies(
                    opened
                        .metadata()
                        .get(RATE_LIMIT_COPIES)
                        .is_some_and(|value| value == "1"),
                );
                opened.into_inner()
            }
            Ok(Err(status)) => return Ended::refused(&status, false),
            Err(_quiet) => return Ended::waits(false, self.silent("opened no stream")),
        };
        // The leader's snapshot while its parts arrive.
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
                    // A nomination can wake the election immediately.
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
                // The leader's snapshot follows its word, a part a batch,
                // and its log follows the snapshot. No leader of this build
                // sends a part or an event beside the word, where nothing
                // would stage the one or apply the other: the wire's guards
                // alone.
                if batch.snapshot.is_some() {
                    return sync.unread(PART_BESIDE_THE_WORD, landed);
                }
                if !batch.events.is_empty() {
                    return sync.unread(EVENTS_BESIDE_THE_WORD, landed);
                }
                // A second word starts its staging over.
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
                match self.follower.restore(cut, generation.as_ref(), spending) {
                    Ok(true) => {}
                    // The rows landed alone. A redial must not vouch for the cut's spending.
                    Ok(false) if self.follower.place() == at => {
                        return self.lost(leader, at, landed);
                    }
                    Ok(false) => return Ended::unfollowed(at, landed),
                    Err(refused) => return sync.unread(refused, landed),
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
                match self.follower.apply(&batch, now) {
                    Ok(()) => {}
                    Err(Halt::Lost(at)) => {
                        // The events of the batch ahead of that one landed
                        // and stand, as a whole batch's would: an event
                        // followed the last restore.
                        let partly = at.seq > batch.first_seq;
                        if partly {
                            self.fresh.store(false, Ordering::Relaxed);
                        }
                        return self.lost(leader, at, landed || partly);
                    }
                    Err(Halt::Unread(refused)) => return sync.unread(refused, landed),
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

    /// An event of `leader`'s did not land at `at`: the standby's tables or
    /// its log refused it, though the leader's log may hold its place. The
    /// next stream asks to be restored ([`Follower::asking`]), and the ask
    /// is counted and said here: the leader cannot tell it from a head
    /// under no term. The next stream opens at once, unless this event
    /// follows a restore with no event landed between: two in a row are
    /// two restores a streak's wait apart, never a loop at the stream's
    /// speed. The sync ends here: the standby holds less than its leader.
    fn lost(&self, leader: &Leader, at: Position, landed: bool) -> Ended {
        self.asks.store(true, Ordering::Relaxed);
        self.lag.asked();
        self.lag.forget();
        warn!(
            controller_id = %self.shared.controller_id,
            leader = %leader.controller_id,
            seq = at.seq,
            term = at.term,
            "an event of the leader's did not land on this standby; it asks to be restored from a snapshot"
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
