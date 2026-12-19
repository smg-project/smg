//! `WatchWorkers` (`docs/design-controller.md`, "On main, call by call"): the store's membership as
//! one history. A watcher is sent the rows as one write of the log left them, then every membership
//! and status event after that write in the log's order, or is told to start again: never a gap,
//! never a replay.
//!
//! - No writer waits for a watcher. A stream has no task or queue: the transport polls it on the
//!   task of its call. It starts from the cut of its place (taken once per place from the worker
//!   objects in their holder's turn, and shared), then reads the log, at most [`HELD`] entries a
//!   read, when a watched write landed or the role's word was told, never for a load row. An event
//!   is built when the transport takes it: what a watcher has not taken waits in the log; one the
//!   log's ring let go is told to start again. A watcher that takes nothing for [`STALL`] after an
//!   event is ended at its stream's next poll: no timer runs for a watcher.
//! - A stream ends when its replica stops leading under the watch's term: the role's word and the
//!   fence are read before the cut and before each page and each entry is handed over.
//! - A standby serves too, while synced with its leader's log. Its stream stands under no term and
//!   reads the standby's own log (the leader's events as its applier lands them, each at the
//!   leader's place and term). Each step asks what the open asked ([`Follows::at`]), behind the
//!   word and the fence; where the sync is gone the stream ends `UNAVAILABLE`, by the leader that
//!   replica knows. A snapshot restore tells it to start again. A resume from a place not applied
//!   yet is held until it lands ([`Log::behind`]), or told to start again where the log cannot come
//!   to it.
//! - A leader whose list is unproven ([`MemoryStore::lead_taken`]: a first lead over no row, or an
//!   unsynced take even over rows) holds a watcher that resumes from a place of another run. The
//!   watcher keeps the proven list it holds while its stream stays open and silent, and is told to
//!   start again once this list is proven (a row stands, none reads pending, no row or status was
//!   written for [`SETTLE`]) or at the word's bound, whatever the rows read. A watch that asks for
//!   a snapshot is never held (its watcher may hold nothing); one that resumes behind the proof, or
//!   from a place this log's own line passed ([`Log::passed`]), is told to start again at once.
//!   From the first watch held so until the list is proven or the word's bound, the leader
//!   decides nothing ([`MemoryStore::decides_nothing`]), so the watcher's host decides over the
//!   list it kept.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use prost::encoding::message;
use rustc_hash::FxHashMap;
use tokio::{
    sync::{watch, Notify},
    task::JoinSet,
    time,
};
use tonic::{codegen::tokio_stream::Stream, Status};
use tracing::{info, warn};

use super::{
    super::{principal::Principal, service::Follows},
    worker_wire,
};
pub(in crate::service::controller) use crate::document::operator::snapshot::PAGE_BYTES;
use crate::{
    document::operator::{
        snapshot::{serves, serves_models},
        SerialTurn,
    },
    service::{
        elector::Fence,
        proto,
        protocol::WATCH_LEAD_LOST,
        replication::{Entry, Event, Log, LogPositionLost, ReadStamp},
    },
    store::{GatewayId, MemoryStore, Position, StoreCheckpoint, WorkerRow},
    worker_host::{Members, Objects},
};

/// The rows of one snapshot page.
const PAGE: usize = 128;

/// The log entries a stream takes at one read: what it holds of the log
/// until its watcher took them.
const HELD: usize = 64;

/// How long a watcher may take nothing after an event, read when the transport next polls the
/// stream (no timer). It resumes by the place of the last event it took.
const STALL: Duration = Duration::from_secs(30);

/// How long the rows must read proven at one epoch before a leader's unproven list is proven
/// ([`Looks::settled`]). The leader has no word of registrations still to come, so the list is
/// read as whole once no row and no status was written for this long. Too short: the workers that
/// register later arrive as events. Too long: a held watcher waits longer. No option sets it.
const SETTLE: Duration = Duration::from_secs(5);

/// How often the feed's task looks at an unproven list.
const LOOK: Duration = Duration::from_secs(1);

/// The watches one principal holds open at a replica: a gateway follows with one and holds one
/// more across a reconnect, so twice that.
pub(crate) const WATCHES_MAX: usize = 4;

/// What a watch reads: the store's log, and where a stream waits for it to move.
#[derive(Clone, Debug)]
pub(crate) struct Feed {
    /// The store's log, read by streams only through the feed's methods; what is built over it
    /// takes it where the two are made ([`journaled_at`](super::super::replication::journaled_at)).
    log: Arc<Log>,
    /// Wakes the feed's one task: once per watched write, issued after the store let its locks go.
    landed: Arc<Notify>,
    moved: Arc<watch::Sender<()>>,
    /// The streams that wait on the log: that task wakes them.
    parked: Arc<Mutex<Parked>>,
    /// The feed's one task ([`Feed::start`]), ended with the last feed.
    teller: Arc<Mutex<JoinSet<()>>>,
    /// The place of the last membership entry with no wire form ([`Feed::untold`]): such an entry
    /// is logged once a replica.
    unwired: Arc<Mutex<Position>>,
    /// The cut the first read at one place took, shared by every read that starts there
    /// ([`Feed::rows_at_head`]); let go by [`Feed::let_go`] and [`Feed::keep_none`].
    rows: Arc<Mutex<Option<Arc<StoreCheckpoint>>>>,
}

impl Feed {
    /// The feed of `log`. Each watched write wakes the feed's one task through `landed`, once the
    /// store has let its locks go: one wake whatever the count of watches, kept once while the task
    /// is busy or not started. The log's listener is made beside the store that journals to it
    /// ([`journaled_at`](super::super::replication::journaled_at)).
    pub(crate) fn of(log: Arc<Log>, landed: Arc<Notify>) -> Self {
        Self {
            log,
            landed,
            moved: Arc::default(),
            parked: Arc::default(),
            teller: Arc::default(),
            unwired: Arc::default(),
            rows: Arc::default(),
        }
    }

    /// Told by the feed's task at each watched write, off the writer's thread.
    pub(crate) fn moved(&self) -> watch::Receiver<()> {
        self.moved.subscribe()
    }

    /// Starts the feed's one task where none lives. The serve starts it with its election
    /// ([`Shared::elect`](super::super::service::Shared::elect)), on its runtime; a watch starts it
    /// where it finds none (a feed under no serve, or the task ended with its runtime), on the
    /// watch's runtime. A watch on another runtime is woken by no write from that end until the
    /// next watch starts the task. The task ends with the last feed: the serve does not stop it and
    /// the drain does not join it, since it holds nothing a drain waits on. `role` and `store` are
    /// the replica's, one of each for every watch: the task takes nothing of a watch.
    ///
    /// The task wakes the parked streams after each watched write and at each word of `role`, off
    /// the writer and under no store lock; a write on a feed nobody watches still wakes it once.
    /// While the list of `store`'s replica is unproven it also wakes once a [`LOOK`], watched or
    /// not, from the replica's first take on (the one timer here, for the word's time alone), and
    /// turns the word where the rows are settled ([`Looks::look`]); only a membership or status
    /// change puts a look off by one [`LOOK`], but vetoes can arrive faster on a settled list. The
    /// word's bound is read at every turn, whatever woke the task ([`Looks::bound`]): a list
    /// written more often than a look still ends at its bound. The task looks until one of its
    /// turns turned the word ([`MemoryStore::list_owes_a_look`]): the bound's passing alone ends no
    /// look, so no stream held ahead of the bound waits behind it for a write. Rows that read
    /// proven for [`SETTLE`] while no gateway watches prove the list there, and a watcher that
    /// resumes behind that is held by no look.
    pub(in crate::service::controller) fn start(
        &self,
        mut role: watch::Receiver<Option<u64>>,
        store: Arc<MemoryStore>,
    ) {
        let mut teller = self.teller.lock();
        // A live task alone counts. The set keeps one that ended until it
        // is joined: those are taken out first.
        while teller.try_join_next().is_some() {}
        if !teller.is_empty() {
            return;
        }
        let (landed, parked) = (Arc::clone(&self.landed), Arc::clone(&self.parked));
        let moved = Arc::clone(&self.moved);
        teller.spawn(async move {
            let (mut woken, mut told) = (Vec::new(), true);
            let mut looks = Looks::default();
            let mut timer = time::interval(LOOK);
            timer.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
            let mut seen = None;
            // The clock a stream's step reads, and the timer below.
            let now = || time::Instant::now().into_std();
            loop {
                // Read at each turn: the word starts at a take (the role's word tells it), and a
                // look of this task ends it. No clock here: a turn behind the bound still owes the
                // look that wakes a stream that read the hold ahead of the bound and parked behind
                // the task's last wake.
                let unproven = store.list_owes_a_look();
                if unproven {
                    let epoch = store.list_epoch();
                    if seen.replace(epoch) != Some(epoch) {
                        timer.reset();
                    }
                } else {
                    seen = None;
                    looks = Looks::default();
                }
                tokio::select! {
                    biased;
                    _ = timer.tick(), if unproven => looks.look(&store, now),
                    word = role.changed(), if told => {
                        told = word.is_ok();
                        if told && role.borrow().is_none() {
                            seen = None;
                            looks = Looks::default();
                        }
                    }
                    () = landed.notified() => {
                        moved.send_replace(());
                    }
                }
                if unproven {
                    Looks::bound(&store, now());
                }
                // Taken out under the list's lock and woken outside it: a
                // stream that parks meanwhile stands behind no wake.
                parked.lock().take(&mut woken);
                for waker in woken.drain(..) {
                    waker.wake();
                }
            }
        });
    }

    /// A slot for one more stream among the parked ones ([`Slot::park`]); the slot is the next
    /// stream's once this one lets it go.
    fn slot(&self) -> Slot {
        let parked = Arc::clone(&self.parked);
        let at = parked.lock().slot();
        Slot { parked, at }
    }

    /// Lets the kept cut go once a write has moved the log past its place: no watch that starts now
    /// shares it. The lock is tried, never waited on, so a tail parks no runtime thread behind a
    /// copy of the rows; a stale cut it leaves goes at the next write or with the last seat.
    fn let_go(&self) {
        let Some(mut kept) = self.rows.try_lock() else {
            return;
        };
        if kept.as_ref().is_some_and(|cut| cut.at != self.log.head()) {
            *kept = None;
        }
    }

    /// Lets the kept cut go whatever its place: no reader is left to share it. Called at the last
    /// seat given back and the last snapshot call out with no watch open ([`Readers`]). It waits
    /// for the lock, where [`Feed::let_go`] tries it and lets go only a cut the log has passed.
    fn keep_none(&self) {
        *self.rows.lock() = None;
    }

    /// Whether `other` is this feed: a clone of a feed shares its kept cut,
    /// and a feed made apart keeps one of its own.
    fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows)
    }

    /// The rows at the log's last watched write. The first read that starts at a place cuts them
    /// from `objects`, in their holder's turn for the copy ([`Objects::checkpoint`]); every read
    /// that starts there shares the cut (a watch's start, the operators' snapshot). The kept cut is
    /// named by its place with its term, never by a sequence alone: a restore can leave one
    /// sequence over other rows.
    fn rows_at_head(
        &self,
        objects: &Objects<Members>,
        store: &MemoryStore,
    ) -> Arc<StoreCheckpoint> {
        let mut kept = self.rows.lock();
        let head = self.log.head();
        if let Some(cut) = kept.as_ref().filter(|cut| cut.at == head) {
            return Arc::clone(cut);
        }
        let cut = Arc::new(objects.checkpoint(store));
        *kept = Some(Arc::clone(&cut));
        cut
    }

    /// The kept cut where it stands at the log's last watched write, shared with no copy. None
    /// where a write moved the log past it, and where none is kept.
    fn kept_at_head(&self) -> Option<Arc<StoreCheckpoint>> {
        let kept = self.rows.lock();
        let head = self.log.head();
        kept.as_ref().filter(|cut| cut.at == head).cloned()
    }

    /// The earliest place a reader of the log continues from ([`Log::floor`]): a stream names it in
    /// its word to start again.
    fn floor(&self) -> Position {
        self.log.floor()
    }

    /// Whether a standby's log stands behind `place` and may come to hold
    /// it ([`Log::behind`]): a stream that resumes there waits.
    fn behind(&self, place: Position) -> bool {
        self.log.behind(place)
    }

    /// Whether a stream continues from `place` ([`Log::holds`]).
    fn holds(&self, place: Position) -> bool {
        self.log.holds(place)
    }

    /// Whether the log's own line of places passed `place` and retains it
    /// no more ([`Log::passed`]): its watcher followed this history.
    fn passed(&self, place: Position) -> bool {
        self.log.passed(place)
    }

    /// One read of the log for the stream that stands at `after`
    /// ([`Log::read_if_moved`]): at most `at_most` entries into `out`, and
    /// none where the log stands as the read that set `stamp` left it.
    ///
    /// # Errors
    ///
    /// The log holds `after` no more.
    fn read_if_moved(
        &self,
        stamp: &mut ReadStamp,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        self.log.read_if_moved(stamp, after, at_most, out)
    }

    /// Logs a membership entry the wire has no form for, once a replica, by the first stream that
    /// comes to it ([`Asked::tells`]), whatever the count of streams. No watch is told it, so a
    /// watcher's rows miss that write; the store writes none. The mark orders places by term, then
    /// number: an entry of a later term is logged where a restart of the log left its number under
    /// the mark's. An entry under no term after a marked term is not.
    fn untold(&self, entry: &Entry) {
        let Event::Member { change, .. } = &entry.event else {
            return;
        };
        let at = entry.at;
        {
            let mut last = self.unwired.lock();
            if (at.term, at.seq) <= (last.term, last.seq) {
                return;
            }
            *last = at;
        }
        warn!(
            seq = at.seq,
            term = at.term,
            ?change,
            "a membership entry has no wire form: no watch is told it"
        );
    }
}

/// What the feed's task keeps of its looks at an unproven list: the epoch
/// a look found the rows proven at, and when a look first found it.
#[derive(Debug, Default)]
struct Looks(Option<(u64, Instant)>);

impl Looks {
    /// Whether the rows have read proven at one epoch for [`SETTLE`], with this look at `now`.
    /// `proof` is the epoch they read proven at, none where no row stands or one reads pending
    /// ([`MemoryStore::list_proof`]). A moved epoch, or a look that finds no proof, starts the time
    /// again.
    fn settled(&mut self, proof: Option<u64>, now: Instant) -> bool {
        match (proof, self.0) {
            (Some(epoch), Some((seen, since))) if epoch == seen => {
                now.saturating_duration_since(since) >= SETTLE
            }
            (Some(epoch), _) => {
                self.0 = Some((epoch, now));
                false
            }
            (None, _) => {
                self.0 = None;
                false
            }
        }
    }

    /// One look at the list of `store`: the word turns to proven where the rows
    /// are settled at the same recovery epoch. Samples `now` after reading the
    /// proof so any lock wait ahead of `lead_opened` is not credited toward [`SETTLE`].
    fn look(&mut self, store: &MemoryStore, now: impl FnOnce() -> Instant) {
        let proof = store.list_proof();
        let at = now();
        if self.settled(proof, at) && proof.is_some_and(|epoch| store.list_proven_at(epoch)) {
            Self::log_proven(true);
        }
    }

    /// The bound's read at `now`, which every turn of the feed's task
    /// makes whatever woke it: an unproven word whose bound has passed
    /// turns to proven.
    fn bound(store: &MemoryStore, now: Instant) {
        if store.list_bound_passed(now) {
            Self::log_proven(false);
        }
    }

    /// Logs the turn, and which of the two made it: the rows settled, or the bound passed.
    fn log_proven(settled: bool) {
        info!(
            settled,
            "the list of workers is proven: a held watch is told to start again"
        );
    }
}

/// Where a watch starts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Start {
    /// The rows as the log's last watched write left them, then the tail.
    Snapshot,
    /// The tail after the place of the last event the watcher took.
    After(Position),
}

/// The start a request asks for, or the refusal of a field by its name.
pub(crate) fn start(request: &proto::WatchWorkersRequest) -> Result<Start, Status> {
    if request.with_needs {
        return Err(Status::invalid_argument(
            "with_needs: no generation's needs are told by this build",
        ));
    }
    // The list is kept for the stream's life and read at each row: it is
    // held to a row's own bounds before a seat is taken.
    worker_wire::watched(&request.models).map_err(|refused| {
        Status::invalid_argument(format!("{}: {}", refused.path, refused.why))
    })?;
    match (request.resume_seq, request.resume_term) {
        (0, 0) => Ok(Start::Snapshot),
        (0, _) => Err(Status::invalid_argument(
            "resume_term: a term comes with the position it was written under",
        )),
        (seq, term) => Ok(Start::After(Position { seq, term })),
    }
}

/// What a stream reads.
#[derive(Debug)]
pub(crate) struct Source {
    pub(crate) store: Arc<MemoryStore>,
    /// The holder of the replica's worker objects: a watch's first copy
    /// is cut from them.
    pub(crate) objects: Arc<Objects<Members>>,
    pub(crate) feed: Feed,
    pub(crate) fence: Arc<Fence>,
    /// The term this replica leads, if any. A term is told at its start; "leads none" is told again
    /// at every move of the serve, since the word a stream found at its start may be the one before
    /// the lead it was admitted under. A stream under a term ends at "leads none", whatever the
    /// word before it was; every stream ends where the word's teller is gone.
    pub(crate) role: watch::Receiver<Option<u64>>,
    /// The term the watch stands under: its admission's on a replica that led, or the first its
    /// stream found this replica to lead. `None` for a standby's watch until then.
    pub(crate) term: Option<u64>,
    /// Whether this replica follows its leader in sync: what a watch under
    /// no term asks at each step, as its open asked it ([`Follows::at`]).
    pub(crate) follows: Arc<Follows>,
}

impl Source {
    /// Whether the watch stands at this instant, by the fence alone. Under a term it stands while
    /// this replica leads that term: the open was admitted where the store's log led it, and while
    /// the fence holds it no other replica leads a later one, so there is no leader to send a later
    /// term's event or a snapshot's place. Under no term the watch is a standby's and no fence ends
    /// it: its sync does ([`Self::unsynced`]); it takes the term this read finds its replica
    /// leading, since its log goes on under that term, and ends from then as a watch opened under
    /// it does.
    fn stands(&mut self) -> bool {
        let led = self.fence.leader_term(Instant::now());
        match self.term {
            Some(_) => led == self.term,
            None => {
                self.term = led;
                true
            }
        }
    }

    /// The refusal that ends a watch still under no term: none while its replica follows its leader
    /// in sync. It is the open's own test and refusal ([`Follows::at`]), asked behind the fence
    /// ([`Self::stands`]). A watch under a term reads no lag. A change of leader ends a standby's
    /// watch at the step that reads no frame of the new leader; the serve tells the role's word at
    /// the sync's lapse and at each turn of the lag, which wakes a parked stream for that step. A
    /// step between the replica's take and its fence opening ends the watch: the take's write tells
    /// the lag the replica's own take, for which no frame of the last leader counts.
    fn unsynced(&self) -> Option<Status> {
        match self.term {
            Some(_) => None,
            None => self.follows.at(Instant::now()).err(),
        }
    }

    /// The rows a watch starts from: the feed's cut at the log's last
    /// watched write ([`Feed::rows_at_head`]).
    fn rows(&self) -> Arc<StoreCheckpoint> {
        self.feed.rows_at_head(&self.objects, &self.store)
    }
}

type Told = Result<proto::WorkerEvent, Status>;

/// The streams that wait on the log: a slot a stream, which holds its waker while it is parked.
/// The slot of a stream that is gone is the next stream's, so the list is as long as the most
/// watches open at once.
#[derive(Debug, Default)]
struct Parked {
    wakers: Vec<Option<Waker>>,
    free: Vec<usize>,
}

impl Parked {
    /// A slot for one more stream.
    fn slot(&mut self) -> usize {
        self.free.pop().unwrap_or_else(|| {
            self.wakers.push(None);
            self.wakers.len() - 1
        })
    }

    /// Parks `waker` in `slot`, for one wake of the feed's task.
    fn park(&mut self, slot: usize, waker: &Waker) {
        match self.wakers.get_mut(slot) {
            Some(Some(parked)) if parked.will_wake(waker) => {}
            Some(parked) => *parked = Some(waker.clone()),
            None => {}
        }
    }

    /// Gives `slot` back, with whatever it held.
    fn leave(&mut self, slot: usize) {
        if let Some(parked) = self.wakers.get_mut(slot) {
            *parked = None;
        }
        self.free.push(slot);
    }

    /// Takes every parked waker out, into `woken`.
    fn take(&mut self, woken: &mut Vec<Waker>) {
        woken.extend(self.wakers.iter_mut().filter_map(Option::take));
    }
}

/// One stream's slot among a feed's parked streams ([`Feed::slot`]). It is
/// given back once, when the stream that holds it is let go.
#[derive(Debug)]
struct Slot {
    parked: Arc<Mutex<Parked>>,
    at: usize,
}

impl Slot {
    /// Parks `waker` here, for one wake of the feed's task.
    fn park(&self, waker: &Waker) {
        self.parked.lock().park(self.at, waker);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.parked.lock().leave(self.at);
    }
}

/// Where a stream stands.
#[derive(Debug)]
enum At {
    /// Before its first poll: the start its watcher asked for.
    Start(Start),
    /// In the snapshot: the cut, and the first of its rows not told yet.
    Snapshot {
        cut: Arc<StoreCheckpoint>,
        next: usize,
    },
    /// In the tail: the place of the last entry it took out of a read,
    /// and the stamp of its last read of the log.
    Tail(Position, ReadStamp),
    /// Told its last word, or ended with none: the next poll ends it.
    Ended,
}

/// One watcher's stream. It has no task and no queue of its own: the
/// transport polls it, and each poll reads the role's word and the fence,
/// then the stream's place of the log.
#[derive(Debug)]
pub(crate) struct Watching {
    /// The stream's slot among the feed's parked streams. Declared first, so it is given back ahead
    /// of what the stream read: a stream that is going is woken no more.
    slot: Slot,
    source: Source,
    asked: Asked,
    at: At,
    /// One read of the log, and the first of its entries not looked at.
    entries: Vec<Entry>,
    seen: usize,
    /// When the transport took the stream's last event, until the stream
    /// parks: a watcher that takes nothing for [`STALL`] from then is ended.
    handed: Option<time::Instant>,
    /// The watch's seat, given back when the transport lets the stream go.
    _seat: WatchPlace,
}

impl Watching {
    /// Whether the word was told, since the watch's open or the stream's last poll, that this
    /// replica does not lead, or nobody is left to tell it. It ends the stream whatever the word
    /// before it was. A standby's watch (under no term) is told nothing new by it and ends only
    /// where nobody is left to tell it; the word still wakes it, and the step it wakes reads the
    /// sync.
    fn left(&mut self) -> bool {
        match self.source.role.has_changed() {
            Ok(false) => false,
            Ok(true) => {
                self.source.role.borrow_and_update().is_none() && self.source.term.is_some()
            }
            Err(_) => true,
        }
    }

    /// The stream's last word: the next poll ends it.
    fn last(&mut self, word: Told) -> Poll<Option<Told>> {
        self.at = At::Ended;
        Poll::Ready(Some(word))
    }

    /// The word to a watcher that cannot continue from its place.
    fn start_again(&mut self) -> Poll<Option<Told>> {
        let floor = self.source.feed.floor();
        self.last(Ok(worker_wire::start_again(floor)))
    }
}

/// Who reads the rows of one feed and can share its kept cut: each principal that holds a watch
/// open, with how many, and the operators' snapshot calls let in to their turn. A copy of every row
/// is held only while one of them can share it, and the readers let it go themselves: at the last
/// seat given back, and at the last snapshot call out with no watch open. They are built over their
/// feed, so the copy they let go is the one their reads share.
///
/// A peer sets none of three bounds: [`WATCHES_MAX`] watches a principal, the rows it was built for
/// (as many principals watch a replica as may be present at a leader), and the snapshot calls that
/// may wait their turn.
#[derive(Debug)]
pub(crate) struct Readers {
    /// The feed these readers read: its kept cut is theirs to let go.
    feed: Feed,
    /// A principal's open watches, under the key a `Session` seats it by.
    /// No row stands at zero.
    held: Mutex<FxHashMap<GatewayId, usize>>,
    /// The ceiling of rows.
    principals: usize,
    /// The turn of the operators' snapshots: one is taken at a time, and a
    /// call let in is a reader until its place goes back.
    snapshots: SerialTurn,
}

/// One open watch's place in the table, held by its stream and given back when the transport lets
/// the stream go. The last place given back lets the feed's kept cut go. A watcher that takes
/// nothing keeps its stream and seat, so the ceiling of watches bounds what a principal leaves
/// unread.
#[derive(Debug)]
struct WatchPlace {
    readers: Arc<Readers>,
    of: GatewayId,
}

impl Readers {
    /// The readers of `feed`: a table of at most `principals` rows, and a
    /// turn that lets `waiting` snapshot calls wait behind the one taken.
    pub(crate) fn of(feed: Feed, principals: usize, waiting: usize) -> Self {
        Self {
            feed,
            held: Mutex::new(FxHashMap::default()),
            principals,
            snapshots: SerialTurn::new(waiting),
        }
    }

    /// A seat for one more watch of `by`, or the refusal by name. No gauge: the refusal and its log
    /// line are the signal.
    fn seat(self: &Arc<Self>, by: &Principal) -> Result<WatchPlace, Status> {
        let of = by.gateway();
        let mut held = self.held.lock();
        let open = held.get(&of).copied().unwrap_or(0);
        if open >= WATCHES_MAX {
            warn!(
                refused = %by.subject,
                ceiling = WATCHES_MAX,
                "a watch past its principal's ceiling of open watches: refused"
            );
            return Err(Status::resource_exhausted(format!(
                "this principal holds its ceiling of {WATCHES_MAX} open watches: end one, then watch again"
            )));
        }
        if open == 0 && held.len() >= self.principals {
            warn!(
                refused = %by.subject,
                ceiling = self.principals,
                "a watch would make a new row past the ceiling of watching principals: refused"
            );
            return Err(Status::resource_exhausted(format!(
                "this replica holds its ceiling of {} watching principals: watch again later",
                self.principals
            )));
        }
        held.insert(of, open + 1);
        Ok(WatchPlace {
            readers: Arc::clone(self),
            of,
        })
    }

    /// A snapshot call's turn, with its place among the readers: both are
    /// held until what this returns is dropped. None where as many calls
    /// wait as may. The last call out lets the feed's kept cut go where no
    /// watch is open to share it ([`Readers::unshared`]), whether its take
    /// ended or its caller left while it waited.
    pub(crate) async fn snapshot(self: &Arc<Self>) -> Option<impl Send + use<>> {
        let last = Arc::clone(self);
        self.snapshots.take_with(move || last.unshared()).await
    }

    /// The cut a snapshot's take shares, or none where the take reads the rows it may tell and
    /// keeps nothing: the cheapest road that keeps calls that come together at one copy a write. A
    /// cut kept at the log's head is shared with no copy. The feed's cut is taken and kept where
    /// another call is let in or a watch is open (somebody can share it), and for a take of `every`
    /// row: it copies every row anyway, and a call let in while it runs shares the copy.
    pub(crate) fn cut(
        &self,
        every: bool,
        objects: &Objects<Members>,
        store: &MemoryStore,
    ) -> Option<Arc<StoreCheckpoint>> {
        if let Some(cut) = self.feed.kept_at_head() {
            return Some(cut);
        }
        let shared = every || self.snapshots.let_in() > 1 || self.open();
        shared.then(|| self.feed.rows_at_head(objects, store))
    }

    /// Lets the feed's kept cut go where no watch is open: what the last snapshot call out does,
    /// once no other call is let in to share it. The last seat given back does the same
    /// ([`WatchPlace`]). The table's lock is given back first, as there: a watch that opens now
    /// takes a cut of its own at worst.
    fn unshared(&self) {
        if !self.open() {
            self.feed.keep_none();
        }
    }

    /// Whether a watch holds a seat: a reader that can share a kept cut.
    fn open(&self) -> bool {
        !self.held.lock().is_empty()
    }

    /// Whether these are the readers of `feed`: a clone of a feed shares its
    /// kept cut, so a clone of the feed they were built over is theirs too.
    fn are_of(&self, feed: &Feed) -> bool {
        self.feed.shares_with(feed)
    }
}

impl Drop for WatchPlace {
    fn drop(&mut self) {
        let last = {
            let mut held = self.readers.held.lock();
            match held.get_mut(&self.of) {
                Some(open) if *open > 1 => *open -= 1,
                _ => {
                    held.remove(&self.of);
                }
            }
            held.is_empty()
        };
        // The table's lock is given back first: a watch that opens now
        // takes a cut of its own at worst.
        if last {
            self.readers.feed.keep_none();
        }
    }
}

/// Opens the watch `by` asked for: from `start`, of the rows that serve one of `models`, or of
/// every row when none is named. It takes one of the principal's seats among `readers`, or is
/// refused by name. The source must read the feed those readers were built over, or the cut its
/// watch keeps would not be the one its seat lets go: a debug build stops here.
pub(crate) fn open(
    source: Source,
    readers: &Arc<Readers>,
    by: &Principal,
    start: Start,
    models: Vec<String>,
) -> Result<Watching, Status> {
    debug_assert!(
        readers.are_of(&source.feed),
        "a watch's source reads the feed its readers were built over"
    );
    let seat = readers.seat(by)?;
    source
        .feed
        .start(source.role.clone(), Arc::clone(&source.store));
    info!(
        by = %by.subject,
        ?start,
        models = models.len(),
        term = source.term,
        "watch opened"
    );
    let slot = source.feed.slot();
    Ok(Watching {
        source,
        asked: Asked { models },
        at: At::Start(start),
        entries: Vec::new(),
        seen: 0,
        slot,
        handed: None,
        _seat: seat,
    })
}

/// The models a watcher asked for; none is every model.
#[derive(Debug)]
struct Asked {
    models: Vec<String>,
}

impl Asked {
    fn serves(&self, row: &WorkerRow) -> bool {
        serves(&self.models, row)
    }

    /// Whether a watch comes to the write: a row it names serves an asked model (the row the write
    /// left in the table, or the one it took out). A row's models change with its incarnation at
    /// the door, so a row leaves a watcher's models by a replacement, which names both rows. A
    /// membership entry that names no row has no wire form and every watch comes to it: the first
    /// logs it ([`Feed::untold`]). A status entry names no row; it holds the models its row served
    /// at the write, which the same rule reads.
    fn tells(&self, entry: &Entry) -> bool {
        match &entry.event {
            Event::Member { row, left, .. } => {
                (row.is_none() && left.is_none())
                    || [row, left]
                        .into_iter()
                        .flatten()
                        .any(|row| self.serves(row))
            }
            Event::Status { models, .. } => serves_models(&self.models, models),
            Event::Term | Event::Generation { .. } | Event::RateLimits { .. } => false,
        }
    }

    /// The page of `cut` that starts at its row `from`, of the rows that
    /// serve: the page, the row after its last, and whether it ends the
    /// snapshot. An empty fleet is one empty page, which ends it.
    fn page(&self, cut: &StoreCheckpoint, from: usize) -> (Vec<proto::WorkerRow>, usize, bool) {
        // One row more than a page holds: whether a page follows.
        let mut rows = Vec::with_capacity(PAGE + 1);
        let mut after = Vec::with_capacity(PAGE + 1);
        for (index, row) in cut.rows.iter().enumerate().skip(from) {
            if self.serves(row) {
                rows.push(row);
                after.push(index + 1);
                if rows.len() > PAGE {
                    break;
                }
            }
        }
        let page = fill(rows.iter().copied(), worker_wire::row);
        let last = page.len() == rows.len();
        let next = match page.len().checked_sub(1).and_then(|at| after.get(at)) {
            Some(next) if !last => *next,
            _ => cut.rows.len(),
        };
        (page, next, last)
    }
}

/// The page that starts `rows`, each as `told` tells it: at most [`PAGE`]
/// of them while they take at most [`PAGE_BYTES`] on the wire. A page takes
/// its first row whatever it weighs: a row past a page's bytes goes alone.
/// A watch's snapshot and a standby's are paged here alike.
pub(in crate::service::controller) fn fill<'a>(
    rows: impl IntoIterator<Item = &'a WorkerRow>,
    told: impl Fn(&WorkerRow) -> proto::WorkerRow,
) -> Vec<proto::WorkerRow> {
    fill_within(PAGE, rows, told)
}

/// [`fill`] under a count of the caller's: at most `most` of `rows` while
/// they take at most [`PAGE_BYTES`] on the wire, the first whatever it
/// weighs.
pub(in crate::service::controller) fn fill_within<'a>(
    most: usize,
    rows: impl IntoIterator<Item = &'a WorkerRow>,
    told: impl Fn(&WorkerRow) -> proto::WorkerRow,
) -> Vec<proto::WorkerRow> {
    let mut page = Vec::new();
    let mut bytes = 0;
    for row in rows.into_iter().take(most) {
        let told = told(row);
        // A row in a page: its bytes under the page's tag and a length
        // (`WorkerSnapshot.workers`, `ReplicationSnapshot.workers`,
        // `Snapshot.workers`: a tag of one byte each).
        let framed = message::encoded_len(1, &told);
        if !page.is_empty() && bytes + framed > PAGE_BYTES {
            break;
        }
        bytes += framed;
        page.push(told);
    }
    page
}

impl Watching {
    /// Steps at `now` until the stream has something for its watcher: each step reads the watcher's
    /// bound, the role's word and the fence, a standby's sync, then the stream's place. `Pending`,
    /// with no waker parked here ([`Watching::park`]), where the log holds nothing for the stream,
    /// where a standby's log has not come to the place its watcher resumes from, and where a leader
    /// holds a watcher of another run for its unproven list.
    fn step(&mut self, now: time::Instant) -> Poll<Option<Told>> {
        loop {
            if matches!(self.at, At::Ended) {
                return Poll::Ready(None);
            }
            // The transport took an event and did not come back for the next: its watcher takes
            // nothing. The stream ends with no error, and the watcher resumes after the last event
            // it took.
            if self
                .handed
                .is_some_and(|handed| now.duration_since(handed) >= STALL)
            {
                self.at = At::Ended;
                return Poll::Ready(None);
            }
            // The word that this replica does not lead ends the stream whatever the fence reads
            // now: a leader that leaves says so before its fence closes. A standby's watch (no
            // term) ends here only where nobody is left to tell its replica's role: the serve is
            // over.
            if self.left() || !self.source.stands() {
                let why = match self.source.term {
                    Some(_) => WATCH_LEAD_LOST,
                    None => "this replica is stopping",
                };
                return self.last(Err(Status::aborted(why)));
            }
            // A watch still under no term stands while its replica follows its leader in sync, read
            // behind the fence. Where the sync is gone the stream ends as a refused open is
            // answered.
            if let Some(refused) = self.source.unsynced() {
                return self.last(Err(refused));
            }
            match &mut self.at {
                At::Ended => return Poll::Ready(None),
                At::Start(Start::After(place)) => {
                    let place = *place;
                    let feed = &self.source.feed;
                    // A standby's log is its leader's as far as its applier
                    // landed it. A place it may yet come to holds the
                    // stream here until it does. A replica that leads reads
                    // its own history: a place past its head is another's.
                    if self.source.term.is_none() && feed.behind(place) {
                        return Poll::Pending;
                    }
                    if !feed.holds(place) {
                        // A leader whose list is unproven holds the stream here, as a standby does
                        // above, where the place is another run's: its watcher holds that run's
                        // proven list. A place this log's own line passed is a watcher of this run
                        // that fell behind the ring: it starts again as ever. The feed's task wakes
                        // a held stream where the word turns, and it is told to start again there.
                        // No bound of the watcher runs meanwhile: it was handed nothing. One line
                        // says the first watch held so, which is where the leader stops deciding.
                        let another = self.source.term.is_some() && !feed.passed(place);
                        let (store, now) = (&self.source.store, now.into_std());
                        let first = !store.decides_nothing(now);
                        if another && store.holds_watch(now) {
                            if first {
                                info!(
                                    "a watch that resumed from another run's place is held: the list of workers is unproven, and this leader decides nothing until it is proven"
                                );
                            }
                            return Poll::Pending;
                        }
                        return self.start_again();
                    }
                    self.at = At::Tail(place, ReadStamp::default());
                }
                At::Start(Start::Snapshot) => {
                    self.at = At::Snapshot {
                        cut: self.source.rows(),
                        next: 0,
                    };
                }
                At::Snapshot { cut, next } => {
                    let (page, reached, last) = self.asked.page(cut, *next);
                    let (at, epoch) = (cut.at, cut.epoch);
                    if last {
                        self.at = At::Tail(at, ReadStamp::default());
                    } else {
                        *next = reached;
                    }
                    return Poll::Ready(Some(Ok(worker_wire::page(page, last, at, epoch))));
                }
                At::Tail(place, stamp) => {
                    while let Some(entry) = self.entries.get(self.seen) {
                        self.seen += 1;
                        *place = entry.at;
                        if !self.asked.tells(entry) {
                            continue;
                        }
                        let Some(told) = worker_wire::member(entry) else {
                            self.source.feed.untold(entry);
                            continue;
                        };
                        return Poll::Ready(Some(Ok(told)));
                    }
                    self.seen = 0;
                    // A stream comes back to the log after each event and after each park. Where
                    // the log stands as its last read left it, the read takes nothing and no lock.
                    let feed = &self.source.feed;
                    if feed
                        .read_if_moved(stamp, *place, HELD, &mut self.entries)
                        .is_err()
                    {
                        return self.start_again();
                    }
                    if self.entries.is_empty() {
                        return Poll::Pending;
                    }
                    // The log moved past the kept cut's place: no watch
                    // that starts now shares it.
                    self.source.feed.let_go();
                }
            }
        }
    }
}

impl Stream for Watching {
    type Item = Told;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let now = time::Instant::now();
        match this.step(now) {
            Poll::Ready(told) => this.hand(told, now),
            Poll::Pending => this.park(cx.waker(), now),
        }
    }
}

impl Watching {
    /// Parks the stream's waker with the feed, then steps once more. A
    /// write that landed or a word that was told between the stream's last
    /// read and its park is found by that step, whether the feed's task
    /// took the parked wakers before the park or after it.
    fn park(&mut self, waker: &Waker, now: time::Instant) -> Poll<Option<Told>> {
        self.slot.park(waker);
        match self.step(now) {
            Poll::Ready(told) => self.hand(told, now),
            Poll::Pending => {
                self.handed = None;
                Poll::Pending
            }
        }
    }

    /// Hands the watcher `told`. An event starts the watcher's bound: the
    /// transport comes back for the next within [`STALL`], or the stream
    /// ends.
    fn hand(&mut self, told: Option<Told>, now: time::Instant) -> Poll<Option<Told>> {
        self.handed = matches!(told, Some(Ok(_))).then_some(now);
        Poll::Ready(told)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/watch_workers/tests.rs"]
pub(crate) mod tests;
