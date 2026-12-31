//! `WatchWorkers`: a watcher gets the rows as one write of the log left them, then every event
//! after it in log order, or is told to start again: never a gap, never a replay.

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
        elector::{Fence, Take},
        proto,
        protocol::WATCH_LEAD_LOST,
        replication::{Entry, Event, Log, LogPositionLost, ReadStamp},
    },
    store::{GatewayId, MemoryStore, Position, StoreCheckpoint, WorkerRow},
    worker_host::{Members, Objects},
};

const PAGE: usize = 128;

const HELD: usize = 64;

/// Read when the transport next polls the stream; no timer runs.
const STALL: Duration = Duration::from_secs(30);

/// The leader has no word of registrations still to come, so the list is read as whole once no row
/// and no status was written for this long.
const SETTLE: Duration = Duration::from_secs(5);

const LOOK: Duration = Duration::from_secs(1);

pub(crate) const WATCHES_MAX: usize = 4;
type KeptCut = (u64, Arc<StoreCheckpoint>);

#[derive(Clone, Debug)]
pub(crate) struct Feed {
    log: Arc<Log>,
    /// Wakes the feed's one task: once per watched write, issued after the store let its locks go.
    landed: Arc<Notify>,
    moved: Arc<watch::Sender<()>>,
    parked: Arc<Mutex<Parked>>,
    teller: Arc<Mutex<JoinSet<()>>>,
    unwired: Arc<Mutex<Position>>,
    rows: Arc<Mutex<Option<KeptCut>>>,
}

impl Feed {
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

    pub(crate) fn moved(&self) -> watch::Receiver<()> {
        self.moved.subscribe()
    }

    pub(in crate::service::controller) fn start(
        &self,
        mut role: watch::Receiver<Option<u64>>,
        store: Arc<MemoryStore>,
    ) {
        let mut teller = self.teller.lock();
        // The set keeps a task that ended until it is joined, so those are taken out first.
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
            let now = || time::Instant::now().into_std();
            loop {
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

    fn slot(&self) -> Slot {
        let parked = Arc::clone(&self.parked);
        let at = parked.lock().slot();
        Slot { parked, at }
    }

    /// The lock is tried, never waited on, so a tail parks no runtime thread behind a copy of the
    /// rows; a stale cut it leaves goes at the next write or with the last seat.
    fn let_go(&self) {
        let Some(mut kept) = self.rows.try_lock() else {
            return;
        };
        let head = self.log.head_and_restarts();
        if kept.as_ref().is_some_and(|(r, c)| (c.at, *r) != head) {
            *kept = None;
        }
    }

    fn keep_none(&self) {
        *self.rows.lock() = None;
    }

    fn shares_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.rows, &other.rows)
    }

    /// The kept cut is named by its place with its term, never by a sequence alone: a restore can
    /// leave one sequence over other rows.
    fn rows_at_head(
        &self,
        objects: &Objects<Members>,
        store: &MemoryStore,
    ) -> (u64, Arc<StoreCheckpoint>) {
        let mut kept = self.rows.lock();
        let head = self.log.head_and_restarts();
        if let Some((restarts, cut)) = kept.as_ref().filter(|(r, cut)| (cut.at, *r) == head) {
            return (*restarts, Arc::clone(cut));
        }
        let cut = self.log.cut_at(|| objects.checkpoint(store));
        *kept = Some((cut.0, Arc::clone(&cut.1)));
        cut
    }

    fn kept_at_head(&self) -> Option<Arc<StoreCheckpoint>> {
        let kept = self.rows.lock();
        let (r, c) = kept.as_ref()?;
        ((c.at, *r) == self.log.head_and_restarts()).then(|| Arc::clone(c))
    }

    fn floor(&self) -> Position {
        self.log.floor()
    }

    fn behind(&self, place: Position, by: Option<&Take>) -> bool {
        self.log.behind(place, by)
    }

    fn holds(&self, place: Position, by: Option<&Take>) -> bool {
        self.log.holds_of(place, by)
    }

    fn passed(&self, place: Position) -> bool {
        self.log.passed(place)
    }

    fn read_if_moved(
        &self,
        stamp: &mut ReadStamp,
        after: Position,
        at_most: usize,
        out: &mut Vec<Entry>,
    ) -> Result<(), LogPositionLost> {
        self.log.read_if_moved(stamp, after, at_most, out)
    }

    /// The mark orders places by term, then number: an entry of a later term is logged where a log
    /// restart left its number under the mark's.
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

#[derive(Debug, Default)]
struct Looks(Option<(u64, Instant)>);

impl Looks {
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

    /// Samples `now` after reading the proof so any lock wait ahead of `lead_opened` is not
    /// credited toward [`SETTLE`].
    fn look(&mut self, store: &MemoryStore, now: impl FnOnce() -> Instant) {
        let proof = store.list_proof();
        let at = now();
        if self.settled(proof, at) && proof.is_some_and(|epoch| store.list_proven_at(epoch)) {
            Self::log_proven(true);
        }
    }

    fn bound(store: &MemoryStore, now: Instant) {
        if store.list_bound_passed(now) {
            Self::log_proven(false);
        }
    }

    fn log_proven(settled: bool) {
        info!(
            settled,
            "the list of workers is proven: a held watch is told to start again"
        );
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Start {
    Snapshot,
    After(Position),
}

pub(crate) fn start(request: &proto::WatchWorkersRequest) -> Result<Start, Status> {
    if request.with_needs {
        return Err(Status::invalid_argument(
            "with_needs: no generation's needs are told by this build",
        ));
    }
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

#[derive(Debug)]
pub(crate) struct Source {
    pub(crate) store: Arc<MemoryStore>,
    pub(crate) objects: Arc<Objects<Members>>,
    pub(crate) feed: Feed,
    pub(crate) fence: Arc<Fence>,
    pub(crate) role: watch::Receiver<Option<u64>>,
    pub(crate) term: Option<u64>,
    pub(crate) follows: Arc<Follows>,
}

impl Source {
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

    fn unsynced(&self) -> Option<Status> {
        match self.term {
            Some(_) => None,
            None => self.follows.at(Instant::now()).err(),
        }
    }

    fn rows(&self) -> KeptCut {
        self.feed.rows_at_head(&self.objects, &self.store)
    }
}

type Told = Result<proto::WorkerEvent, Status>;

#[derive(Debug, Default)]
struct Parked {
    wakers: Vec<Option<Waker>>,
    free: Vec<usize>,
}

impl Parked {
    fn slot(&mut self) -> usize {
        self.free.pop().unwrap_or_else(|| {
            self.wakers.push(None);
            self.wakers.len() - 1
        })
    }

    fn park(&mut self, slot: usize, waker: &Waker) {
        match self.wakers.get_mut(slot) {
            Some(Some(parked)) if parked.will_wake(waker) => {}
            Some(parked) => *parked = Some(waker.clone()),
            None => {}
        }
    }

    fn leave(&mut self, slot: usize) {
        if let Some(parked) = self.wakers.get_mut(slot) {
            *parked = None;
        }
        self.free.push(slot);
    }

    fn take(&mut self, woken: &mut Vec<Waker>) {
        woken.extend(self.wakers.iter_mut().filter_map(Option::take));
    }
}

#[derive(Debug)]
struct Slot {
    parked: Arc<Mutex<Parked>>,
    at: usize,
}

impl Slot {
    fn park(&self, waker: &Waker) {
        self.parked.lock().park(self.at, waker);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.parked.lock().leave(self.at);
    }
}

#[derive(Debug)]
enum At {
    Start(Start),
    Snapshot {
        cut: Arc<StoreCheckpoint>,
        next: usize,
    },
    Tail(Position, ReadStamp),
    Ended,
}

#[derive(Debug)]
pub(crate) struct Watching {
    /// The stream's slot among the feed's parked streams. Declared first, so it is given back ahead
    /// of what the stream read: a stream that is going is woken no more.
    slot: Slot,
    source: Source,
    asked: Asked,
    at: At,
    /// The take its watcher states for the place it resumes from.
    by: Option<Take>,
    restarts: u64,
    entries: Vec<Entry>,
    seen: usize,
    handed: Option<time::Instant>,
    _seat: WatchPlace,
}

impl Watching {
    /// Ahead of the stream's first step.
    pub(crate) fn resumed_by(mut self, asked: &proto::WatchWorkersRequest) -> Self {
        let by = asked.resume_acquired_by.clone();
        let by = Take::stated(by, asked.resume_acquired_at_micros, asked.resume_term);
        self.by = by.map(|(take, _)| take);
        self
    }

    fn left(&mut self) -> bool {
        match self.source.role.has_changed() {
            Ok(false) => false,
            Ok(true) => {
                self.source.role.borrow_and_update().is_none() && self.source.term.is_some()
            }
            Err(_) => true,
        }
    }

    fn last(&mut self, word: Told) -> Poll<Option<Told>> {
        self.at = At::Ended;
        Poll::Ready(Some(word))
    }

    fn start_again(&mut self) -> Poll<Option<Told>> {
        let floor = self.source.feed.floor();
        self.last(Ok(worker_wire::start_again(floor)))
    }

    pub(crate) fn caught_up(&self) -> bool {
        let At::Start(Start::After(place)) = self.at else {
            return false;
        };
        let role_left = match self.source.role.has_changed() {
            Ok(false) => false,
            Ok(true) => self.source.role.borrow().is_none() && self.source.term.is_some(),
            Err(_) => true,
        };
        if role_left
            || self
                .source
                .term
                .is_some_and(|term| self.source.fence.leader_term(Instant::now()) != Some(term))
            || self.source.unsynced().is_some()
            || !self.source.feed.holds(place, self.by.as_ref())
        {
            return false;
        }
        let mut cursor = place;
        let mut stamp = Log::stamp_at(self.restarts);
        let mut entries = Vec::new();
        loop {
            if self
                .source
                .feed
                .read_if_moved(&mut stamp, cursor, HELD, &mut entries)
                .is_err()
            {
                return false;
            }
            if entries.is_empty() {
                return true;
            }
            for entry in &entries {
                cursor = entry.at;
                if self.asked.tells(entry) && worker_wire::member(entry).is_some() {
                    return false;
                }
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Readers {
    feed: Feed,
    held: Mutex<FxHashMap<GatewayId, usize>>,
    principals: usize,
    snapshots: SerialTurn,
}

#[derive(Debug)]
struct WatchPlace {
    readers: Arc<Readers>,
    of: GatewayId,
}

impl Readers {
    pub(crate) fn of(feed: Feed, principals: usize, waiting: usize) -> Self {
        Self {
            feed,
            held: Mutex::new(FxHashMap::default()),
            principals,
            snapshots: SerialTurn::new(waiting),
        }
    }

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

    /// The turn is held until the returned value drops; `None` where as many calls wait as may.
    pub(crate) async fn snapshot(self: &Arc<Self>) -> Option<impl Send + use<>> {
        let last = Arc::clone(self);
        self.snapshots.take_with(move || last.unshared()).await
    }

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
        shared.then(|| self.feed.rows_at_head(objects, store).1)
    }

    /// The table's lock is given back first: a watch that opens now takes a cut of its own at
    /// worst.
    fn unshared(&self) {
        if !self.open() {
            self.feed.keep_none();
        }
    }

    fn open(&self) -> bool {
        !self.held.lock().is_empty()
    }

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

/// `source` must read the feed `readers` was built over, or the cut its watch keeps is not the one
/// its seat lets go.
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
        restarts: source.feed.log.head_and_restarts().1,
        source,
        asked: Asked { models },
        at: At::Start(start),
        by: None,
        entries: Vec::new(),
        seen: 0,
        slot,
        handed: None,
        _seat: seat,
    })
}

#[derive(Debug)]
struct Asked {
    models: Vec<String>,
}

impl Asked {
    fn serves(&self, row: &WorkerRow) -> bool {
        serves(&self.models, row)
    }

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

pub(in crate::service::controller) fn fill<'a>(
    rows: impl IntoIterator<Item = &'a WorkerRow>,
    told: impl Fn(&WorkerRow) -> proto::WorkerRow,
) -> Vec<proto::WorkerRow> {
    fill_within(PAGE, rows, told)
}

pub(in crate::service::controller) fn fill_within<'a>(
    most: usize,
    rows: impl IntoIterator<Item = &'a WorkerRow>,
    told: impl Fn(&WorkerRow) -> proto::WorkerRow,
) -> Vec<proto::WorkerRow> {
    let mut page = Vec::new();
    let mut bytes = 0;
    for row in rows.into_iter().take(most) {
        let told = told(row);
        // Each row is framed under a one-byte tag and a length (`WorkerSnapshot.workers`,
        // `ReplicationSnapshot.workers`, `Snapshot.workers`).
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
    fn step(&mut self, now: time::Instant) -> Poll<Option<Told>> {
        loop {
            if matches!(self.at, At::Ended) {
                return Poll::Ready(None);
            }
            if self
                .handed
                .is_some_and(|handed| now.duration_since(handed) >= STALL)
            {
                self.at = At::Ended;
                return Poll::Ready(None);
            }
            // The word that this replica does not lead ends the stream whatever the fence reads: a
            // leader that leaves says so before its fence closes.
            if self.left() || !self.source.stands() {
                let why = match self.source.term {
                    Some(_) => WATCH_LEAD_LOST,
                    None => "this replica is stopping",
                };
                return self.last(Err(Status::aborted(why)));
            }
            if let Some(refused) = self.source.unsynced() {
                return self.last(Err(refused));
            }
            match &mut self.at {
                At::Ended => return Poll::Ready(None),
                At::Start(Start::After(place)) => {
                    let place = *place;
                    let feed = &self.source.feed;
                    let by = self.by.as_ref();
                    if self.source.term.is_none() && feed.behind(place, by) {
                        return Poll::Pending;
                    }
                    if !feed.holds(place, by) {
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
                    self.at = At::Tail(place, Log::stamp_at(self.restarts));
                }
                At::Start(Start::Snapshot) => {
                    let (restarts, cut) = self.source.rows();
                    self.restarts = restarts;
                    self.at = At::Snapshot { cut, next: 0 };
                }
                At::Snapshot { cut, next } => {
                    let (page, reached, last) = self.asked.page(cut, *next);
                    let (at, epoch) = (cut.at, cut.epoch);
                    if last {
                        self.at = At::Tail(at, Log::stamp_at(self.restarts));
                    } else {
                        *next = reached;
                    }
                    return Poll::Ready(Some(Ok(worker_wire::page(page, last, at, epoch))));
                }
                At::Tail(place, stamp) => {
                    while let Some(entry) = self.entries.get(self.seen) {
                        if self.source.feed.log.head_and_restarts().1 != self.restarts {
                            return self.start_again();
                        }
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
    /// Parks first, then steps once more, so a write or word between the last read and the park is
    /// found whether the feed's task took the wakers before or after it.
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

    fn hand(&mut self, mut told: Option<Told>, now: time::Instant) -> Poll<Option<Told>> {
        if let Some(Ok(event)) = &mut told {
            match self.source.feed.log.writer(self.restarts, event.term, None) {
                Some(take) => worker_wire::stamp(event, take.as_ref()),
                None if matches!(self.at, At::Ended) => {}
                None => {
                    self.at = At::Ended;
                    told = Some(Ok(worker_wire::start_again(self.source.feed.floor())));
                }
            }
        }
        self.handed = matches!(told, Some(Ok(_))).then_some(now);
        Poll::Ready(told)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/watch_workers/tests.rs"]
pub(crate) mod tests;
