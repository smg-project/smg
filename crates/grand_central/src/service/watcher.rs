//! A gateway's side of `WatchWorkers`: a store and its host's worker objects that follow a
//! controller's watch.

use std::{
    future::Future,
    mem,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::circuit_breaker::CircuitState,
    identity::basic::{BasicWorker, Worker},
    registry::Generation,
};

use crate::{
    engine::view::{fingerprint, WorkerId},
    service::{
        client::{self, Client, Link, Watch},
        proto::{self, gateway_veto, worker_event::Event},
        protocol::told_rows::{self, Refused},
    },
    store::{MembershipChange, MemoryStore, Position, StoreCheckpoint, WorkerRow},
    worker_host::Objects,
};

/// Why a watcher lost its place in the watch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum WatchPositionLost {
    Required,
    Unread {
        path: &'static str,
        why: &'static str,
    },
    Order,
    Apart,
}

#[derive(Debug)]
struct Staged {
    at: Position,
    epoch: u64,
    rows: Vec<WorkerRow>,
}

#[derive(Debug)]
enum Stands {
    Nowhere,
    Inside(Staged),
    At(Position),
    LetGo,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Wrote {
    Nothing,
    Row(WorkerId),
    Every,
}

impl Wrote {
    fn names(self, row: WorkerId) -> bool {
        match self {
            Self::Nothing => false,
            Self::Row(wrote) => wrote == row,
            Self::Every => true,
        }
    }

    fn of(change: &MembershipChange) -> Self {
        match *change {
            MembershipChange::Registered { id }
            | MembershipChange::Replaced { new: id, .. }
            | MembershipChange::StatusChanged { id, .. }
            | MembershipChange::Relabelled { id }
            | MembershipChange::Resized { id } => Self::Row(id),
            MembershipChange::Removed { .. } => Self::Nothing,
        }
    }
}

/// False for an object that is not a [`BasicWorker`]: it states no breaker, and the crate says no
/// veto of it.
fn lets_through(worker: &dyn Worker) -> bool {
    let object = worker.as_any().downcast_ref::<BasicWorker>();
    object.is_some_and(|object| {
        !matches!(
            object.circuit_breaker.load().peek_state(),
            CircuitState::Open
        )
    })
}

/// One store and its host's worker objects, written as a controller's watch tells them.
#[derive(Debug)]
pub struct Watcher<G> {
    store: Arc<MemoryStore>,
    objects: Arc<Objects<G>>,
    stands: Stands,
    /// Acquire stamp and holder of the take that wrote the last event taken.
    writer: (u64, String),
    snapshots: u64,
}

/// One stream of the watch as its watcher follows it, writing each event into the watcher's store.
#[derive(Debug)]
pub struct WatchStream<'w, G> {
    watcher: &'w mut Watcher<G>,
    watch: Watch,
}

/// Why a stream is followed no further.
#[derive(Debug)]
#[non_exhaustive]
pub enum WatchStreamEnd {
    Lost(WatchPositionLost),
    Client(client::Error),
}

impl<G: Generation> WatchStream<'_, G> {
    /// `Ok(true)`: an event was taken. `Ok(false)`: the controller ended the stream with no error,
    /// and the place stands; the wait has no bound.
    pub async fn next(&mut self) -> Result<bool, WatchStreamEnd> {
        match self.watch.next().await {
            Ok(Some(event)) => self
                .watcher
                .take(&event, Instant::now())
                .map(|()| true)
                .map_err(WatchStreamEnd::Lost),
            Ok(None) => Ok(false),
            Err(error) => Err(WatchStreamEnd::Client(error)),
        }
    }

    pub(crate) async fn next_lifting(&mut self, link: &Link) -> Result<bool, WatchStreamEnd> {
        match self.watch.next().await {
            Ok(Some(event)) => {
                let laid = self.watcher.lay(&event, Instant::now());
                let wrote = laid.map_err(WatchStreamEnd::Lost)?;
                self.watcher.key(link, &event, wrote);
                self.watcher.lift(link, wrote);
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(error) => Err(WatchStreamEnd::Client(error)),
        }
    }

    /// The watcher that follows the stream.
    #[must_use]
    pub fn watcher(&self) -> &Watcher<G> {
        self.watcher
    }
}

fn unread(refused: Refused) -> WatchPositionLost {
    WatchPositionLost::Unread {
        path: refused.path,
        why: refused.why,
    }
}

impl<G: Generation> Watcher<G> {
    /// Use a store with no journal, since watch places can skip; a journaled store takes a snapshot
    /// only at a place its journal accepts ([`WatchPositionLost::Apart`] otherwise).
    #[must_use]
    pub fn new(store: Arc<MemoryStore>, objects: Arc<Objects<G>>) -> Self {
        objects.follow_overload();
        Self {
            store,
            objects,
            stands: Stands::Nowhere,
            writer: Default::default(),
            snapshots: 0,
        }
    }

    pub(crate) fn pause_overload(&self) {
        self.objects.pause_followed_overload();
    }

    /// The store the watcher writes.
    #[must_use]
    pub fn store(&self) -> &Arc<MemoryStore> {
        &self.store
    }

    /// The holder of the worker objects the watcher lays.
    #[must_use]
    pub fn objects(&self) -> &Arc<Objects<G>> {
        &self.objects
    }

    /// The place of the last event taken: none before a snapshot's last page, and after a lost
    /// place.
    #[must_use]
    pub fn at(&self) -> Option<Position> {
        match self.stands {
            Stands::At(at) => Some(at),
            Stands::Nowhere | Stands::Inside(_) | Stands::LetGo => None,
        }
    }

    /// The count of snapshots applied so far; a stream opened while the watcher holds a place is
    /// told the tail alone and adds none.
    #[must_use]
    pub fn snapshots(&self) -> u64 {
        self.snapshots
    }

    /// Opens the watch's next stream on `client` and follows it: the tail after the last event
    /// taken, or a snapshot first where the watcher holds no place.
    pub async fn open(&mut self, client: &mut Client) -> Result<WatchStream<'_, G>, client::Error> {
        self.open_with(move |request| client.watch_workers(request))
            .await
    }

    /// The holder learns its host's gateway only from the link's welcome, so open behind a
    /// session's welcome; otherwise every row of the stream gets its object.
    pub async fn open_on(&mut self, link: &Link) -> Result<WatchStream<'_, G>, client::Error> {
        if let Some(own) = link.gateway() {
            self.objects.follow_as(own);
        }
        self.open_with(|request| link.watch_workers(request)).await
    }

    async fn open_with<F: Future<Output = Result<Watch, client::Error>>>(
        &mut self,
        open: impl FnOnce(proto::WatchWorkersRequest) -> F,
    ) -> Result<WatchStream<'_, G>, client::Error> {
        let watch = open(self.request()).await?;
        if watch.caught_up() && self.at().is_some() {
            self.objects.resume_followed_overload(&self.store);
        }
        Ok(WatchStream {
            watcher: self,
            watch,
        })
    }

    fn request(&mut self) -> proto::WatchWorkersRequest {
        let at = self.at().unwrap_or_default();
        if !matches!(self.stands, Stands::At(_)) {
            self.stands = Stands::Nowhere;
            self.writer = Default::default();
        }
        let (stamp, holder) = self.writer.clone();
        proto::WatchWorkersRequest {
            // Every model: a watch that names some is told some changes only, and a followed
            // write takes the next epoch alone.
            models: Vec::new(),
            resume_seq: at.seq,
            with_needs: false,
            resume_term: at.term,
            resume_acquired_at_micros: stamp,
            resume_acquired_by: holder,
        }
    }

    fn take(&mut self, told: &proto::WorkerEvent, now: Instant) -> Result<(), WatchPositionLost> {
        self.lay(told, now).map(|_| ())
    }

    fn lay(&mut self, told: &proto::WorkerEvent, now: Instant) -> Result<Wrote, WatchPositionLost> {
        let taken = self.taken(told, now);
        if taken.is_err() {
            self.stands = Stands::LetGo;
            self.writer = Default::default();
        } else if matches!(self.stands, Stands::At(_)) {
            if told.acquired_at_micros != 0 && !told.acquired_by.is_empty() {
                self.writer.0 = told.acquired_at_micros;
                self.writer.1.clone_from(&told.acquired_by);
            } else {
                self.writer = Default::default();
            }
        }
        taken
    }

    fn key(&self, link: &Link, told: &proto::WorkerEvent, wrote: Wrote) {
        let keyed = |row: &proto::WorkerRow| {
            let key = fingerprint(row.registration_key.as_bytes());
            (WorkerId(row.id), key)
        };
        match told.event.as_ref() {
            Some(Event::Snapshot(_)) if wrote == Wrote::Every => link.key_rows(self.store.keyed()),
            Some(Event::Registered(row)) => link.key_row(None, Some(keyed(row))),
            Some(Event::Replaced(replaced)) => {
                let left = replaced.old.as_ref().map(|old| WorkerId(old.id));
                link.key_row(left, replaced.new.as_ref().map(keyed));
            }
            Some(Event::Removed(removed)) => link.key_row(Some(WorkerId(removed.worker_id)), None),
            _ => {}
        }
    }

    /// The registry puts an open breaker on trial when its status turns ready, ahead of the veto's
    /// window, so the lift follows the breaker, not the status.
    fn lift(&self, link: &Link, wrote: Wrote) {
        if wrote == Wrote::Nothing || !link.says_breaker_vetoes() {
            return;
        }
        for row in link.breaker_vetoes() {
            let through = |object: Arc<dyn Worker>| lets_through(object.as_ref());
            if wrote.names(row) && self.objects.object_of(row).is_some_and(through) {
                // A lift is never refused: the kind is named.
                let _ = link.veto(row, gateway_veto::Kind::Breaker, Duration::ZERO);
            }
        }
    }

    fn taken(
        &mut self,
        told: &proto::WorkerEvent,
        now: Instant,
    ) -> Result<Wrote, WatchPositionLost> {
        let at = Position {
            seq: told.seq,
            term: told.term,
        };
        match told.event.as_ref() {
            Some(Event::Snapshot(page)) => self.page(at, told.membership_epoch, page, now),
            Some(Event::SnapshotRequired(_)) => Err(WatchPositionLost::Required),
            Some(event) => {
                let Stands::At(held) = self.stands else {
                    return Err(WatchPositionLost::Order);
                };
                if at.seq <= held.seq || at.term < held.term {
                    return Err(WatchPositionLost::Order);
                }
                let wrote = if matches!(event, Event::Needs(_)) {
                    self.objects.resume_followed_overload(&self.store);
                    Wrote::Nothing
                } else {
                    let (epoch, change, row) =
                        told_rows::followed_change(told, now).map_err(unread)?;
                    let wrote = Wrote::of(&change);
                    // A change that does not fit writes nothing, and one at the epoch the store
                    // held moves none: the holder says whether the store took it.
                    if !self.objects.follow_at(&self.store, at, epoch, change, row) {
                        return Err(WatchPositionLost::Apart);
                    }
                    wrote
                };
                self.stands = Stands::At(at);
                Ok(wrote)
            }
            None => Err(WatchPositionLost::Unread {
                path: "event",
                why: "an event this build does not know",
            }),
        }
    }

    fn page(
        &mut self,
        at: Position,
        epoch: u64,
        page: &proto::WorkerSnapshot,
        now: Instant,
    ) -> Result<Wrote, WatchPositionLost> {
        // A page at a place held is out of order: a resumed stream is told the tail or the
        // controller's word, and no page follows the tail.
        let mut staged = match mem::replace(&mut self.stands, Stands::Nowhere) {
            Stands::Inside(staged) if staged.at == at && staged.epoch == epoch => staged,
            Stands::Inside(_) | Stands::At(_) | Stands::LetGo => {
                return Err(WatchPositionLost::Order)
            }
            Stands::Nowhere => Staged {
                at,
                epoch,
                rows: Vec::new(),
            },
        };
        for row in &page.workers {
            staged
                .rows
                .push(told_rows::followed_row(row, now).map_err(unread)?);
        }
        if !page.last {
            self.stands = Stands::Inside(staged);
            return Ok(Wrote::Nothing);
        }
        let cut = StoreCheckpoint {
            at,
            epoch,
            rows: staged.rows,
        };
        if !self.objects.watch_from(&self.store, cut) {
            return Err(WatchPositionLost::Apart);
        }
        self.snapshots += 1;
        self.stands = Stands::At(at);
        Ok(Wrote::Every)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/service/watcher/tests.rs"]
mod tests;
