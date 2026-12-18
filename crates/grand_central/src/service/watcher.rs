//! A gateway's side of `WatchWorkers`: a store and its host's worker objects
//! that follow a controller's watch and keep what it last told.
//!
//! A [`Watcher`] applies a snapshot's rows at its last page
//! ([`MemoryStore::watch_from`]): the store keeps its leases and session pins,
//! and workers still present keep their gateway vetoes. Each later membership
//! or status event lands as a standby's does ([`MemoryStore::follow`]). A row
//! holds the controller's id and revision; the store's epoch is the
//! controller's. The next stream goes on after the last event taken.
//!
//! Every write goes through the holder of the worker objects ([`Objects`]), so
//! a row's object stands when the event that told it returns. The exception:
//! once a link's welcome names the host's gateway ([`Watcher::open_on`]), a row
//! naming another gateway as its dialer is kept with no object in the registry.
//!
//! [`WatchStream`] borrows the watcher, one stream at a time: snapshot pages
//! carry no page number, so a page of a stream let go would read as a first.
//! The request names every model: a followed write takes the next epoch alone,
//! and a watch that names models is told some changes only. Watch places can
//! skip, so the store holds no journal; the place is the watcher's own.
//!
//! The watcher loses its place ([`WatchPositionLost`]) on `SnapshotRequired`,
//! an event the wire's conversion refuses, one out of order, or one that does
//! not land where the store stands. It takes nothing more of that stream; the
//! next starts from a snapshot, and what the store held stands until its last
//! page.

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
    /// The controller's word: the watch cannot go on from the place asked.
    Required,
    /// A field the wire's conversion refuses.
    Unread {
        /// The field's path in the event.
        path: &'static str,
        /// Why it is refused.
        why: &'static str,
    },
    /// A page of another snapshot or at a place held; a tail event where a page
    /// is due or not past the last place; a page or change of a stream that
    /// lost the place.
    Order,
    /// The event did not land: the store does not stand where the
    /// controller's stood before it.
    Apart,
}

/// The snapshot whose pages are arriving: its place, its epoch and the rows
/// told so far.
#[derive(Debug)]
struct Staged {
    at: Position,
    epoch: u64,
    rows: Vec<WorkerRow>,
}

/// Where a watcher stands in the stream it reads.
#[derive(Debug)]
enum Stands {
    /// Nowhere: a snapshot's first page is due.
    Nowhere,
    /// Inside a snapshot, with its pages so far.
    Inside(Staged),
    /// At the place of the last event taken.
    At(Position),
    /// The stream lost the place: nothing more of it is taken.
    LetGo,
}

/// Which workers' statuses an event's lay wrote on their objects: what the
/// lift behind that lay reads ([`Watcher::lift`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Wrote {
    /// None: a snapshot's page short of its last, a generation's needs, a
    /// worker that left.
    Nothing,
    /// One worker's, by its record: the row an event of the tail tells, or
    /// the one whose status it tells.
    Row(WorkerId),
    /// Every worker's: a snapshot's last page lays them all.
    Every,
}

impl Wrote {
    /// Whether the lay wrote the status of the worker under `row`.
    fn names(self, row: WorkerId) -> bool {
        match self {
            Self::Nothing => false,
            Self::Row(wrote) => wrote == row,
            Self::Every => true,
        }
    }

    /// What the lay of a tail's `change` wrote: the status of the row that
    /// stands behind it. A removal leaves none.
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

/// Whether the circuit breaker of `worker` lets a request through: it is
/// not open, by a read that moves nothing. False for a worker whose object
/// is not the worker crate's own ([`BasicWorker`]): another kind of object
/// states no breaker, and the crate says no veto of it.
fn lets_through(worker: &dyn Worker) -> bool {
    let object = worker.as_any().downcast_ref::<BasicWorker>();
    object.is_some_and(|object| {
        !matches!(
            object.circuit_breaker.load().peek_state(),
            CircuitState::Open
        )
    })
}

/// One store and its host's worker objects, written as a controller's
/// watch tells them.
#[derive(Debug)]
pub struct Watcher<G> {
    store: Arc<MemoryStore>,
    /// The holder each event and each snapshot is handed to.
    objects: Arc<Objects<G>>,
    stands: Stands,
    /// The snapshots applied so far.
    snapshots: u64,
}

/// One stream of the watch as its watcher follows it. It also writes each
/// event into the watcher's store. It borrows the
/// watcher: the watcher takes this stream's events and no other's, and
/// opens its next stream only once this one is dropped.
#[derive(Debug)]
pub struct WatchStream<'w, G> {
    watcher: &'w mut Watcher<G>,
    watch: Watch,
}

/// Why a stream is followed no further.
#[derive(Debug)]
#[non_exhaustive]
pub enum WatchStreamEnd {
    /// The watcher lost its place: its next stream starts from a snapshot.
    Lost(WatchPositionLost),
    /// The client's error: what the watcher held stands; its next stream goes
    /// on after its place, or restarts a snapshot the stream was cut inside.
    Client(client::Error),
}

impl<G: Generation> WatchStream<'_, G> {
    /// Takes the stream's next event into the store, at the instant it is
    /// read. `Ok(true)`: an event was taken. `Ok(false)`: the controller
    /// ended the stream with no error, and the place stands. The wait
    /// holds no bound: a fleet that does not change tells nothing.
    ///
    /// # Errors
    ///
    /// [`WatchStreamEnd`]: the watcher lost its place, or the stream ended with an
    /// error.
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

    /// [`Self::next`] for the keeper of `link`, the link the stream was
    /// opened on. Behind the event's lay it tells the link the key of each
    /// row the lay put in the list or took out of it ([`Watcher::key`]).
    /// Then it takes back the link's veto of the breaker's kind on each
    /// worker whose status the lay wrote, where that worker's breaker lets
    /// a request through again ([`Watcher::lift`]).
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
    /// A watcher of `store`, whose worker rows come from the controller,
    /// and of `objects`, the holder of the host's worker objects over that
    /// store. The watch alone writes the store's rows, and through the
    /// holder: the object of a row stands when its event returns. The
    /// watch tells each status, and the holder lays it on the row's
    /// object: it needs no option for that.
    /// A snapshot keeps the store's leases and session pins, and gateway
    /// vetoes for workers still present. Use a store with no journal, since
    /// the places in a watch can skip. A journaled store takes a snapshot
    /// only at a place its journal accepts ([`WatchPositionLost::Apart`]
    /// otherwise).
    #[must_use]
    pub fn new(store: Arc<MemoryStore>, objects: Arc<Objects<G>>) -> Self {
        Self {
            store,
            objects,
            stands: Stands::Nowhere,
            snapshots: 0,
        }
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

    /// The place of the last event taken: none before a snapshot's last
    /// page, and after a lost place.
    #[must_use]
    pub fn at(&self) -> Option<Position> {
        match self.stands {
            Stands::At(at) => Some(at),
            Stands::Nowhere | Stands::Inside(_) | Stands::LetGo => None,
        }
    }

    /// The snapshots applied so far: one where the watcher never lost its
    /// place, since a stream opened at a place that stands is told the
    /// tail alone.
    #[must_use]
    pub fn snapshots(&self) -> u64 {
        self.snapshots
    }

    /// Opens the watch's next stream on `client` and follows it: the tail
    /// after the last event taken, or a snapshot first where the watcher
    /// holds no place.
    ///
    /// # Errors
    ///
    /// The client's: the open had no answer inside its bound, or the
    /// controller refused it.
    pub async fn open(&mut self, client: &mut Client) -> Result<WatchStream<'_, G>, client::Error> {
        self.open_with(move |request| client.watch_workers(request))
            .await
    }

    /// Opens the watch as [`Self::open`] does, on the link's channel.
    ///
    /// The holder is told its host's own gateway ahead of the stream: the
    /// key of the subject the link's welcome echoes, as the controller
    /// keys that gateway. A row that names another gateway then gets no
    /// object in the host's registry, and stays in the copy.
    ///
    /// The holder learns it here and nowhere else. A link that never had
    /// a session echoes no subject. So a watch opened ahead of its link's
    /// first welcome tells the holder nothing. Each row of that stream
    /// gets its object, and keeps it until the row is put again. The
    /// crate's keeper opens its watch behind a session's welcome.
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
        Ok(WatchStream {
            watcher: self,
            watch,
        })
    }

    /// The request that opens the watch's next stream: every model, and the
    /// tail after the last event taken, or a snapshot first where the
    /// watcher holds no place. A stream cut inside a snapshot starts that
    /// snapshot again: the pages taken so far are let go.
    fn request(&mut self) -> proto::WatchWorkersRequest {
        let at = self.at().unwrap_or_default();
        if !matches!(self.stands, Stands::At(_)) {
            self.stands = Stands::Nowhere;
        }
        proto::WatchWorkersRequest {
            models: Vec::new(),
            resume_seq: at.seq,
            with_needs: false,
            resume_term: at.term,
        }
    }

    /// One event of the watch, taken at `now`: a snapshot's page is kept
    /// until its last, which applies the rows, and an event of the tail
    /// is written where the store stands. A generation's needs, which the
    /// watcher does not ask for, write no row.
    ///
    /// # Errors
    ///
    /// [`WatchPositionLost`]: the watcher holds no place now and lets the stream go.
    /// Every later event of it is refused until the next stream, which
    /// starts from a snapshot.
    fn take(&mut self, told: &proto::WorkerEvent, now: Instant) -> Result<(), WatchPositionLost> {
        self.lay(told, now).map(|_| ())
    }

    /// [`Self::take`], with which workers' statuses the lay wrote on their
    /// objects: what a lift behind it reads ([`Self::lift`]).
    fn lay(&mut self, told: &proto::WorkerEvent, now: Instant) -> Result<Wrote, WatchPositionLost> {
        let taken = self.taken(told, now);
        if taken.is_err() {
            self.stands = Stands::LetGo;
        }
        taken
    }

    /// Tells `link` the registration key, as its fingerprint, of each row the
    /// lay of `told` put in the store's list, and each row it took out
    /// ([`Link::key_row`]); after a snapshot's last page, the whole list
    /// ([`Link::key_rows`]). A row changed in place keeps its id and key, and a
    /// status moves neither: both tell nothing. Off every request's path.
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

    /// Takes back `link`'s breaker veto ([`Link::say_breaker_vetoes`]) on each
    /// worker whose status the lay behind `wrote` put on its object, where its
    /// breaker is not open. The registry puts an open breaker on trial when its
    /// status turns ready, ahead of the veto's window, so the lift follows the
    /// breaker, not the status. Nothing unless the host turned the vetoes on,
    /// and nothing for a worker the holder holds no object for.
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
                // The tail follows a snapshot's last page, never a page,
                // and each of its places is past the last.
                let Stands::At(held) = self.stands else {
                    return Err(WatchPositionLost::Order);
                };
                if at.seq <= held.seq || at.term < held.term {
                    return Err(WatchPositionLost::Order);
                }
                let wrote = if matches!(event, Event::Needs(_)) {
                    Wrote::Nothing
                } else {
                    let (epoch, change, row) =
                        told_rows::followed_change(told, now).map_err(unread)?;
                    let wrote = Wrote::of(&change);
                    // A change that does not fit writes nothing, and one
                    // at the epoch the store held already moves none: the
                    // holder says whether the store took it.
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

    /// Keep a snapshot's pages until the last, then apply its rows together:
    /// the last page's lay writes every worker's status.
    fn page(
        &mut self,
        at: Position,
        epoch: u64,
        page: &proto::WorkerSnapshot,
        now: Instant,
    ) -> Result<Wrote, WatchPositionLost> {
        // A snapshot starts where the watcher stands nowhere. A page at a
        // place held is out of its order: a stream that resumes is told
        // the tail or the controller's word, and no page follows the tail.
        let mut staged = match mem::replace(&mut self.stands, Stands::Nowhere) {
            // Every page of one snapshot stands at its place.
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
