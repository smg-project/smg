//! The one-process store: plain tables behind
//! mutexes. The controller's own store once its drivers move in (soft state
//! its sources republish, no log), and the double the contract tests and the
//! controller's tests run over. Nothing here is on a decision path: a decision
//! reads the world the store publishes ([`MemoryStore::snapshot`]), not
//! through these locks.

use std::{
    collections::{HashMap, VecDeque},
    mem,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;

#[cfg(feature = "worker-host")]
use crate::engine::view::fingerprint;
#[cfg(feature = "controller")]
use crate::engine::{
    explain::shadow::{ShadowCount, ShadowsRead},
    external_prefix::ExternalPrefixCaches,
    sticky_sessions::SessionVerdict,
    CacheIndexes,
};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision_engine::DecodeRefused,
        view::{Session, WorkerId, LOAD_REPORT_CLOCK_HISTORY_MS},
    },
    store::{
        applied::EngineFaults,
        health::VetoWrite,
        journal::{Journal, Position},
        leases::{DecodeMark, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, Sides},
        snapshot::{left_models, micros, StoreSnapshot, Writer},
        workers::{same_worker, MembershipChange, WorkerFacts, WorkerRow, WorkerStatus},
        GatewayId, StaleGeneration,
    },
    tracking::{
        lease::{Dispatch, LeaseId, Membership, Outcome, ReleaseReason, Said, Side, DISPATCH_TTL},
        HostCount,
    },
};

mod blocks;
#[cfg(feature = "controller")]
mod list_proof;
#[cfg(feature = "controller")]
mod on_file;
mod remembered;
mod turn;

use blocks::{Blocks, Minted};
#[cfg(feature = "controller")]
pub(crate) use on_file::SideOnFile;
use remembered::Remembered;
pub use turn::{AtWork, Hand, LookOutcome};

/// The store's counts one scrape reports.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct StoreStats {
    /// The lifecycle calls of a lease that panicked and were held
    /// ([`MemoryStore::lifecycle_faults`]).
    pub lifecycle_faults: u64,
    /// The panics the store's engine held under its own catches, over
    /// every document the store applied: counts of their own too.
    pub engine_faults: EngineFaults,
}

/// The store. `Default` is empty with term `0`.
pub struct MemoryStore {
    /// The rows, behind the membership lock. A write that records a change
    /// holds it as a [`Writing`], which tells the journal when the write's
    /// locks are let go.
    workers: Mutex<Workers>,
    health: Mutex<HealthTables>,
    /// The world's write side: every world is made and shown under this
    /// lock, so the deciders see the worlds in the order they were made. It
    /// is the last lock a writer takes: the workers lock, then the health
    /// lock, then this one.
    loads: Mutex<Loads>,
    /// The files of leases behind their turns, one a decider ([`turn`]).
    files: turn::Files,
    /// The blocks of the leading term's counter, each block's file and the
    /// tables kept for terms that led ([`blocks`]): how a lease's id names
    /// its file.
    blocks: Blocks,
    /// What a decision reads, through one load: swapped whole at each
    /// publication.
    world: ArcSwap<StoreSnapshot>,
    /// The host's reader of a worker's count, once the host gave one
    /// ([`MemoryStore::counted_by`]): what a door of the leases asks where
    /// a side books a worker.
    counted: OnceLock<CountOf>,
    /// Where the store's clock starts.
    origin: Instant,
    /// Where the term is told, and that a write's locks are let go; `None`
    /// for a store nobody follows. The membership writes tell through
    /// their table's own handle.
    journal: Option<Arc<dyn Journal>>,
    /// Where the list that this store's replica leads stands
    /// ([`list_proof`]): no take yet, unproven, holding or proven.
    #[cfg(feature = "controller")]
    list_word: AtomicU64,
}

/// The replicated rows at one place of the log's history, cut from a
/// host's worker objects by their holder (`Objects::checkpoint`, under the
/// `worker-host` feature). The contract's three snapshot messages are
/// built from it: the operator's, the watch's and the replication's.
#[derive(Clone, Debug)]
#[expect(clippy::exhaustive_structs, reason = "its mark comes with its call")]
pub struct StoreCheckpoint {
    /// The last journaled write that the tables hold, with its term; the
    /// default for a store with no journal.
    pub at: Position,
    /// The membership epoch.
    pub epoch: u64,
    /// Every row, by registration key.
    pub rows: Vec<WorkerRow>,
}

impl Default for MemoryStore {
    fn default() -> Self {
        Self::built()
    }
}

impl std::fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // One guard per table, each dropped before the next is taken: the
        // mutex is not reentrant and a chained statement keeps every guard
        // to its end.
        let (workers, epoch) = {
            let workers = self.workers.lock();
            (workers.rows.len(), workers.epoch)
        };
        // Each turn is tried, never taken: a line that prints the store
        // from under a turn (a tell's, a panic's) reads no count there.
        let leases = self.files.iter().try_fold(0, |leases, file| {
            Some(leases + file.try_take()?.records.len())
        });
        let mut form = f.debug_struct("MemoryStore");
        form.field("workers", &workers).field("epoch", &epoch);
        match leases {
            Some(leases) => form.field("leases", &leases),
            None => form.field("leases", &format_args!("under the turn")),
        };
        form.finish_non_exhaustive()
    }
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// A store with no member and no journal.
    fn built() -> Self {
        let now = Instant::now();
        // An hour before the store was made, where the host's clock reaches
        // that far: a sample older than the store keeps an instant of its
        // own.
        let history = Duration::from_millis(u64::from(LOAD_REPORT_CLOCK_HISTORY_MS));
        let origin = now.checked_sub(history).unwrap_or(now);
        let writer = Writer::new(origin);
        let world = ArcSwap::new(writer.world());
        let leases = Leases::empty(0, origin);
        Self {
            workers: Mutex::default(),
            health: Mutex::default(),
            loads: Mutex::new(Loads { writer }),
            files: turn::Files::one(leases),
            blocks: Blocks::default(),
            world,
            counted: OnceLock::new(),
            origin,
            journal: None,
            #[cfg(feature = "controller")]
            list_word: AtomicU64::new(0),
        }
    }

    /// A store that tells `journal` its replicated writes (membership and
    /// status, and the term), each inside the write's own critical
    /// section: a store a standby or a watcher of its rows can follow.
    pub fn journaled(journal: Arc<dyn Journal>) -> Self {
        Self::default().telling(journal)
    }

    /// The store, telling `journal` its replicated writes
    /// ([`Self::journaled`]): a maker's last step, on a store that holds
    /// no member yet.
    fn telling(mut self, journal: Arc<dyn Journal>) -> Self {
        self.workers.get_mut().journal = Some(Arc::clone(&journal));
        self.journal = Some(journal);
        self
    }

    /// The term the journal followed where the store's last take started
    /// no term in it: the journal had seen that term or a later one, so
    /// the store's writes stand under no term and no standby follows them
    /// until a later take. `None` while the store leads the journal's
    /// term, and for a store with no journal.
    pub fn followed(&self) -> Option<u64> {
        self.journal.as_ref().and_then(|journal| journal.followed())
    }

    /// The tables replaced by `cut`, a leader's snapshot whole: what a
    /// standby starts from, and starts from again when the leader's log no
    /// longer holds its place. Every row the store held leaves
    /// with what lives as long as a row (the prober's counts, the gateways'
    /// vetoes in the table and in the world), the epoch
    /// is the cut's, and the journal starts again at the cut's place inside
    /// the same locks: a reader of the tables sees them before the restore
    /// or after it, never between. The session pins take the steps of the
    /// writes the cut stands for, as at a watch ([`Self::watch_from`]). The
    /// store's term rises to
    /// the cut's, as following that term's start leaves it. The engine is told the
    /// members once, by id, as an apply tells a generation's
    /// ([`Membership::Snapshot`]), and the journal's listener once the
    /// restore's locks are let go. `false`, with nothing changed, where the
    /// journal refuses the place ([`Journal::restart`]).
    ///
    /// The world's members are laid from the cut's rows at once: a
    /// decision after the restore reads its rows.
    ///
    /// A replica that restores holds no lease. What stands on file was
    /// filed while this replica led and is another history's by now: its
    /// end was told to another leader, and no frame of the stream ends it
    /// here. Behind the restore's locks each lease leaves its file on the
    /// count it booked: its end is handed to the file as a removed
    /// worker's release ([`ReleaseReason::WorkerRemoved`]) and told as a
    /// frame's is, by the file's decider at work or by the restore where
    /// that decider rests. The stages that stood at the lease's issue hear
    /// it once, where a generation that holds them stands. The restore
    /// returns when
    /// every end is handed: a lease of a file whose decider works stands,
    /// its count booked, until that decider's next take, and a full ring
    /// holds the restore's thread until then. A gateway's
    /// `Hello` files what it lists again once this replica leads
    /// ([`MemoryStore::restore`]).
    ///
    /// A take beside the restore stands whole on one side of it. The
    /// take's write waits for the files' turns ([`MemoryStore::set_term`]),
    /// which the restore holds from its start until it has read the ids
    /// on file: the leases it ends are those, and none of a term taken
    /// behind it. Ahead of the restore, the journal weighs the cut
    /// against the take.
    ///
    /// The store keeps the rows this call lays, as [`Self::follow`] keeps
    /// its own, and files a member the cut drops as gone by the row it
    /// kept. Of a member that a holder of worker objects or
    /// [`Self::follow_handed`] wrote it kept no row: where the cut drops
    /// one, nothing is filed of it and its session pins leave at once.
    pub fn restore_from(&self, cut: StoreCheckpoint) -> bool {
        self.restored(cut, Vec::new(), Door::Bare)
    }

    /// [`Self::restore_from`] by a holder of worker objects, with the rows
    /// the cut drops as the holder states them of its objects: `dropped`.
    /// Each is held to its member's key and revision, and a dropped key is
    /// filed as gone under the facts handed ([`Workers::lay_gone`]). The
    /// store keeps no row this door lays: the holder holds each
    /// ([`Door::Handed`]).
    #[cfg(feature = "worker-host")]
    pub(crate) fn restore_handed(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>) -> bool {
        self.restored(cut, dropped, Door::Handed)
    }

    /// One body for a restore, by the door it came through
    /// ([`Self::lay_snapshot`]).
    fn restored(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>, door: Door) -> bool {
        // Taken before the first lock, so dropped after the last: the journal
        // restarts inside the locks, and its listener is told behind them.
        let _released = self.releasing();
        // Every file's turn first, as their order has it, and held until
        // the ids on file are read: a take's write waits for them, so a
        // take lands whole ahead of the restore or whole behind it.
        let mut turns = self.every_turn();
        let term = cut.at.term;
        let Some(ended) = self.lay_snapshot(cut, false, dropped, door) else {
            return false;
        };
        // The term rises and the leases on file are read under the turns.
        // Their releases are handed to the files once the turns are let go.
        self.rise(&mut turns, term);
        self.empty(turns);
        self.forget_gone(&ended);
        true
    }

    /// Lays the worker rows and epoch of a `WatchWorkers` snapshot and
    /// builds the world at once. The store keeps its lease files and their
    /// term. Its session pins take the steps of the writes the cut stands
    /// for. A key the cut holds under a new id takes its pins where it is
    /// the worker it was, and another worker's pins leave. A key the cut
    /// drops is filed as gone by this store's own clock, as a followed
    /// removal files it. A worker still present keeps its gateway
    /// vetoes. Its row is the cut's, the admission instant
    /// too: a holder of worker objects states the instant it keeps on the
    /// cut's row before it hands the cut here (`Objects::watch_from`).
    ///
    /// Returns `false` with the store as it was if the journal refuses the
    /// snapshot's place.
    ///
    /// A follower's store has no journal. On a journaled store the journal
    /// takes the cut's place: it follows the cut's term and leads no
    /// longer, as at a restore, and the lease files keep their own term.
    /// The two terms are in step after a restore and not after this door.
    ///
    /// The store keeps the rows this call lays, and a member the cut
    /// drops is filed by the row the store kept, as at a restore
    /// ([`Self::restore_from`]).
    pub fn watch_from(&self, cut: StoreCheckpoint) -> bool {
        self.watched(cut, Vec::new(), Door::Bare)
    }

    /// [`Self::watch_from`] by a holder of worker objects, with the rows
    /// the cut drops as the holder states them of its objects
    /// ([`Self::restore_handed`]).
    #[cfg(feature = "worker-host")]
    pub(crate) fn watch_handed(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>) -> bool {
        self.watched(cut, dropped, Door::Handed)
    }

    /// One body for a watch's snapshot, by the door it came through
    /// ([`Self::lay_snapshot`]).
    fn watched(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>, door: Door) -> bool {
        let _released = self.releasing();
        let Some(ended) = self.lay_snapshot(cut, true, dropped, door) else {
            return false;
        };
        self.forget_gone(&ended);
        true
    }

    /// Lays the rows and publishes their world. A watch carries the
    /// gateway vetoes on the ids it sees again. The session pins take the steps
    /// of the writes the cut stands for ([`Workers::lay_gone`]), behind
    /// the lay: a member the cut drops is read off `dropped`, the rows the
    /// cut drops as its writer handed them. One that came with no row is
    /// read off the row the store kept ([`Row::kept`]). Where the store
    /// kept none, nothing is filed of it and its pins leave now. The ids
    /// whose pins leave are returned, for the caller to forget behind its
    /// locks ([`Self::forget_gone`]). `None`, with the store as it was,
    /// where the journal refuses the cut's place.
    ///
    /// `door` is the door the cut came through: the store keeps the rows
    /// it lays, or the two words of each ([`Row::laid`]).
    fn lay_snapshot(
        &self,
        cut: StoreCheckpoint,
        keep_local: bool,
        mut dropped: Vec<WorkerRow>,
        door: Door,
    ) -> Option<Vec<WorkerId>> {
        let mut workers = self.workers.lock();
        // The previous membership. Either door reads the members the cut
        // drops: their session pins take a leave's steps.
        let mut previous;
        // The cut's rows by id, where their door keeps none in the store:
        // the pins' steps read a laid row's facts off them.
        let mut handed: FxHashMap<WorkerId, &WorkerRow> = FxHashMap::default();
        // Whether the cut names an id twice: it stands under its last row.
        let mut twice = false;
        {
            let mut health = self.health.lock();
            let mut loads = self.loads.lock();
            if let Some(journal) = &self.journal {
                if !journal.restart(cut.at) {
                    return None;
                }
            }
            // A row handed of a member the cut drops is that member's by
            // its key and its revision ([`Workers::stands_as`]), read
            // ahead of the lay: the lay replaces the index it is held to.
            dropped.retain(|row| workers.stands_as(row.id, row));
            previous = mem::take(&mut workers.rows);
            if !keep_local {
                health.vetoes.clear();
                // A world over no row, never shown, drops the restore's
                // old vetoes and its members' ids.
                drop(loads.writer.lay(std::iter::empty()));
            }
            workers.by_key.clear();
            workers.epoch = cut.epoch;
            workers.rows.reserve(cut.rows.len());
            // An entry a row, as the door keeps it: the row whole, or two
            // words of it beside the cut's own row. A row the store kept
            // and the cut lays again keeps its box.
            match door {
                Door::Bare => {
                    for row in cut.rows {
                        let id = row.id;
                        workers.by_key.insert(row.facts.key.clone(), id);
                        let entry = match previous.remove(&id) {
                            Some(mut stood) => {
                                stood.lay(row, door);
                                stood
                            }
                            None => Row::laid(row, door),
                        };
                        twice |= workers.rows.insert(id, entry).is_some();
                    }
                }
                Door::Handed => {
                    handed.reserve(cut.rows.len());
                    for row in &cut.rows {
                        workers.by_key.insert(row.facts.key.clone(), row.id);
                        twice |= workers.rows.insert(row.id, Row::handed(row)).is_some();
                        handed.insert(row.id, row);
                    }
                }
            }
            if keep_local {
                // Prune each table once for the whole membership.
                let stays = |id: &WorkerId| workers.rows.contains_key(id);
                health.vetoes.retain(|(_, id), _| stays(id));
            }
        }
        // The members the cut drops, each by the id it had: under the row
        // its holder handed, or under the row the store kept. Where the
        // store kept none and none is handed, nothing is filed of the
        // member and its pins leave now.
        previous.retain(|id, _| !workers.rows.contains_key(id));
        let mut left = Vec::with_capacity(previous.len());
        for row in dropped {
            if previous.remove(&row.id).is_some() {
                left.push((row.id, row.facts));
            }
        }
        let mut unfiled = Vec::new();
        for (id, held) in previous {
            match held.into_kept() {
                Some(row) => left.push((id, row.facts)),
                None => unfiled.push(id),
            }
        }
        // The session pins take the steps of the writes the cut stands
        // for, ahead of the world that lists its members: no decision reads
        // a new row before its pins stand under its id. Until that world
        // stands, a pin renamed here names a worker the standing world does
        // not list: a request of its key is placed by the rule, as inside a
        // replacement ([`Self::pins_follow`]).
        let (follows, mut ended) = workers.lay_gone(
            &handed,
            left.into_iter(),
            Instant::now(),
            self.pins_absence(),
        );
        ended.extend(unfiled);
        if twice {
            // The pins have stepped by the row that stands under each id,
            // whatever key named it. Now the key an earlier row of a twice
            // named id held leaves the index: a key the index holds names
            // the member whose row holds that key.
            let Workers { rows, by_key, .. } = &mut *workers;
            by_key.retain(|key, id| {
                laid_row(rows, &handed, *id).is_some_and(|laid| laid.facts.key == *key)
            });
        }
        for (old, new) in follows {
            self.pins_follow(old, new);
        }
        self.swap_world(&workers);
        Self::tell_members(&workers, |list| self.tell_engine(list));
        Some(ended)
    }

    /// One of the leader's membership or status writes, applied as the
    /// replication stream tells it: a standby's side of a journaled write
    /// of a row or of a row's status. `row` is the row as the
    /// leader's write left it, and none for a removal or a status change;
    /// a resize is told as a relabel and recorded as the leader recorded
    /// it, by the widths. Nothing is minted and no revision is guarded: the
    /// leader's log is the order. A row that leaves takes its tables with
    /// it as the leader's own write does, and its key's session pins take
    /// the leader's steps: they stand through the key's absence, follow
    /// the worker it was to its next id and leave with another worker. A
    /// row that stays keeps its admission instant. `at` is the event's
    /// place in that log, which the applier holds ([`Journal::member`],
    /// [`Journal::status`]): the journal takes the write there, and no
    /// write of the store's own does.
    ///
    /// It is the call of a store with no holder of worker objects, and of a
    /// fixture. A holder is told nothing of a change written here. The row
    /// such a change leaves has no object until a cut is laid whole, and the
    /// holder's registration of its key is refused until then. A standby's
    /// applier and a watcher also lay it at the next event that tells the
    /// row and that the store takes.
    ///
    /// The world follows as at the leader's own write: a join lists its
    /// member and a leave takes it out, each in the world its write
    /// publishes and ahead of its word to the engine. A refresh and a patch
    /// publish nothing.
    ///
    /// The change is applied only where it fits the tables: the epoch is
    /// the next one, a new row's id is free and a registration's key too,
    /// a row that stays or is replaced keeps its key, and any other change
    /// names a row the store holds (a status change, in the status it
    /// leaves). A change that does not fit writes nothing and tells the
    /// journal nothing, so the guard of its position does not land and the
    /// caller starts again from a snapshot.
    ///
    /// The world's engine is told the change as at the leader's own write
    /// ([`MembershipChange::as_lifecycle`]), and with it the models a
    /// registration took its worker off ([`Membership::Left`]): ahead of
    /// the change where the registration keeps its id, and behind it, for
    /// the new id, where a new incarnation replaced the row. A standby's
    /// stages hold what its leader's hold, with no step at a take.
    ///
    /// This call hands no row before the change. So the store keeps each
    /// row the call lays, and reads it back at the next change. A host
    /// that keeps its rows hands that row with the change
    /// ([`Self::follow_handed`]), and the store keeps none of them.
    ///
    /// A change here over a member that a holder of worker objects or
    /// [`Self::follow_handed`] wrote does not fit: the store kept no row
    /// of it. A status of such a member is written at a store that tells
    /// no journal, and not at one that tells one.
    ///
    /// A status change that comes with no row has a door of its own, and
    /// this call hands it on (`MemoryStore::status_followed`). One that
    /// comes with a row fits no table.
    pub fn follow(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
    ) {
        if let (MembershipChange::StatusChanged { id, from, to }, None) = (change, &row) {
            self.status_followed(at, epoch, id, from, to, None);
        } else {
            self.landed(at, epoch, change, row, None, Door::Bare);
        }
    }

    /// [`Self::follow`] by a host that keeps its rows: `before` is the row
    /// before the change, as the host holds it. It is the row a change in
    /// place is laid over, the row a removal takes out, the old life a
    /// key's next life replaces, and the row a status is about. A
    /// registration comes with none.
    ///
    /// The store reads no row of its own here. It holds the handed
    /// row to the member's key and revision, and tells its journal the
    /// rest as handed. A change over a
    /// member that comes with no row before, or with a row that is not the
    /// member's, does not fit: it writes nothing and tells the journal
    /// nothing, as a change that names a row and comes with none.
    ///
    /// A host that writes a row by this call writes every later change of
    /// that row by it. The store keeps no row this call lays: of each it
    /// holds what a later write is held to, the member's key, its revision
    /// and its status. A later change of that row by [`Self::follow`] does
    /// not fit. A snapshot that drops such a member
    /// ([`Self::restore_from`], [`Self::watch_from`]) files nothing of it:
    /// the store kept no row to file its key as gone under, and the key's
    /// session pins leave at once. The rows a snapshot lays are kept, until
    /// this call writes over them.
    ///
    /// The handed row is the write's to use. The store lays the status
    /// it holds over it. Where the write lands it takes out of it what it
    /// keeps: the facts of a row that leaves, and the models a change
    /// takes its worker off. A host that keeps its rows lays the row the
    /// change leaves in its place.
    ///
    /// A status change names the models of the row before, which a status
    /// entry holds. A status handed with no row before lands at a store
    /// that tells no journal, and fits none that tells one.
    pub fn follow_handed(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
        before: Option<&mut WorkerRow>,
    ) {
        if let (MembershipChange::StatusChanged { id, from, to }, None) = (change, &row) {
            let mut workers = self.writing_at(Some(at));
            let before = before.as_deref();
            let told = workers.journal.is_some();
            if epoch != workers.epoch + 1
                || !before.is_none_or(|row| workers.stands_as(id, row))
                || (told && before.is_none())
            {
                return;
            }
            // A status entry names the models of the row before: the list
            // is built only where a journal stands to be told it.
            let models = before.filter(|_| told);
            let models = models.map(|before| before.facts.models.as_slice().into());
            workers.follow_status(id, from, to, models);
        } else if before.is_some() || matches!(change, MembershipChange::Registered { .. }) {
            self.follow_landed(at, epoch, change, row, before);
        }
    }

    /// [`Self::follow`] for a membership change, and whether the change
    /// landed. A holder of worker objects asks it: the object of the row a
    /// change leaves is put in its registry only where the store took the
    /// change. `before` is the row before the change, as the holder states
    /// it of its object: the row a change in place is laid over, a
    /// removal's row, a replacement's old life. The journal is told a row
    /// the change takes out, as at a leader's write
    /// (`MemoryStore::follow_objects`). A holder with no object under the
    /// row's id hands none: the row is one a door that hands none laid,
    /// and the row the store kept stands in ([`Self::decided`]). The store
    /// keeps no row this door lays. A status change fits no table
    /// here: it has its own door ([`Self::status_followed`]).
    pub(crate) fn follow_landed(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
        before: Option<&mut WorkerRow>,
    ) -> bool {
        self.landed(at, epoch, change, row, before, Door::Handed)
    }

    /// One body for a followed membership change, by the door it came
    /// through: whether the change landed ([`Self::decided`]).
    fn landed(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
        before: Option<&mut WorkerRow>,
        door: Door,
    ) -> bool {
        let workers = self.writing_at(Some(at));
        epoch == workers.epoch + 1
            && self.decided(workers, Instant::now(), change, row, before, door)
    }

    /// One of the leader's status writes, applied as the replication
    /// stream tells it: a standby's side of a told status, as
    /// `MemoryStore::status_told` is a leader's. The row `id` left `from`
    /// and took `to`. The write lands only where it fits the table: the
    /// epoch is the next one, and the row stands in the status it leaves.
    /// One that does not fit writes nothing and tells the journal nothing,
    /// as [`Self::follow`] says of every change. `at` is the event's place
    /// in the leader's log, which the applier holds: the journal takes the
    /// write there ([`Journal::status`]). No world holds a status, so none is
    /// published. The row's revision stands: it counts the row's stated
    /// facts.
    ///
    /// `models` are the models the row's worker object serves, read by the
    /// holder of the objects in its turn and handed ahead of this lock.
    /// The journal is told them with the status, and no row. A holder
    /// hands a list only where the store tells a journal
    /// (`MemoryStore::journals`), so a host that tells none builds none. A
    /// status that comes with none to a store that tells one names the
    /// models of the row the store kept: the public [`Self::follow`] hands
    /// none, and so does a holder with no object under the row's id. Where
    /// the store kept no row, such a status is not written.
    pub(crate) fn status_followed(
        &self,
        at: Position,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        models: Option<Arc<[String]>>,
    ) -> bool {
        let mut workers = self.writing_at(Some(at));
        epoch == workers.epoch + 1 && workers.follow_status(id, from, to, models)
    }

    /// A decided membership change, written under the write's hold of the
    /// membership lock: the tables, the epoch and the
    /// journal's telling, the world
    /// the write shows, the word to the stages and the session
    /// pins. One body for every writer that hands a change with the
    /// row it leaves: [`Self::follow`] hands a leader's, and where the
    /// replica keeps worker objects their holder hands the ones it decided
    /// (`MemoryStore::follow_objects`). `now` is the write's one read of the
    /// clock, behind the lock. Whether the change fit the tables, as
    /// [`Self::follow`] says it: one that does not writes nothing and tells
    /// the journal nothing.
    ///
    /// Nothing of a row's write moves ahead of the journal's word. Each
    /// arm tests the change by reads. The journal is then told, with the
    /// term of the write's hold ([`Writing::tell`]). Where it refuses that
    /// term, the write ends as one that does not fit: no table, index,
    /// count or epoch has moved. Behind a yes stand moves alone, and none
    /// refuses.
    ///
    /// The journal is told the row its writer handed, with the admission
    /// instant of the row it is laid over, and the table takes its entry
    /// behind the telling: the event of such a write tells no row the
    /// store kept. `door` is the door the write came through: the entry is
    /// the row whole, or two words of it ([`Row::laid`]).
    ///
    /// `before` is the row before the change, as its writer holds it: the
    /// row a change in place is laid over, a removal's row and the old
    /// life a key's next life replaces. A holder of worker objects reads
    /// it back from the object, on a leader and on a standby. The store
    /// holds it to the member's key and revision
    /// ([`Workers::stands_as`]), and reads the rest off it:
    /// the width and the admission instant of a row changed in place, and
    /// the whole row a write takes out, which the journal is told as
    /// handed. A row that is not the member's does not fit.
    ///
    /// Where a change over a member comes with no row before, the row the
    /// store kept stands in: the public [`Self::follow`] hands none, and
    /// neither does a holder with no object under the row's id. The body
    /// reads that row where it stands, so no row is copied on either
    /// road. A member whose row the store did not keep takes no change
    /// that comes with none.
    ///
    /// The status the entry held is laid over a handed row: the status
    /// the log last told of a row is the log's own word, which the entry
    /// holds for it. It stays on the handed row where the journal refuses
    /// the write: its holder reads that row no more, and the objects stand
    /// as they stood. Behind a yes the write takes out of the row before
    /// what it keeps: the facts a removal files its key as gone under, and
    /// the models a change takes its worker off.
    /// A row changed in place is laid no status here: a standby's told
    /// row comes in its leader's status, and a leader's holder lays the
    /// entry's in its own door (`MemoryStore::follow_objects`). A status
    /// is no change of this body: it comes with no row, its event holds
    /// none, and it is written by a door of its own on a standby
    /// ([`Self::status_followed`]) and on a leader
    /// (`MemoryStore::status_told`).
    ///
    /// The body stands out of line, by measurement: built into
    /// [`Self::follow`], it slowed the status write that shares that
    /// function (the store's journal bench, `status_write/plain`).
    #[inline(never)]
    fn decided(
        &self,
        mut workers: Writing<'_>,
        now: Instant,
        change: MembershipChange,
        row: Option<WorkerRow>,
        before: Option<&mut WorkerRow>,
        door: Door,
    ) -> bool {
        use std::collections::hash_map::Entry;

        // A key's session pins, here as in the leader's own write: the ids
        // they follow their worker between, and the ids they leave with.
        let mut follows = None;
        let mut ended = Vec::new();
        // The row the change leaves, as its writer handed it: the journal
        // is told from it, and the table takes it behind the telling. With
        // it, the id of the member the change is over: the row a change in
        // place is laid over, and the row a removal or a key's next life
        // takes out. A row's write is tested here by reads alone: it moves
        // nothing ahead of the journal's word.
        let (mut laid, over) = match (change, row) {
            (MembershipChange::Registered { id }, Some(row))
                if row.id == id
                    && !workers.rows.contains_key(&id)
                    && !workers.by_key.contains_key(&row.facts.key) =>
            {
                (Some(row), None)
            }
            (MembershipChange::Relabelled { id } | MembershipChange::Resized { id }, Some(row))
                if row.id == id =>
            {
                (Some(row), Some(id))
            }
            (MembershipChange::Replaced { old, new }, Some(row))
                if row.id == new && !workers.rows.contains_key(&new) =>
            {
                (Some(row), Some(old))
            }
            (MembershipChange::Removed { id }, None) => (None, Some(id)),
            // A status is no membership change: it has its own door
            // (`MemoryStore::status_followed`), and fits no table here.
            _ => return false,
        };
        // The row before a change over a member: its writer's where one
        // is handed, and that row is the member's by its key and its
        // revision ([`Workers::stands_as`]). Where none is handed, the row
        // the store kept stands in: a door that hands none laid it
        // ([`Row::kept`]). A change over a member whose row the store did
        // not keep fits only with its row handed. A row handed where the
        // change is over no member does not fit, and neither does a change
        // over a member that does not stand.
        let told = over.and_then(|id| workers.rows.get(&id));
        let mut handed = match (over, before) {
            (None, None) => None,
            (Some(id), Some(before)) if workers.stands_as(id, before) => Some(before),
            (Some(_), None) if told.is_some_and(|told| told.kept().is_some()) => None,
            _ => return false,
        };
        // The status the entry holds is laid over a handed row: the
        // status the log last told of a row is the log's own word, which
        // the entry holds for it.
        if let (Some(handed), Some(told)) = (handed.as_deref_mut(), told) {
            handed.status = told.status();
        }
        // The reads ahead of the journal's word, off the row before as it
        // stands: the handed one, or the kept one.
        let before = match &handed {
            Some(handed) => Some(&**handed),
            None => told.and_then(Row::kept),
        };
        // A row that stays keeps its key, and a key's next life too.
        let keeps_key =
            |row: &WorkerRow| before.is_none_or(|before| before.facts.key == row.facts.key);
        if !laid.as_ref().is_none_or(keeps_key) {
            return false;
        }
        // A row changed in place keeps the instant it was admitted at, and
        // it is a resize where the width moved: both are read off the row
        // before.
        let mut change = change;
        if let (
            MembershipChange::Relabelled { id } | MembershipChange::Resized { id },
            Some(row),
            Some(before),
        ) = (change, laid.as_mut(), before)
        {
            row.admitted_at = before.admitted_at;
            change = if before.facts.dp_size == row.facts.dp_size {
                MembershipChange::Relabelled { id }
            } else {
                MembershipChange::Resized { id }
            };
        }
        // The row a write takes out is told as its writer handed it, in
        // the status the entry holds, and as the store kept it where the
        // writer handed none. A row changed in place is no row taken out:
        // its event holds the row laid alone.
        let out = matches!(
            change,
            MembershipChange::Replaced { .. } | MembershipChange::Removed { .. }
        );
        let left = before.filter(|_| out);
        // A journal that refuses the write's term took no event, and
        // nothing has moved: the write ends here.
        if !workers.tell(change, laid.as_ref(), left) {
            return false;
        }
        workers.step();
        // Behind the journal's word stand moves alone, and none refuses.
        // First what the write reads and takes of the row before, where
        // that row stands: whether a key's next life is the worker it was,
        // the models a row that stays or a next life takes its worker off,
        // for the stages ([`left_models`]), and the facts a removal files
        // its key as gone under.
        let old = match handed {
            Some(handed) => Some(handed),
            None => {
                let held = over.and_then(|id| workers.rows.get_mut(&id));
                held.and_then(Row::kept_mut)
            }
        };
        let same = match (&old, &laid) {
            (Some(old), Some(row)) => same_worker(&old.facts, &row.facts),
            _ => false,
        };
        let (off, gone) = match (old, &laid) {
            (Some(old), Some(row)) => (left_models(&mut old.facts, &row.facts), None),
            (Some(old), None) => (Vec::new(), Some(mem::take(&mut old.facts))),
            (None, _) => (Vec::new(), None),
        };
        // The row a write takes out leaves, and the worker's health tables
        // go with it.
        if let Some(id) = over.filter(|_| out) {
            workers.rows.remove(&id);
            self.forget_worker(id);
        }
        // The key's index, and what its session pins follow or leave with:
        // a key's next life is the worker it was by the row before.
        match (change, &laid) {
            (MembershipChange::Registered { id }, Some(row)) => {
                workers.by_key.insert(row.facts.key.clone(), id);
                let (old, past) = workers.take_gone(&row.facts, now, self.pins_absence());
                follows = old.map(|old| (old, id));
                ended = past;
            }
            (MembershipChange::Replaced { old, new }, Some(row)) => {
                if same {
                    follows = Some((old, new));
                } else {
                    ended.push(old);
                }
                workers.by_key.insert(row.facts.key.clone(), new);
            }
            (MembershipChange::Removed { .. }, _) => {
                // The key leaves the index by the row's own.
                if let Some(facts) = &gone {
                    workers.by_key.remove(&facts.key);
                }
            }
            _ => {}
        }
        // The table follows the row told: over the entry that stood under
        // its id, or under a new id. The entry is the door's: the row
        // whole, or two words of it ([`Row::laid`], [`Row::lay`]).
        if let Some(row) = laid {
            match workers.rows.entry(row.id) {
                Entry::Occupied(mut stood) => {
                    debug_assert!(
                        matches!(
                            change,
                            MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. }
                        ),
                        "a row laid over the one that stands under its id is a change in place"
                    );
                    stood.get_mut().lay(row, door);
                }
                Entry::Vacant(free) => {
                    free.insert(Row::laid(row, door));
                }
            }
        }
        // The world each write leaves, as the leader's own and in the
        // write's own step, under the workers lock: a join lists its
        // member and a leave takes its member out, each ahead of its word
        // to the engine. A refresh and a patch publish nothing.
        match change {
            MembershipChange::Registered { .. } => {
                #[cfg(feature = "controller")]
                self.show_members(|writer| writer.join(change.id()));
                self.tell_membership(change);
            }
            MembershipChange::Replaced { old, new } => {
                // A replacement that takes its worker off a model says so
                // for the new id, behind the world it publishes and behind
                // its own word, as at the leader's own write.
                #[cfg(feature = "controller")]
                self.show_members(|writer| writer.replace(old, new, now));
                #[cfg(not(feature = "controller"))]
                self.show_members(|writer| writer.leave(old, now));
                self.tell_membership(change);
                self.tell_left(new, &off);
            }
            MembershipChange::Relabelled { .. } | MembershipChange::Resized { .. } => {
                self.tell_left(change.id(), &off);
                self.tell_membership(change);
            }
            // A status never comes this far: its own door writes it.
            MembershipChange::StatusChanged { .. } => {}
            MembershipChange::Removed { id } => {
                self.show_members(|writer| writer.leave(id, now));
                self.tell_membership(change);
                // The key is filed as gone, by this store's own clock.
                if let Some(facts) = gone {
                    ended = workers.file_gone(facts, id, now, self.pins_absence());
                }
            }
        }
        if let Some((old, new)) = follows {
            self.pins_follow(old, new);
        }
        drop(workers);
        self.forget_gone(&ended);
        true
    }

    /// The start of a leader's term, applied as the replication stream
    /// tells it: it writes no row. The journal keeps the event's place,
    /// `at`, where the applier holds it ([`Journal::term_followed`]), and
    /// the store's term rises to the term's. The store took nothing: it
    /// leads no term by it, as it does by a take
    /// ([`MemoryStore::set_term`]).
    pub fn follow_term(&self, at: Position) {
        // Taken before the turns, so dropped after them, as at a take.
        let _released = self.releasing();
        let mut turns = self.every_turn();
        if let Some(journal) = &self.journal {
            journal.term_followed(at);
        }
        self.rise(&mut turns, at.term);
    }

    /// Apply a generation: every world from here on is published under
    /// `spec`, the first at once, with the members' ids as they stand. The
    /// store reads no row for it. The store's one entry for a generation;
    /// a store starts under [`AppliedSpec::unbound`].
    ///
    /// The number only rises. A generation whose number is not above the
    /// standing one is refused by naming the standing one, and nothing is
    /// published: a reader that saw a generation never sees a lower one,
    /// and a document that names no generation (number 0) is never applied.
    ///
    /// The generation applied before the standing one is let go here, by
    /// the applying thread and outside the store's lock, and so is a
    /// generation the store refuses.
    ///
    /// No member moved, so the store's epoch stays and no watcher is told:
    /// the members are published as they stood, under the new generation,
    /// whatever its pairing mode. An apply takes the workers lock and then
    /// the load lock, as a membership write does: a writer's wait, never a
    /// decision's.
    ///
    /// In a build with the `in-process` feature the store keeps one engine
    /// for its life and the generation is put in force on it, by the call a
    /// host that decides in its own process makes (`InProcess::apply`). The
    /// session table and its pins, the records of sent prefixes and the
    /// stage objects of each profile that did not change stand across the
    /// apply, as that call rules. A build without that feature keeps
    /// nothing: every stage is built new. That call runs under both locks,
    /// behind the last word that may refuse the generation: a generation
    /// the store does not publish is never in force on the engine. A number
    /// that does not rise is refused behind that word too, by the number
    /// alone, and keeps nothing. The stages it built new are then told
    /// every member once, by id ([`Membership::Snapshot`]), under the
    /// workers lock and with the load lock let go: they start empty, and a
    /// stage kept heard each member as it came. Each membership write after
    /// it is told behind the same lock, in its order. A count of sends
    /// stands where the standing generation holds one under the same
    /// settings, whether a profile that reads it is kept or not: a profile
    /// built new reads that count. One thing built new does not start
    /// empty: a count of sends under settings that no standing count has.
    /// It takes a copy of the sends that generation's counts hold, before
    /// the publication
    /// ([`Engine::succeed`](crate::engine::Engine::succeed)). One such
    /// count takes no copy, where both generations state an admission's
    /// load limit: a load limit's count under another report delay and no
    /// time limit. It goes on with a standing count under no time limit
    /// that counts each send whole, and reads that count's entries by its
    /// own delay: the one its load limit read, where the generation leaves
    /// that one behind or a count that no load limit reads keeps its
    /// settings, else one that the generation leaves behind. In the second
    /// place the count that keeps those settings does not stand: it is
    /// built new and takes such a copy, and each profile that reads it is
    /// built new. Where a second load limit's count holds the count its
    /// load limit read, the load limit's count takes a copy of that one,
    /// and is told each word that the standing generation's engine is told
    /// from the copy's read on. A build without the `in-process` feature
    /// keeps no count: one built new takes over the standing generation's
    /// count under the same settings, or else such a copy. The take-over is
    /// a step of the call that puts the generation in place of the standing
    /// one, under the workers lock and the load lock. A copy takes as long
    /// as the sends it copies, and a taker of the load lock alone waits for
    /// it too. A send told behind a copy and ahead of the publication
    /// enters the standing generation's counts: it is in no copy.
    ///
    /// A decision that read its world ahead of the apply ends under that
    /// world's generation: its list's value, its lease and the stages told
    /// its issue are that generation's
    /// ([`StoreSnapshot::spec`]).
    ///
    /// The journal is told the generation's number there too, behind the
    /// publication ([`Journal::generation`]).
    pub fn apply(&self, spec: AppliedSpec) -> Result<(), StaleGeneration> {
        self.apply_at(None, spec, || true).map(drop)
    }

    /// [`MemoryStore::apply`] where `admit` has the last word: it is asked
    /// under the two locks the generation is published under, behind the
    /// last one this entry waits for and ahead of the publication, and
    /// where it refuses nothing is published and the answer is `false`.
    /// The entry of a source that writes only while its replica leads
    /// reads the replica's fence here, so a lead that ended while the
    /// entry waited for either lock publishes nothing.
    #[cfg(feature = "controller")]
    pub(crate) fn apply_admitted(
        &self,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        self.apply_at(None, spec, admit)
    }

    /// A leader's generation, applied as the replication stream tells it:
    /// [`MemoryStore::apply`] with the place of the leader's event, `at`,
    /// which the journal keeps for this write where the applier holds it.
    /// A generation the store refuses tells the journal nothing, so the
    /// guard of its position does not land.
    pub fn follow_generation(
        &self,
        at: Position,
        spec: AppliedSpec,
    ) -> Result<(), StaleGeneration> {
        self.apply_at(Some(at), spec, || true).map(drop)
    }

    /// A leader's generation event that changes nothing here: the store
    /// runs that generation already, or the generation stood no longer when
    /// its leader sent the event and a later event tells what replaced it.
    /// It writes nothing, and the journal keeps the place under the
    /// membership lock, as an apply's is kept.
    pub fn follow_generation_place(&self, at: Position, generation: u64) {
        let _released = self.releasing();
        let _workers = self.workers.lock();
        if let Some(journal) = &self.journal {
            journal.generation(Some(at), generation);
        }
    }

    /// Lend this store's engine the indexes of cache events its host
    /// keeps, once: a later call is ignored, by the engine's own rule
    /// ([`Affinity::set_indexes`](crate::engine::Affinity::set_indexes)).
    /// The store's one engine is handed them here and keeps them under
    /// every policy spec applied from now on: an apply builds no engine
    /// and hands nothing on. The store keeps none of what it is handed and
    /// calls nothing of it. The call takes no lock: every world of the
    /// store holds the one engine, so an apply beside it loses nothing.
    #[cfg(feature = "controller")]
    pub(crate) fn lend_cache_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        self.world.load().front().affinity().set_indexes(indexes);
    }

    /// Lend this store's engine its host's shared external KV prefix caches,
    /// once: a later call is ignored, by the engine's own rule
    /// ([`Affinity::set_external_caches`](crate::engine::Affinity::set_external_caches)).
    #[cfg(feature = "controller")]
    pub fn lend_external_caches(&self, caches: Arc<dyn ExternalPrefixCaches>) {
        self.world
            .load()
            .front()
            .affinity()
            .set_external_caches(caches);
    }

    /// [`MemoryStore::apply`], its telling at `at` where a standby's
    /// applier holds that place, and `admit` asked under both its locks
    /// (`MemoryStore::apply_admitted`, a controller's): `false` where it
    /// refused.
    fn apply_at(
        &self,
        at: Option<Position>,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        let generation = spec.generation();
        let before = {
            // Taken before the lock, so dropped after it: the journal
            // wakes its readers with the membership lock let go.
            let _released = self.releasing();
            let workers = self.workers.lock();
            let mut loads = self.loads.lock();
            // The last word, behind every lock this entry waits for: what
            // follows is the publication, or the refusal of a number that
            // does not rise. The generation is put in force on the
            // store's engine behind it and never ahead: the engine takes
            // no generation back.
            if !admit() {
                return Ok(false);
            }
            // Behind the workers lock no apply moves the standing
            // generation. A number that does not rise is refused here, by
            // the number alone. A generation refused here or by `admit`
            // is let go after the locks: this call holds it still.
            let standing = self.world.load().spec().generation();
            if generation <= standing {
                return Err(StaleGeneration {
                    standing,
                    offered: generation,
                });
            }
            // The generation is put in place inside this call. There a
            // count of sends goes on where its settings stand, and one
            // built new takes over what the standing counts hold. A copy
            // of them is so made under both locks: a taker of the load
            // lock alone waits for it.
            let writer = &mut loads.writer;
            let (world, before) = writer.apply(spec)?;
            // A case's hook runs here, under both locks, between the engine's
            // turn and the publication of the generation's world.
            #[cfg(test)]
            seam::turned();
            // The members are published as they stood.
            writer.replaced(self.world.swap(world));
            drop(loads);
            // A stage the generation kept heard each member as it came.
            // The world that stands is the generation's: the workers lock
            // holds every other apply off.
            let shown = self.world.load();
            Self::tell_members(&workers, |list| shown.applied().tell_built_new(list));
            if let Some(journal) = &self.journal {
                journal.generation(at, generation);
            }
            before
        };
        drop(before);
        Ok(true)
    }

    /// The snapshot as the last publication left it, taken through no lock.
    /// Its identity moves with every publication.
    ///
    /// This door hands an owned pointer, for a reader that keeps a world
    /// across calls. Taking it and dropping it each write the count every
    /// holder of that world shares, so deciding threads that took it would
    /// write one cache line twice a decision. A decision reads the world
    /// through [`deciding`](Self::deciding), which borrows it and writes no
    /// shared count.
    pub fn snapshot(&self) -> Arc<StoreSnapshot> {
        self.world.load_full()
    }

    /// Read the snapshot of this instant under one load, held until `read`
    /// returns: the vetoes it reads, the generation and its engine
    /// ([`StoreSnapshot::spec`]) are of one publication. Like
    /// [`deciding`](Self::deciding) it borrows the world and writes no
    /// shared count. The load is held for as long as `read` runs: a reader
    /// that waits inside keeps that world from being let go.
    pub fn with_snapshot<R>(&self, read: impl FnOnce(&StoreSnapshot) -> R) -> R {
        let world = self.world.load();
        read(&world)
    }

    /// One decision's door: `decide` is handed the world of this instant
    /// under one borrow, with the engine of the generation it was published
    /// under ([`StoreSnapshot::spec`]). What the decision reads of the world,
    /// the engine and the generation's number are then of one load, and the
    /// borrow writes no shared count, so no two deciding threads write one
    /// line through it. A publication that replaces the world meanwhile is
    /// the next decision's: the world handed here stays whole until `decide`
    /// returns.
    pub fn deciding<R>(&self, decide: impl FnOnce(&StoreSnapshot) -> R) -> R {
        decide(&self.world.load())
    }

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// Publish the members of a snapshot at once. The caller holds the
    /// workers lock.
    fn swap_world(&self, workers: &Workers) {
        let mut loads = self.loads.lock();
        let writer = &mut loads.writer;
        let world = writer.lay(workers.rows.keys().copied());
        writer.replaced(self.world.swap(world));
    }

    /// Show the deciders the world a membership write made of the members'
    /// ids, where it made one (`Writer::join`, [`Writer::leave`],
    /// `Writer::replace`). Called under the workers lock, which the row's
    /// own write holds: a row and its id among the published ids are one
    /// step, and the load lock is taken under the workers lock as every
    /// membership write takes it.
    fn show_members(&self, write: impl FnOnce(&mut Writer) -> Option<Arc<StoreSnapshot>>) {
        let mut loads = self.loads.lock();
        let world = write(&mut loads.writer);
        self.show(&mut loads.writer, world);
    }

    /// Tell every member once, by id ([`Membership::Snapshot`]), through
    /// `tell`: a snapshot tells the engine of the generation that stands,
    /// and an apply the stages its generation built new
    /// ([`Applied::tell_built_new`](super::applied::Applied::tell_built_new)).
    /// Called under the workers lock, after the world of those members is
    /// shown and with the load lock let go.
    fn tell_members(workers: &Workers, tell: impl FnOnce(&Membership<'_>)) {
        let mut members: Vec<WorkerId> = workers.rows.keys().copied().collect();
        members.sort_unstable();
        tell(&Membership::Snapshot(&members));
    }

    /// Tell the store's engine one membership word, through the world the
    /// store shows: under the workers lock, with the load lock let go. The
    /// engine tells the generation in force on it, which is the standing
    /// one: an apply holds the workers lock.
    fn tell_engine(&self, word: &Membership<'_>) {
        self.world.load().applied().on_membership(word);
    }

    /// Tell the standing generation's engine what `change` is to it
    /// ([`MembershipChange::as_lifecycle`]). Called by every membership
    /// write under the workers lock, after the write showed its world, and
    /// with the load lock let go: the engine hears the writes in their
    /// order, and an apply, which takes the workers lock, moves no
    /// generation in between. A leave is told after the world that takes
    /// its worker out: no world lists the worker when its write returns,
    /// whoever wrote. A list a holder of worker objects lent can hold it
    /// still. A join is told behind the world that lists its worker. A
    /// write in place that names a new model is told as a join is, and
    /// publishes nothing. A decision takes neither
    /// lock and meets the call at a stage's own lock or at a record of
    /// sent prefixes' own, and nowhere else. One that read its world
    /// before a leave's swap may still name the worker: a stage answers
    /// that from its own state, as the ring fences a pruned id
    /// ([`crate::stages::RETIRED_WORKER_TTL`]).
    fn tell_membership(&self, change: MembershipChange) {
        if let Some(change) = change.as_lifecycle() {
            self.tell_engine(&change);
        }
    }

    /// Tell the engine the models a write took its worker off, under the
    /// id that stands behind the write, and no word where it left none. A
    /// replacement says it behind the world it publishes and behind its
    /// own word: a stage has retired the old id and carried its places to
    /// the new one by then. A registration that stays under its id says it
    /// ahead of its own word.
    fn tell_left(&self, id: WorkerId, models: &[String]) {
        if !models.is_empty() {
            self.tell_engine(&Membership::Left { id, models });
        }
    }

    /// Show the deciders the world a write made, when it made one. Called
    /// with the load lock held: the worlds reach the cell in the order the
    /// writer made them, and the writer takes back the one each replaces.
    fn show(&self, writer: &mut Writer, world: Option<Arc<StoreSnapshot>>) {
        if let Some(world) = world {
            writer.replaced(self.world.swap(world));
        }
    }

    /// Publish `gateway`'s veto on `id` with its hold's end, or its
    /// clearing, at once. Called under the health lock, which serializes
    /// the vetoes' writers, so the published vetoes follow the health
    /// table's own order.
    fn show_veto(
        &self,
        gateway: GatewayId,
        id: WorkerId,
        until: Option<Instant>,
        hold: Option<Instant>,
    ) {
        let mut loads = self.loads.lock();
        let world = loads.writer.veto(gateway, id, until, hold);
        self.show(&mut loads.writer, world);
    }

    /// Publish the lifting of every veto of the gateways in `gone` at once,
    /// in one world. Called under the health lock, as a veto's own write is.
    fn show_gateways_gone(&self, gone: &[GatewayId]) {
        let mut loads = self.loads.lock();
        let world = loads.writer.drop_gateways(gone);
        self.show(&mut loads.writer, world);
    }

    /// The counts one scrape reports.
    pub fn stats(&self) -> StoreStats {
        StoreStats {
            lifecycle_faults: self.lifecycle_faults(),
            engine_faults: self.world.load().applied().faults(),
        }
    }

    /// The shadow counts of the store's engine, each with what it grew by
    /// since `last` read it (`Loaded::shadow_growth`): the counts of the
    /// document the store's newest world holds, the one in force on its
    /// engine. A controller's scrape reads them, under the lock it holds
    /// `last` by. The read takes no lock of the store and none of a
    /// decision.
    #[cfg(feature = "controller")]
    pub(crate) fn shadow_growth(&self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.world.load().front().shadow_growth(last, each);
    }

    /// A worker's row is gone (removed, or replaced by a new incarnation):
    /// the store's tables that live exactly as long as the row leave with
    /// it: the health tables. The vetoes a world
    /// carries are not among them: they leave with the row in the
    /// publication of the membership write that calls this. Nor are the
    /// engine's session pins that name the worker: they stand through
    /// the key's absence ([`Workers::gone`]) and leave where the key does
    /// not return as the worker it was ([`Self::forget_gone`]), at the
    /// store's own write and at a followed one. A row a snapshot drops
    /// keeps them too: its key is filed as gone by this store's own
    /// clock ([`Workers::lay_gone`]), and a worker that returns as the
    /// one it was is pinned by them again. A standby is sent no
    /// pin, so its own are of a term this store led itself. Called under
    /// the workers lock: the health writers take it first, so a write racing
    /// the removal finds the row gone or lands before the tables are
    /// cleared.
    ///
    /// The walk stands out of line, by measurement: built into the
    /// write's body ([`Self::decided`]), it ran slower where a change of
    /// that body moved its loop (the store's view bench,
    /// `member_write/512` and `member_write_spread/512`).
    #[inline(never)]
    fn forget_worker(&self, id: WorkerId) {
        let mut health = self.health.lock();
        health.forget(id);
    }

    /// The keys that stayed away past the absence's time leave the list
    /// at the store's tick, with their pins: a membership that stands
    /// still ends them too, under any rules.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn end_gone(&self, now: Instant) {
        let ended = {
            let mut workers = self.workers.lock();
            if workers.gone.is_empty() {
                return;
            }
            workers.ended_gone(now, self.pins_absence())
        };
        self.forget_gone(&ended);
    }

    /// Keys that left do not return as the workers they were, or stayed
    /// away past the absence's time: their session pins leave the standing
    /// engine's table, in one walk for them all. With the workers lock let
    /// go: the walk is as long as the table, and no writer of the
    /// membership or of a worker's health waits on it.
    fn forget_gone(&self, ids: &[WorkerId]) {
        if ids.is_empty() {
            return;
        }
        self.world.load().spec().engine().pins_forget(ids);
    }

    /// A key is registered again as the worker it was: its session pins
    /// name `new` where they named `old`, in the standing engine's
    /// table. Under the workers lock and behind the
    /// registration's own word, at the store's own write and at a
    /// followed one. The write's world stands by then and lists `new`: a
    /// decision between that world and this call reads a pin on a worker
    /// its world does not list, and that one request is placed by the
    /// rule. Renamed ahead of that world, the pin would name a worker the
    /// standing world did not list yet.
    fn pins_follow(&self, old: WorkerId, new: WorkerId) {
        self.world.load().spec().engine().pins_follow(old, new);
    }

    /// How long a key that left keeps its session pins: the standing
    /// engine's time ([`Engine::pins_absence_micros`](crate::engine::Engine::pins_absence_micros)).
    fn pins_absence(&self) -> Duration {
        Duration::from_micros(self.world.load().spec().engine().pins_absence_micros())
    }

    /// How many worlds the store published since it was made. A write that
    /// changes nothing publishes none, and neither does a status change: a
    /// world holds no worker's status. The gateways one sweep lets go leave
    /// in one.
    pub fn publications(&self) -> u64 {
        self.loads.lock().writer.publications()
    }
}

// ---------------------------------------------------------------- workers

/// The most keys the store files as gone ([`Workers::gone`]). A leave
/// past it forgets the one that left first ([`Workers::file_gone`]). A
/// snapshot past it keeps the list and lets the pins of the keys it
/// would add leave ([`Workers::lay_gone`]): its rows left at one
/// instant, and none of them left before a key on file.
pub(super) const GONE_KEYS: usize = 4_096;

/// A key that left membership while its session pins stand
/// ([`Workers::gone`]).
struct Gone {
    /// The id the key had.
    id: WorkerId,
    /// The instant it left.
    left: Instant,
    /// The registration it stood under: the worker it was.
    facts: WorkerFacts,
}

#[derive(Default)]
struct Workers {
    rows: FxHashMap<WorkerId, Row>,
    by_key: HashMap<String, WorkerId>,
    /// The keys that left by a removal, the store's own or a followed
    /// one, while their session pins stand: one entry a key,
    /// [`GONE_KEYS`] at most. A key registered again as the worker it
    /// was, inside the absence's time ([`MemoryStore::pins_absence`]),
    /// takes its pins under its new id. One that is not, or that stays
    /// away longer, is forgotten. In no journal and no snapshot: a
    /// follower files its own by its own clock, at the removals it
    /// follows and at the rows a snapshot drops ([`Self::lay_gone`]).
    gone: HashMap<String, Gone>,
    epoch: u64,
    /// The store's journal: every membership write passes
    /// [`Writing::tell`], and every status write
    /// [`Writing::follow_status`] or [`Writing::set_status`], which tell
    /// it.
    journal: Option<Arc<dyn Journal>>,
}

/// A member of the store, as the door that wrote it left it. Of its row
/// every entry states two words, beside the id it stands under: the
/// revision its facts stand at and the status the log last told. The
/// member's key stands in the index alone ([`Workers::by_key`]), under
/// one rule: a key the index holds names the member whose row holds that
/// key. Every write keeps it, and a snapshot's lay too, where it names an
/// id twice (`MemoryStore::lay_snapshot`). The row itself is its writer's
/// to hold. The store keeps it only for a door that hands no row before a
/// later change ([`Door::Bare`]), which reads it back here.
enum Row {
    /// Laid by a door that hands no row before a change: the row, whole.
    Kept(Box<WorkerRow>),
    /// Laid by a door whose writer holds the row: the two words alone.
    Handed {
        /// The revision the row's facts stand at.
        revision: u64,
        /// The status the log last told of the row.
        status: WorkerStatus,
    },
}

/// The door a membership write came through: what the store keeps of the
/// row the write lays ([`Row::laid`]).
#[derive(Clone, Copy)]
enum Door {
    /// A door that hands no row before a change: the public
    /// [`MemoryStore::follow`], [`MemoryStore::restore_from`] and
    /// [`MemoryStore::watch_from`]. The store keeps the row it lays, and
    /// the door's next change over the member reads it back.
    Bare,
    /// A door whose writer holds the row and hands it before each later
    /// change: the doors of a holder of worker objects, and the public
    /// [`MemoryStore::follow_handed`]. The store keeps no row.
    Handed,
}

impl Row {
    /// The entry `door` leaves for the `row` its write laid.
    fn laid(row: WorkerRow, door: Door) -> Self {
        match door {
            Door::Bare => Self::Kept(Box::new(row)),
            Door::Handed => Self::handed(&row),
        }
    }

    /// Lay `row` over this entry, as `door` keeps it. A door that keeps
    /// its rows writes into the box a kept row stands in: its change in
    /// place allocates none.
    fn lay(&mut self, row: WorkerRow, door: Door) {
        match (self, door) {
            (Self::Kept(kept), Door::Bare) => **kept = row,
            (entry, _) => *entry = Self::laid(row, door),
        }
    }

    /// The two words of `row`, for a door whose writer holds the row.
    fn handed(row: &WorkerRow) -> Self {
        Self::Handed {
            revision: row.revision,
            status: row.status,
        }
    }

    /// The revision the member's facts stand at.
    fn revision(&self) -> u64 {
        match self {
            Self::Kept(row) => row.revision,
            Self::Handed { revision, .. } => *revision,
        }
    }

    /// The status the log last told of the member.
    fn status(&self) -> WorkerStatus {
        match self {
            Self::Kept(row) => row.status,
            Self::Handed { status, .. } => *status,
        }
    }

    /// The told status moves to `to`.
    fn set_status(&mut self, to: WorkerStatus) {
        match self {
            Self::Kept(row) => row.status = to,
            Self::Handed { status, .. } => *status = to,
        }
    }

    /// The member's row, where the store kept it.
    fn kept(&self) -> Option<&WorkerRow> {
        match self {
            Self::Kept(row) => Some(row),
            Self::Handed { .. } => None,
        }
    }

    /// [`Self::kept`], for the write that takes out of the row what it
    /// keeps.
    fn kept_mut(&mut self) -> Option<&mut WorkerRow> {
        match self {
            Self::Kept(row) => Some(row),
            Self::Handed { .. } => None,
        }
    }

    /// [`Self::kept`], for a cut that drops the member.
    fn into_kept(self) -> Option<WorkerRow> {
        match self {
            Self::Kept(row) => Some(*row),
            Self::Handed { .. } => None,
        }
    }
}

impl Workers {
    /// Whether `before` is the member that stands under `id`, by its key
    /// and its revision. A handed row before a write is held to nothing
    /// else. The revision is read off the member's entry and the key off
    /// the index: a key the index holds names the member whose row holds
    /// that key ([`Row`]), so a row whose key the index holds under `id`
    /// states the member's key. A row whose key names another member, or
    /// none, is not the member's.
    fn stands_as(&self, id: WorkerId, before: &WorkerRow) -> bool {
        let held = self.rows.get(&id);
        before.id == id
            && self.by_key.get(&before.facts.key) == Some(&id)
            && held.is_some_and(|held| held.revision() == before.revision)
    }

    /// The ids of the keys gone longer than `bound` at `now`: they leave
    /// the list, and their pins are the caller's to forget.
    fn ended_gone(&mut self, now: Instant, bound: Duration) -> Vec<WorkerId> {
        let mut ended = Vec::new();
        self.gone.retain(|_, gone| {
            let stays = now.saturating_duration_since(gone.left) <= bound;
            if !stays {
                ended.push(gone.id);
            }
            stays
        });
        ended
    }

    /// The key of `facts` is registered again at `now` and leaves the
    /// list. The id its pins follow from is returned where the key left
    /// inside `bound` as the worker `facts` registers. The ids whose pins
    /// leave now come with it: the key's own where another worker
    /// registers or it stayed away longer, and those of the keys gone
    /// longer than `bound`.
    fn take_gone(
        &mut self,
        facts: &WorkerFacts,
        now: Instant,
        bound: Duration,
    ) -> (Option<WorkerId>, Vec<WorkerId>) {
        let returned = self.gone.remove(&facts.key);
        let mut ended = self.ended_gone(now, bound);
        let old = returned.and_then(|gone| {
            let inside = now.saturating_duration_since(gone.left) <= bound;
            if inside && same_worker(&gone.facts, facts) {
                return Some(gone.id);
            }
            ended.push(gone.id);
            None
        });
        (old, ended)
    }

    /// Files the key of `facts` as gone at `now`, under the id it had. The
    /// ids whose pins leave now are returned: the keys gone longer than
    /// `bound`, and the one that left first where the list is full.
    fn file_gone(
        &mut self,
        facts: WorkerFacts,
        id: WorkerId,
        now: Instant,
        bound: Duration,
    ) -> Vec<WorkerId> {
        let mut ended = self.ended_gone(now, bound);
        if self.gone.len() >= GONE_KEYS {
            let first = self.gone.iter().min_by_key(|(_, gone)| gone.left);
            let first = first.map(|(key, _)| key.clone());
            if let Some(gone) = first.and_then(|key| self.gone.remove(&key)) {
                ended.push(gone.id);
            }
        }
        self.gone.insert(
            facts.key.clone(),
            Gone {
                id,
                left: now,
                facts,
            },
        );
        ended
    }

    /// A snapshot's rows are laid: the session pins take the steps of the
    /// writes the snapshot stands for. `left` holds the rows it did not
    /// keep, each by the id it had, as their writer handed them. A key
    /// the index holds again, of `left` or of the list, was registered
    /// again: its pins follow to its new id where it is the worker it
    /// was, the pairs returned first. Another worker's pins leave, with
    /// those of the keys gone longer than `bound`: the ids returned
    /// second. A row of `left` whose key the index does not hold left: it
    /// is filed as gone at `now`, as a followed removal files it, and
    /// where the list is full its pins leave now.
    ///
    /// The worker a key was registered again as is read off the row laid
    /// under its id ([`laid_row`]): `handed` holds the snapshot's rows by
    /// id where their door keeps none in the store.
    fn lay_gone(
        &mut self,
        handed: &FxHashMap<WorkerId, &WorkerRow>,
        left: impl Iterator<Item = (WorkerId, WorkerFacts)>,
        now: Instant,
        bound: Duration,
    ) -> (Vec<(WorkerId, WorkerId)>, Vec<WorkerId>) {
        let mut follows = Vec::new();
        let mut ended = self.ended_gone(now, bound);
        let (rows, by_key) = (&self.rows, &self.by_key);
        let same = |facts: &WorkerFacts, new: WorkerId| {
            laid_row(rows, handed, new).is_some_and(|laid| same_worker(facts, &laid.facts))
        };
        self.gone.retain(|key, gone| {
            let Some(&new) = by_key.get(key) else {
                return true;
            };
            if same(&gone.facts, new) {
                follows.push((gone.id, new));
            } else {
                ended.push(gone.id);
            }
            false
        });
        for (old, facts) in left {
            match by_key.get(&facts.key) {
                Some(&new) if same(&facts, new) => follows.push((old, new)),
                Some(_) => ended.push(old),
                None if self.gone.len() < GONE_KEYS => {
                    let gone = Gone {
                        id: old,
                        left: now,
                        facts,
                    };
                    self.gone.insert(gone.facts.key.clone(), gone);
                }
                None => ended.push(old),
            }
        }
        (follows, ended)
    }

    /// The row under `id` when `revision` is still its revision. A status
    /// a holder of worker objects tells is its one caller.
    #[cfg(any(test, feature = "worker-host"))]
    fn guarded(&mut self, id: WorkerId, revision: u64) -> Option<&mut Row> {
        self.rows
            .get_mut(&id)
            .filter(|row| row.revision() == revision)
    }
}

/// Tells the journal, at its drop, that a write's locks are let go
/// ([`Journal::released`]). A write takes it before its first lock: what a
/// scope takes first it drops last.
struct Released<'a>(Option<&'a dyn Journal>);

impl Drop for Released<'_> {
    fn drop(&mut self) {
        if let Some(journal) = self.0 {
            journal.released();
        }
    }
}

/// The membership lock as a journaled write holds it. The fields drop in
/// their order: the lock, then the word to the journal that the write's
/// locks are let go. What the journal wakes for a write, it wakes behind
/// no writer and no reader of the rows.
struct Writing<'a> {
    workers: MutexGuard<'a, Workers>,
    /// The place of the leader's event the write applies, for the journal:
    /// none for a write of the store's own.
    at: Option<Position>,
    /// The term the write is made under, for the journal: none for a
    /// writer that names no term.
    term: Option<u64>,
    _released: Released<'a>,
}

impl Deref for Writing<'_> {
    type Target = Workers;

    fn deref(&self) -> &Workers {
        &self.workers
    }
}

impl DerefMut for Writing<'_> {
    fn deref_mut(&mut self) -> &mut Workers {
        &mut self.workers
    }
}

/// The row a snapshot laid under `id`: the row the store kept, or the
/// snapshot's own where its door keeps none in the store (`handed`, the
/// snapshot's rows by id).
fn laid_row<'a>(
    rows: &'a FxHashMap<WorkerId, Row>,
    handed: &FxHashMap<WorkerId, &'a WorkerRow>,
    id: WorkerId,
) -> Option<&'a WorkerRow> {
    let kept = rows.get(&id).and_then(Row::kept);
    kept.or_else(|| handed.get(&id).copied())
}

/// The models a kept `row` serves, as the one shared list a status entry
/// holds: what a status tells where its writer handed no list. Each id is
/// copied, under the membership lock. A door that hands none asks it, of
/// a row such a door laid ([`Row::kept`]).
fn table_models(row: &WorkerRow) -> Arc<[String]> {
    row.facts.models.as_slice().into()
}

/// A change is recorded through the write's guard alone: a path that takes
/// the membership lock bare has no way to journal a write, so none is
/// journaled whose release the journal does not hear.
impl Writing<'_> {
    /// The epoch's step for a change the journal took ([`Self::tell`]).
    fn step(&mut self) {
        self.workers.epoch += 1;
    }

    /// Tell the journal `change` ahead of the epoch's step, with the epoch
    /// that step gives and the term the write is made under
    /// ([`Journal::member`]). Whether the write goes on: a journal says no
    /// to a write whose term its store does not lead, and nothing has
    /// moved then. A store with no journal has no term to lead.
    fn tell(
        &self,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        let epoch = self.workers.epoch + 1;
        let journal = self.workers.journal.as_ref();
        journal.is_none_or(|journal| journal.member(self.at, self.term, epoch, change, row, left))
    }

    /// Write a status the store follows on the row under `id`: the row
    /// left `from` and takes `to`. Whether it fits the table: the row
    /// stands in the status it leaves, and one that does not writes
    /// nothing and tells nothing. The journal is told first
    /// ([`Journal::status`]): the change, the models the row serves and
    /// the epoch the step gives, and no row. `models` is the list its
    /// writer handed. A writer that hands none tells the kept row's,
    /// copied here where a journal stands ([`table_models`]), and writes
    /// nothing where the store kept no row. Its writer
    /// names no term, so the journal takes it. Behind the
    /// telling stand the field's write and the epoch's step. The row is
    /// looked up once, and no row is copied: the twin of
    /// `Writing::set_status` for a told status.
    fn follow_status(
        &mut self,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        models: Option<Arc<[String]>>,
    ) -> bool {
        let (at, term) = (self.at, self.term);
        let workers = &mut *self.workers;
        let held = workers.rows.get_mut(&id);
        let Some(held) = held.filter(|held| held.status() == from) else {
            return false;
        };
        if let Some(journal) = &workers.journal {
            // A status entry names its row's models. A writer that hands
            // none tells the kept row's. Where the store kept no row, the
            // status has no entry to tell and is not written.
            let Some(models) = models.or_else(|| held.kept().map(table_models)) else {
                return false;
            };
            let epoch = workers.epoch + 1;
            let goes_on = journal.status(at, term, epoch, id, from, to, models);
            debug_assert!(goes_on, "a write that names no term goes on");
        }
        // The revision counts a row's stated facts: a status change leaves
        // it, here as in the leader's own write.
        held.set_status(to);
        workers.epoch += 1;
        true
    }

    /// Write `status` on the row under `id`, under the hold's term. The
    /// journal is told first ([`Journal::status`]): the change, the models
    /// the row serves and the epoch the step gives, and no row. `models`
    /// is the list its writer handed. A writer that hands none tells the
    /// kept row's, copied here where a journal stands
    /// ([`table_models`]), and writes nothing where the store kept no
    /// row. Where the
    /// journal refuses the hold's term, nothing has moved. Behind a yes
    /// stand two moves alone, and neither refuses: the field's write and
    /// the epoch's step. The row is looked up once, and no row is copied.
    /// A status a holder of worker objects tells is its one caller.
    #[cfg(any(test, feature = "worker-host"))]
    fn set_status(
        &mut self,
        id: WorkerId,
        status: WorkerStatus,
        models: Option<Arc<[String]>>,
    ) -> StatusSet {
        let (at, term) = (self.at, self.term);
        let workers = &mut *self.workers;
        let Some(held) = workers.rows.get_mut(&id) else {
            return StatusSet::Stood;
        };
        let from = held.status();
        if from == status {
            return StatusSet::Stood;
        }
        if let Some(journal) = &workers.journal {
            // As a followed status: a writer that hands no models tells
            // the kept row's, and writes nothing where the store kept none.
            let Some(models) = models.or_else(|| held.kept().map(table_models)) else {
                return StatusSet::Refused;
            };
            let epoch = workers.epoch + 1;
            if !journal.status(at, term, epoch, id, from, status, models) {
                return StatusSet::Refused;
            }
        }
        // The revision counts the row's stated facts: a status change
        // leaves it, so the holder of a row's revision stays current while
        // the worker's health moves.
        held.set_status(status);
        workers.epoch += 1;
        StatusSet::Moved
    }
}

/// What a status write under a hold of the membership lock made
/// ([`Writing::set_status`]).
#[cfg(any(test, feature = "worker-host"))]
enum StatusSet {
    /// The status moved.
    Moved,
    /// Nothing to write: the row holds the status already, or no row
    /// stands.
    Stood,
    /// Nothing moved: the journal refused the hold's term, or the write
    /// handed no models for an entry of a member whose row the store did
    /// not keep.
    Refused,
}

impl MemoryStore {
    /// The word to the journal, at its drop, that a write's locks are let
    /// go.
    fn releasing(&self) -> Released<'_> {
        Released(self.journal.as_deref())
    }

    /// The membership lock for a write the journal is told with `at`: the
    /// place of the leader's event a standby's applier applies by it.
    fn writing_at(&self, at: Option<Position>) -> Writing<'_> {
        self.hold(at, None)
    }

    /// The membership lock for a write made under `term`: the journal
    /// takes its event only while the store leads that term. A holder of
    /// worker objects is its one caller in the product, with the term its
    /// own caller names or with none: a change it decided, and a status
    /// it tells. The cases' own roads into the table take it with none.
    #[cfg(any(test, feature = "worker-host"))]
    fn writing_under(&self, term: Option<u64>) -> Writing<'_> {
        self.hold(None, term)
    }

    /// The membership lock for a write the journal is told: every path
    /// that records a change takes the lock here.
    fn hold(&self, at: Option<Position>, term: Option<u64>) -> Writing<'_> {
        let released = self.releasing();
        Writing {
            workers: self.workers.lock(),
            at,
            term,
            _released: released,
        }
    }
}

#[cfg(feature = "worker-host")]
use super::health::{HealthWrite, LeadWord};

/// The status the journal last told of each row, at one place of the log
/// ([`MemoryStore::told`]).
#[cfg(feature = "worker-host")]
#[derive(Debug)]
pub(crate) struct Told {
    /// The last journaled write the statuses hold, with its term; the
    /// default for a store with no journal.
    pub(crate) at: Position,
    /// The membership epoch.
    pub(crate) epoch: u64,
    statuses: FxHashMap<WorkerId, WorkerStatus>,
}

#[cfg(feature = "worker-host")]
impl Told {
    /// The status the journal last told of the row `id`. `None` for a
    /// row that does not stand at that place.
    pub(crate) fn status(&self, id: WorkerId) -> Option<WorkerStatus> {
        self.statuses.get(&id).copied()
    }
}

#[cfg(feature = "worker-host")]
impl MemoryStore {
    /// Whether the store tells a journal its writes. It is fixed where the
    /// store is built, and read under no lock: a holder of worker objects
    /// builds what a status entry names only for a store that tells one
    /// ([`Self::status_told`]).
    pub(crate) fn journals(&self) -> bool {
        self.journal.is_some()
    }

    /// The told status of every row: the status its last write left, which
    /// a journaled store told its journal. It comes with the journal's
    /// place and the membership epoch, all read in one hold of the
    /// membership lock. A store with no journal answers the default place.
    /// A status write holds that lock across its telling and its apply,
    /// so no status stands half told here. The hold copies a place and one
    /// status a row, and no row.
    ///
    /// The told status is the log's own word, kept beside the epoch:
    /// no copy of what a decision reads. A decision reads a
    /// worker's status on its object. The told status has eight readers:
    ///
    /// - the proof of a leader's unproven list, which asks whether a row
    ///   is told pending (`MemoryStore::list_proof`, a controller's);
    /// - the next status event, which says the status its row moved from
    ///   ([`Self::status_told`]);
    /// - the event of a row changed in place, which carries it: a status
    ///   moves by its own event alone ([`Self::follow_objects`]);
    /// - the event of a row a write takes out, which its writer handed
    ///   and which is told in it ([`Self::decided`]);
    /// - a first copy, which the holder of the worker objects cuts with
    ///   each row's told status (`Objects::checkpoint`,
    ///   `Objects::rows_serving`), by this read;
    /// - a tell the store refused, whose object takes the told status
    ///   back (`Objects::table_status`);
    /// - a holder that follows its leader's log, which lays on an object
    ///   the status the log told of its row (`Objects::copy_status`);
    /// - a status event the store follows, which is written only where
    ///   its row stands in the status the event left
    ///   (`Writing::follow_status`).
    ///
    /// A first copy reads it by this read. A tell the store refused and a
    /// holder that follows its leader's log read one row's
    /// ([`Self::told_status`]). The others read it inside a write's body,
    /// off the entry the write is about, whether the write lands or is
    /// refused.
    pub(crate) fn told(&self) -> Told {
        let workers = self.workers.lock();
        let at = self
            .journal
            .as_ref()
            .map_or_else(Position::default, |journal| journal.head());
        let statuses = workers
            .rows
            .iter()
            .map(|(id, held)| (*id, held.status()))
            .collect();
        Told {
            at,
            epoch: workers.epoch,
            statuses,
        }
    }

    /// The told status of one row ([`Self::told`]): the status the table
    /// holds for the row `id`, where the row stands at `revision`. `None`
    /// where no row stands under the id, and where the row stands at
    /// another revision. One hold of the membership lock copies one
    /// status, and no row.
    ///
    /// A holder of worker objects reads it under an object's mutation
    /// lock, for the status the object takes from the log's word
    /// (`Objects::table_status`). `revision` is the row's revision the
    /// object was built from. The test rests on the member's entry, which
    /// holds the revision. It keeps the status of a row the holder
    /// has not laid again off the object of the row before. A row of
    /// another history under the same id and revision passes it.
    pub(crate) fn told_status(&self, id: WorkerId, revision: u64) -> Option<WorkerStatus> {
        let workers = self.workers.lock();
        let held = workers.rows.get(&id)?;
        (held.revision() == revision).then_some(held.status())
    }

    /// The instant the row under `id` was admitted at, where the store
    /// kept the row ([`Row::kept`]). `None` where no member stands under
    /// the id, and for a member whose row the store did not keep. One hold
    /// of the membership lock copies one instant, and no row.
    ///
    /// A holder of worker objects reads it where an event told through it
    /// changes in place a row that has no object: a row a door that hands
    /// none laid, around the holder (`Objects::follow_at`). The wire tells
    /// a row's age and not this instant, and the store lays such a change
    /// over the row it kept, whose instant stays. The object the event
    /// lays takes that instant, so the row the holder hands at the next
    /// change states it.
    #[cfg_attr(
        not(any(test, feature = "follower", feature = "controller")),
        expect(
            dead_code,
            reason = "a standby and a gateway's watcher lay a row told through the holder"
        )
    )]
    pub(crate) fn admitted_at(&self, id: WorkerId) -> Option<Instant> {
        let workers = self.workers.lock();
        let kept = workers.rows.get(&id).and_then(Row::kept);
        kept.map(|row| row.admitted_at)
    }

    /// Whether a row stands under `id`. One hold of the membership lock,
    /// and no row copied. A holder of worker objects asks it where a step
    /// of a removal unwound: the removal's second step is owed where the
    /// row left (`Objects::remove`).
    pub(crate) fn holds(&self, id: WorkerId) -> bool {
        self.workers.lock().rows.contains_key(&id)
    }

    /// Every member with the fingerprint of its registration key
    /// ([`fingerprint`] over the key's bytes), in no order: the index of
    /// keys, walked once in one hold of the membership lock. Two keys that
    /// share a fingerprint both stand in the list. A link's keeper asks it
    /// behind a snapshot its watch laid, for the keys its link states. A
    /// controller asks it where a gateway's page names by its key a worker
    /// it does not list. No request's road asks it.
    #[cfg_attr(
        not(any(feature = "follower", feature = "controller")),
        expect(
            dead_code,
            reason = "a link's keeper and a controller's session read the keys"
        )
    )]
    pub(crate) fn keyed(&self) -> Vec<(WorkerId, u64)> {
        let workers = self.workers.lock();
        let keyed = |(key, id): (&String, &WorkerId)| (*id, fingerprint(key.as_bytes()));
        workers.by_key.iter().map(keyed).collect()
    }

    /// How many gateways hold a standing veto on each worker at `now`: one
    /// pass over the vetoes in one hold of the health lock, for an
    /// operator's read of the rows' health. A veto stands until its
    /// instant, as a decision's mask reads it. A worker no gateway vetoes
    /// is in no entry.
    #[cfg(feature = "controller")]
    pub(crate) fn vetoing(&self, now: Instant) -> FxHashMap<WorkerId, u32> {
        let health = self.health.lock();
        let mut vetoing = FxHashMap::default();
        for ((_, worker), until) in &health.vetoes {
            if *until > now {
                *vetoing.entry(*worker).or_insert(0) += 1;
            }
        }
        vetoing
    }

    /// One membership write this replica's worker objects decided, applied
    /// as their holder tells it: a leader's side of [`Self::follow`], over
    /// the one body ([`Self::decided`]). The holder decided the change over
    /// its objects and built the object of the row the change leaves. The
    /// store steps its own epoch and journals the write as its own. `row`
    /// is that row, and none for a removal.
    ///
    /// `seen` is the revision of the row the holder decided over, and none
    /// where it read no row under the key. The member must stand at
    /// that revision still, under this hold of the membership lock.
    /// A writer outside the
    /// holder's turn can move the row between the holder's read and this
    /// call: a change handed to the store around the holder
    /// ([`Self::follow`]) takes no turn of the holder.
    ///
    /// `before` is the row before the change, as the holder states it of
    /// its object in its turn: the row a change in place is laid over, a
    /// removal's row, a replacement's old life, and none for a
    /// registration. The journal is told a row the write takes out: of
    /// the rows such a write tells, the table gives a status alone. The
    /// store holds `before` to the member's key and revision, and reads
    /// every other fact of the row before off it ([`Self::decided`]).
    ///
    /// A worker object's status leads its row's. The holder read `row`'s
    /// off the object, and the rule every writer decides by handed it on
    /// to a key's next life ([`WorkerRow::hands_on`]): the store takes
    /// that. A row changed in place keeps the status the entry holds: a
    /// status moves by its own event alone, and the holder tells the
    /// object's behind the write ([`Self::status_told`]). A row the write
    /// takes out is told in the status the entry held too, which the one
    /// body lays over it for a leader and a standby alike
    /// ([`Self::decided`]).
    ///
    /// `term` is the term the write is made under, where its writer names
    /// one: a door's call. It goes to the journal with the write's event,
    /// ahead of every move of the tables ([`Self::decided`]). The journal
    /// compares it in the take of its lock that gives the event its place.
    /// Where the store has left the term, the journal takes no event and
    /// the store moves nothing. A writer that names none is journaled as
    /// the store's own.
    ///
    /// Whether the store took the change. One it does not take writes
    /// nothing: another writer moved the row under the holder's turn, the
    /// change does not fit the tables, as [`Self::follow`] says it, or the
    /// store has left the write's term.
    pub(crate) fn follow_objects(
        &self,
        change: MembershipChange,
        mut row: Option<WorkerRow>,
        seen: Option<u64>,
        before: Option<&mut WorkerRow>,
        term: Option<u64>,
    ) -> bool {
        let workers = self.writing_under(term);
        let table = |id: WorkerId| workers.rows.get(&id);
        // The member the change was decided over, as its entry stands now.
        let over = match change {
            MembershipChange::Registered { .. } => None,
            MembershipChange::Replaced { old, .. } => table(old),
            MembershipChange::Relabelled { id }
            | MembershipChange::Resized { id }
            | MembershipChange::Removed { id } => table(id),
            // A status is told by its own entry.
            MembershipChange::StatusChanged { .. } => return false,
        };
        if over.map(Row::revision) != seen {
            return false;
        }
        if let (Some(row), Some(over)) = (&mut row, over) {
            if !matches!(change, MembershipChange::Replaced { .. }) {
                row.status = over.status();
            }
        }
        self.decided(workers, Instant::now(), change, row, before, Door::Handed)
    }

    /// The status this replica's worker object states for the row `id`,
    /// told by the holder of the objects: a leader's side of a told status
    /// ([`Self::follow`]). The object's status leads. Its holder tells each
    /// move here: a probe's verdict, a connect signal and a drain. The
    /// store steps its own epoch and journals the write as its own.
    ///
    /// `revision` is the row's revision the object was built from. The
    /// member must stand at it still, under this hold of the
    /// membership lock: a stale status is dropped, never written onto a
    /// successor.
    ///
    /// `word` is the writer's word of its lead. The store asks its read
    /// behind the lock the write waits for. Where it says no, the status
    /// is stale: a term that ended while the write waited there moves no
    /// status and tells the journal nothing. It is asked under the store's
    /// lock and takes none of the store's: a lock it takes is never held
    /// by its writer across a write of the store. A writer with no term
    /// to end hands a word that always holds.
    ///
    /// The word's term goes to the journal with the event, ahead of the
    /// table's move ([`Journal::status`]). The journal compares it in the
    /// take of its lock that gives the event its place. Where the store
    /// has left the term, the journal takes no event, the store moves
    /// nothing, and the status is stale.
    ///
    /// `models` are the models the object serves, read by its holder under
    /// the hold that read the status and handed ahead of this lock. The
    /// journal is told them with the status, and no row: of the member's
    /// entry a leader's status entry holds the status it left alone. A
    /// holder hands a list only where the store tells a journal
    /// ([`Self::journals`]), so a host that tells none builds none. A
    /// status that comes with none to a store that tells one names the
    /// models of the row the store kept. It is stale where the store kept
    /// none: of a member its holder wrote it keeps no row.
    ///
    /// What the write found: the status moved; it stood, because the row
    /// holds it already; the row left `revision`; or no row stands.
    pub(crate) fn status_told(
        &self,
        id: WorkerId,
        status: WorkerStatus,
        revision: u64,
        word: LeadWord<'_>,
        models: Option<Arc<[String]>>,
    ) -> HealthWrite {
        let mut workers = self.writing_under(word.term);
        let Some(row) = workers.guarded(id, revision) else {
            // Judged against nothing: stale where a row stands under
            // another revision, no row where none stands.
            return if workers.rows.contains_key(&id) {
                HealthWrite::Stale
            } else {
                HealthWrite::NoRow
            };
        };
        if !(word.leads)() {
            return HealthWrite::Stale;
        }
        let from = row.status();
        match workers.set_status(id, status, models) {
            StatusSet::Moved => HealthWrite::Moved { from, to: status },
            StatusSet::Stood => HealthWrite::Stood(from),
            StatusSet::Refused => HealthWrite::Stale,
        }
    }
}

/// The membership store, as its host reads it: the epoch of its last write,
/// and the reader of the counts the host keeps of its workers. Neither
/// entry reads a row.
///
/// Neither writes one. A host writes a row through the holder of its
/// worker objects. A store with no holder takes a decided change
/// ([`MemoryStore::follow`]). Its own write hands that call
/// the default place. A journaled store journals it only under a term the
/// store took.
///
/// Every write moves the store's epoch; a write of a row's facts moves the
/// row's revision, a status change does not. The store keeps no log of
/// its changes. A journaled store tells each write to its journal
/// ([`Journal::member`], and a status write
/// [`Journal::status`]), and a watcher reads
/// the journal's log. A
/// snapshot carries the
/// facts the gateways' pools derive from (role, wire modes, engine kind,
/// reachability), never a pool list.
///
/// A write is answered once its row is written, told to the journal and
/// counted in the epoch, and it is in force for decisions when it answers:
/// a join lists its member and a leave takes its member out in the
/// write's own step, and no call publishes, wakes or waits. A status
/// change publishes nothing: a decision reads a worker's status on its
/// worker object, which the holder of the objects moves with the row's.
///
/// A host with a holder reads a row off its worker objects:
/// `Objects::read_row`, `Objects::read_row_under` and
/// `Objects::checkpoint`, under the `worker-host` feature. Each takes the
/// holder's turn, so code that runs inside that turn calls none of them:
/// the read never returns there. The store calls its journal inside the
/// turn of a holder's write of a row,
/// [`Journal::released`] too, and of its cut
/// ([`Journal::head`]). A journal is told the row a
/// write leaves and the one it takes out
/// ([`Journal::member`]). A host with no holder
/// reads no row of the store: it keeps the rows it handed the store.
impl MemoryStore {
    /// The epoch of the last write.
    pub fn epoch(&self) -> u64 {
        self.workers.lock().epoch
    }

    /// Gives the store its host's reader of a worker's count: for a
    /// worker's id, the handle of the count the host keeps of that worker's
    /// requests ([`HostCount`]), or none for a worker it keeps no count
    /// of. A door of the leases asks it where a side books a worker, and
    /// the file keeps the handle it answered: the side frees on that
    /// handle and asks no second time. So a lease booked on a count frees
    /// on that count, whatever the host answers for the id by then.
    ///
    /// Given once: the first stays, and the answer says whether this one
    /// was kept. A store given none books nothing, and so does a side
    /// whose worker the reader answers none for.
    ///
    /// The reader is asked under a turn of the leases' files, or under no
    /// lock of the store. It answers a handle it owns or none and steps no
    /// count. It takes no door's turn, no document door's lock, no object's
    /// mutation lock and no lock of the store. The crate's holder of worker
    /// objects answers under its entries' read lock alone
    /// (`Objects::count_of`, under the `worker-host` feature): the order of
    /// the locks is said once there, at the holder's turn.
    #[must_use = "the first reader stays: one the store did not keep is never asked"]
    pub fn counted_by(
        &self,
        reader: impl Fn(WorkerId) -> Option<Arc<dyn HostCount>> + Send + Sync + 'static,
    ) -> bool {
        self.counted.set(Box::new(reader)).is_ok()
    }
}

// ----------------------------------------------------------------- health

#[derive(Default)]
struct HealthTables {
    /// A gateway's veto on a worker, until the instant. The veto's hold is
    /// the world's alone: no answer of this table turns on it.
    vetoes: FxHashMap<(GatewayId, WorkerId), Instant>,
}

impl HealthTables {
    /// Drop every gateway's veto on the worker.
    fn forget(&mut self, id: WorkerId) {
        self.vetoes.retain(|(_, worker), _| *worker != id);
    }

    /// Drop the vetoes of every gateway in `gone`, a sorted list, on every
    /// worker: one pass over the vetoes for them all.
    fn forget_gateways(&mut self, gone: &[GatewayId]) {
        self.vetoes
            .retain(|(owner, _), _| gone.binary_search(owner).is_err());
    }
}

/// Where a gateway's own health words are written. The pool's view is the
/// prober's, on the worker objects; a gateway's breaker and liveness
/// vetoes are its own and mask the worker for that gateway alone.
impl MemoryStore {
    /// A gateway's standing veto on a worker until `until`; `None` clears
    /// it. A veto standing across a reconnect is re-asserted in the
    /// gateway's `Hello`. The store keeps no kind of a veto. It keeps two
    /// ends: the veto's, and the hold's where a part of the veto is one no
    /// rule may lift, as a breaker's open window is
    /// ([`gateway_veto_noted`](Self::gateway_veto_noted) writes both). A
    /// veto written here tells no kind, so the whole of it holds: a
    /// decision reads it as an open breaker's to its end, and no rule
    /// lifts it. A caller that means a doubt of the worker's liveness, the
    /// veto the all-vetoed rule lifts as its last resort, says so through
    /// the noted door, with no hold. A veto for a worker without a row
    /// (never registered, or
    /// removed) writes nothing; the clear needs no such guard. A worker
    /// with a row is a member of the world that stands, so the world this
    /// write leaves carries the veto on one of its members. A gateway
    /// gone past its grace period takes its vetoes with it
    /// ([`Self::drop_gateways`]).
    /// The controller's presence table alone writes a gateway's vetoes,
    /// through the note it keeps of them. A veto set around the table never
    /// counts against the gateway's ceiling of vetoes. One lifted around it
    /// can still count until its own instant, the gateway's next frame for
    /// that worker, its next list, or its first frame at the ceiling after
    /// a membership write.
    pub fn gateway_veto(&self, gateway: GatewayId, id: WorkerId, until: Option<Instant>) {
        match until {
            Some(until) => {
                // Under the workers lock, taken before the health lock as
                // every writer takes it: a veto landing after the worker's
                // removal (a breaker opening on a torn-down worker's
                // failures) would re-create its entry for good.
                let workers = self.workers.lock();
                if !workers.rows.contains_key(&id) {
                    return;
                }
                let mut health = self.health.lock();
                health.vetoes.insert((gateway, id), until);
                // No kind is told through this door, so the veto holds to
                // its end: no rule lifts a veto it cannot name.
                self.show_veto(gateway, id, Some(until), Some(until));
            }
            None => {
                let mut health = self.health.lock();
                health.vetoes.remove(&(gateway, id));
                self.show_veto(gateway, id, None, None);
            }
        }
    }

    /// [`gateway_veto`](Self::gateway_veto) for a caller that keeps a note
    /// of the gateway's vetoes on the worker, with the veto's hold. The
    /// note's check and the write run under the store's locks taken once,
    /// so no row leaves or comes back between them. `hold` is the end of
    /// the part of the veto no rule may lift, and `None` where the whole
    /// veto is a doubt of the worker's liveness. The store keeps it beside
    /// `until` and never past it: while it stands a decision of the
    /// gateway reads the worker as behind an open breaker, and from then
    /// to the veto's own end as doubted. The caller alone knows a veto's
    /// kinds and says which of them hold. `stands` says the note keeps an
    /// end that stands at `now` apart from this write. Where it does and
    /// the store shows no veto of the gateway on the worker at `now`, the
    /// worker's row left since the note was written, with its vetoes:
    /// nothing is written and the caller is told. A row registered again
    /// under the same id is never written an end of the row before it.
    pub fn gateway_veto_noted(
        &self,
        gateway: GatewayId,
        id: WorkerId,
        until: Option<Instant>,
        hold: Option<Instant>,
        stands: bool,
        now: Instant,
    ) -> VetoWrite {
        // The workers lock first, as every writer takes it, and held to the
        // end: a row leaves and comes back under it, so the note's check
        // and the write read one membership.
        let workers = self.workers.lock();
        let mut health = self.health.lock();
        // Asked only behind a note: a write with none reads no entry.
        let left = stands
            && !health
                .vetoes
                .get(&(gateway, id))
                .is_some_and(|until| *until > now);
        if left {
            return VetoWrite::Left;
        }
        match until {
            Some(until) => {
                if !workers.rows.contains_key(&id) {
                    return VetoWrite::NoRow;
                }
                health.vetoes.insert((gateway, id), until);
                self.show_veto(gateway, id, Some(until), hold);
            }
            None => {
                health.vetoes.remove(&(gateway, id));
                self.show_veto(gateway, id, None, None);
            }
        }
        VetoWrite::Written
    }

    /// Whether `gateway` vetoes the worker at `now`.
    pub fn vetoed(&self, gateway: GatewayId, id: WorkerId, now: Instant) -> bool {
        self.health
            .lock()
            .vetoes
            .get(&(gateway, id))
            .is_some_and(|until| *until > now)
    }
}

// ------------------------------------------------------------------ loads

/// The world's write side, behind its lock.
struct Loads {
    writer: Writer,
}

// ----------------------------------------------------------------- leases

/// The leases on file, the ids the store mints for a decision's, and the
/// order their dispatch deadlines fall due in.
struct Leases {
    term: u64,
    records: FxHashMap<Key, Held>,
    /// The decode side of each pair's lease on file: a place for each
    /// record that carries the mark of a pair's lease
    /// ([`LeaseRecord::decode`]) and for no other, named by the record's
    /// entry ([`Held::decode`]). A record and its place are laid under
    /// one hold of the turn ([`Leases::file`], and a decision's issue of
    /// a pair, `issue_decided_pair`) and leave under one
    /// ([`Leases::leave`]): no other door lays or takes either.
    decodes: Decodes,
    /// The block of the term's counter the file mints from, as far as it
    /// minted into it ([`MemoryStore::issue_decided`]).
    minted: Minted,
    /// Every lease filed as issued, by its dispatch deadline, the earliest
    /// first. A lease that left the file or was dispatched keeps its place
    /// until the issues that follow step over it, so no door searches the
    /// queue to take a place out: it holds the leases that wait for a
    /// dispatch, and behind the first of those the places of what one
    /// dispatch deadline issued. One door reads it through, a request
    /// asked again's, for the lease its earlier ask was issued.
    due: VecDeque<(Instant, Key)>,
    /// When a sweep next asks the file, shared with the file so a sweep
    /// can pass it without taking its turn ([`NextDue`]).
    next_due: Arc<NextDue>,
    /// The leases the dispatch deadline's end took off the file, each as
    /// that end found it: a dispatch said late files one again
    /// ([`Leases::filed_again`]). The file keeps them inside two bounds,
    /// and holds no table while it remembers none ([`Remembered`]).
    remembered: Remembered,
    /// Each gateway's leases on this file with a side in flight
    /// ([`Leases::is_live`]), kept at the writes that turn that word
    /// ([`Leases::flown`]). A gateway's entry is laid at its first such
    /// lease on the file and leaves at its last. The table so holds the
    /// gateways with a lease in flight here and nothing else. An
    /// operator's snapshot reads it
    /// ([`MemoryStore::in_flight_by_gateway`]).
    #[cfg(feature = "controller")]
    in_flight: FxHashMap<GatewayId, u32>,
}

/// How many gateways a file's table of leases in flight holds at least
/// from the file's making ([`Leases::in_flight`]). Past what the table
/// holds, a gateway's first lease in flight on the file grows it, under
/// the turn of the write that lays its entry.
#[cfg(feature = "controller")]
const GATEWAYS_LAID: usize = 64;

/// When a sweep next asks a file, as microseconds from the store's origin
/// plus one. Zero while the sweep found its queue empty. One where the
/// queue's first place is new and no sweep has read it. Else the deadline
/// the sweep read at the first place on its last visit.
///
/// A deciding thread reads no clock for it: an issue marks a new first
/// place with one store, and the places its issues step over leave the
/// word as it is. The word is then the first place's deadline or earlier,
/// never later, and an early one costs the sweep one visit.
///
/// Relaxed: every store is made under the file's turn, and the sweep's
/// read may lag by a pass.
struct NextDue {
    origin: Instant,
    at: AtomicU64,
}

impl NextDue {
    fn new(origin: Instant) -> Self {
        Self {
            origin,
            at: AtomicU64::new(0),
        }
    }

    fn word(&self, at: Instant) -> u64 {
        micros(self.origin, at).saturating_add(1)
    }

    /// The queue's first place is new: the next sweep asks the file.
    fn ask(&self) {
        self.at.store(1, Relaxed);
    }

    /// The first place's deadline as the turn's holder reads it, or none
    /// for an empty queue.
    fn set(&self, at: Option<Instant>) {
        self.at.store(at.map_or(0, |at| self.word(at)), Relaxed);
    }

    fn reached(&self, now: Instant) -> bool {
        let at = self.at.load(Relaxed);
        at != 0 && at <= self.word(now)
    }
}

/// A lease's key on file: its gateway and its id.
type Key = (GatewayId, LeaseId);

/// The leases past their dispatch deadline that one issue ends at most.
pub(crate) const ABANDONED: usize = 2;

/// The places of the deadline queue one issue steps over at most, the
/// places of leases that were dispatched or left the file among them: four
/// for the one it adds, so the queue shortens under any run of issues.
const DUE_STEPS: usize = 4;

/// A lease on file with the handle of the count it books on its worker: a
/// single's lease whole, or the prefill part of a pair's.
struct Held {
    record: LeaseRecord,
    /// `None` for a lease on a worker that is no member when the lease was
    /// written or moved ([`Counts::of`]): it books no count a decision
    /// reads. A pair's prefill side that ended books none.
    booked: Option<Count>,
    /// The place of a pair's decode side in the file's list
    /// ([`Decodes`]), read where the record carries the mark of a pair's
    /// lease. A single's entry names no place of its own.
    decode: u32,
    /// Whether the lease's sides book their keys' requests in flight, each
    /// on its worker's count ([`book`]): said once, where
    /// the lease is filed, so an end frees what the filing booked. A
    /// decision's lease counts where [`MemoryStore::issue_keyed`] files it,
    /// and a pair's decision always (`issue_decided_pair`). A
    /// record filed whole carries no such word and counts wherever it has
    /// a key: more than a cap reads, never less.
    keyed: bool,
}

/// The decode side of a pair's lease on file, with the handle of the
/// count it books until it ends.
struct FiledDecode {
    side: DecodeSide,
    booked: Option<Count>,
    /// Whether the side started as chosen, kept after issue or dispatch.
    filed_chosen: bool,
    /// How many calls issued the side. An undo names the count it issued
    /// under, so it undoes its own issue alone.
    issues: u8,
    /// The index of the pick's target the prefill's dispatch took: 0, the
    /// pick's first, until that dispatch names another target the side's
    /// pick holds.
    taken: u8,
    /// Whether the side's own dispatch deadline runs: the deadline's door
    /// started it at its first pass behind the end of the prefill the side
    /// was issued with ([`Leases::waits_on`]). The door's next pass ends a
    /// side that still waits.
    own_deadline: bool,
    /// Whether the request's encode was said to be out while the prefill
    /// waited for its dispatch ([`Leases::dispatched_side`]). The
    /// deadline's door keeps the lease while the prefill waits under that
    /// word ([`Leases::waits_on`]).
    encode_out: bool,
    /// Whether the deadline's pass ended a side of the lease while its
    /// other side was in flight, and no word has named that side since
    /// ([`Leases::abandon_due`]). The side stands released as abandoned on
    /// file, and its late dispatch takes it up again
    /// ([`Leases::taken_up`]). The pair's last end reads the word once, for
    /// what the file remembers of the lease ([`Leases::left_due`]).
    due_ended: bool,
    /// Whether the binding's canary decided the pair, as its first
    /// decision said it
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    /// The door of a pair's decision writes it once
    /// (`MemoryStore::issue_decided_pair`), and a decode call reads it
    /// with the pair it holds (`MemoryStore::held_pair`). An issue of
    /// the side and its undo leave it. The end its dispatch deadline
    /// gives a pair keeps it with what the file remembers of the pair: a
    /// pair a dispatch said late files again is filed under it
    /// ([`Leases::filed_again`]). A pair that any other door files says
    /// none: its record is filed whole, and no decision is in hand.
    canary: bool,
    /// The first decision's word of the row of the pair's prefill: what a
    /// decode call holds that prefill's row to, read with the pair it
    /// holds (`MemoryStore::held_pair`). The door of a pair's decision
    /// writes it once (`MemoryStore::issue_decided_pair`), and it stands
    /// wherever [`Self::canary`] stands: an issue of the side and its undo
    /// leave it, and a pair a dispatch said late files again is filed
    /// under it. `0` says none, as a pair that any other door files does:
    /// its decode call takes no worker. The file reads no meaning in the
    /// word: the decider that wrote it compares it.
    prefill_row: u64,
}

/// One issue of a chosen decode side, for a caller that may undo it
/// ([`MemoryStore::unissue_decode`]): the count of the side's issues with
/// this one. What the issue replaced stays with the side's place
/// ([`Decodes::keep`]).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "controller"),
    expect(dead_code, reason = "the served door alone undoes an issue")
)]
pub(crate) struct DecodeIssue(u8);

/// What the store did with a lease a gateway's `Hello` pages list
/// ([`MemoryStore::remember`]).
#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Listed {
    /// Laid among the leases its file remembers while it waits: its own
    /// dispatch files it.
    Laid,
    /// On file under its key already: nothing was written, whatever
    /// worker its page names. It stands as held, and is counted.
    OnFile,
    /// A dispatch is owed, at this place of the pick its file knows: the
    /// lease is held for that dispatch, or waits for it on file. The
    /// record's own side comes first, a single's lease or a pair's
    /// prefill, then a pair's decode side: each where its page says it
    /// was sent.
    Sent([Option<u8>; 2]),
    /// Of a term above the store's, or under an id that names no file. So
    /// too where its file remembers a single's lease under the key and the
    /// pages list a pair's, or a pair's where they list a single's, or a
    /// pick that does not hold a target the pages name. So too where the
    /// pages list alone the decode of a pair its file remembers with that
    /// side ended.
    Refused,
}

/// What an issue of a chosen decode side replaced: the side and the
/// lease's dispatch deadline as they stood.
#[cfg(feature = "controller")]
type Replaced = (DecodeSide, Instant);

/// What a decode call reads of the lease it names
/// ([`MemoryStore::held_pair`]). The held prefill's worker comes first,
/// then the worker and the rank of the decode its first decision chose,
/// then the claim that decision made for the decode side: its key, and the
/// worker it claimed, `WorkerId(0)` where it claimed none. Then comes the
/// instant the lease was issued at. Then comes the side's own word of
/// whether it is kept from its profile ([`DecodeSide::untold`]), as its
/// first decision filed it: a decode decided again keeps that word where
/// it names the same decode. Then comes whether the binding's canary
/// decided the pair, as that first decision said it: a decode decided
/// again follows it. Last comes that decision's word of the row of the
/// held prefill ([`FiledDecode::prefill_row`]), `0` where it said none:
/// the call tests the prefill's row against it.
#[cfg(feature = "controller")]
pub(crate) type HeldPair = (
    WorkerId,
    Option<(WorkerId, u16)>,
    (Session, WorkerId),
    u64,
    bool,
    bool,
    u64,
);

/// A pair's two words of its first decision, as the door of that decision
/// hands them to the file ([`MemoryStore::issue_decided_pair`]): whether
/// the binding's canary decided the pair ([`FiledDecode::canary`]), then
/// the decision's word of the row of the pair's prefill
/// ([`FiledDecode::prefill_row`]). The file keeps both beside the decode
/// side, and what it remembers of a pair keeps both.
pub(crate) type FirstSaid = (bool, u64);

/// What a pair says of a first decision where none is in hand: no canary,
/// and no word of its prefill's row.
pub(crate) const UNSAID: FirstSaid = (false, 0);

impl FiledDecode {
    /// `side` as a door files it with `booked`, the handle of its worker's
    /// count, under `said`, its pair's two words of its first decision:
    /// the canary's ([`Self::canary`]), then the one of its prefill's row
    /// ([`Self::prefill_row`]). Only a live side books a count at filing.
    fn laid(side: DecodeSide, booked: Option<Count>, said: FirstSaid) -> Self {
        let booked = booked.filter(|_| side.state.is_live());
        let filed_chosen = side.state.is_chosen();
        let (canary, prefill_row) = said;
        Self {
            side,
            booked,
            filed_chosen,
            issues: 0,
            taken: 0,
            own_deadline: false,
            encode_out: false,
            due_ended: false,
            canary,
            prefill_row,
        }
    }

    /// The decode, with its rank, of the target the prefill's dispatch
    /// took ([`Self::taken`]): the one a decode decided again behind that
    /// prefill starts from. Every target of a pair's pick names the one
    /// prefill, so the index its dispatch names says which decode its
    /// host took.
    #[cfg(feature = "controller")]
    fn taken_decode(&self) -> Option<(WorkerId, u16)> {
        self.side.target_at(self.taken)
    }

    /// The claim the side's decision made for its session: the key, and
    /// the worker its verdict claimed, `WorkerId(0)` where it claimed
    /// none. The verdict is of the pick's first target, whichever target
    /// the prefill's dispatch took.
    #[cfg(feature = "controller")]
    const fn claimed(&self) -> (Session, WorkerId) {
        match self.side.session_verdict {
            SessionVerdict::Claimed(worker) => (self.side.session, worker),
            _ => (self.side.session, WorkerId(0)),
        }
    }
}

/// The decode sides of the pairs' leases on file, each in a place its
/// record's entry names: no door looks a decode side up by a key. A place
/// holds the key of its lease, so a place read under another key reads as
/// no side. A place let go is the next one laid: the list is as long as
/// the most pairs that stood at once, and it keeps its room.
#[derive(Default)]
struct Decodes {
    places: Vec<Option<(Key, FiledDecode)>>,
    free: Vec<u32>,
    /// What the last issue of a chosen side replaced, by the side's place
    /// and under its lease's key. A decode call's issue alone lays one: the
    /// list is empty where no pair asks its decode later.
    #[cfg(feature = "controller")]
    replaced: Vec<Option<(Key, Replaced)>>,
}

impl Decodes {
    /// Lays `decode` for the lease under `key` in a free place and names
    /// the place: the door of an issue, and of an issue alone. With that
    /// one caller, the door that issues a pair has the lay built in. A
    /// door that files a record whole lays by [`Self::put`] itself.
    fn lay(&mut self, key: Key, decode: FiledDecode) -> u32 {
        self.put(key, decode)
    }

    /// The lay itself, built into each caller: the issue's door
    /// ([`Self::lay`]), and the door that files a record whole
    /// ([`Leases::file_as`]).
    #[inline(always)]
    fn put(&mut self, key: Key, decode: FiledDecode) -> u32 {
        let laid = Some((key, decode));
        if let Some(at) = self.free.pop() {
            if let Some(place) = self.places.get_mut(at as usize) {
                *place = laid;
            }
            return at;
        }
        // A place past what four bytes name is named as the last they
        // name: read under this key it reads as no side. No memory holds
        // that many pairs at once.
        let at = u32::try_from(self.places.len()).unwrap_or(u32::MAX);
        self.places.push(laid);
        at
    }

    /// The decode side in the place `at`, where that place is the lease's
    /// under `key`.
    fn get(&self, at: u32, key: &Key) -> Option<&FiledDecode> {
        match self.places.get(at as usize)? {
            Some((owner, decode)) if owner == key => Some(decode),
            _ => None,
        }
    }

    /// [`Self::get`], to write.
    fn get_mut(&mut self, at: u32, key: &Key) -> Option<&mut FiledDecode> {
        match self.places.get_mut(at as usize)? {
            Some((owner, decode)) if owner == key => Some(decode),
            _ => None,
        }
    }

    /// Takes the decode side out of the place `at`, where that place is
    /// the lease's under `key`: the place is free.
    fn take(&mut self, at: u32, key: &Key) -> Option<FiledDecode> {
        let place = self.places.get_mut(at as usize)?;
        let (_, decode) = place.take_if(|(owner, _)| *owner == *key)?;
        self.free.push(at);
        Some(decode)
    }

    /// Keeps `replaced`, what an issue replaced of the side in the place
    /// `at` of the lease under `key`, until that side is put back. A place
    /// no side stands in keeps nothing.
    #[cfg(feature = "controller")]
    fn keep(&mut self, at: u32, key: Key, replaced: Replaced) {
        let at = at as usize;
        if at >= self.places.len() {
            return;
        }
        if self.replaced.len() <= at {
            self.replaced.resize(at + 1, None);
        }
        if let Some(place) = self.replaced.get_mut(at) {
            *place = Some((key, replaced));
        }
    }

    /// Whether an issue ever kept a side here. A file no decode call issued
    /// into keeps none.
    #[cfg(feature = "controller")]
    fn keeps_any(&self) -> bool {
        !self.replaced.is_empty()
    }

    /// The chosen side an issue replaced in the place `at` of the lease
    /// under `key`, while the side that issue laid is issued or dispatched.
    /// It is read and stays kept. `None` for a side no call issued, and for
    /// an issued side that ended: a place keeps what an issue replaced past
    /// its lease's end, so the side's own count of issues says whether a
    /// call laid it.
    #[cfg(feature = "controller")]
    fn replaced_side(&self, at: u32, key: &Key) -> Option<DecodeSide> {
        let issued = self.get(at, key)?;
        let kept = self.replaced.get(at as usize)?.as_ref();
        let (_, (first, _)) = kept.filter(|(owner, _)| owner == key)?;
        (issued.issues != 0 && issued.side.state.is_live()).then_some(*first)
    }

    /// Returns the issued, originally chosen decode at `at` and takes its saved side
    /// and deadline only if both belong to `key` and any named issue is still current.
    #[cfg(feature = "controller")]
    fn kept(
        &mut self,
        at: u32,
        key: &Key,
        issue: Option<DecodeIssue>,
    ) -> Option<(&mut FiledDecode, Replaced)> {
        let (owner, decode) = self.places.get_mut(at as usize)?.as_mut()?;
        if owner != key
            || !decode.filed_chosen
            || !decode.side.state.is_issued()
            || issue.is_some_and(|issue| issue.0 != decode.issues)
        {
            return None;
        }
        let place = self.replaced.get_mut(at as usize)?;
        let (_, replaced) = place.take_if(|(owner, _)| *owner == *key)?;
        Some((decode, replaced))
    }
}

/// A pair's decode side with the handle of its worker's count, as a door
/// that files a pair is handed them; `None` files a single's lease.
type Paired = Option<(DecodeSide, Option<Count>)>;

/// Whether `side` of the lease `found` waits for its dispatch: a single's
/// lease is its one lease under any side.
fn waits(found: &Sides, side: Side) -> bool {
    let side = found.side(side);
    side.is_some_and(|(_, state)| state.is_issued())
}

/// Whether a dispatch moves `side` of the lease `found`
/// ([`Leases::dispatched_side`]): a side that waits for it, or a pair's
/// decode side still chosen, which a dispatch that names a target books.
/// A handed frame's dispatch is told by this, whatever index it names. A
/// record's own state is never chosen, so a single's dispatch and a
/// prefill's read one state: a pair's decode side alone is asked the
/// second.
fn takes_dispatch(found: &Sides, side: Side) -> bool {
    waits(found, side)
        || (side == Side::Decode && found.decode.is_some_and(|decode| decode.state.is_chosen()))
}

/// The place each listed side's target holds in the pick of `found`, the
/// lease as its file knows it ([`Sides::place_of`]): the record's own side
/// first, a single's lease or a pair's prefill, then a pair's decode side.
/// `page` is the lease as a gateway's pages state it. A pair whose prefill
/// ended at its gateway lists no prefill, and that side has no place.
/// `None` where the pick holds no target a listed side names, and where
/// one of the two is a single's lease and the other a pair's.
#[cfg(feature = "controller")]
fn listed_places(found: &Sides, page: &Sides) -> Option<[Option<u8>; 2]> {
    match (found.decode, page.decode) {
        (None, None) => Some([Some(found.place_of(page, Side::Single)?), None]),
        (Some(_), Some(_)) => {
            let decode = found.place_of(page, Side::Decode)?;
            let prefill = if page.record.state.is_issued() {
                Some(found.place_of(page, Side::Prefill)?)
            } else {
                None
            };
            Some([prefill, Some(decode)])
        }
        _ => None,
    }
}

/// The lease `found`, both its parts, as the dispatch deadline's end left
/// them: each side that waited released as abandoned, and every other side
/// as it stood.
fn left_whole(found: Sides) -> Sides {
    Sides {
        record: left(found.record),
        decode: found.decode.map(|decode| DecodeSide {
            state: state_after_deadline(decode.state),
            ..decode
        }),
    }
}

/// `record`, of a lease the dispatch deadline's end took, as that end
/// left it: released as abandoned where it waited. A pair's record is its
/// prefill part, which stands as it was where a dispatch had named it.
fn left(mut record: LeaseRecord) -> LeaseRecord {
    record.state = state_after_deadline(record.state);
    record
}

/// The state of a side after the deadline sweep. Only issued sides end.
fn state_after_deadline(state: LeaseState) -> LeaseState {
    if state.is_issued() {
        LeaseState::Released(ReleaseReason::Abandoned)
    } else {
        state
    }
}

/// The handle of one worker's count of requests in flight, as a lease's
/// file keeps it from the side's booking to its end.
type Count = Arc<dyn HostCount>;

/// The host's reader of a worker's count by the worker's id
/// ([`MemoryStore::counted_by`]).
type CountOf = Box<dyn Fn(WorkerId) -> Option<Count> + Send + Sync>;

/// One lease more books the worker of `count`, in one atomic step of the
/// host's own count. The turn of a leases' file orders that file's
/// writers alone, and two files book one worker where it serves two
/// models: neither step is lost under the other. `session` is the
/// lease's where the lease counts for its key: the count takes the
/// session's step too. A lease that counts for no key names
/// [`Session::NONE`].
fn book(count: &dyn HostCount, session: Session) {
    count.booked();
    if !session.is_none() {
        count.session_booked(session);
    }
}

/// One lease that booked the worker of `count` books it no longer: the
/// twin of [`book`], on the handle the booking kept. `session` is the one
/// its booking named.
fn free(count: &dyn HostCount, session: Session) {
    count.freed();
    if !session.is_none() {
        count.session_freed(session);
    }
}

/// What the sides of a lease take of the counts as they are laid on file:
/// `record` books `booked`, its worker's count, and `decode`, the side laid
/// beside it, books its own ([`book_decode`]). Where the lease counts for
/// its key (`counts`) the record books the key's too ([`keyed`]). Each
/// handle is the one the file keeps for its side: the side frees on it.
fn book_laid(
    record: &LeaseRecord,
    booked: Option<&dyn HostCount>,
    decode: Option<&FiledDecode>,
    counts: bool,
) {
    if let Some(booked) = booked {
        book(booked, keyed(counts, record));
    }
    if let Some(decode) = decode {
        book_decode(decode, counts);
    }
}

/// `decode`, a decode side on its way into its place, books its worker's
/// count where it is filed live, and where the lease counts for its key
/// (`counts`) the key's ([`keyed_decode`]).
fn book_decode(decode: &FiledDecode, counts: bool) {
    if let Some(booked) = &decode.booked {
        book(booked.as_ref(), keyed_decode(counts, &decode.side));
    }
}

/// Moves a side's booking to `to`, the handle of another worker's count:
/// `to` is booked before the count the side booked is free, and with them
/// the count of `session` on each, where the side counts for its key. A
/// reader that reads the worker the booking leaves and then the worker it
/// goes to counts the request on one of the two or on both.
fn rebook(booked: &mut Option<Count>, to: Option<Count>, session: Session) {
    if let Some(to) = &to {
        book(to.as_ref(), session);
    }
    if let Some(first) = mem::replace(booked, to) {
        free(first.as_ref(), session);
    }
}

/// The session `record`'s own part books for on its worker's count
/// ([`book`]): its key's where its lease counts for its
/// key (`counts`, [`Held::keyed`]), and none where it does not. A
/// single's lease counts while it is on file, and a pair's prefill part
/// while it lives, as each books its worker's count ([`marked`]). What
/// the decision did with the key's pin says nothing here: a request
/// placed on a worker at its cap moves no pin and is one more of the
/// key's requests there. The part reads as it stands at the call, so an
/// end frees what the issue booked: a dispatch that moves it moves its
/// booking with the record's target.
fn keyed(counts: bool, record: &LeaseRecord) -> Session {
    let stands = counts && (record.decode.is_none() || record.state.is_live());
    if stands {
        record.lease.session
    } else {
        Session::NONE
    }
}

/// [`keyed`] for `decode`, a pair's decode side: it books while it lives.
fn keyed_decode(counts: bool, decode: &DecodeSide) -> Session {
    let stands = counts && decode.state.is_live();
    if stands {
        decode.session
    } else {
        Session::NONE
    }
}

impl Leases {
    /// An empty file under `term`, sharing its deadline hint with the
    /// file that owns its turn.
    fn empty(term: u64, origin: Instant) -> Self {
        Self {
            term,
            records: HashMap::default(),
            decodes: Decodes::default(),
            minted: Minted::default(),
            due: VecDeque::new(),
            next_due: Arc::new(NextDue::new(origin)),
            remembered: Remembered::default(),
            #[cfg(feature = "controller")]
            in_flight: FxHashMap::with_capacity_and_hasher(GATEWAYS_LAID, Default::default()),
        }
    }

    /// Turns `gateway`'s count of leases in flight on this file
    /// ([`Self::in_flight`]) where a write turned that word of one lease
    /// ([`Self::is_live`]): `was` before the write, `is` behind it. A
    /// write that leaves the word as it was turns nothing.
    ///
    /// Six doors call it, each under the file's turn. Three put a lease in
    /// flight: a record laid whole ([`Self::file`]), a decision's issue and
    /// a pair's dispatch ([`Self::dispatched`]). Three land one: a pair's
    /// side ended ([`Self::end_side`]), a decode issue undone and a record
    /// that leaves ([`Self::gone`]). No other write turns the word.
    #[cfg(feature = "controller")]
    #[inline(always)]
    fn flown(&mut self, gateway: GatewayId, was: bool, is: bool) {
        if was != is {
            self.turned(gateway, is);
        }
    }

    /// [`Self::flown`] in a build with no controller: no count is kept
    /// there, and every door calls the one name.
    #[cfg(not(feature = "controller"))]
    #[inline(always)]
    #[expect(
        clippy::unused_self,
        reason = "the twin of the controller's body: every door calls one name"
    )]
    fn flown(&mut self, _gateway: GatewayId, _was: bool, _is: bool) {}

    /// One lease of `gateway` on this file takes flight (`is`) or lands.
    /// The gateway's entry is laid at its first lease in flight and leaves
    /// at its last, so a lease that lands finds its entry at one or more.
    #[cfg(feature = "controller")]
    fn turned(&mut self, gateway: GatewayId, is: bool) {
        use std::collections::hash_map::Entry;

        let entry = self.in_flight.entry(gateway);
        if is {
            let count = entry.or_insert(0);
            *count = count.saturating_add(1);
            return;
        }
        debug_assert!(
            matches!(entry, Entry::Occupied(_)),
            "a lease lands on a file that counts one in flight of its gateway"
        );
        if let Entry::Occupied(mut entry) = entry {
            let left = entry.get().saturating_sub(1);
            if left == 0 {
                entry.remove();
            } else {
                *entry.get_mut() = left;
            }
        }
    }

    /// The next id under the store's term: the term in bits 32 to 62 over a
    /// counter that starts at 1 in each term, as the contract bounds a
    /// controller's ids. The counter comes from the block `file` holds of
    /// `blocks`, or from the next one it claims ([`Minted::mint`]). `None`
    /// for a term past 31 bits and for a term whose counter is spent: an
    /// id is never 0, never carries the bit of a gateway's own ids and
    /// never repeats.
    fn mint(&mut self, blocks: &Blocks, file: u8) -> Option<LeaseId> {
        let term = self.term;
        if term >= 1 << 31 {
            return None;
        }
        let counter = self.minted.mint(blocks, term, file)?;
        Some(LeaseId(term << LeaseId::MINTED_UNDER | u64::from(counter)))
    }

    /// Files `record` under `key` with `booked`, the handle of the count it
    /// books: a single's lease, or with `pair` the prefill part of a
    /// pair's beside its decode side. A record on file under that key
    /// gives its counts back first, and a lease the file remembers under
    /// it leaves: the key names the record filed here. An id the store
    /// mints repeats none it minted, and its issue asks nothing: a lease a
    /// host filed by hand under that id can stand remembered beside the
    /// minted one ([`Self::filed_again`]).
    fn file(&mut self, key: Key, record: LeaseRecord, booked: Option<Count>, pair: Paired) {
        self.remembered.forget(&key);
        // A record filed whole says nothing of its decision: it counts
        // for its key wherever it has one, and a pair says no canary and
        // no word of its prefill's row.
        self.file_as(key, record, booked, pair, true, UNSAID);
    }

    /// [`Self::file`] under words of its own for `keyed` and `said`:
    /// whether the lease's sides book their key's requests in flight
    /// ([`Held::keyed`]), and a pair's two words of its first decision
    /// ([`FirstSaid`]). A lease filed again counts as its first filing
    /// said, and a pair filed again says what its first decision said
    /// ([`Self::filed_again`]).
    fn file_as(
        &mut self,
        key: Key,
        mut record: LeaseRecord,
        booked: Option<Count>,
        pair: Paired,
        keyed: bool,
        said: FirstSaid,
    ) {
        self.end(&key);
        let booked = marked(&mut record, booked, &pair);
        let side = pair.map(|(side, booked)| FiledDecode::laid(side, booked, said));
        book_laid(&record, booked.as_deref(), side.as_ref(), keyed);
        self.queue_laid(key, &record, side.as_ref().map(|side| &side.side));
        // A record is laid in the states it is handed: it takes flight
        // here where a side of it is issued or dispatched.
        let decoding = side.as_ref().is_some_and(|side| side.side.state.is_live());
        let flies = record.state.is_live() || decoding;
        // The lay itself, built in here: the issue's door keeps its one
        // caller ([`Decodes::lay`]).
        let decode = side.map_or(0, |side| self.decodes.put(key, side));
        let held = Held {
            record,
            booked,
            decode,
            keyed,
        };
        self.records.insert(key, held);
        self.flown(key.0, false, flies);
    }

    /// Queues the dispatch deadline of the lease laid under `key` where a
    /// side of it is filed as issued: `record`, or `decode`, the side laid
    /// beside it. A lease takes one place of the queue.
    fn queue_laid(&mut self, key: Key, record: &LeaseRecord, decode: Option<&DecodeSide>) {
        let issued = record.state.is_issued() || decode.is_some_and(|side| side.state.is_issued());
        if issued {
            self.queue(record.dispatch_deadline, key);
        }
    }

    /// The place a decode call can issue into, while its prefill is held:
    /// a side still chosen. A side a repeat's ending put back is one. A
    /// side whose count of issues is full is none: it is refused as one
    /// that stands, so no count repeats, an undo names one issue for the
    /// lease's life, and the first pick's dispatch still books the side.
    fn chosen_decode(&mut self, key: &Key) -> Result<(&mut Held, &mut FiledDecode), DecodeRefused> {
        let held = self.records.get_mut(key).ok_or(DecodeRefused::NoLease)?;
        let found = held
            .record
            .decode
            .and_then(|_| self.decodes.get_mut(held.decode, key))
            .ok_or(DecodeRefused::NotChosen)?;
        if !found.side.state.is_chosen() {
            return Err(if found.filed_chosen {
                DecodeRefused::DecodeStands
            } else {
                DecodeRefused::NotChosen
            });
        }
        if !matches!(held.record.state, LeaseState::Dispatched { .. }) {
            return Err(DecodeRefused::PrefillNotHeld);
        }
        if found.issues == u8::MAX {
            return Err(DecodeRefused::DecodeStands);
        }
        Ok((held, found))
    }

    /// The chosen side a decode call's issue replaced on the lease under
    /// `key`, as the pair's first decision filed it
    /// ([`Decodes::replaced_side`]). A file no decode call issued into
    /// looks no record up.
    #[cfg(feature = "controller")]
    fn replaced_decode(&self, key: &Key) -> Option<DecodeSide> {
        if !self.decodes.keeps_any() {
            return None;
        }
        let at = self.records.get(key)?.decode;
        self.decodes.replaced_side(at, key)
    }

    /// Undoes the current decode issue if `issue` is `None` or matches, returning both prior sides.
    /// Returns `None` without changes if there is no matching issue with saved state.
    #[cfg(feature = "controller")]
    fn taken_back(&mut self, key: &Key, issue: Option<DecodeIssue>) -> Option<Sides> {
        use std::collections::hash_map::Entry;

        let Entry::Occupied(mut entry) = self.records.entry(*key) else {
            return None;
        };
        let held = entry.get_mut();
        let (decode, (before, deadline)) = self.decodes.kept(held.decode, key, issue)?;
        let found = Sides {
            record: held.record,
            decode: Some(decode.side),
        };
        let side_key = keyed_decode(held.keyed, &decode.side);
        let was = held.record.state.is_live() || decode.side.state.is_live();
        decode.side = before;
        held.record.dispatch_deadline = deadline;
        let flies = held.record.state.is_live() || decode.side.state.is_live();
        if let Some(booked) = decode.booked.take() {
            free(booked.as_ref(), side_key);
        }
        if !flies {
            let held = entry.remove();
            self.gone(held, key, |_, _| ());
        }
        // The side the undo puts back is chosen: where the prefill is not
        // held either, the lease's flight ends at this write.
        self.flown(key.0, was, flies);
        Some(found)
    }

    /// Replaces a chosen decode side in its place while the prefill is
    /// held. What the issue replaced is kept with the place, for its undo
    /// and for a repeat's ending. The side's lease comes with the issue's
    /// count.
    fn issue_decode(
        &mut self,
        key: Key,
        mut decode: DecodeSide,
        booked: Option<Count>,
        now: Instant,
    ) -> Result<(crate::tracking::Lease, DecodeIssue), DecodeRefused> {
        let (held, found) = self.chosen_decode(&key)?;
        #[cfg(feature = "controller")]
        let kept = (held.decode, (found.side, held.record.dispatch_deadline));
        // The place's own test left room for one more: nothing wraps.
        let count = found.issues.wrapping_add(1);
        decode.state = LeaseState::ISSUED;
        decode.target_index = 0;
        let laid = FiledDecode {
            side: decode,
            booked,
            issues: count,
            ..*found
        };
        held.record.dispatch_deadline = now + DISPATCH_TTL;
        let (record, keyed) = (held.record, held.keyed);
        // The side books the handle its place takes with it.
        book_decode(&laid, keyed);
        *found = laid;
        #[cfg(feature = "controller")]
        self.decodes.keep(kept.0, key, kept.1);
        self.queue_laid(key, &record, Some(&decode));
        Ok((decode.lease(&record.lease), DecodeIssue(count)))
    }

    /// The keys of `gateway`'s leases on file.
    fn of(&self, gateway: GatewayId) -> Vec<Key> {
        let keys = self.records.keys();
        keys.filter(|(owner, _)| *owner == gateway)
            .copied()
            .collect()
    }

    /// Takes the lease under `key` off the file and gives its counts back
    /// ([`Self::gone`]): the way a record leaves the file by its key,
    /// whichever door ends it.
    fn end(&mut self, key: &Key) -> Option<LeaseRecord> {
        self.leave(key, |held, _| held.record)
    }

    /// [`Self::end`], with what a tell of the lease takes: both its parts
    /// as the file held them. Inline at each caller, so the answer is
    /// built where it is read.
    #[inline(always)]
    fn taken(&mut self, key: &Key) -> Option<Sides> {
        self.leave(key, |held, decode| {
            let record = held.record;
            Sides { record, decode }
        })
    }

    /// The one end behind [`Self::end`] and [`Self::taken`]: the record
    /// leaves the file and gives its count back, and a pair's decode side
    /// leaves with it under the same hold. `shape` makes the answer of
    /// what the file held. Inline in both, so an end whose caller reads
    /// no decode side builds none.
    #[inline(always)]
    fn leave<T>(
        &mut self,
        key: &Key,
        shape: impl FnOnce(Held, Option<DecodeSide>) -> T,
    ) -> Option<T> {
        let held = self.records.remove(key)?;
        Some(self.gone(held, key, shape))
    }

    /// What `held`, a lease that just left the file under `key`, gives
    /// back: its count and its key's booking, and a pair's decode side,
    /// which leaves with it under the same hold. `shape` makes the answer
    /// of what the file held. Every record that leaves the file passes
    /// here.
    #[inline(always)]
    fn gone<T>(
        &mut self,
        held: Held,
        key: &Key,
        shape: impl FnOnce(Held, Option<DecodeSide>) -> T,
    ) -> T {
        if let Some(booked) = &held.booked {
            free(booked.as_ref(), keyed(held.keyed, &held.record));
        }
        let decode = if held.record.decode.is_some() {
            self.unpaired(held.decode, key, held.keyed)
        } else {
            None
        };
        // A record that leaves with a side still in flight lands here: a
        // single's end, an end by key, a gateway that goes. A pair whose
        // last side ended landed at that write.
        let decoding = decode.as_ref().is_some_and(|side| side.state.is_live());
        self.flown(key.0, held.record.state.is_live() || decoding, false);
        shape(held, decode)
    }

    /// Takes the decode side of the pair's lease under `key` out of its
    /// place `at` and gives its count back, and its key's booking where
    /// the lease counts for its key (`counts`). Out of line: the end of a
    /// single's lease carries none of it.
    #[inline(never)]
    fn unpaired(&mut self, at: u32, key: &Key, counts: bool) -> Option<DecodeSide> {
        let decode = self.decodes.take(at, key)?;
        if let Some(booked) = &decode.booked {
            free(booked.as_ref(), keyed_decode(counts, &decode.side));
        }
        Some(decode.side)
    }

    /// Both parts of the lease `held` under `key`: its record and, where
    /// the record carries the mark of a pair's lease, its decode side.
    fn sides(&self, key: &Key, held: &Held) -> Sides {
        let record = held.record;
        let decode = if record.decode.is_some() {
            (self.decodes.get(held.decode, key)).map(|decode| decode.side)
        } else {
            None
        };
        Sides { record, decode }
    }

    /// Whether a side of the lease `held` under `key` waits for its
    /// dispatch.
    fn waits(&self, key: &Key, held: &Held) -> bool {
        let issued = |state: LeaseState| state.is_issued();
        let decode = || self.decodes.get(held.decode, key);
        issued(held.record.state)
            || (held.record.decode.is_some()
                && decode().is_some_and(|decode| issued(decode.side.state)))
    }

    /// Whether a side of the lease `held` under `key` is issued or
    /// dispatched.
    fn is_live(&self, key: &Key, held: &Held) -> bool {
        let decode = || self.decodes.get(held.decode, key);
        held.record.state.is_live()
            || (held.record.decode.is_some()
                && decode().is_some_and(|decode| decode.side.state.is_live()))
    }

    /// Returns the sides before dispatch so the teller sees the original
    /// target and state even when this report moves the booking. `None`
    /// for a key the file holds no lease under, and for no other: its
    /// caller then asks what the file remembers ([`Self::filed_again`]).
    #[inline(always)]
    fn dispatched(
        &mut self,
        counts: Counts<'_>,
        key: &Key,
        dispatch: Dispatch,
        at: Instant,
    ) -> Option<Sides> {
        let held = self.records.get_mut(key)?;
        let mut found = Sides {
            record: held.record,
            decode: None,
        };
        if held.record.decode.is_some() {
            // A dispatch that names a target of a chosen decode side puts
            // that side in flight and asks nothing of the prefill: a pair
            // filed with its prefill ended takes flight at this write.
            let mut flight = (false, false);
            if let Some(decode) = self.decodes.get_mut(held.decode, key) {
                found.decode = Some(decode.side);
                let was = held.record.state.is_live() || decode.side.state.is_live();
                Self::dispatched_side(counts, held, decode, dispatch, at);
                flight = (
                    was,
                    held.record.state.is_live() || decode.side.state.is_live(),
                );
            }
            self.flown(key.0, flight.0, flight.1);
            return Some(found);
        }
        if !held.record.state.is_issued() {
            return Some(found);
        }
        held.record.state = LeaseState::Dispatched { at };
        // A dispatch on another target of the pick: the record names that
        // target's index from here on. Where the target is another worker
        // the lease books it and the count of the first one is free, the
        // new count added before the first is taken; another rank of the
        // lease's own worker moves no count.
        let Some((target, _)) = held.record.target_at(dispatch.target_index) else {
            // No target of the pick: the file's teller is lent nothing of
            // this dispatch, and the record says that no count took the
            // send.
            #[cfg(feature = "controller")]
            held.record.untaken_at(dispatch.target_index);
            return Some(found);
        };
        if target != held.record.target {
            let session = if held.keyed {
                held.record.lease.session
            } else {
                Session::NONE
            };
            rebook(&mut held.booked, counts.of(target), session);
            held.record.target = target;
        }
        held.record.lease.target_index = dispatch.target_index;
        Some(found)
    }

    /// Files again the lease a dispatch names where the file holds none
    /// under `key` and remembers one: a lease its dispatch deadline's end
    /// took off the file ([`Remembered`]). The lease is filed as that end
    /// found it: each side that waited is issued again and books its
    /// worker's count, under a deadline counted from `at`. A decode that
    /// stood chosen stands chosen, and a side that had ended stands ended
    /// and books nothing. A pair is filed under its first decision's word
    /// of the canary ([`Kept::canary`](remembered::Kept::canary)). The
    /// dispatch is then applied by the door of a lease on file
    /// ([`Self::dispatched`]), and from there the lease lives by the rules
    /// of any lease on file.
    ///
    /// The dispatch names the first side that waited. That is the record's
    /// own side where it waited: a single's lease, which reads no side, or
    /// a pair's prefill. A host sends a pair's prefill first, so a decode
    /// said first of such a pair meets no lease. Where a pair's prefill had
    /// ended, the side is its decode: the one side that waited.
    ///
    /// The answer is the lease as it stood before the frame: as the
    /// deadline's end left it ([`left_whole`]). No lease on file answers a
    /// dispatch so, on a side released as abandoned, and is told: its
    /// teller reads there that the dispatch filed the lease again, and
    /// tells the issue of each side that end took again ahead of the
    /// dispatch.
    ///
    /// `None`, and nothing written, where the file remembers no lease
    /// under `key`, where the lease is at its age, on another side, and at
    /// an index the pick holds no target at: but for the aged one, the
    /// lease stays remembered.
    ///
    /// **A lease on file under `key`.** Where the deadline's pass ended a
    /// side of it beside one in flight, the dispatch takes that side up
    /// again on file ([`Self::taken_up`]). Any other lease on file took
    /// nothing of the dispatch, and nothing is filed over it. The file can
    /// hold such a lease beside one it remembers, once the store mints an
    /// id another door filed before. That lease's end finds a side to end
    /// and asks the file nothing, so a dispatch said behind it under the
    /// key files the remembered lease again, inside its age.
    ///
    /// **A remembered lease a side of which reads dispatched**, with no
    /// lease on file: the pass kept it beside a side in flight, and it
    /// left the file whole since, by a release, a record filed over it or
    /// its gateway's end. No send of it is owed: it files nothing, and the
    /// file remembers it no more. The end of that side by its own word
    /// would have been written ([`Self::left_due`]).
    ///
    /// Cold and out of line: a dispatch that moved no lease on file alone
    /// comes here.
    #[cold]
    #[inline(never)]
    fn filed_again(
        &mut self,
        counts: Counts<'_>,
        key: &Key,
        dispatch: Dispatch,
        at: Instant,
    ) -> Option<Sides> {
        let found = self.remembered.get(key, at)?.sides;
        if self.records.contains_key(key) {
            return self.taken_up(counts, key, found, dispatch, at);
        }
        // A side that reads dispatched was in flight on file when the
        // pass kept the lease, and no end of it was written since: the
        // lease left the file whole. No send of it is owed.
        let sent = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
        if sent(found.record.state) || found.decode.is_some_and(|side| sent(side.state)) {
            self.remembered.forget(key);
            return None;
        }
        // The first side that waited: a pair's prefill, or its decode
        // where that prefill had ended. A single's lease reads no side.
        let side = match found.decode {
            Some(_) if found.record.state.is_issued() => Side::Prefill,
            Some(_) => Side::Decode,
            None => dispatch.side,
        };
        if dispatch.side != side {
            return None;
        }
        found.target_of(side, dispatch.target_index)?;
        let kept = self.remembered.take(key)?;
        let mut record = found.record;
        record.dispatch_deadline = at + DISPATCH_TTL;
        let pair = found.decode.map(|side| (side, counts.of_side(&side)));
        let booked = counts.of(record.target);
        let said = (kept.canary, kept.prefill_row);
        self.file_as(*key, record, booked, pair, kept.keyed, said);
        self.dispatched(counts, key, dispatch, at)?;
        Some(left_whole(found))
    }

    /// Takes up again the side the deadline's pass ended on the pair's
    /// lease on file under `key`, while its other side is in flight
    /// ([`FiledDecode::due_ended`]). The dispatch names that side, at a
    /// target of its own pick, inside the age of what the file remembers
    /// of the lease: `found`, in which that side still reads issued. The
    /// side stands issued again and books its worker's count, the mark and
    /// the remembered lease leave, and the dispatch is applied by the door
    /// of a lease on file ([`Self::dispatched`]). The side's place stands
    /// as it stood: a decode a call issued keeps its count of issues, and
    /// the chosen side that call replaced.
    ///
    /// The answer is the lease as it stood on file before the frame: the
    /// side released as abandoned, the other in flight. Its teller reads
    /// there that the dispatch filed the side again, and tells that side's
    /// issue again ahead of the dispatch: the other side reads dispatched,
    /// and is told nothing.
    ///
    /// `None`, and nothing written, for a lease on file that bears no
    /// mark, whatever the file remembers under its key: the dispatch moved
    /// no side of it, as before. So too on the other side, and at an index
    /// the side's pick holds no target at: the mark stands.
    #[cold]
    #[inline(never)]
    fn taken_up(
        &mut self,
        counts: Counts<'_>,
        key: &Key,
        found: Sides,
        dispatch: Dispatch,
        at: Instant,
    ) -> Option<Sides> {
        let held = self.records.get_mut(key)?;
        let decode = self.decodes.get_mut(held.decode, key)?;
        if !decode.due_ended {
            return None;
        }
        let side = if found.record.state.is_issued() {
            Side::Prefill
        } else {
            Side::Decode
        };
        if dispatch.side != side {
            return None;
        }
        found.target_of(side, dispatch.target_index)?;
        let stood = Sides {
            record: held.record,
            decode: Some(decode.side),
        };
        decode.due_ended = false;
        if side == Side::Prefill {
            held.record.state = LeaseState::ISSUED;
            held.booked = counts.of(held.record.target);
            if let Some(booked) = &held.booked {
                book(booked.as_ref(), keyed(held.keyed, &held.record));
            }
        } else {
            decode.side.state = LeaseState::ISSUED;
            decode.booked = counts.of(decode.side.target);
            book_decode(decode, held.keyed);
        }
        self.remembered.forget(key);
        self.dispatched(counts, key, dispatch, at)?;
        Some(stood)
    }

    /// The side a dispatch read at `now` takes up again on the pair's
    /// lease on file under `key` ([`Self::taken_up`]): the one the
    /// deadline's pass ended beside its other side in flight. The lease
    /// bears that pass's mark, and the file remembers it inside its age,
    /// with that side read as issued. `None` for any other lease.
    #[cfg(feature = "controller")]
    fn due_side(&mut self, key: &Key, now: Instant) -> Option<Side> {
        let place = self.records.get(key)?.decode;
        if !self.decodes.get(place, key)?.due_ended {
            return None;
        }
        let kept = self.remembered.get(key, now)?.sides;
        Some(if kept.record.state.is_issued() {
            Side::Prefill
        } else {
            Side::Decode
        })
    }

    /// The pair's lease under `key` left the file at the end of `side`,
    /// its last side in flight, which ended as `ended`, and the lease bore
    /// the deadline's mark ([`FiledDecode::due_ended`]). The file remembers
    /// it since the pass that ended its other side, with `side` read as
    /// dispatched ([`Self::abandon_due`]). That end is written there
    /// ([`Remembered::settle`]): the lease is remembered as it left the
    /// file, and the late dispatch of the side the deadline ended files it
    /// again ([`Self::filed_again`]).
    ///
    /// An end its gateway said as a release for abandonment is not
    /// written: the file keeps no pair with such a side
    /// ([`Self::abandon_due`]), and remembers this one no more.
    ///
    /// Cold and out of line: the last end of a pair the deadline ended no
    /// side of never comes here.
    #[cold]
    #[inline(never)]
    fn left_due(&mut self, key: &Key, side: Side, ended: LeaseState) {
        if ended == LeaseState::Released(ReleaseReason::Abandoned) {
            self.remembered.forget(key);
        } else {
            self.remembered.settle(key, side, ended);
        }
    }

    /// A release or an end found no side to end under `key`. Where the
    /// file remembers a lease under it, no send of that lease will come,
    /// and it leaves ([`Remembered::forget`]). The word ended nothing, as
    /// before the file remembered any.
    ///
    /// Its caller is the door of such a word, behind its miss: a frame's
    /// ([`MemoryStore::missed`]) and a host's own
    /// ([`MemoryStore::completed`], [`MemoryStore::released`]). One door of
    /// the file itself calls it too: [`Self::end_side`], for a word on the
    /// side the deadline's pass ended beside one in flight, which that
    /// side's mark tells ([`FiledDecode::due_ended`]). No other door of the
    /// file reads what the file remembers. Cold and out of line: a word
    /// that ended a side never comes here.
    #[cold]
    #[inline(never)]
    fn forgotten(&mut self, key: &Key) {
        self.remembered.forget(key);
    }

    /// Dispatches the named side if it is issued or chosen. Every target
    /// of a pair's pick names the same prefill, so only the decode's
    /// booking can move. A chosen decode books its target at a dispatch
    /// that names one, and stays chosen at an index its pick holds no
    /// target at. A dispatch that names the encode side dispatches
    /// neither: met while the prefill waits, it says that the request's
    /// encode is out, and the deadline's door keeps the lease from there
    /// ([`Self::waits_on`]).
    fn dispatched_side(
        counts: Counts<'_>,
        held: &mut Held,
        decode: &mut FiledDecode,
        dispatch: Dispatch,
        at: Instant,
    ) {
        match dispatch.side {
            Side::Prefill if held.record.state.is_issued() => {
                held.record.state = LeaseState::Dispatched { at };
                // The target the prefill went to stays with the decode
                // side, for a decode decided again behind it. An index
                // the pick holds no target at moves nothing.
                if decode.side.target_at(dispatch.target_index).is_some() {
                    decode.taken = dispatch.target_index;
                } else {
                    // Where the index names no target of the prefill's
                    // either, the file's teller is lent nothing of this
                    // dispatch: the record says that no count took the
                    // send.
                    #[cfg(feature = "controller")]
                    held.record.untaken_at(dispatch.target_index);
                }
            }
            Side::Decode if decode.side.state.is_issued() => {
                let side = &mut decode.side;
                let named = side.target_at(dispatch.target_index);
                side.state = LeaseState::Dispatched { at };
                if let Some((target, _)) = named {
                    if target != side.target {
                        let session = if held.keyed {
                            side.session
                        } else {
                            Session::NONE
                        };
                        rebook(&mut decode.booked, counts.of(target), session);
                        side.target = target;
                    }
                    side.target_index = dispatch.target_index;
                } else {
                    // No target of the side's pick: the file's teller is
                    // lent nothing of this dispatch, and the side's own
                    // record says that no count took the send.
                    #[cfg(feature = "controller")]
                    side.untaken_at(dispatch.target_index);
                }
            }
            Side::Decode if decode.side.state.is_chosen() => {
                let side = &mut decode.side;
                // The side has no issue outstanding, and a word that names
                // no target of its pick names no worker to book: the side
                // waits on for a call, or for a word that names one.
                let Some((target, _)) = side.target_at(dispatch.target_index) else {
                    return;
                };
                side.target = target;
                side.target_index = dispatch.target_index;
                side.state = LeaseState::Dispatched { at };
                decode.booked = counts.of(side.target);
                if let Some(booked) = &decode.booked {
                    book(booked.as_ref(), keyed_decode(held.keyed, side));
                }
            }
            // The request's encode is out ahead of its pair: no side
            // moves and no count, and the deadline's door keeps the lease
            // while its prefill waits ([`Self::waits_on`]).
            Side::Encode if held.record.state.is_issued() => decode.encode_out = true,
            _ => {}
        }
    }

    /// The lease under `key` given up on `side`, or with `None` whole;
    /// `None` where it is not on file, else what a tell of it takes, both
    /// its parts as the door found them. One side of a pair's lease ends
    /// alone. A release with no side, and any release of a single's
    /// lease, ends the lease. Inline at each caller: a single's release
    /// is its end.
    #[inline(always)]
    fn released(&mut self, key: &Key, side: Option<Side>, reason: ReleaseReason) -> Option<Sides> {
        match side {
            Some(side) => self.end_side(key, side, LeaseState::Released(reason)),
            None => self.taken(key),
        }
    }

    /// Returns the prior sides. Any side ends a single. A pair ignores absent or ended sides.
    /// Each side frees its bookings (none for a chosen decode). The last live side removes the pair.
    ///
    /// A pair the deadline's pass ended a side of beside one in flight
    /// bears that pass's mark ([`FiledDecode::due_ended`]), and two words
    /// read it. A word on the side the pass ended says no send of it will
    /// come: the mark and what the file remembers of the lease leave
    /// ([`Self::forgotten`]). The end of the side in flight takes the
    /// lease off the file, and is written into what the file remembers
    /// ([`Self::left_due`]). Each read is one byte of the side's place, on
    /// a word that names an ended side and on a pair's last end.
    #[inline(always)]
    fn end_side(&mut self, key: &Key, side: Side, ended: LeaseState) -> Option<Sides> {
        use std::collections::hash_map::Entry;

        let Entry::Occupied(mut entry) = self.records.entry(*key) else {
            return None;
        };
        let held = entry.get_mut();
        let mut found = Sides {
            record: held.record,
            decode: None,
        };
        if held.record.decode.is_none() {
            let held = entry.remove();
            self.gone(held, key, |_, _| ());
            return Some(found);
        }
        let Some(decode) = self.decodes.get_mut(held.decode, key) else {
            return Some(found);
        };
        found.decode = Some(decode.side);
        let was = held.record.state.is_live() || decode.side.state.is_live();
        // The session the side books for on its worker's count, read while
        // it lives.
        let side_key = match side {
            Side::Prefill => keyed(held.keyed, &held.record),
            Side::Decode => keyed_decode(held.keyed, &decode.side),
            Side::Single | Side::Encode => return Some(found),
        };
        let (state, booked) = match side {
            Side::Prefill => (&mut held.record.state, &mut held.booked),
            Side::Decode => (&mut decode.side.state, &mut decode.booked),
            Side::Single | Side::Encode => return Some(found),
        };
        if !(state.is_live() || state.is_chosen()) {
            // A word on the side the deadline's pass ended beside one in
            // flight: no send of that side will come. The mark leaves, and
            // what the file remembers of the lease with it.
            if decode.due_ended {
                decode.due_ended = false;
                self.forgotten(key);
            }
            return Some(found);
        }
        *state = ended;
        if let Some(booked) = booked.take() {
            free(booked.as_ref(), side_key);
        }
        let flies = held.record.state.is_live() || decode.side.state.is_live();
        if !flies {
            // The pass's mark, read before the side's place leaves: what
            // the file remembers of the lease takes this end.
            let due = decode.due_ended;
            let held = entry.remove();
            self.gone(held, key, |_, _| ());
            if due {
                self.left_due(key, side, ended);
            }
        }
        // The lease lands where its last side in flight ends. A chosen
        // side that ends beside an ended prefill was in no flight.
        self.flown(key.0, was, flies);
        Some(found)
    }

    /// Queues `deadline` in its order. The deadlines come in rising order
    /// but for two deciders whose clock reads lie a moment apart and for a
    /// record written with a deadline of its own: those are placed by a
    /// search.
    fn queue(&mut self, deadline: Instant, key: Key) {
        let first = if self.due.back().is_none_or(|&(last, _)| last <= deadline) {
            self.due.push_back((deadline, key));
            self.due.len() == 1
        } else {
            let at = self.due.partition_point(|&(due, _)| due <= deadline);
            self.due.insert(at, (deadline, key));
            at == 0
        };
        // A new first place asks the sweep once; no clock is read here.
        if first {
            self.next_due.ask();
        }
    }

    /// Shows the sweep the deadline of the queue's first place, or that
    /// the queue is empty: the file is asked again once that instant is
    /// reached. The sweep's, at its take and behind its ends, under the
    /// file's turn. The first lease the file remembers asks the sweep too,
    /// at its age ([`Remembered::first_leaves`]): the earlier of the two
    /// instants is shown.
    fn show_due(&self) {
        let due = self.due.front().map(|&(due, _)| due);
        let aged = self.remembered.first_leaves();
        let next = match (due, aged) {
            (Some(due), Some(aged)) => Some(due.min(aged)),
            (due, aged) => due.or(aged),
        };
        self.next_due.set(next);
    }

    /// Clears the deadline queue and its hint under the file's turn, and
    /// what the file remembers with them: a file emptied remembers
    /// nothing.
    fn clear_due(&mut self) {
        self.due.clear();
        self.remembered.clear();
        self.next_due.set(None);
    }

    /// Ends the first lease of the queue that stands issued past its
    /// dispatch deadline at `now`: released as abandoned. A place whose
    /// lease left the file, was dispatched or was written again with
    /// another deadline is stepped over whatever its own deadline, `steps`
    /// of them at most over the calls that share the count: while its
    /// first place moves, the queue holds the leases that wait for a
    /// dispatch, not every issue of the deadline's span. Behind a first
    /// lease that waits out its deadline it keeps a place for every issue
    /// since, the deadline's span of them at most. `None` at a first place
    /// whose lease waits inside its deadline, at an empty queue and once
    /// the steps are spent. A lease waits while a side of it does
    /// ([`Leases::abandon`]). A pair's decode side that waits behind its
    /// prefill is not ended, nor a pair whose request's encode is out: the
    /// lease is queued again, a step as any place stepped over
    /// ([`Leases::waits_on`]).
    fn end_due(&mut self, now: Instant, steps: &mut usize) -> Option<Sides> {
        while *steps > 0 {
            let &(due, key) = self.due.front()?;
            let waits = self
                .records
                .get(&key)
                .is_some_and(|held| self.waits(&key, held) && held.record.dispatch_deadline == due);
            if waits && due > now {
                return None;
            }
            self.due.pop_front();
            *steps -= 1;
            if waits && !self.waits_on(&key, now) {
                return self.abandon_due(&key, now);
            }
        }
        None
    }

    /// [`Self::abandon`] for the deadline's own pass at `now`, which
    /// remembers the lease it ends a side of, as the pass found it, a pair
    /// with its first decision's word of the canary
    /// ([`Remembered::keep`]): a dispatch said late files it again
    /// ([`Self::filed_again`]).
    ///
    /// - **A lease the pass takes off the file**: a single's lease, and a
    ///   pair's each side of which waited, stood chosen or had ended. The
    ///   pass ends the last side that held such a pair on file.
    /// - **A pair with a side in flight** stays on file by that side. The
    ///   side the pass ends there is marked on file
    ///   ([`FiledDecode::due_ended`]): its late dispatch takes it up again
    ///   ([`Self::taken_up`]). What the file remembers reads the other side
    ///   as dispatched until the pair's last end writes the end that side
    ///   took ([`Self::left_due`]).
    ///
    /// One pair is not kept: a pair with a side an earlier word released as
    /// abandoned, which leaves the file here. The teller of a lease filed
    /// again reads that state as this pass's end
    /// (`Sides::filed_again_by`), and would tell that side's issue again.
    ///
    /// The first lease a file remembers asks the sweep for the file, as a
    /// new first place of the deadline queue does: the sweep lets the aged
    /// ones go. Cold, as the end it wraps.
    #[cold]
    fn abandon_due(&mut self, key: &Key, now: Instant) -> Option<Sides> {
        let held = self.records.get(key);
        let keyed = held.is_some_and(|held| held.keyed);
        // A pair's two words of its first decision stand beside its decode
        // side, and the end hands the sides alone: they are read ahead of
        // the end.
        let said = held
            .and_then(|held| self.decodes.get(held.decode, key))
            .map_or(UNSAID, |decode| (decode.canary, decode.prefill_row));
        let found = self.abandon(key)?;
        let abandoned = |state: LeaseState| state == LeaseState::Released(ReleaseReason::Abandoned);
        if abandoned(found.record.state) || found.decode.is_some_and(|side| abandoned(side.state)) {
            return Some(found);
        }
        // A pair still on file stands by a side in flight: the side this
        // pass ended bears the mark from here.
        if let Some(at) = self.records.get(key).map(|held| held.decode) {
            let Some(decode) = self.decodes.get_mut(at, key) else {
                return Some(found);
            };
            decode.due_ended = true;
        }
        if self.remembered.keep(*key, found, keyed, said, now) {
            self.next_due.ask();
        }
        Some(found)
    }

    /// Whether the pair's lease under `key`, whose deadline the door found
    /// due at `now`, waits on: the lease's deadline is then written one
    /// span behind `now` and queued again, and nothing ends. A pair waits
    /// on in two cases.
    ///
    /// The first is for its decode side alone. A decode side issued with
    /// its prefill is sent when that prefill has
    /// answered, so the time to name its dispatch starts at the prefill's
    /// end. The side stands while its prefill is dispatched, as it stands
    /// in a gateway's own process, where no deadline runs. At the door's
    /// first pass behind that prefill's end it takes one whole deadline of
    /// its own ([`FiledDecode::own_deadline`]), and the pass behind that
    /// ends a side that still waits. An end hands the file no instant: the
    /// door's own pass dates the side's deadline, and no clock is read.
    ///
    /// The second is a pair whose prefill waits while its request's encode
    /// is out ([`FiledDecode::encode_out`]): its host sends the pair when
    /// the encode has ended, however long that takes. The prefill stands
    /// with its count, and with it a decode issued beside it and one that
    /// stands chosen. The hold ends at the prefill's dispatch, from where
    /// the first case holds a decode issued with it, at a release, and
    /// with the lease's gateway. It has no bound of its own, as a
    /// dispatched side has none.
    ///
    /// `false` for every other lease, which the deadline ends as it did: a
    /// single's, a pair whose prefill waits too with no encode said to be
    /// out, and a side a decode call issued, whose deadline the call wrote
    /// ([`Leases::issue_decode`]).
    /// Cold, as [`Leases::abandon`] is: a due deadline alone reaches it.
    #[cold]
    fn waits_on(&mut self, key: &Key, now: Instant) -> bool {
        let Some(held) = self.records.get_mut(key) else {
            return false;
        };
        if held.record.decode.is_none() {
            return false;
        }
        let Some(decode) = self.decodes.get_mut(held.decode, key) else {
            return false;
        };
        if held.record.state.is_issued() {
            // The prefill waits: it stands behind an encode that is out,
            // whatever its decode's state, and for nothing else.
            if !decode.encode_out {
                return false;
            }
        } else {
            if decode.filed_chosen || !decode.side.state.is_issued() {
                return false;
            }
            if !matches!(held.record.state, LeaseState::Dispatched { .. }) {
                if decode.own_deadline {
                    return false;
                }
                decode.own_deadline = true;
            }
        }
        let deadline = now + DISPATCH_TTL;
        held.record.dispatch_deadline = deadline;
        self.queue(deadline, *key);
        true
    }

    /// Ends what waits of the lease under `key` as abandoned: a single's
    /// lease whole, and of a pair's each side no dispatch named, while a
    /// side that was dispatched stands. The lease comes back as the call
    /// found it, both its parts: the sides it ended are those it holds as
    /// issued ([`waits`]). Cold: a deadline that ends a lease is the rare
    /// way off the file, and the issue that looks for one keeps the frame
    /// of its search.
    #[cold]
    fn abandon(&mut self, key: &Key) -> Option<Sides> {
        let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
        let held = self.records.get(key)?;
        if held.record.decode.is_none() {
            return self.taken(key);
        }
        let found = self.sides(key, held);
        for side in [Side::Decode, Side::Prefill] {
            if waits(&found, side) {
                self.end_side(key, side, abandoned);
            }
        }
        Some(found)
    }

    /// Ends what waits of the lease `gateway`'s request was issued, the
    /// request whose id's fingerprint is `request`: the first such lease
    /// of the deadline queue, which holds every lease that waits for a
    /// dispatch. The lease comes back as [`Self::abandon`] found it, both
    /// its parts; `None` where no lease of the request waits. The walk
    /// reads a record for each place of the gateway's it passes: the
    /// leases that wait and, behind one that waits out its deadline, the
    /// issues since.
    #[cfg(feature = "controller")]
    fn end_asked_again(&mut self, gateway: GatewayId, request: u64) -> Option<Sides> {
        let waits = |key: &Key| {
            key.0 == gateway
                && self
                    .records
                    .get(key)
                    .is_some_and(|held| held.record.request == request && self.waits(key, held))
        };
        let key = self.due.iter().map(|&(_, key)| key).find(waits)?;
        self.abandon(&key)
    }
}

/// Marks `record` as a door files it, in place, and gives the handle it
/// books: with `pair` the record takes the mark of a pair's lease, and a
/// prefill side that ended books none; a
/// record alone is a single's and carries no mark. A pair's record keeps
/// the word its caller wrote of a request kept from its profile
/// ([`LeaseRecord::untold`]): the prefill side's, as the decode side keeps
/// its own. In place: the record is not copied on its way to the file.
fn marked(record: &mut LeaseRecord, booked: Option<Count>, pair: &Paired) -> Option<Count> {
    record.decode = pair.as_ref().map(|_| DecodeMark);
    booked.filter(|_| pair.is_none() || record.state.is_live())
}

impl MemoryStore {
    /// Issues the lease of one decision made under `record.term`, the
    /// store's own term: the store mints its id ([`Leases::mint`]), files
    /// the record under it and books the count its host keeps of the
    /// record's target ([`Self::counted_by`]). `Ok` is the lease as filed,
    /// with its id.
    ///
    /// # Errors
    ///
    /// The record's term is above the store's, or the store mints no id
    /// under it: the term is not the store's own any more, is past the
    /// width an id carries, or its counter is spent.
    ///
    /// Everything handed to the file is applied first ([`turn`]), and
    /// `issued` is told the lease as filed under the same hold of the turn
    /// as its write: a lease is told issued before any holder can end it.
    /// The same call ends the leases at the head of the deadline queue that no
    /// gateway named a dispatch for by `record.issued_at`, [`ABANDONED`]
    /// of them at most, released as abandoned, and tells their engine
    /// under the turn, as a frame's end is told: of a pair's lease each
    /// side that waited. So a lease
    /// past its deadline stands no longer than the next issues take, and no
    /// call passes over the file: an issue adds one place to the queue and
    /// steps over [`DUE_STEPS`] at most.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn issue_decided(
        &self,
        record: LeaseRecord,
        issued: impl Fn(&crate::tracking::Lease),
    ) -> Result<crate::tracking::Lease, LeaseRefused> {
        self.issue_minted(record, None, false, issued)
    }

    /// Issues the two leases of one pair's decision under the one id the
    /// store mints: [`Self::issue_keyed`] for `record`, the prefill
    /// part, with `side`, the decode side, laid beside it under the same
    /// hold of the turn. `issued` hears the prefill and then the
    /// decode if it was issued. `Ok` is the prefill side's lease.
    ///
    /// The lease counts for each side's key, under any sessions rule and
    /// under none, as a keyed single's lease counts for its key
    /// ([`Self::issue_keyed`]): each side books one request of its own
    /// session on its worker while it lives, and a side with no session
    /// books none. A decode side filed chosen books none until its issue
    /// or its dispatch, and a decode call's side books the session its own
    /// frame states, whatever the pair's first frame stated.
    ///
    /// `said` holds the decision's two words of the pair ([`FirstSaid`]).
    /// The first is whether the binding's canary decided the pair
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    /// The second is the decision's word of the row of the pair's prefill,
    /// `0` where it says none. The file keeps both beside the decode side,
    /// and a decode call reads them with the pair it holds
    /// ([`Self::held_pair`]): the call's decode follows the pair, and the
    /// call tests its prefill's row against the word.
    ///
    /// # Errors
    ///
    /// Those of [`Self::issue_decided`].
    #[cfg(feature = "controller")]
    pub(crate) fn issue_decided_pair(
        &self,
        record: LeaseRecord,
        side: DecodeSide,
        said: FirstSaid,
        issued: impl Fn(&crate::tracking::Lease),
    ) -> Result<crate::tracking::Lease, LeaseRefused> {
        self.issue_minted(record, Some((side, said)), true, issued)
    }

    /// [`MemoryStore::issue_decode`] for a caller that tells the issue:
    /// the `issued` callback hears the decode lease under the file's turn.
    /// The lease comes with the issue's count, for a caller that may undo
    /// it ([`Self::unissue_decode`]).
    pub(crate) fn issue_decided_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        decode: DecodeSide,
        now: Instant,
        issued: impl FnOnce(&crate::tracking::Lease),
    ) -> Result<(crate::tracking::Lease, DecodeIssue), DecodeRefused> {
        // The handle of the side's count: asked before the turn is taken.
        let booked = self.counts().of(decode.target);
        let mut leases = self.turn_of(self.file_of(lease));
        let (lease, issue) = leases.issue_decode((gateway, lease), decode, booked, now)?;
        issued(&lease);
        Ok((lease, issue))
    }

    /// [`Self::issue_decided`] for a keyed single decision, under any
    /// sessions rule and under none: the lease books one request of its key
    /// on its worker until it leaves the file, whatever the decision did
    /// with the key's pin, and the worker's count of the key's requests
    /// steps with the lease's own ([`book`]). A pair's
    /// decision counts for each side's key (`issue_decided_pair`). The
    /// lease of any other decision books no key.
    ///
    /// # Errors
    ///
    /// Those of [`Self::issue_decided`].
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "called by the served controller alone")
    )]
    pub(crate) fn issue_keyed(
        &self,
        record: LeaseRecord,
        issued: impl Fn(&crate::tracking::Lease),
    ) -> Result<crate::tracking::Lease, LeaseRefused> {
        self.issue_minted(record, None, true, issued)
    }

    /// Takes back the issue that stands of the decode side of `gateway`'s
    /// lease `lease`, where a call issued the side and no dispatch named
    /// it: for a gateway that asks the call again and holds no answer to
    /// it, so no dispatch will name what that answer carried. The caller
    /// is the lease's decider, the thread at work at its file: a decode
    /// call is handed to the decider whose file holds its lease. An answer
    /// that does not leave its stream is given up on the stream's task,
    /// and hands the file a word instead ([`Self::hand_taken_back`]). The
    /// issue is released under `reason` with its engine told, and the side
    /// holds the first pick's targets again: that pick's dispatch books
    /// it, and a later call issues it anew. The lease's prefill keeps its
    /// booking. Everything handed to the file is applied first, as at an
    /// issue. `false` where no issue stands, a side still chosen, one a
    /// dispatch named or one that ended, and for a caller that may not act
    /// at the file.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn take_back_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        reason: ReleaseReason,
    ) -> bool {
        let at = self.file_of(lease);
        let mut leases = self.files[at].take();
        if !self.applied(at, &mut leases) {
            return false;
        }
        let Some(found) = leases.taken_back(&(gateway, lease), None) else {
            return false;
        };
        let mut one = turn::OneLoad::default();
        let released = Said::Released(Some(Side::Decode), reason);
        self.tell(at, one.world(self), &found, released);
        true
    }

    /// Gives up `gateway`'s lease `lease` whole under `reason`, for a
    /// decision whose answer does not leave. The caller is the lease's
    /// decider, the thread at work at its file, inside that decision:
    /// `world` is the decision's own load. Everything handed to the file
    /// is applied first, as at an issue. The lease then leaves the file,
    /// and the file's own word tells its engine a release that names no
    /// side over what the door found ([`Self::tell`]), as it tells a
    /// `Released` frame's. So a decode side filed chosen leaves with its
    /// prefill, for the session table and for no stage, and a stage's call
    /// that panics is held where the engine is told. The word is told by
    /// the generation in force at it: where a document was applied inside
    /// the decision, the stages that document kept hear the release, and
    /// no other. Where the lease is not on file, ended by another hand,
    /// the door gives nothing up and tells nothing of it. A caller that
    /// may not act at the file applies nothing, gives nothing up and tells
    /// nothing.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn give_up(
        &self,
        world: &StoreSnapshot,
        gateway: GatewayId,
        lease: LeaseId,
        reason: ReleaseReason,
    ) {
        let at = self.file_of(lease);
        let mut leases = self.files[at].take();
        if !self.applied(at, &mut leases) {
            return;
        }
        if let Some(found) = leases.released(&(gateway, lease), None, reason) {
            self.tell(at, world, &found, Said::Released(None, reason));
        }
    }

    /// Applies the take-back of `issue` that was handed to the file at
    /// `at` ([`Self::hand_taken_back`]). Where that issue of the decode
    /// side under `key` still stands, the side returns to chosen and the
    /// engine hears the decode side's release under `reason`. Where the
    /// side moved since, nothing moves and nothing is told.
    #[cfg(feature = "controller")]
    #[cold]
    fn apply_taken_back(
        &self,
        at: usize,
        leases: &mut Leases,
        key: Key,
        issue: DecodeIssue,
        reason: ReleaseReason,
        one: &mut turn::OneLoad,
    ) {
        if let Some(found) = leases.taken_back(&key, Some(issue)) {
            let released = Said::Released(Some(Side::Decode), reason);
            self.tell(at, one.world(self), &found, released);
        }
    }

    /// Undoes `issue`, an issue of the decode side of `gateway`'s lease
    /// `lease` whose answer does not leave: the side stands as the issue
    /// found it and its booking is freed. `false` where the side moved
    /// since, and nothing moves: the caller tells its engine of a release
    /// only behind `true`.
    #[cfg(feature = "controller")]
    pub(crate) fn unissue_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        issue: DecodeIssue,
    ) -> bool {
        self.turn_of(self.file_of(lease))
            .taken_back(&(gateway, lease), Some(issue))
            .is_some()
    }

    /// The pair of the lease a decode call names, where the lease still
    /// takes a decode side: its prefill is dispatched and held and its
    /// decode side is chosen. The prefill's worker comes first, then the
    /// worker and the rank of the decode the lease's first decision chose
    /// for the target the prefill's dispatch took: the pick's first
    /// target, or the one that dispatch named. The call reads this before
    /// it decides, and its issue tests the same again under its own turn.
    ///
    /// Then comes the claim that first decision made for the decode side's
    /// key, by the side's own verdict.
    ///
    /// Then comes the instant the lease was issued at, as the record's own
    /// lease states it (`Lease::issued_micros`). Every word of the lease is
    /// told under that date, and a claim the call makes is dated by it.
    ///
    /// Last come three words the pair's first decision filed: whether the
    /// decode side is kept from its profile, whether the binding's canary
    /// decided the pair, and its word of the row of the held prefill.
    ///
    /// # Errors
    ///
    /// Why the lease takes no decode side: the test of an issue
    /// ([`Self::issue_decided_decode`]).
    #[cfg(feature = "controller")]
    pub(crate) fn held_pair(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
    ) -> Result<HeldPair, DecodeRefused> {
        self.turn_of(self.file_of(lease))
            .chosen_decode(&(gateway, lease))
            .map(|(held, decode)| {
                let issued_micros = held.record.lease.issued_micros;
                (
                    held.record.target,
                    decode.taken_decode(),
                    decode.claimed(),
                    issued_micros,
                    decode.side.untold,
                    decode.canary,
                    decode.prefill_row,
                )
            })
    }

    /// Why `gateway`'s lease `lease` takes no decode side now, and `None`
    /// where it takes one: the test of an issue
    /// ([`Self::issue_decided_decode`]), run under the turn of the lease's
    /// file with nothing issued. For a decode call's issuer whose pick is
    /// no member of the store: it issues nothing, and still owes the
    /// lease's word first. Out of line and cold, and a door of its own:
    /// the call's first test ([`Self::held_pair`]) keeps its one caller
    /// in the product.
    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_refused(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
    ) -> Option<DecodeRefused> {
        let mut leases = self.turn_of(self.file_of(lease));
        leases.chosen_decode(&(gateway, lease)).err()
    }

    /// The one issue behind the doors: a single's lease with no `pair`,
    /// which then reads no decode part and takes no branch of one, and
    /// with `keyed` a lease that books its key's requests in flight. A
    /// pair's decode side comes with its decision's two words of the pair
    /// ([`FirstSaid`]), which the file keeps beside the side.
    /// Inline in each door, so the single's door is the issue it was and
    /// tests no key.
    #[inline(always)]
    fn issue_minted(
        &self,
        mut record: LeaseRecord,
        pair: Option<(DecodeSide, FirstSaid)>,
        keyed: bool,
        issued: impl Fn(&crate::tracking::Lease),
    ) -> Result<crate::tracking::Lease, LeaseRefused> {
        use std::collections::hash_map::Entry;

        // The handle of each side's count, asked of the host's reader
        // before the turn is taken. A side filed chosen asks none.
        let counts = self.counts();
        let booked = counts.of(record.target);
        let said = pair.map_or(UNSAID, |(_, said)| said);
        let pair = pair.map(|(side, _)| side);
        let told = pair;
        let pair: Paired = pair.map(|side| (side, counts.of_side(&side)));
        // The file of the decider that issues, under its turn: what is
        // handed is applied, and the due leases ended and told, where the
        // caller may act at that file.
        let at = self.acting();
        let file = u8::try_from(at).unwrap_or(u8::MAX);
        let mut leases = self.files[at].take();
        let acts = self.applied(at, &mut leases);
        let (lease, store) = (record.term, leases.term);
        if lease > store {
            return Err(LeaseRefused::TermAhead { lease, store });
        }
        let unminted = LeaseRefused::Unminted { lease, store };
        if lease < store {
            return Err(unminted);
        }
        let booked = marked(&mut record, booked, &pair);
        let side = pair.map(|(side, booked)| FiledDecode::laid(side, booked, said));
        let on_file = &mut *leases;
        let key = loop {
            record.lease.id = on_file.mint(&self.blocks, file).ok_or(unminted)?;
            let key = (record.gateway, record.lease.id);
            // An id on file already is a restored lease's: the next one.
            if let Entry::Vacant(entry) = on_file.records.entry(key) {
                // Each side books the handle the file takes with it. The
                // decode side is laid under the lease's own key, and the
                // record's entry names its place.
                book_laid(&record, booked.as_deref(), side.as_ref(), keyed);
                let decode = side.map_or(0, |side| on_file.decodes.lay(key, side));
                entry.insert(Held {
                    record,
                    booked,
                    decode,
                    keyed,
                });
                break key;
            }
        };
        leases.queue_laid(key, &record, told.as_ref());
        // The lease takes flight at its issue, where a side of it is
        // issued or dispatched.
        let decoding = told.as_ref().is_some_and(|side| side.state.is_live());
        leases.flown(key.0, false, record.state.is_live() || decoding);
        // The file's write and its tell under one hold of the turn: the
        // lease is told issued before any holder can end it. The decode
        // is told after the prefill when both are issued together.
        issued(&record.lease);
        if let Some(side) = told.filter(|side| side.state.is_issued()) {
            issued(&side.lease(&record.lease));
        }
        // A second lease is looked for where a first one was ended: a
        // call that ends none stopped at a lease that waits, at an empty
        // queue or at its last step, and so would the next.
        let (now, mut steps) = (record.issued_at, DUE_STEPS);
        // The ends of one issue are told under one load of the world,
        // taken at the first: an issue that ends none loads none.
        let mut one = turn::OneLoad::default();
        for _ in 0..if acts { ABANDONED } else { 0 } {
            let Some(found) = leases.end_due(now, &mut steps) else {
                break;
            };
            self.tell_abandoned(at, one.world(self), &found);
        }
        Ok(record.lease)
    }

    /// Ends the lease `gateway`'s earlier ask of a request was issued,
    /// where that lease still waits for its dispatch: the door of a
    /// request its gateway asks again because the answer never arrived
    /// (`DecideRequest.again`). The gateway holds no answer, so no dispatch
    /// will name the lease. It ends here as its dispatch deadline would
    /// end it, released as abandoned with its engine told
    /// ([`Self::tell_abandoned`]), and not up to that deadline later,
    /// beside the lease the request is issued next. `request` is the
    /// fingerprint of the request's id, all a record keeps of it: two ids
    /// of one gateway that share it read as one request. Of a pair's lease
    /// each side that waits ends, and a side that was dispatched stands.
    ///
    /// The caller is the decider of the request's model, in its requests'
    /// order. Every request of a model goes to one decider, which issues
    /// into its own file: the earlier lease is on the caller's file, filed
    /// before this call. Everything handed to the file is applied first,
    /// as at an issue, so a lease whose dispatch was said in time stands.
    /// `false` where no lease of the request waits there, and for a caller
    /// that may not act at the file.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn asked_again(&self, gateway: GatewayId, request: u64) -> bool {
        let at = self.acting();
        let mut leases = self.files[at].take();
        if !self.applied(at, &mut leases) {
            return false;
        }
        let Some(found) = leases.end_asked_again(gateway, request) else {
            return false;
        };
        let mut one = turn::OneLoad::default();
        self.tell_abandoned(at, one.world(self), &found);
        true
    }

    /// Tells the engine of each side the dispatch deadline's end took from
    /// `found`, the lease as that end found it on the file at `at`: a
    /// single's lease whole, with its record as the end left it, and of a
    /// pair's each side that waited, the prefill's first, with the lease
    /// as found: the word reads a side's lease where that side stands. An
    /// issue's ends and the store's own sweep tell by it, each under the
    /// one `world` it loaded for its ends ([`turn::OneLoad`]).
    fn tell_abandoned(&self, at: usize, world: &StoreSnapshot, found: &Sides) {
        let abandoned = |side| Said::Released(side, ReleaseReason::Abandoned);
        if found.decode.is_none() {
            let (record, decode) = (left(found.record), None);
            return self.tell(at, world, &Sides { record, decode }, abandoned(None));
        }
        for side in [Side::Prefill, Side::Decode] {
            if waits(found, side) {
                self.tell(at, world, found, abandoned(Some(side)));
            }
        }
    }
}

impl MemoryStore {
    /// The store with a file of leases for each decision slot, for a caller
    /// that decides on `deciders` threads and names them
    /// ([`crate::engine::DecisionSlot`]): each slot issues into its own
    /// file under its own turn, and a lease's events are told under the
    /// name of the decider whose file it is on. The files start empty,
    /// under the store's term, and keep the word to the engine and the
    /// fault count the store had.
    ///
    /// # Panics
    ///
    /// Where a lease is on file: its file would go with it, and the count
    /// it books would stand for good.
    #[must_use]
    pub fn with_decision_slots(mut self, deciders: usize) -> Self {
        // Every file is read, each under its own turn: a lease on any of
        // them would go with its file.
        let empty = self.files.iter().all(|file| file.take().records.is_empty());
        assert!(empty, "a store's files are laid before a lease is filed");
        let term = self.files[0].take().term;
        let files = turn::Files::of(deciders, &self.files, || Leases::empty(term, self.origin));
        self.files = files;
        self
    }

    /// How many files of leases the store holds: one for each decision slot.
    #[must_use]
    pub fn decision_slots(&self) -> usize {
        self.files.len()
    }

    /// Raises the files' term to `term` where it is above theirs, and
    /// calls `rose` under their turns, every one held
    /// ([`Self::every_turn`]). Each file reads the term under its own
    /// turn.
    fn raise(&self, term: u64, rose: impl FnOnce()) {
        if term <= self.files[0].take().term {
            return;
        }
        let mut turns = self.every_turn();
        if self.rise(&mut turns, term) {
            rose();
        }
    }

    /// Every file's turn, taken in the files' order with nothing applied.
    /// A term's rise holds them, the start of a term the store follows
    /// ([`Self::follow_term`]) and a standby's restore
    /// ([`Self::restore_from`]): no other path holds two turns.
    fn every_turn(&self) -> Vec<turn::Turn<'_>> {
        self.files.iter().map(turn::File::take).collect()
    }

    /// Writes `term` on every file where it is above theirs, under their
    /// turns, and says whether it rose.
    fn rise(&self, turns: &mut [turn::Turn<'_>], term: u64) -> bool {
        if !turns.first().is_some_and(|leases| term > leases.term) {
            return false;
        }
        for leases in &mut *turns {
            leases.term = term;
        }
        // The blocks start again under the new term, and the table the
        // rise leaves is kept while a lease of its term is on some file,
        // or remembered by one: a dispatch can file that one again, and
        // finds its file by the same table.
        let on_file = turns
            .iter()
            .flat_map(|leases| leases.records.keys().chain(leases.remembered.keys()));
        self.blocks.rise(term, on_file.map(|&(_, lease)| lease));
        true
    }

    /// Takes every lease off its file: what a restore leaves of the
    /// leases this replica filed. `turns` are the files', every one held
    /// by the restore since its start, and nothing is told under them:
    /// the ids on file are read and each file's deadline queue is
    /// cleared, since every end is a removed worker's release and never a
    /// deadline's. The turns are let go there, and each lease's end is
    /// handed to its file with no turn held ([`Self::hand`]), in the
    /// files' order: applied and told as a frame's is, by the file's
    /// decider at work or by this caller where none is. A lease filed
    /// behind the turns is none of those read, and stays.
    fn empty(&self, mut turns: Vec<turn::Turn<'_>>) {
        let removed = Said::Released(None, ReleaseReason::WorkerRemoved);
        let mut on_file: Vec<Key> = Vec::new();
        for leases in &mut turns {
            leases.clear_due();
            on_file.extend(leases.records.keys().copied());
        }
        drop(turns);
        for (gateway, lease) in on_file {
            self.hand(&Hand::new(gateway), lease, removed);
        }
    }
}

/// Where a door of the leases asks the handle of a worker's count: the
/// reader the store's host gave ([`MemoryStore::counted_by`]). One word,
/// the store's own: the dispatch arm carries it under every take of a
/// turn.
#[derive(Clone, Copy)]
struct Counts<'a>(&'a MemoryStore);

impl Counts<'_> {
    /// The handle of `target`'s count: none for a worker the host keeps
    /// no count of, and none from a store whose host gave no reader.
    /// Asked once for each side that books, where it books: the file
    /// keeps the answer, and the side frees on it.
    #[inline]
    fn of(self, target: WorkerId) -> Option<Count> {
        self.0.counted.get().and_then(|reader| reader(target))
    }

    /// The handle `side`, a pair's decode side, books at its filing: a
    /// live side's. A side filed chosen books none until its issue or its
    /// dispatch, and asks none.
    #[inline]
    fn of_side(self, side: &DecodeSide) -> Option<Count> {
        if side.state.is_live() {
            self.of(side.target)
        } else {
            None
        }
    }
}

impl MemoryStore {
    /// The reader of the leases' doors ([`Counts::of`]).
    fn counts(&self) -> Counts<'_> {
        Counts(self)
    }

    /// Whether the store lists `target`, a worker the world a decision
    /// read does not list: in the world that stands. A decision in flight
    /// can pick a member whose join's write landed behind the world it
    /// read: the objects follow a registration as its write lands. It can
    /// pick a worker whose row a removal took too, until the object ends:
    /// the standing world does not list that one, and a decision whose own
    /// world does not list it either files no lease for a side it issues
    /// on the pick.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn lists(&self, target: WorkerId) -> bool {
        self.world.load().lists(target)
    }

    /// The term the calling decider's own file stands under
    /// ([`Self::acting`]), read under that file's turn with nothing
    /// applied: the term an issue of that decider is judged by. For an
    /// issuer that files nothing for its pick and still owes the store's
    /// word on the term. It takes no other file's turn.
    #[cfg(feature = "controller")]
    pub(crate) fn acting_term(&self) -> u64 {
        self.files[self.acting()].take().term
    }

    /// Ends the leases past their dispatch deadline at `now`
    /// ([`MemoryStore::expire`]). The files take their turns in their
    /// order, one at a time. A file takes its turn where it may hold work
    /// for a sweep and the caller may act there ([`Self::sweep_turn`]). A
    /// decider at work ends its own file's due leases at its issues. Each
    /// end is told under the turn, as a frame's end is told.
    ///
    /// A file is passed too where `settled` says no. That is asked under
    /// the file's turn, behind everything handed to it. A host may keep
    /// what was said of a file's leases beside its ring. It says no until
    /// it has handed that on, so no lease is ended ahead of a dispatch
    /// said of it. The file's deadline is shown ahead of that question
    /// too: a file passed at it is asked again at that instant.
    ///
    /// Returns both parts of each lease as the sweep left them.
    pub(crate) fn expire_where(&self, now: Instant, settled: impl Fn(usize) -> bool) -> Vec<Sides> {
        let mut ended = Vec::new();
        for at in 0..self.files.len() {
            let Some(mut leases) = self.sweep_turn(at, now) else {
                continue;
            };
            if !settled(at) {
                continue;
            }
            // The ends of one file's sweep are told under one load of
            // the world, taken at the first.
            let (mut steps, mut one) = (usize::MAX, turn::OneLoad::default());
            while let Some(found) = leases.end_due(now, &mut steps) {
                self.tell_abandoned(at, one.world(self), &found);
                ended.push(left_whole(found));
            }
            // The leases the file remembers past their age leave at this
            // pass, from the front, ahead of the instant it shows.
            leases.remembered.forget_aged(now);
            leases.show_due();
        }
        ended
    }

    /// Files `record` under its own id, with `booked` and `pair` as
    /// [`Leases::file`] takes them: the door behind [`MemoryStore::issue`]
    /// and [`MemoryStore::issue_pair`]. Inline in both, so a single's
    /// issue builds no pair's part.
    #[inline(always)]
    fn issue_filed(
        &self,
        record: LeaseRecord,
        booked: Option<Count>,
        pair: Paired,
    ) -> Result<(), LeaseRefused> {
        // The file the id names for good, asked under a file's turn: a
        // rise of the term holds every turn, so the answer stands while
        // one is held. The first turn is the file's that the id reads with
        // no turn, and an answer that names another file is asked again
        // under that file's turn: the lease is filed under the turn of the
        // file its id names. An id whose file is not settled is filed in
        // none.
        let id = record.lease.id;
        let files = self.files.len();
        let mut at = self.file_of(id);
        let (mut leases, settled) = loop {
            let leases = self.turn_of(at);
            match self.blocks.settled(id, files) {
                Some(named) if named != at => at = named,
                settled => break (leases, settled),
            }
        };
        if record.term > leases.term {
            return Err(LeaseRefused::TermAhead {
                lease: record.term,
                store: leases.term,
            });
        }
        if settled.is_none() {
            return Err(LeaseRefused::Unclaimed);
        }
        let key = (record.gateway, record.lease.id);
        if leases.records.contains_key(&key) {
            return Err(LeaseRefused::Duplicate);
        }
        leases.file(key, record, booked, pair);
        Ok(())
    }
}

/// Where leases are recorded.
///
/// A lease carries the term of the leader that issued it; a record whose term
/// is above the store's own is refused, one below is kept (a lease the old
/// leader issued is learned from the gateway's `Hello` pages: a served
/// controller lays it among the leases its file remembers,
/// `MemoryStore::remember`). A gateway gone past its grace period releases
/// every lease of its own. A lease of the `reservation` kind and a pin are
/// replicated; one of the `credit` kind is rebuilt from `Hello`.
impl MemoryStore {
    /// The store's term: the leader's, from the elector; `0` before any.
    pub fn term(&self) -> u64 {
        self.files[0].take().term
    }

    /// The elector's new term; never below the current one.
    pub fn set_term(&self, term: u64) {
        // Taken before the turn, so dropped after it: a rise is told to the
        // journal under the turn, and released once that is let go.
        let _released = self.releasing();
        self.raise(term, || {
            if let Some(journal) = &self.journal {
                journal.term_rose(term);
                // A term's history starts with the generation that stands:
                // one applied under no term took no place, and a standby
                // joins at this start. The number is read behind the rise:
                // an apply that published ahead of it is read here, and
                // one that publishes behind it tells itself under the term.
                let standing = self.world.load().spec().generation();
                if standing != 0 {
                    journal.generation(None, standing);
                }
            }
        });
    }

    /// Files `record`, a single's lease. A record alone is a single's: the
    /// mark of a pair's lease is cleared on it.
    pub fn issue(&self, record: LeaseRecord) -> Result<(), LeaseRefused> {
        // The handle of the record's target's count: asked before the turn
        // is taken.
        let booked = self.counts().of(record.target);
        self.issue_filed(record, booked, None)
    }

    /// Files a pair's lease: `record`, its prefill part, with `decode`,
    /// its decode side, under one hold. The record takes the mark of a
    /// pair's lease. A chosen decode side is filed without a booking or
    /// a dispatch deadline of its own. A pair that is handed to another
    /// store travels by this door, with its decode side.
    pub fn issue_pair(&self, record: LeaseRecord, decode: DecodeSide) -> Result<(), LeaseRefused> {
        // The handle of each side's count, asked as a single's.
        let counts = self.counts();
        let booked = counts.of(record.target);
        let pair = (decode, counts.of_side(&decode));
        self.issue_filed(record, booked, Some(pair))
    }

    /// Issues the pair's chosen decode side once, while its prefill is
    /// dispatched and still held. The side takes `decode`'s targets,
    /// session, and tokens, books its first target, and has a new dispatch
    /// deadline starting at `now`.
    ///
    /// If `decode` carries an issued state's session TTL, the new side
    /// keeps it.
    pub fn issue_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        decode: DecodeSide,
        now: Instant,
    ) -> Result<(), DecodeRefused> {
        self.issue_decided_decode(gateway, lease, decode, now, |_| ())
            .map(|_| ())
    }

    /// The gateway dispatched the lease as `dispatch` says, at `at`;
    /// `false` when the lease is unknown. A first dispatch that names
    /// another target of the pick moves the lease to it: the record's
    /// index, and where that target is another worker the record's target
    /// and the count the lease books. On a pair's lease the dispatch moves
    /// the side it names and no other: a decode's on another target moves
    /// the decode's booking alone. A dispatch on a chosen decode side
    /// books the target it names. At an index the pick holds no target at,
    /// that side stays chosen and books none.
    ///
    /// A dispatch that names the encode side of a pair's lease moves no
    /// side and no count. It says that the request's encode is out ahead
    /// of its pair. Met while the prefill waits for its dispatch, it keeps
    /// the lease past its dispatch deadline ([`Self::expire`]) until the
    /// prefill's own dispatch, a release, or the end of the lease's
    /// gateway. Behind the prefill's dispatch it changes nothing.
    ///
    /// A lease the dispatch deadline's end took off its file is known a
    /// while longer: a single's, and a pair's no side of which was in
    /// flight at that end. Its file remembers it inside two bounds, a time
    /// from that end (`REMEMBERED_FOR`) and a count of such ends
    /// (`REMEMBERED`). A dispatch said inside both on the first side that
    /// waited files the lease again: a single's lease, a pair's prefill,
    /// or its decode where that prefill had ended. Each side that waited
    /// is issued again and books its worker's count, and the dispatch
    /// moves the lease as it moves one on file. A release or a completion
    /// that names a remembered lease finds none, and the file remembers it
    /// no more.
    ///
    /// A pair with a side in flight at that end stays on file by that
    /// side, and is remembered inside the same two bounds. A dispatch on
    /// the side the deadline ended takes that side up again on file: it is
    /// issued again, books its worker's count and is dispatched. Where the
    /// side in flight ends first, the lease leaves the file and is
    /// remembered as it left: the dispatch then files it again, as above.
    /// A release or a completion that names the side the deadline ended
    /// says no send of it will come. A pair a side of which was released
    /// as abandoned by another word is not remembered.
    pub fn dispatched(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        dispatch: Dispatch,
        at: Instant,
    ) -> bool {
        let mut leases = self.turn_of(self.file_of(lease));
        let (counts, key) = (self.counts(), (gateway, lease));
        // A pair needs its decode place even to dispatch its prefill.
        let placed = |found: Sides| found.record.decode.is_none() || found.decode.is_some();
        match leases.dispatched(counts, &key, dispatch, at) {
            Some(found) => {
                // A dispatch that names a side released as abandoned moved
                // nothing. Where the deadline's pass ended that side
                // beside one in flight, it is taken up again here.
                let named = match found.decode {
                    Some(decode) if dispatch.side == Side::Decode => decode.state,
                    _ => found.record.state,
                };
                if named == LeaseState::Released(ReleaseReason::Abandoned) {
                    leases.filed_again(counts, &key, dispatch, at);
                }
                placed(found)
            }
            // No lease on file: one the file remembers is filed again.
            None => leases
                .filed_again(counts, &key, dispatch, at)
                .is_some_and(placed),
        }
    }

    /// A side completed. Returns `false` when the lease is unknown. A
    /// pair's live side ends alone and gives its count back. The lease
    /// and any chosen side leave the file at the last live side's end.
    pub fn completed(&self, gateway: GatewayId, lease: LeaseId, outcome: &Outcome) -> bool {
        let mut leases = self.turn_of(self.file_of(lease));
        let key = (gateway, lease);
        let ended = leases.end_side(&key, outcome.side, LeaseState::Completed);
        if ended.is_none() {
            // No side ended. A lease the file remembers under the key
            // leaves: no send of it will come.
            leases.forgotten(&key);
        }
        ended.is_some()
    }

    /// The gateway gave the lease up, on `side` or, with `None`, on every
    /// side (a pair's leases share an id); `false` when the lease is
    /// unknown. A second release of one lease changes nothing.
    pub fn released(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        side: Option<Side>,
        reason: ReleaseReason,
    ) -> bool {
        let mut leases = self.turn_of(self.file_of(lease));
        let key = (gateway, lease);
        let released = leases.released(&key, side, reason).is_some();
        if !released {
            // Nothing given up. A lease the file remembers under the key
            // leaves: no send of it will come.
            leases.forgotten(&key);
        }
        released
    }

    /// The record of the lease: a single's whole, or the prefill part of
    /// a pair's ([`Self::sides`] reads both parts).
    pub fn get(&self, gateway: GatewayId, lease: LeaseId) -> Option<LeaseRecord> {
        let leases = self.turn_of(self.file_of(lease));
        leases
            .records
            .get(&(gateway, lease))
            .map(|held| held.record)
    }

    /// Both parts of the lease, read under one hold: its record and, for
    /// a pair's, its decode side.
    pub fn sides(&self, gateway: GatewayId, lease: LeaseId) -> Option<Sides> {
        let leases = self.turn_of(self.file_of(lease));
        let key = (gateway, lease);
        let held = leases.records.get(&key)?;
        Some(leases.sides(&key, held))
    }

    /// Releases issued sides past their dispatch deadline at `now` as
    /// abandoned and returns both parts of each lease as the call left
    /// them. A pair's decode side that was issued with its prefill is not
    /// released while that prefill is dispatched, nor at the first
    /// deadline behind the prefill's end: it has a whole deadline from
    /// there. No side of a pair is released while its prefill waits behind
    /// an encode its host said to be out ([`Self::dispatched`]). A file
    /// whose decider is at work is left to its decider, who ends due
    /// leases at its issues. The store tells the lifecycle of each end
    /// itself.
    ///
    /// The store's pass over its files, none held back by a host.
    pub fn expire(&self, now: Instant) -> Vec<Sides> {
        self.expire_where(now, |_| true)
    }

    /// Restore what a gateway's `Hello` pages list, releasing what they
    /// omit; a record above the store's term is skipped, and so is one
    /// whose id names no file yet ([`LeaseRefused::Unclaimed`]).
    /// Returns how many stand after it. A record alone is a single's: a
    /// page lists no decode side, and the mark of a pair's lease is
    /// cleared on what it lists.
    ///
    /// A host's own door: it ends every lease the gateway holds, a pair's
    /// among them, and tells no engine. A served controller restores a
    /// gateway's pages by another road, which does neither
    /// (`MemoryStore::remember`).
    pub fn restore(&self, gateway: GatewayId, records: &[LeaseRecord]) -> usize {
        // Each lease the pages list books the count its host keeps of its
        // worker, asked under the file's turn.
        let counts = self.counts();
        // Each file's turn in the files' order, one at a time: the
        // gateway's leases there go, and the records its ids name are
        // filed. A record whose id names no file yet is filed in none
        // ([`LeaseRefused::Unclaimed`]).
        let files = self.files.len();
        let mut held = 0;
        for at in 0..self.files.len() {
            let mut leases = self.turn_of(at);
            let term = leases.term;
            for key in leases.of(gateway) {
                leases.end(&key);
            }
            // What the file remembers of the gateway goes with what its
            // pages omit: the pages are the whole of what it holds.
            leases.remembered.forget_gateways(&[gateway]);
            for record in records {
                let id = record.lease.id;
                let here = self.blocks.settled(id, files) == Some(at);
                if record.gateway != gateway || record.term > term || !here {
                    continue;
                }
                let booked = counts.of(record.target);
                leases.file((gateway, record.lease.id), *record, booked, None);
            }
            held += leases.of(gateway).len();
        }
        held
    }

    /// Lays `page`, a lease that a gateway's `Hello` pages list, among the
    /// leases its file remembers, as one the end of its dispatch deadline
    /// took at `now` ([`Remembered::keep`]): a served controller's
    /// restore. A dispatch handed for it then files it by the road of a
    /// dispatch said late ([`Leases::filed_again`]): the file holds it
    /// again, booked, and the engine hears its issue ahead of that
    /// dispatch. A lease listed while it waits for its dispatch stays
    /// remembered until its own `Dispatched` comes, inside the file's two
    /// bounds. No engine is told here, and no lease on file is ended.
    ///
    /// The lease is a single's, or a pair's with its decode side. A pair's
    /// sides are laid in the states the page hands: a decode side chosen
    /// stands chosen, and a prefill that ended at its gateway stands
    /// ended, so the decode's dispatch files the pair. A page states no
    /// canary, so a pair laid from one says none.
    ///
    /// A lease on file under the record's key stays as its file holds it,
    /// and so does one the file remembers under it: each knows more of the
    /// lease than a page says. One word of a page stands over a remembered
    /// pair: where the page lists the decode alone, a remembered prefill
    /// that still waits reads ended, and the decode's dispatch files the
    /// pair. Where the decode the file remembers had ended, the page
    /// restores nothing ([`Listed::Refused`]).
    ///
    /// Among several files, an id of the store's own term from a block
    /// none of them claimed is another run's: a controller that runs
    /// alone leads its term again. The blocks up to the id's own are
    /// claimed first, below the term's mark ([`Blocks::claim_to`]): the id
    /// then names its block's file, and this run mints no id of those
    /// blocks. A record of a term above the store's, or whose id names no
    /// file even so, is laid nowhere.
    ///
    /// `sent` is the pages' word that the gateway sent the request: the
    /// record's own side first, then a pair's decode side. Each dispatch
    /// is then owed at the place the page's target holds in the pick the
    /// file knows ([`Listed::Sent`]): the page's own pick of one target,
    /// or the pick of the lease the file remembers or holds. A remembered
    /// pick that holds no such target restores nothing
    /// ([`Listed::Refused`]). On file, a side is owed its dispatch where
    /// one still moves it: a side that waits, a decode that stands chosen,
    /// or a side the deadline's pass ended beside one in flight, which its
    /// dispatch takes up again ([`Leases::taken_up`]). A lease on file
    /// that is owed none stays as held, and is counted
    /// ([`Listed::OnFile`]): it stands, whatever its page names.
    /// Until a dispatch is applied the lease is held outside the bound of
    /// the file's places ([`Remembered::hold`]), so no later lay lets it
    /// go: one laid here, and what the file remembers of one on file a
    /// side of which that dispatch takes up again. One a side of which
    /// waits on file takes a whole new dispatch deadline from `now`,
    /// written and queued as a waiting lease's is: no pass ends it into a
    /// place ahead of its dispatch.
    ///
    /// A lease laid while it waits holds the page's one target, as the
    /// first of its pick. A `Dispatched` at another index finds no target
    /// there, and files nothing.
    #[cfg(feature = "controller")]
    pub(crate) fn remember(&self, page: Sides, sent: [bool; 2], now: Instant) -> Listed {
        let (record, [sent_own, sent_decode]) = (page.record, sent);
        // The file the id names for good, asked under a file's turn, as an
        // issue asks it ([`Self::issue_filed`]).
        let (id, files) = (record.lease.id, self.files.len());
        let mut at = self.file_of(id);
        let (mut leases, settled) = loop {
            let leases = self.turn_of(at);
            // An id of the store's own term from a block no file claimed
            // is another run's: the blocks up to its own are claimed.
            let settled = self.blocks.settled(id, files);
            let settled = settled.or_else(|| self.blocks.claim_to(leases.term, id, files));
            match settled {
                Some(named) if named != at => at = named,
                settled => break (leases, settled),
            }
        };
        if record.term > leases.term || settled.is_none() {
            return Listed::Refused;
        }
        let key = (record.gateway, id);
        let on_file = leases.records.get(&key);
        if let Some(found) = on_file.map(|held| leases.sides(&key, held)) {
            let own_side = if found.decode.is_some() {
                Side::Prefill
            } else {
                Side::Single
            };
            // A side the deadline's pass ended beside one in flight reads
            // released on file: its dispatch takes it up again.
            let due = leases.due_side(&key, now);
            let moves = |side| takes_dispatch(&found, side) || due == Some(side);
            let [own, decode] = listed_places(&found, &page).unwrap_or_default();
            let own = own.filter(|_| sent_own && moves(own_side));
            let decode = decode.filter(|_| sent_decode && moves(Side::Decode));
            if own.is_none() && decode.is_none() {
                return Listed::OnFile;
            }
            // A dispatch is owed and handed in this step. A side that
            // waits has one whole deadline for it from here, so no pass
            // ends it into a place ahead of that word. A decode that
            // stands chosen waits under none.
            let waiting = waits(&found, own_side) || waits(&found, Side::Decode);
            if let Some(held) = leases.records.get_mut(&key).filter(|_| waiting) {
                let deadline = now + DISPATCH_TTL;
                held.record.dispatch_deadline = deadline;
                leases.queue(deadline, key);
            }
            // The dispatch that takes a side up again reads what the file
            // remembers of the lease: that is held outside the bound of
            // the file's places until the word is applied.
            if due.is_some() {
                if let Some(kept) = leases.remembered.get(&key, now) {
                    let said = (kept.canary, kept.prefill_row);
                    let (sides, keyed) = (kept.sides, kept.keyed);
                    leases.remembered.hold(key, sides, keyed, said, now);
                }
            }
            return Listed::Sent([own, decode]);
        }
        let known = leases.remembered.get(&key, now);
        let known = known.map(|kept| (kept.sides, kept.keyed, (kept.canary, kept.prefill_row)));
        // A page says no canary, and no word of a prefill's row.
        let (mut found, keyed, said) = known.unwrap_or((page, true, UNSAID));
        let Some([own, decode]) = listed_places(&found, &page) else {
            return Listed::Refused;
        };
        // A page that lists a pair's decode alone says its prefill ended
        // at the gateway. A remembered prefill that still waits takes that
        // end, so the decode's dispatch files the pair. Where the decode
        // the file remembers had ended, no dispatch moves the lease: the
        // page restores nothing.
        let ended = page.decode.is_some() && !page.record.state.is_issued();
        if ended && found.record.state.is_issued() {
            if !takes_dispatch(&found, Side::Decode) {
                return Listed::Refused;
            }
            found.record.state = page.record.state;
            leases
                .remembered
                .settle(&key, Side::Prefill, page.record.state);
        }
        if sent_own || sent_decode {
            leases.remembered.hold(key, found, keyed, said, now);
            let owed = [own.filter(|_| sent_own), decode.filter(|_| sent_decode)];
            return Listed::Sent(owed);
        }
        if known.is_none() && leases.remembered.keep(key, found, true, UNSAID, now) {
            leases.next_due.ask();
        }
        Listed::Laid
    }

    /// The sides of `gateway`'s leases on file that stand dispatched: what
    /// a served controller's restore asks ahead of its pages' inverse
    /// rule. A single's lease is named with no side. With `pairs`, each
    /// dispatched side of a pair's lease is named too: the caller read
    /// that its gateway's build lists each pair it holds. Without it a
    /// pair's lease is none of them, since such a gateway's pages can
    /// leave out a pair it holds. A side that waits for its dispatch is
    /// none either: its deadline ends it. A file that holds no lease in
    /// flight of the gateway is not walked.
    ///
    /// **This read takes the turn a decision takes**, a file at a time.
    /// One hold reads [`on_file::SIDES_A_TURN`] records at most, and the
    /// turn is let go between two holds. A hold first steps over the
    /// records behind its place, under the turn and without reading one:
    /// the file's table is a hash table, and no read goes on where another
    /// stopped but by that step. So a hold's time grows with its place in
    /// the file, and the whole read of a file of n records takes n squared
    /// over 8,192 such steps: 524,288 for a file of 65,536. A file whose
    /// table moves between two holds can be read twice in part or passed
    /// over in part. A lease read twice is told once more, and its
    /// caller's second release finds nothing. A lease passed over stays on
    /// file, as before this read was made.
    #[cfg(feature = "controller")]
    pub(crate) fn dispatched_sides(
        &self,
        gateway: GatewayId,
        pairs: bool,
    ) -> Vec<(LeaseId, Option<Side>)> {
        let sent = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
        let mut sides = Vec::new();
        for at in 0..self.files.len() {
            for from in (0..).step_by(on_file::SIDES_A_TURN) {
                let leases = self.turn_of(at);
                if !leases.in_flight.contains_key(&gateway) || from >= leases.records.len() {
                    break;
                }
                let part = leases.records.iter().skip(from);
                let part = part.take(on_file::SIDES_A_TURN);
                for (key, held) in part.filter(|(key, _)| key.0 == gateway) {
                    let found = leases.sides(key, held);
                    let Some(decode) = found.decode else {
                        sides.extend(sent(found.record.state).then_some((key.1, None)));
                        continue;
                    };
                    let live = [
                        (Side::Prefill, found.record.state),
                        (Side::Decode, decode.state),
                    ];
                    let live = live.into_iter().filter(|(_, state)| pairs && sent(*state));
                    sides.extend(live.map(|(side, _)| (key.1, Some(side))));
                }
            }
        }
        sides
    }

    /// The gateways are gone past their grace: every lease of each released
    /// as expired, its engine told where the store was given a word to it,
    /// and with them what the store holds of each gateway's
    /// own about a worker: its vetoes. One write
    /// a table for them all: one pass over the leases, one over the vetoes
    /// and one publication. Returns how many leases each held, in the order
    /// of `gone`. It is the store's one door for a gone gateway.
    pub fn drop_gateways(&self, gone: &[GatewayId]) -> Vec<usize> {
        if gone.is_empty() {
            return Vec::new();
        }
        // Sorted once: each table's one pass asks the list by search. A
        // gateway named twice is found at one place, so its one count is
        // said twice.
        let mut sorted = gone.to_vec();
        sorted.sort_unstable();
        let mut released = vec![0_usize; sorted.len()];
        // A lease that leaves with its gateway is released whole, as the
        // stream rule's grace ends it, and its engine is told so.
        let expired = Said::Released(None, ReleaseReason::Expired);
        let mut handed: Vec<Key> = Vec::new();
        // Each file's turn in the files' order, one at a time, with
        // everything handed applied where no thread is at work there.
        for file in 0..self.files.len() {
            let mut leases = self.files[file].take();
            let acts = self.applied(file, &mut leases);
            // What the file remembers of a gateway that goes leaves with
            // it, told to nobody: its end was told at its deadline.
            leases.remembered.forget_gateways(&sorted);
            // One pass names the leases of every gateway that goes.
            let ended: Vec<(usize, Key)> = leases
                .records
                .keys()
                .filter_map(|key| sorted.binary_search(&key.0).ok().map(|at| (at, *key)))
                .collect();
            // The ends of one file are told under one load of the world.
            let mut one = turn::OneLoad::default();
            for (at, key) in ended {
                released[at] += 1;
                if acts {
                    // The lease leaves by the door a frame's release takes:
                    // its count is given back and its engine is told.
                    self.apply_frame(file, &mut leases, key, expired, &mut one);
                } else {
                    handed.push(key);
                }
            }
        }
        // A file whose decider is at work is told by that thread alone. Its
        // leases' ends are handed to it with no turn held, and it applies
        // them at its next take, as it applies a frame ([`Self::hand`]).
        for (gateway, lease) in handed {
            self.hand(&Hand::new(gateway), lease, expired);
        }
        // The turn is taken first or not at all, so it is let go here. The
        // gateways' vetoes leave under the health
        // lock and the published vetoes under the load lock inside it: the
        // order a veto's own write takes.
        let mut health = self.health.lock();
        health.forget_gateways(&sorted);
        self.show_gateways_gone(&sorted);
        gone.iter()
            .map(|gateway| sorted.binary_search(gateway).map_or(0, |at| released[at]))
            .collect()
    }

    /// The leases of a gateway that are issued or dispatched.
    pub fn live(&self, gateway: GatewayId) -> usize {
        let files = 0..self.files.len();
        files
            .map(|at| {
                let leases = self.turn_of(at);
                let live =
                    |(key, held): &(&Key, &Held)| key.0 == gateway && leases.is_live(key, held);
                leases.records.iter().filter(live).count()
            })
            .sum()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/store/memory/tests.rs"]
mod tests;

/// A seam for the cases: a hook the applying thread runs once inside an
/// apply of a generation, between the engine's turn and the publication of
/// the generation's world ([`MemoryStore::apply`]). No case reaches that
/// place from outside. In no build but the cases'.
#[cfg(test)]
#[path = "../../tests/unit/store/memory/seam.rs"]
pub(crate) mod seam;
