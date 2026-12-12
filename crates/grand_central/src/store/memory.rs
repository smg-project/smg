//! The in-process store: plain tables behind mutexes. It is the
//! controller's store, a gateway watcher's copy of the controller's
//! workers, and the double the contract tests run over. A controller's
//! decision takes its candidates from worker objects, its spec and vetoes
//! from the world the store publishes ([`MemoryStore::deciding`]), and
//! files its lease here.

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
    /// Lease lifecycle calls that panicked and were caught
    /// ([`MemoryStore::lifecycle_faults`]).
    pub lifecycle_faults: u64,
    /// Panics the store's engine caught, over every spec the store applied.
    pub engine_faults: EngineFaults,
}

/// The store. `Default` is empty with term `0`.
pub struct MemoryStore {
    /// The rows, behind the membership lock. A write that records a change holds it as a
    /// [`Writing`], which notifies the journal when the write's locks are released.
    workers: Mutex<Workers>,
    health: Mutex<HealthTables>,
    /// The world's write side: every world is built and published under it, so deciders see
    /// worlds in build order. Taken last: the workers lock, then health, then this.
    loads: Mutex<Loads>,
    files: turn::Files,
    notifier: OnceLock<turn::Notifier<Self, StoreSnapshot>>,
    /// The leading term's counter blocks, each block's file, and the tables
    /// kept for terms that led ([`blocks`]): how a lease id names its file.
    blocks: Blocks,
    /// What a decision reads, in one load: replaced whole at each publication.
    world: ArcSwap<StoreSnapshot>,
    /// The host's reader of a worker's count, once given ([`MemoryStore::counted_by`]): what a
    /// lease door asks where a side books a worker.
    counted: OnceLock<CountOf>,
    /// Where the store's clock starts.
    origin: Instant,
    /// Where the term is written and a write's lock release notified; `None` for a store nobody
    /// follows. Membership writes notify through their table's own handle.
    journal: Option<Arc<dyn Journal>>,
    /// The state of the list this replica leads ([`list_proof`]): no lead
    /// taken yet, unproven, holding or proven.
    #[cfg(feature = "controller")]
    list_word: AtomicU64,
}

/// The replicated rows at one position of the log, cut from a host's worker
/// objects by their holder (`Objects::checkpoint`, `worker-host` feature).
/// The contract's three snapshot messages (operator, watch, replication)
/// are built from it.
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
        // One guard at a time: the mutex is not reentrant, and a chained
        // statement would hold every guard to its end.
        let (workers, epoch) = {
            let workers = self.workers.lock();
            (workers.rows.len(), workers.epoch)
        };
        // Each turn is tried, never waited on: printing the store while a
        // turn is held (in a notification, a panic) prints no lease count.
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
        // that far, so a sample older than the store keeps its own instant.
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
            notifier: OnceLock::new(),
            blocks: Blocks::default(),
            world,
            counted: OnceLock::new(),
            origin,
            journal: None,
            #[cfg(feature = "controller")]
            list_word: AtomicU64::new(0),
        }
    }

    /// A store that writes its replicated writes (membership, status and the
    /// term) to `journal`, each inside the write's own critical section, so
    /// a standby or a watcher of its rows can follow it.
    pub fn journaled(journal: Arc<dyn Journal>) -> Self {
        Self::default().telling(journal)
    }

    /// Attaches `journal` ([`Self::journaled`]): a constructor's last step,
    /// on a store with no member yet.
    fn telling(mut self, journal: Arc<dyn Journal>) -> Self {
        self.workers.get_mut().journal = Some(Arc::clone(&journal));
        self.journal = Some(journal);
        self
    }

    /// The term the journal followed where the store's last take started
    /// no term in it (the journal had seen that term or a later one): the
    /// store's writes then belong to no term, and no standby follows them
    /// until a later take. `None` while the store leads the journal's term,
    /// and for a store with no journal.
    pub fn followed(&self) -> Option<u64> {
        self.journal.as_ref().and_then(|journal| journal.followed())
    }

    /// The highest term this store's take started in its journal ([`Journal::led`]), `0` where
    /// none is tracked: a restore's loss then stands.
    pub fn led(&self) -> u64 {
        self.journal
            .as_ref()
            .and_then(|journal| journal.led())
            .unwrap_or(0)
    }

    /// Replaces the tables with `cut`, a leader's whole snapshot: what a standby starts from, and
    /// starts from again when the leader's log no longer holds its position. `false`, with nothing
    /// changed, where the journal refuses the position ([`Journal::restart`]).
    ///
    /// Every row leaves with its prober counts and gateway vetoes, in the table and in the world.
    /// The epoch is the cut's; the term rises to the cut's where that is higher. The world lists
    /// the cut's members at once, and the engine hears them once, by id ([`Membership::Snapshot`]).
    /// Session pins step as at a watch ([`Self::watch_from`]). Each lease on file ends as a removed
    /// worker's release ([`ReleaseReason::WorkerRemoved`]) on the count it booked, heard once by
    /// the stages in force at its issue where a generation holding them is in force. A gateway's
    /// `Hello` files its leases again once this replica leads ([`MemoryStore::restore`]).
    ///
    /// # Invariants
    /// - The journal restarts inside the tables' locks: a reader sees the tables before or after
    ///   the restore, never between. Its listener is notified after the locks.
    /// - A take racing the restore lands whole on one side: its write ([`MemoryStore::set_term`])
    ///   waits for the files' turns, held until the ids on file are read; the journal weighs both.
    /// - Returns once every end is handed. A file whose decider is at work keeps the lease, count
    ///   booked, until that decider's next turn; a full ring blocks the restore until then.
    /// - The store keeps the rows laid here and files a dropped member as gone by its kept row;
    ///   with none kept (a holder's, [`Self::follow_handed`]'s) nothing is filed, its pins leave.
    pub fn restore_from(&self, cut: StoreCheckpoint) -> bool {
        self.restored(cut, Vec::new(), Door::Bare)
    }

    /// [`Self::restore_from`] by a holder of worker objects, with `dropped`:
    /// the rows the cut drops, as the holder's objects state them. Each is
    /// checked against its member's key and revision, and a dropped key is
    /// filed as gone under the facts handed ([`Workers::lay_gone`]). The
    /// store keeps no row this door lays: the holder does ([`Door::Handed`]).
    #[cfg(feature = "worker-host")]
    pub(crate) fn restore_handed(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>) -> bool {
        self.restored(cut, dropped, Door::Handed)
    }

    /// One body for a restore, by the door it came through
    /// ([`Self::lay_snapshot`]).
    fn restored(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>, door: Door) -> bool {
        // Taken before the first lock, so dropped after the last: the journal
        // restarts inside the locks, and its listener is notified after them.
        let _released = self.releasing();
        // Every file's turn first, in the files' order, held until the ids
        // on file are read: a take's write waits for them, so a take lands
        // whole before the restore or whole after it.
        let mut turns = self.every_turn();
        let term = cut.at.term;
        let Some(ended) = self.lay_snapshot(cut, false, dropped, door) else {
            return false;
        };
        // The term rises and the leases on file are read under the turns;
        // their releases are handed to the files once the turns are released.
        self.rise(&mut turns, term);
        self.empty(turns);
        self.forget_gone(&ended);
        true
    }

    /// Lays the worker rows and epoch of a `WatchWorkers` snapshot and builds the world at once;
    /// `false`, with the store as it was, if the journal refuses the snapshot's position. The lease
    /// files keep their term, while a journal takes the cut's position and follows its term,
    /// leading no longer: the two terms agree after a restore, but not after this call.
    ///
    /// A worker still present keeps its gateway vetoes. Its row is the cut's, admission instant
    /// included: a holder of worker objects sets the instant it keeps on the cut's row first
    /// (`Objects::watch_from`). Session pins take the steps of the writes the cut stands for: a key
    /// held under a new id keeps its pins where it is the worker it was, and another worker's pins
    /// leave. A key the cut drops is filed as gone by this store's own clock, as a followed removal
    /// files it, by the row the store kept, as at a restore ([`Self::restore_from`]).
    pub fn watch_from(&self, cut: StoreCheckpoint) -> bool {
        self.watched(cut, Vec::new(), Door::Bare)
    }

    /// [`Self::watch_from`] by a holder of worker objects, with the rows the
    /// cut drops as its objects state them ([`Self::restore_handed`]).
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

    /// Lays the rows as `door` keeps them ([`Row::laid`]) and publishes their world; a watch keeps
    /// the gateway vetoes on the ids it sees again. Pins step ([`Workers::lay_gone`]) by a dropped
    /// member's row in `dropped`, else its kept row. Returns the ids whose pins leave, to forget
    /// after the locks ([`Self::forget_gone`]); `None`, store unchanged, where the journal refuses.
    fn lay_snapshot(
        &self,
        cut: StoreCheckpoint,
        keep_local: bool,
        mut dropped: Vec<WorkerRow>,
        door: Door,
    ) -> Option<Vec<WorkerId>> {
        let mut workers = self.workers.lock();
        // The previous membership: either door reads the members the cut
        // drops, whose session pins take a removal's steps.
        let mut previous;
        // The cut's rows by id, where their door keeps none in the store:
        // the pins' steps read a laid row's facts off them.
        let mut handed: FxHashMap<WorkerId, &WorkerRow> = FxHashMap::default();
        // Whether the cut names an id twice: its last row wins.
        let mut twice = false;
        {
            let mut health = self.health.lock();
            let mut loads = self.loads.lock();
            if let Some(journal) = &self.journal {
                if !journal.restart(cut.at) {
                    return None;
                }
            }
            // A handed row of a dropped member must match its key and
            // revision ([`Workers::stands_as`]), checked before the lay
            // replaces the index it is checked against.
            dropped.retain(|row| workers.stands_as(row.id, row));
            previous = mem::take(&mut workers.rows);
            if !keep_local {
                health.vetoes.clear();
                // An empty world, never published, drops the restore's old
                // vetoes and member ids.
                drop(loads.writer.lay(std::iter::empty()));
            }
            workers.by_key.clear();
            workers.epoch = cut.epoch;
            workers.rows.reserve(cut.rows.len());
            // One entry per row, as the door keeps it: the row whole, or its
            // revision and status. A kept row the cut lays again keeps its
            // box.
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
        // The members the cut drops, each by the id it had, under the row
        // its holder handed or the row the store kept. With neither,
        // nothing is filed of the member and its pins leave now.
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
        // Pins step before the world listing the cut's members, so no decision reads a new row
        // before its pins are under its id. Until that world is published, a request of a renamed
        // pin's key is placed by the rule, as during a replacement ([`Self::pins_follow`]).
        let (follows, mut ended) = workers.lay_gone(
            &handed,
            left.into_iter(),
            Instant::now(),
            self.pins_absence(),
        );
        ended.extend(unfiled);
        if twice {
            // The pins have stepped by the row under each id. Now the key of
            // an earlier row of a twice-named id leaves the index, so a key
            // the index holds names the member whose row holds that key.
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

    /// Applies a leader's membership or status write as the replication stream delivers it, at
    /// `at`, its log position: the journal takes the write there ([`Journal::member`],
    /// [`Journal::status`]), and no write of the store's own does. `row` is the row the write left,
    /// none for a removal or a status change; a resize arrives as a relabel, recorded by the
    /// widths. Nothing is minted and no revision checked: the leader's log is the order. World and
    /// engine take the leader's steps (`MemoryStore::tell_membership`, `MemoryStore::tell_left`); a
    /// standby's stages hold what its leader's do, with no step at a take.
    ///
    /// For a store with no holder of worker objects, and for fixtures: the store keeps each row
    /// laid here. A holder is notified of nothing written here: the row has no object, and the
    /// holder's registration of its key is refused, until a cut is laid whole.
    ///
    /// # Invariants
    /// - A change fits only where the epoch is the next one, a new row's id and a registration's
    ///   key are free, a row that stays or is replaced keeps its key, and others name a held row.
    /// - A status change fits only in the status it leaves; one handed with a row fits no table.
    /// - A change that does not fit writes nothing and notifies the journal of nothing, so the
    ///   guard of its position does not land and the caller starts again from a snapshot.
    /// - A change over a member written by a holder or [`Self::follow_handed`] does not fit (no row
    ///   was kept); a status of such a member is written only at a store with no journal.
    /// - A leaving row takes its tables; one that stays keeps its admission instant. Pins stay
    ///   through the key's absence, follow its worker to its next id, and leave with another.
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

    /// [`Self::follow`] by a host that keeps its rows. `before` is the row before the change as the
    /// host holds it: the row laid over in place, removed, or replaced by a key's next life, or the
    /// row a status is about; a registration has none. The store reads no row of its own: it checks
    /// `before` against the member's key and revision and journals it as handed. A change over a
    /// member with no `before`, or one not the member's, does not fit; a status with none lands
    /// only at a store with no journal. A status entry names the models of the row before.
    ///
    /// The store keeps only the key, revision and status of a row laid here (a snapshot's rows
    /// whole, until this call writes over them), so every later change of that row comes through
    /// here; one through [`Self::follow`] does not fit. `before` is the write's to use: the store
    /// lays its status over it and, where the write lands, takes out a leaving row's facts and the
    /// models a change takes its worker off. The host puts the row the change leaves in its place.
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
            // is built only where there is a journal to receive it.
            let models = before.filter(|_| told);
            let models = models.map(|before| before.facts.models.as_slice().into());
            workers.follow_status(id, from, to, models);
        } else if before.is_some() || matches!(change, MembershipChange::Registered { .. }) {
            self.follow_landed(at, epoch, change, row, before);
        }
    }

    /// [`Self::follow`] for a membership change, returning whether it
    /// landed: a holder of worker objects registers the object of the row a
    /// change leaves only where the store took the change. `before` is the
    /// row before the change, as the holder's object states it: the row a
    /// change in place is laid over, a removal's row, a replacement's old
    /// life. The journal is given a row the change takes out, as at a
    /// leader's write (`MemoryStore::follow_objects`). A holder with no
    /// object under the row's id hands none: a door that hands none laid
    /// that row, and the row the store kept is used ([`Self::decided`]). The
    /// store keeps no row this door lays. A status change fits no table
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

    /// A followed membership change through `door`; whether it landed
    /// ([`Self::decided`]).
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

    /// Applies one of the leader's status writes as the replication stream delivers it: the
    /// standby's side of `MemoryStore::status_told`. The row `id` left `from` and took `to`. It
    /// lands only where the epoch is the next one and the row is in `from`; else it writes nothing
    /// and notifies the journal of nothing. `at` is the event's position in the leader's log, where
    /// the journal takes the write ([`Journal::status`]). No world holds a status, so none is
    /// published, and the row's revision, which counts its stated facts, does not change.
    ///
    /// `models` are the models the row's worker object serves, read by the holder in its turn and
    /// handed before this lock; the journal gets them with the status, and no row. A holder hands
    /// a list only where the store has a journal (`MemoryStore::journals`). With no list at a store
    /// with a journal, the status names the models of the row the store kept, and is not written
    /// where it kept none.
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

    /// Writes a decided membership change under the membership lock (tables, epoch, journal entry,
    /// world, the stages' notice, session pins), for [`Self::follow`] and a holder of worker
    /// objects (`MemoryStore::follow_objects`). Returns whether it fit; one that does not writes
    /// nothing and notifies the journal of nothing. Inlined, it slowed `status_write/plain`.
    ///
    /// # Invariants
    /// - Every check reads only, before the journal's answer ([`Writing::tell`]): a refused term
    ///   ends the write as one that does not fit, nothing moved; after a yes only moves follow.
    /// - The journal gets the handed row, with the admission instant of the row it is laid over,
    ///   before the table takes it ([`Row::laid`]), so the event carries no row the store kept.
    /// - The entry's status is laid over a handed row and stays there even where the journal
    ///   refuses (the holder no longer reads that row).
    /// - A row changed in place gets no status here: a standby's arrives in its leader's status,
    ///   and a leader's holder sets it itself. A status is never a change of this body.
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

        // A key's session pins, as in the leader's write: the ids they
        // follow their worker between, and the ids they leave with.
        let mut follows = None;
        let mut ended = Vec::new();
        // The row the change leaves, as handed (the journal gets it, then the table), and the id
        // of the member the change is over: laid over in place, or taken out by a removal or a
        // key's next life. Reads only: nothing moves before the journal's answer.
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
            // A status has its own door (`MemoryStore::status_followed`).
            _ => return false,
        };
        // The row before: the handed one, which must match the member's key and revision
        // ([`Workers::stands_as`]), else the kept one ([`Row::kept`]). Nothing else fits: not a
        // handed row with no member, a member not there, nor an unkept row not handed.
        let told = over.and_then(|id| workers.rows.get(&id));
        let mut handed = match (over, before) {
            (None, None) => None,
            (Some(id), Some(before)) if workers.stands_as(id, before) => Some(before),
            (Some(_), None) if told.is_some_and(|told| told.kept().is_some()) => None,
            _ => return false,
        };
        // The entry's status, the log's own, is laid over a handed row.
        if let (Some(handed), Some(told)) = (handed.as_deref_mut(), told) {
            handed.status = told.status();
        }
        // The reads before the journal's answer, off the row before: the
        // handed one or the kept one.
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
        // A row changed in place keeps its admission instant, and is a
        // resize where the width moved: both read off the row before.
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
        // The row a write takes out is journaled as handed, in the entry's
        // status, or as the store kept it where none was handed. A change
        // in place takes no row out: its event holds only the row laid.
        let out = matches!(
            change,
            MembershipChange::Replaced { .. } | MembershipChange::Removed { .. }
        );
        let left = before.filter(|_| out);
        // A journal that refuses the write's term took no event, and
        // nothing has moved.
        if !workers.tell(change, laid.as_ref(), left) {
            return false;
        }
        workers.step();
        // After the journal's yes only moves follow, and none refuses. Off the row before: whether
        // a next life is the worker it was, the models a change takes its worker off
        // ([`left_models`]), and the facts a removal files its key as gone under.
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
        // A row taken out leaves with its worker's health tables.
        if let Some(id) = over.filter(|_| out) {
            workers.rows.remove(&id);
            self.forget_worker(id);
        }
        // The key's index, and where its session pins follow or leave: a
        // key's next life is judged the worker it was by the row before.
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
                // The key leaves the index by the removed row's own key.
                if let Some(facts) = &gone {
                    workers.by_key.remove(&facts.key);
                }
            }
            _ => {}
        }
        // The table takes the row laid, over the entry under its id or
        // under a new id; the entry is the row whole, or its revision and
        // status, by the door ([`Row::laid`], [`Row::lay`]).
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
        // The world each write leaves, as at the leader, under the workers lock: a join lists its
        // member and a removal takes it out, each before the engine is notified. A refresh and a
        // patch publish nothing.
        match change {
            MembershipChange::Registered { .. } => {
                #[cfg(feature = "controller")]
                self.show_members(|writer| writer.join(change.id()));
                self.tell_membership(change);
            }
            MembershipChange::Replaced { old, new } => {
                // A replacement that takes its worker off a model says so
                // for the new id, after its world and its own notice, as at
                // the leader.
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
            // Unreachable: a status has its own door.
            MembershipChange::StatusChanged { .. } => {}
            MembershipChange::Removed { id } => {
                self.show_members(|writer| writer.leave(id, now));
                self.tell_membership(change);
                // The key is filed as gone, by this store's clock.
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

    /// Applies the start of a leader's term from the replication stream; it
    /// writes no row. The journal keeps the event's position `at`, held by
    /// the applier ([`Journal::term_followed`]), and the store's term rises
    /// to it where higher. The store leads no term by this, unlike a take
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

    /// Applies a generation: every world from now on is published under `spec`, the first at
    /// once, with the members as they are (no epoch step, no watcher notified, whatever the
    /// pairing mode). A store starts under [`AppliedSpec::unbound`]. The applying thread drops the
    /// replaced or refused generation outside the locks; the journal gets the number after the
    /// publication ([`Journal::generation`]). With `in-process` the store keeps one engine for its
    /// life, and `InProcess::apply` puts the generation in force, carrying the session table and
    /// pins, the sent-prefix records and each unchanged profile's stage objects; without it every
    /// stage is built new. A new stage hears every member once ([`Membership::Snapshot`]) under
    /// the workers lock alone, then each later write in order. Counts of sends carry over by the
    /// rules of [`Engine::succeed`](crate::engine::Engine::succeed), with its exception for an
    /// admission's load limits under another report delay (`Engine::keep_from`).
    ///
    /// # Invariants
    /// - A number not above the current one is refused with [`StaleGeneration`] naming the current
    ///   one, nothing published: no reader sees a lower generation, and number 0 never applies.
    /// - Takes the workers lock, then the load lock, as a membership write does: a writer waits
    ///   on it, never a decision.
    /// - `InProcess::apply` runs under both locks after the last check that may refuse (`admit`,
    ///   then the number), so a generation the store does not publish is never in force.
    /// - The count copy runs under both locks before the publication, as long as the sends it
    ///   copies; a send between copy and publication enters the current counts, in no copy.
    /// - A decision that read its world before the apply ends under that world's generation: its
    ///   list's value, lease and notified stages ([`StoreSnapshot::spec`]).
    pub fn apply(&self, spec: AppliedSpec) -> Result<(), StaleGeneration> {
        self.apply_at(None, spec, || true).map(drop)
    }

    /// [`MemoryStore::apply`] where `admit` has the last word: it is asked
    /// under both publication locks, after the last wait and before the
    /// publication; where it refuses, nothing is published and the answer
    /// is `false`. A source that writes only while its replica leads reads
    /// the replica's fence here, so a lead that ended while it waited for
    /// either lock publishes nothing.
    #[cfg(feature = "controller")]
    pub(crate) fn apply_admitted(
        &self,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        self.apply_at(None, spec, admit)
    }

    /// A leader's generation from the replication stream:
    /// [`MemoryStore::apply`] with `at`, the leader's event position, which
    /// the journal keeps for this write where the applier holds it. A
    /// refused generation notifies the journal of nothing, so the guard of
    /// its position does not land.
    pub fn follow_generation(
        &self,
        at: Position,
        spec: AppliedSpec,
    ) -> Result<(), StaleGeneration> {
        self.apply_at(Some(at), spec, || true).map(drop)
    }

    /// A leader's generation event that changes nothing here: the store
    /// already runs that generation, or it was no longer current when the
    /// leader sent the event and a later event carries its replacement. It
    /// writes nothing; the journal keeps the position under the membership
    /// lock, as at an apply.
    pub fn follow_generation_place(&self, at: Position, generation: u64) {
        let _released = self.releasing();
        let _workers = self.workers.lock();
        if let Some(journal) = &self.journal {
            journal.generation(Some(at), generation);
        }
    }

    /// Lends this store's engine the host's cache-event indexes, once: a
    /// later call is ignored
    /// ([`Affinity::set_indexes`](crate::engine::Affinity::set_indexes)).
    /// The store's one engine keeps them under every spec applied from now
    /// on, since an apply builds no engine. The store keeps and calls
    /// nothing of them. No lock is taken: every world holds the one engine,
    /// so an apply racing this call loses nothing.
    #[cfg(feature = "controller")]
    pub(crate) fn lend_cache_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        self.world.load().front().affinity().set_indexes(indexes);
    }

    /// [`MemoryStore::apply`], journaled at `at` where a standby's applier
    /// holds that position, with `admit` asked under both locks
    /// (`MemoryStore::apply_admitted`): `false` where it refused.
    fn apply_at(
        &self,
        at: Option<Position>,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        let generation = spec.generation();
        let before = {
            // Taken before the lock, so dropped after it: the journal
            // wakes its readers with the membership lock released.
            let _released = self.releasing();
            let workers = self.workers.lock();
            let mut loads = self.loads.lock();
            // The last check, after every lock this call waits for: what follows is the
            // publication, or the refusal of a number that does not rise. The engine takes the
            // generation only after it, since it takes none back.
            if !admit() {
                return Ok(false);
            }
            // Under the workers lock no other apply moves the current generation. A generation
            // refused here or by `admit` is dropped after the locks: this call still holds it.
            let standing = self.world.load().spec().generation();
            if generation <= standing {
                return Err(StaleGeneration {
                    standing,
                    offered: generation,
                });
            }
            // The generation is put in place here: a count of sends goes on where its settings
            // are current, and one built new takes over what the current counts hold, under both
            // locks.
            let writer = &mut loads.writer;
            let (world, before) = writer.apply(spec)?;
            // A test's hook, under both locks, between the engine's switch
            // and the publication of the generation's world.
            #[cfg(test)]
            seam::turned();
            // The members are published as they were.
            writer.replaced(self.world.swap(world));
            drop(loads);
            // A stage the generation kept heard each member as it came. The
            // current world is this generation's: the workers lock keeps
            // every other apply out.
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

    /// The last published snapshot, taken through no lock; its identity
    /// changes with every publication.
    ///
    /// An owned pointer, for a reader that keeps a world across calls.
    /// Taking and dropping it each writes the reference count every holder
    /// shares (one cache line, twice a decision), so a decision reads
    /// through [`deciding`](Self::deciding) instead.
    pub fn snapshot(&self) -> Arc<StoreSnapshot> {
        self.world.load_full()
    }

    /// Reads the current snapshot under one load, held until `read`
    /// returns: the vetoes, the generation and its engine
    /// ([`StoreSnapshot::spec`]) are of one publication. A reader that
    /// waits inside keeps that world from being dropped.
    pub fn with_snapshot<R>(&self, read: impl FnOnce(&StoreSnapshot) -> R) -> R {
        let world = self.world.load();
        read(&world)
    }

    /// One decision's entry: `decide` borrows the current world, with the
    /// engine of the generation it was published under
    /// ([`StoreSnapshot::spec`]), so the world, the engine and the
    /// generation number are of one load. The borrow writes no shared
    /// count, so no two deciders write one cache line through it. A
    /// publication meanwhile is the next decision's: the world handed here
    /// stays whole until `decide` returns.
    pub fn deciding<R>(&self, decide: impl FnOnce(&StoreSnapshot) -> R) -> R {
        decide(&self.world.load())
    }

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// Publishes a snapshot's members at once. The caller holds the workers
    /// lock.
    fn swap_world(&self, workers: &Workers) {
        let mut loads = self.loads.lock();
        let writer = &mut loads.writer;
        let world = writer.lay(workers.rows.keys().copied());
        writer.replaced(self.world.swap(world));
    }

    /// Publishes the world a membership write made of the members' ids,
    /// where it made one (`Writer::join`, [`Writer::leave`],
    /// `Writer::replace`). Called under the workers lock the row's write
    /// holds, so a row and its published id are one step; the load lock is
    /// taken under it, as in every membership write.
    fn show_members(&self, write: impl FnOnce(&mut Writer) -> Option<Arc<StoreSnapshot>>) {
        let mut loads = self.loads.lock();
        let world = write(&mut loads.writer);
        self.show(&mut loads.writer, world);
    }

    /// Notifies every member once, by id ([`Membership::Snapshot`]), through `tell`: a snapshot
    /// notifies the current generation's engine, an apply the stages its generation built new
    /// ([`Applied::tell_built_new`](super::applied::Applied::tell_built_new)). Called under the
    /// workers lock, after those members' world is published, with the load lock released.
    fn tell_members(workers: &Workers, tell: impl FnOnce(&Membership<'_>)) {
        let mut members: Vec<WorkerId> = workers.rows.keys().copied().collect();
        members.sort_unstable();
        tell(&Membership::Snapshot(&members));
    }

    /// Notifies the store's engine of one membership event, through the
    /// published world, under the workers lock with the load lock released.
    /// The engine notifies the generation in force on it, which is the
    /// current one: an apply holds the workers lock.
    fn tell_engine(&self, word: &Membership<'_>) {
        self.world.load().applied().on_membership(word);
    }

    /// Notifies the current generation's engine of `change` ([`MembershipChange::as_lifecycle`]).
    /// Every membership write calls it under the workers lock, after publishing its world, with the
    /// load lock released. A change in place that names a new model is notified as a join is, and
    /// publishes nothing.
    ///
    /// # Invariants
    /// - The engine hears the writes in order; an apply, which takes the workers lock, moves no
    ///   generation in between.
    /// - A removal is notified after the world that takes its worker out, so no world lists it when
    ///   its write returns (a list lent by a holder of worker objects can); a join after its world.
    /// - A decision takes neither lock: it meets this call only at a stage's own lock or a
    ///   sent-prefix record's own.
    /// - A decision that read its world before a removal's swap may still name the worker: a stage
    ///   answers from its own state ([`crate::stages::RETIRED_WORKER_TTL`]).
    fn tell_membership(&self, change: MembershipChange) {
        if let Some(change) = change.as_lifecycle() {
            self.tell_engine(&change);
        }
    }

    /// Notifies the engine of the models a write took its worker off, under
    /// the id current after the write; nothing where it took none. A
    /// replacement calls it after its world and its own notice, so a stage
    /// has retired the old id and moved its entries to the new one by then.
    /// A registration that keeps its id calls it before its own notice.
    fn tell_left(&self, id: WorkerId, models: &[String]) {
        if !models.is_empty() {
            self.tell_engine(&Membership::Left { id, models });
        }
    }

    /// Publishes the world a write made, if any. Called with the load lock
    /// held, so worlds are published in the order the writer made them; the
    /// writer takes back the one each replaces.
    fn show(&self, writer: &mut Writer, world: Option<Arc<StoreSnapshot>>) {
        if let Some(world) = world {
            writer.replaced(self.world.swap(world));
        }
    }

    /// Publishes `gateway`'s veto on `id` with its hold's end, or its
    /// clearing, at once. Called under the health lock, which serializes
    /// veto writers, so published vetoes follow the health table's order.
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

    /// Publishes the lifting of every veto of the gateways in `gone` at
    /// once, in one world. Called under the health lock, as a veto write is.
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

    /// The shadow counts of the store's engine, each with its growth since
    /// `last` read it (`Loaded::shadow_growth`): those of the spec in the
    /// newest world, the one in force on the engine. A controller's scrape
    /// reads them under the lock that guards `last`. Takes no lock of the
    /// store and none a decision takes.
    #[cfg(feature = "controller")]
    pub(crate) fn shadow_growth(&self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.world.load().front().shadow_growth(last, each);
    }

    /// A worker's row is gone (removed, or replaced by a new incarnation): its health tables leave
    /// with it. A world's vetoes leave in the calling write's publication; session pins stay
    /// through the key's absence ([`Workers::gone`], [`Self::forget_gone`]). Under the workers
    /// lock, which health writers take first: a racing write finds the row gone or lands first.
    /// Inlined, it slowed `member_write/512` and `member_write_spread/512` (view bench).
    #[inline(never)]
    fn forget_worker(&self, id: WorkerId) {
        let mut health = self.health.lock();
        health.forget(id);
    }

    /// At the store's tick, keys away longer than the absence time leave the
    /// list with their pins, so a membership that does not change ends them
    /// too, under any rules.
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

    /// Keys that left and did not return as the workers they were, or stayed
    /// away past the absence time: their session pins leave the current
    /// engine's table, in one walk for all. Called with the workers lock
    /// released: the walk is as long as the table, and no membership or
    /// health writer waits on it.
    fn forget_gone(&self, ids: &[WorkerId]) {
        if ids.is_empty() {
            return;
        }
        self.world.load().spec().engine().pins_forget(ids);
    }

    /// A key is registered again as the worker it was: its session pins name `new` where they named
    /// `old`. A write calls it under the workers lock after its notice, its world listing `new`: a
    /// decision in between reads a pin on a worker its world does not list, and that one request is
    /// placed by the rule. A snapshot calls it before its world, to the same end
    /// ([`Self::lay_snapshot`]).
    fn pins_follow(&self, old: WorkerId, new: WorkerId) {
        self.world.load().spec().engine().pins_follow(old, new);
    }

    /// How long a key that left keeps its session pins: the current
    /// engine's time ([`Engine::pins_absence_micros`](crate::engine::Engine::pins_absence_micros)).
    fn pins_absence(&self) -> Duration {
        Duration::from_micros(self.world.load().spec().engine().pins_absence_micros())
    }

    /// How many worlds the store published since it was made. A write that
    /// changes nothing publishes none, nor does a status change (a world
    /// holds no status). The gateways one sweep drops leave in one world.
    pub fn publications(&self) -> u64 {
        self.loads.lock().writer.publications()
    }
}

// ---------------------------------------------------------------- workers

/// The most keys the store files as gone ([`Workers::gone`]). Past it a removal forgets the key
/// that left first; a snapshot keeps the list and drops the pins of the keys it would add.
pub(super) const GONE_KEYS: usize = 4_096;

/// A key that left membership while its session pins remain
/// ([`Workers::gone`]).
struct Gone {
    /// The id the key had.
    id: WorkerId,
    /// The instant it left.
    left: Instant,
    /// Its registration: the worker it was.
    facts: WorkerFacts,
}

/// The membership tables. `gone` holds the keys that left by a removal (the store's own or a
/// followed one) while their session pins remain, one entry per key, [`GONE_KEYS`] at most. A key
/// registered again as the worker it was within the absence time ([`MemoryStore::pins_absence`])
/// takes its pins under its new id; one registered as another worker, or away longer, is
/// forgotten. `gone` is in no journal and no snapshot: a follower files its own by its own clock,
/// at the removals it follows and the rows a snapshot drops ([`Self::lay_gone`]).
#[derive(Default)]
struct Workers {
    rows: FxHashMap<WorkerId, Row>,
    by_key: HashMap<String, WorkerId>,
    /// Keys gone while their session pins remain, under the rule on [`Workers`].
    gone: HashMap<String, Gone>,
    epoch: u64,
    /// The store's journal: every membership write goes through [`Writing::tell`], and every
    /// status write through [`Writing::follow_status`] or `Writing::set_status`.
    journal: Option<Arc<dyn Journal>>,
}

/// A member of the store, as the door that wrote it left it. Every entry
/// holds the revision of the row's facts and the status the log last
/// sent. The member's key lives only in the index ([`Workers::by_key`]),
/// under one rule: a key the index holds names the member whose row holds
/// that key. Every write keeps the rule, and so does a snapshot's lay that
/// names an id twice (`MemoryStore::lay_snapshot`). The row itself is its
/// writer's to hold; the store keeps it only for a door that hands no row
/// before a later change ([`Door::Bare`]), which reads it back here.
enum Row {
    /// Laid by a door that hands no row before a change: the row, whole.
    Kept(Box<WorkerRow>),
    /// Laid by a door whose writer holds the row: revision and status only.
    Handed {
        /// The revision of the row's facts.
        revision: u64,
        /// The status the log last sent for the row.
        status: WorkerStatus,
    },
}

/// The door a membership write came through: what the store keeps of the
/// row the write lays ([`Row::laid`]).
#[derive(Clone, Copy)]
enum Door {
    /// Hands no row before a change ([`MemoryStore::follow`], `restore_from`, `watch_from`): the
    /// store keeps the row it lays, and the next change reads it back.
    Bare,
    /// The writer holds the row and hands it before each later change (a holder of worker objects,
    /// [`MemoryStore::follow_handed`]); the store keeps no row.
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

    /// Lays `row` over this entry, as `door` keeps it. A door that keeps
    /// its rows writes into the kept row's box, so a change in place
    /// allocates nothing.
    fn lay(&mut self, row: WorkerRow, door: Door) {
        match (self, door) {
            (Self::Kept(kept), Door::Bare) => **kept = row,
            (entry, _) => *entry = Self::laid(row, door),
        }
    }

    /// The revision and status of `row`, for a door whose writer holds it.
    fn handed(row: &WorkerRow) -> Self {
        Self::Handed {
            revision: row.revision,
            status: row.status,
        }
    }

    fn revision(&self) -> u64 {
        match self {
            Self::Kept(row) => row.revision,
            Self::Handed { revision, .. } => *revision,
        }
    }

    /// The status the log last sent for the member.
    fn status(&self) -> WorkerStatus {
        match self {
            Self::Kept(row) => row.status,
            Self::Handed { status, .. } => *status,
        }
    }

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

    /// [`Self::kept`], for a write that takes out of the row what it keeps.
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
    /// Whether `before` is the member under `id`, by key and revision only: the revision off the
    /// member's entry, the key off the index. A key the index holds names the member whose row
    /// holds it ([`Row`]), so a row whose key the index holds under `id` has the member's key; one
    /// whose key names another member, or none, is not the member's.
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

    /// The key of `facts` is registered again at `now` and leaves the list.
    /// Returns the id its pins follow from, where the key left within
    /// `bound` as the worker `facts` registers, and the ids whose pins leave
    /// now: the key's own where another worker registers or it stayed away
    /// longer, and those of keys gone longer than `bound`.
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

    /// Files the key of `facts` as gone at `now`, under the id it had.
    /// Returns the ids whose pins leave now: keys gone longer than `bound`,
    /// and the one that left first where the list is full.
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

    /// Pins take the steps of the writes a laid snapshot stands for. A key the index holds again,
    /// from `left` (rows the cut dropped, by old id) or the list, follows to its new id where it is
    /// the worker it was, read off the row laid there ([`laid_row`]) (pairs returned first); else
    /// its pins leave, as do those of keys gone past `bound` (ids returned second). A key of `left`
    /// the index lacks is filed as gone at `now`, or its pins leave if the list is full.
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

    /// The row under `id` when `revision` is still its revision. Its one
    /// caller is a status write by a holder of worker objects.
    #[cfg(any(test, feature = "worker-host"))]
    fn guarded(&mut self, id: WorkerId, revision: u64) -> Option<&mut Row> {
        self.rows
            .get_mut(&id)
            .filter(|row| row.revision() == revision)
    }
}

/// Notifies the journal, on drop, that a write's locks are released
/// ([`Journal::released`]). A write takes it before its first lock, so it
/// drops last.
struct Released<'a>(Option<&'a dyn Journal>);

impl Drop for Released<'_> {
    fn drop(&mut self) {
        if let Some(journal) = self.0 {
            journal.released();
        }
    }
}

/// The membership lock as a journaled write holds it. Fields drop in order:
/// the lock, then the journal's release notice, so whatever the journal
/// wakes for a write wakes with no writer or reader of the rows holding it.
struct Writing<'a> {
    workers: MutexGuard<'a, Workers>,
    /// The position of the leader's event the write applies, for the
    /// journal; none for the store's own write.
    at: Option<Position>,
    /// The term the write is made under, for the journal; none for a writer
    /// that names no term.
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

/// The models a kept `row` serves, as the shared list a status entry holds,
/// for a status whose writer handed no list. Each id is copied, under the
/// membership lock. Used by a door that hands none, on a row such a door
/// laid ([`Row::kept`]).
fn table_models(row: &WorkerRow) -> Arc<[String]> {
    row.facts.models.as_slice().into()
}

/// A change is recorded only through the write's guard: a path holding the
/// bare membership lock cannot journal a write, so no write is journaled
/// whose release the journal does not hear.
impl Writing<'_> {
    /// Steps the epoch for a change the journal took ([`Self::tell`]).
    fn step(&mut self) {
        self.workers.epoch += 1;
    }

    /// Journals `change` before the epoch steps, with the epoch that step
    /// gives and the write's term ([`Journal::member`]). Returns whether the
    /// write goes on: a journal refuses a write whose term its store does
    /// not lead, and nothing has moved then. A store with no journal has no
    /// term to lead.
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

    /// Writes a followed status on the row under `id`, which left `from` and takes `to`. Returns
    /// whether it fits (the row is in `from`); else it writes and journals nothing. The journal is
    /// notified first ([`Journal::status`]) with the change, the models and the step's epoch, no
    /// row and no term, so it takes it. `models` is the writer's list, else, at a journaled store,
    /// the kept row's ([`table_models`]); with neither nothing is written.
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
            // A status entry names its row's models: the handed list, or the
            // kept row's. Where the store kept no row, it is not written.
            let Some(models) = models.or_else(|| held.kept().map(table_models)) else {
                return false;
            };
            let epoch = workers.epoch + 1;
            let goes_on = journal.status(at, term, epoch, id, from, to, models);
            debug_assert!(goes_on, "a write that names no term goes on");
        }
        // The revision counts a row's stated facts: a status change leaves
        // it as it is, as at the leader.
        held.set_status(to);
        workers.epoch += 1;
        true
    }

    /// Writes `status` on the row under `id` as [`Self::follow_status`] writes a followed one
    /// (journal first, the same `models` rule, one lookup, no row copied), but with no status to
    /// check and under the hold's term: where the journal refuses it, nothing has moved; after a
    /// yes neither move refuses. Its one caller is a status write by a holder of worker objects.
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
            // As a followed status: a writer that hands no models journals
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
        // leaves it, so a holder of the revision stays current while the
        // worker's health moves.
        held.set_status(status);
        workers.epoch += 1;
        StatusSet::Moved
    }
}

/// The outcome of [`Writing::set_status`].
#[cfg(any(test, feature = "worker-host"))]
enum StatusSet {
    /// The status moved.
    Moved,
    /// Nothing to write: the row already holds the status, or there is no
    /// row.
    Stood,
    /// Nothing moved: the journal refused the hold's term, or no models
    /// were handed for a member whose row the store did not keep.
    Refused,
}

impl MemoryStore {
    /// The journal's release notice, sent on drop ([`Released`]).
    fn releasing(&self) -> Released<'_> {
        Released(self.journal.as_deref())
    }

    /// The membership lock for a write journaled with `at`: the position of
    /// the leader's event a standby's applier applies.
    fn writing_at(&self, at: Option<Position>) -> Writing<'_> {
        self.hold(at, None)
    }

    /// The membership lock for a write made under `term`: the journal takes
    /// its event only while the store leads that term. Outside tests its
    /// one caller is a holder of worker objects, with the term its own
    /// caller names or none: a change it decided, or a status it writes.
    /// Tests' own paths into the table pass none.
    #[cfg(any(test, feature = "worker-host"))]
    fn writing_under(&self, term: Option<u64>) -> Writing<'_> {
        self.hold(None, term)
    }

    /// The membership lock for a journaled write: every path that records a
    /// change takes the lock here.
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

/// The status the journal last recorded for each row, at one log position
/// ([`MemoryStore::told`]).
#[cfg(feature = "worker-host")]
#[derive(Debug)]
pub(crate) struct Told {
    /// The last journaled write the statuses include, with its term; the
    /// default for a store with no journal.
    pub(crate) at: Position,
    /// The membership epoch.
    pub(crate) epoch: u64,
    statuses: FxHashMap<WorkerId, WorkerStatus>,
}

#[cfg(feature = "worker-host")]
impl Told {
    /// The status the journal last recorded for row `id`; `None` for a row
    /// not present at that position.
    pub(crate) fn status(&self, id: WorkerId) -> Option<WorkerStatus> {
        self.statuses.get(&id).copied()
    }
}

#[cfg(feature = "worker-host")]
impl MemoryStore {
    /// Whether the store journals its writes. Fixed at construction and
    /// read under no lock: a holder of worker objects builds what a status
    /// entry names only for a journaled store ([`Self::status_told`]).
    pub(crate) fn journals(&self) -> bool {
        self.journal.is_some()
    }

    /// The status of every row as its last write left it (what a journaled store journaled), with
    /// the journal's position and the membership epoch, all read in one hold of the membership
    /// lock. A store with no journal answers the default position. A status write holds that lock
    /// across its journaling and its apply, so no status is seen half written. The hold copies a
    /// position and one status per row, no row. This is the log's own status, kept beside the
    /// epoch; a decision reads a worker's status on its object instead.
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

    /// One row's journaled status ([`Self::told`]): the status the table
    /// holds for row `id` at `revision`. `None` where no row is under the
    /// id, or the row is at another revision. One hold of the membership
    /// lock, one status copied, no row.
    ///
    /// A holder of worker objects reads it under an object's mutation lock,
    /// for the status the object takes from the log
    /// (`Objects::table_status`); `revision` is the one the object was built
    /// from. The check uses the member's entry, which holds the revision, so
    /// a row the holder has not laid again does not get the status of the
    /// object of the row before. A row of another history under the same id
    /// and revision passes it.
    pub(crate) fn told_status(&self, id: WorkerId, revision: u64) -> Option<WorkerStatus> {
        let workers = self.workers.lock();
        let held = workers.rows.get(&id)?;
        (held.revision() == revision).then_some(held.status())
    }

    /// The admission instant of the row under `id`, where the store kept
    /// the row ([`Row::kept`]). `None` where no member is under the id, or
    /// the store did not keep its row. One hold of the membership lock, one
    /// instant copied, no row.
    ///
    /// A holder of worker objects reads it where an event that comes through
    /// it changes in place a row with no object, one a door that hands none
    /// laid around the holder (`Objects::follow_at`). The wire carries a
    /// row's age, not this instant, and the store lays such a change over
    /// the row it kept, whose instant stays. The object the event lays takes
    /// that instant, so the row the holder hands at the next change has it.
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

    /// Whether a row is under `id`. One hold of the membership lock, no row
    /// copied. A holder of worker objects asks it where a removal step
    /// unwound: the removal's second step is owed where the row left
    /// (`Objects::remove`).
    pub(crate) fn holds(&self, id: WorkerId) -> bool {
        self.workers.lock().rows.contains_key(&id)
    }

    /// Every member with the fingerprint of its registration key
    /// ([`fingerprint`] over the key's bytes), in no order: one walk of the
    /// key index in one hold of the membership lock. Two keys that share a
    /// fingerprint are both listed. A link's keeper asks it after a snapshot
    /// its watch laid; a controller asks it where a gateway's page names by
    /// key a worker it does not list. No request path asks it.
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

    /// How many gateways veto each worker at `now`, for an operator's read
    /// of health: one pass in one hold of the health lock. A veto holds
    /// until its instant, as a decision's mask reads it. A worker no gateway
    /// vetoes has no entry.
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

    /// Applies one membership write this replica's worker objects decided, as their holder hands
    /// it: the leader's side of [`Self::follow`], through [`Self::decided`]. `row` is the row the
    /// change leaves (the holder built its object), none for a removal; `before` is the row before
    /// as the holder's object states it, none for a registration. The store steps its own epoch
    /// and journals the write as its own, under `term` where the writer names one.
    ///
    /// Returns whether the store took the change; one it does not writes nothing. It is not taken
    /// where the member is no longer at `seen` (the revision decided over, none where the holder
    /// read no row), since a write through [`Self::follow`] takes no turn of the holder; where the
    /// change does not fit, as [`Self::follow`] says; or where the store left `term`. A change in
    /// place takes the entry's status, which moves only by its own event ([`Self::status_told`]);
    /// any other row keeps the status read off the object ([`WorkerRow::hands_on`]).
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
        // The member the change was decided over, as its entry is now.
        let over = match change {
            MembershipChange::Registered { .. } => None,
            MembershipChange::Replaced { old, .. } => table(old),
            MembershipChange::Relabelled { id }
            | MembershipChange::Resized { id }
            | MembershipChange::Removed { id } => table(id),
            // A status has its own entry.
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

    /// Writes the status this replica's worker object states for row `id`, as the holder hands it
    /// (a probe's verdict, a connect signal, a drain): the leader's side of a status. The store
    /// steps its own epoch and journals the write as its own, under `word`'s term, before the
    /// table moves ([`Journal::status`]). `models` is as at [`Self::status_followed`]; with none
    /// at a journaled store and no row kept (a member its holder wrote), the status is stale.
    /// Returns what the write found: moved, already the row's, stale, or no row.
    ///
    /// # Invariants
    /// - The member must still be at `revision`, the one the object was built from, under this
    ///   hold: a stale status is dropped, never written onto a successor.
    /// - `word` is asked after the lock the write waits for; where it says no, or the store has
    ///   left its term, the status is stale and nothing moves or is journaled.
    /// - `word` takes no lock of the store, and its writer holds no lock it takes across a store
    ///   write. A writer with no term to end hands a check that always passes.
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
            // Stale where a row is under another revision; no row where
            // none is.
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

/// The membership store as its host reads it: the epoch of the last write, and the reader of the
/// counts the host keeps of its workers; neither reads or writes a row. Every write moves the
/// epoch; a write of a row's facts moves the row's revision, a status change does not. A write is
/// in force for decisions when it answers; a status change publishes nothing, as a decision reads a
/// worker's status on its object. A snapshot carries the facts the gateways' pools derive from
/// (role, wire modes, engine kind, reachability), never a pool list. A holder's row reads
/// (`Objects::read_row`, `Objects::read_row_under`, `Objects::checkpoint`) take its turn, so code
/// inside it, the journal's calls in a write or a cut included, calls none: it would never return.
impl MemoryStore {
    /// The epoch of the last write.
    pub fn epoch(&self) -> u64 {
        self.workers.lock().epoch
    }

    /// Gives the store its host's reader of a worker's count: for a worker id, the handle of the
    /// count the host keeps of that worker's requests ([`HostCount`]), or none. A lease door asks
    /// it where a side books a worker, and the file keeps the handle: the side frees on it and
    /// never asks again, whatever the host answers for the id by then. Given once: the first
    /// stays, and the answer says whether this one was kept. A store given none books nothing, nor
    /// does a side whose worker the reader answers none for.
    ///
    /// The reader is asked under a turn of the lease files, or under no lock of the store. It
    /// answers a handle it owns or none and steps no count. It takes no door's turn, no spec door's
    /// lock, no object's mutation lock and no lock of the store; the crate's holder of worker
    /// objects answers under its entries' read lock alone (`Objects::count_of`).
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
    /// A gateway's veto on a worker, until the instant. Only the world keeps
    /// the veto's hold: no answer of this table depends on it.
    vetoes: FxHashMap<(GatewayId, WorkerId), Instant>,
}

impl HealthTables {
    /// Drops every gateway's veto on the worker.
    fn forget(&mut self, id: WorkerId) {
        self.vetoes.retain(|(_, worker), _| *worker != id);
    }

    /// Drops the vetoes of every gateway in `gone` (sorted) on every worker,
    /// in one pass.
    fn forget_gateways(&mut self, gone: &[GatewayId]) {
        self.vetoes
            .retain(|(owner, _), _| gone.binary_search(owner).is_err());
    }
}

/// Where a gateway's own health signals are written. The pool's view is the
/// prober's, on the worker objects; a gateway's breaker and liveness vetoes
/// are its own and mask the worker for that gateway alone.
impl MemoryStore {
    /// A gateway's veto on a worker until `until`; `None` clears it. A veto in force across a
    /// reconnect is re-asserted in the gateway's `Hello`. A veto written here names no kind, so all
    /// of it holds: a decision reads it as an open breaker's to its end, and no rule lifts it. A
    /// caller that means a doubt of the worker's liveness (the veto the all-vetoed rule lifts as a
    /// last resort) writes through [`Self::gateway_veto_noted`], with no hold.
    ///
    /// A veto for a worker without a row (never registered, or removed) writes nothing; a clear
    /// needs no such check. A gateway gone past its grace period takes its vetoes with it
    /// ([`Self::drop_gateways`]). Only the controller's presence table writes a gateway's vetoes,
    /// through its note. A veto set around the table never counts against the gateway's veto
    /// ceiling; one lifted around it can count until its own instant, the gateway's next frame for
    /// that worker, its next list, or its first frame at the ceiling after a membership write.
    pub fn gateway_veto(&self, gateway: GatewayId, id: WorkerId, until: Option<Instant>) {
        match until {
            Some(until) => {
                // Under the workers lock, taken before the health lock by every writer: a veto
                // landing after the worker's removal (a breaker opening on a torn-down worker's
                // failures) would re-create its entry for good.
                let workers = self.workers.lock();
                if !workers.rows.contains_key(&id) {
                    return;
                }
                let mut health = self.health.lock();
                health.vetoes.insert((gateway, id), until);
                // No kind comes through this door, so the veto holds to its
                // end: no rule lifts a veto it cannot name.
                self.show_veto(gateway, id, Some(until), Some(until));
            }
            None => {
                let mut health = self.health.lock();
                health.vetoes.remove(&(gateway, id));
                self.show_veto(gateway, id, None, None);
            }
        }
    }

    /// [`gateway_veto`](Self::gateway_veto) for a caller that keeps a note of the gateway's vetoes
    /// on the worker, with the veto's hold; the note's check and the write run under one taking of
    /// the store's locks, so no row leaves or comes back between them. `hold` is the end of the
    /// part no rule may lift (`None` where the whole veto is a doubt of the worker's liveness),
    /// kept beside `until`, never past it: until `hold` the gateway's decisions read the worker as
    /// behind an open breaker, then as doubted. Only the caller knows a veto's kinds.
    ///
    /// `stands` says the note keeps an end in force at `now` apart from this write. Where it does
    /// and the store has no veto of the gateway on the worker at `now`, the row left (with its
    /// vetoes) since the note was written: nothing is written and the answer says so. A row
    /// registered again under the same id is never written an end of the row before it.
    pub fn gateway_veto_noted(
        &self,
        gateway: GatewayId,
        id: WorkerId,
        until: Option<Instant>,
        hold: Option<Instant>,
        stands: bool,
        now: Instant,
    ) -> VetoWrite {
        // The workers lock first, as for every writer, held to the end: a
        // row leaves and comes back under it, so the note's check and the
        // write read one membership.
        let workers = self.workers.lock();
        let mut health = self.health.lock();
        // Checked only with a note: a write without one reads no entry.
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

/// The leases on file, the ids the store mints for a decision's, and the order their dispatch
/// deadlines fall due in.
///
/// # Invariants
/// - A record has a `decodes` slot exactly when it carries a pair's mark
///   ([`LeaseRecord::decode`]); its entry names the slot ([`Held::decode`]).
/// - A record and its slot are laid under one hold of the turn ([`Leases::file`],
///   `issue_decided_pair`) and leave under one ([`Leases::leave`]); no other path does either.
/// - `due` holds every lease filed as issued, earliest deadline first. One that left or was
///   dispatched keeps its entry until later issues step over it, so no path searches to remove it.
/// - `in_flight` holds exactly the gateways with a lease in flight on this file
///   ([`Leases::is_live`]), kept at the writes that change that ([`Leases::flown`]).
struct Leases {
    term: u64,
    records: FxHashMap<Key, Held>,
    /// The decode side of each pair's lease on file.
    decodes: Decodes,
    /// The block of the term's counter the file mints from, and how far it
    /// has minted ([`MemoryStore::issue_decided`]).
    minted: Minted,
    /// The leases waiting for a dispatch and, after the first, what one dispatch deadline issued.
    /// One path reads it through: a repeated request, for its earlier request's lease.
    due: VecDeque<(Instant, Key)>,
    /// When a sweep next checks the file, shared so a sweep can skip it
    /// without taking its turn ([`NextDue`]).
    next_due: Arc<NextDue>,
    /// The leases a dispatch deadline's end took off the file, as it found them, for a late
    /// dispatch to file again ([`Leases::filed_again`]); bounded, no table while empty.
    remembered: Remembered,
    /// Each gateway's count of leases on this file with a side in flight, for an operator's
    /// snapshot ([`MemoryStore::in_flight_by_gateway`]).
    #[cfg(feature = "controller")]
    in_flight: FxHashMap<GatewayId, u32>,
}

/// How many gateways a file's in-flight table has room for, at least, from its creation; past it
/// a gateway's first lease in flight grows it, under the turn of the write that lays its entry.
#[cfg(feature = "controller")]
const GATEWAYS_LAID: usize = 64;

/// When a sweep next checks a file, as microseconds from the store's origin plus one: zero while
/// the sweep found the queue empty; one where the queue's first entry is new and no sweep has
/// read it; else the deadline the sweep read at the first entry on its last visit.
///
/// A deciding thread reads no clock for it: an issue marks a new first entry with one store, and
/// entries its issues step over leave the value. So it is the first entry's deadline or earlier,
/// never later, and an early one costs the sweep one visit. Relaxed: every store is made under
/// the file's turn, and the sweep's read may lag by a pass.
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

    /// The queue's first entry is new: the next sweep checks the file.
    fn ask(&self) {
        self.at.store(1, Relaxed);
    }

    /// The first entry's deadline as the turn's holder reads it, or none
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

/// The most deadline-queue entries one issue steps over, those of leases dispatched or gone
/// included: four for the one it adds, so the queue shortens under any run of issues.
const DUE_STEPS: usize = 4;

/// A lease on file with the handle of the count it books on its worker: a single's lease whole,
/// or the prefill part of a pair's. `keyed` says whether its sides book their keys' requests in
/// flight, each on its worker's count ([`book`]): set once, where the lease is filed, so an end
/// frees what the filing booked. A decision's lease counts where [`MemoryStore::issue_keyed`]
/// files it, and a pair's decision always (`issue_decided_pair`). A record filed whole carries no
/// such flag and counts wherever it has a key: more than a cap reads, never less.
struct Held {
    record: LeaseRecord,
    /// `None` for a lease on a worker that was no member when written or moved ([`Counts::of`]),
    /// booking no count a decision reads; also for a pair's prefill side that ended.
    booked: Option<Count>,
    /// The slot of a pair's decode side in the file's list ([`Decodes`]), read where the record
    /// carries a pair's mark; a single's entry names none.
    decode: u32,
    /// Whether the sides book their keys' requests in flight ([`Held`]).
    keyed: bool,
}

/// The decode side of a pair's lease on file, with the handle of the count it books until it
/// ends. `canary` and `prefill_row` are the pair's first decision's ([`FirstSaid`]): written once
/// by a pair's decision (`MemoryStore::issue_decided_pair`) and read with the pair
/// (`MemoryStore::held_pair`). An issue of the side and its undo leave them; a dispatch deadline's
/// end keeps them in what the file remembers, so a pair a late dispatch files again is filed
/// under them ([`Leases::filed_again`]). A pair filed by any other path has none ([`UNSAID`]): its
/// record is filed whole, with no decision in hand.
struct FiledDecode {
    side: DecodeSide,
    booked: Option<Count>,
    /// Whether the side started as chosen, kept after issue or dispatch.
    filed_chosen: bool,
    /// How many calls issued the side. An undo names the count it issued
    /// under, so it undoes only its own issue.
    issues: u8,
    /// The index of the pick's target the prefill's dispatch took: 0 (the
    /// pick's first) until that dispatch names another target in the pick.
    taken: u8,
    /// Whether the side's own dispatch deadline runs: started at the deadline pass's first pass
    /// after its prefill ended ([`Leases::waits_on`]); the next pass ends a side still waiting.
    own_deadline: bool,
    /// Whether the encode was reported out while the prefill waited for its dispatch
    /// ([`Leases::dispatched_side`]); the deadline pass keeps the lease while the prefill waits.
    encode_out: bool,
    /// Whether the deadline pass abandoned a side beside one in flight, no word naming it since
    /// ([`Leases::abandon_due`]); its late dispatch takes it up ([`Leases::taken_up`]).
    due_ended: bool,
    /// Whether the binding's canary decided the pair
    /// ([`DecodePlacing::under_canary`](crate::engine::DecodePlacing::under_canary)).
    canary: bool,
    /// What a decode call checks the prefill's row against; `0` is none, and its decode call takes
    /// no worker. The file gives it no meaning; the decider that wrote it compares it.
    prefill_row: u64,
}

/// One issue of a chosen decode side, for a caller that may undo it
/// (`MemoryStore::unissue_decode`): the side's issue count including this
/// one. What the issue replaced stays with the side's slot
/// (`Decodes::keep`).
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
    /// Already on file under its key: nothing was written, whatever worker
    /// its page names. It stays held, and is counted.
    OnFile,
    /// A dispatch is owed at this index of the pick its file knows, the lease held for it or
    /// waiting on file: the record's own side, then a pair's decode, each where its page says sent.
    Sent([Option<u8>; 2]),
    /// Term above the store's, id naming no file, single remembered and pair listed or the reverse,
    /// target outside the remembered pick, or a decode-only page whose remembered decode ended.
    Refused,
}

/// What an issue of a chosen decode side replaced: the side and the
/// lease's dispatch deadline as they were.
#[cfg(feature = "controller")]
type Replaced = (DecodeSide, Instant);

/// What a decode call reads of the lease it names ([`MemoryStore::held_pair`]), in order: the held
/// prefill's worker; the worker and rank of the decode its first decision chose; that decision's
/// claim for the decode side (its key, and the worker it claimed, `WorkerId(0)` for none); the
/// instant the lease was issued; whether the side is kept from its profile ([`DecodeSide::untold`])
/// as its first decision filed it, which a decode decided again keeps where it names the same
/// decode; whether the binding's canary decided the pair, as that decision said, which a decode
/// decided again follows; and that decision's value for the held prefill's row
/// ([`FiledDecode::prefill_row`], `0` for none), which the call checks the prefill's row against.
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

/// Two values of a pair's first decision, as that decision hands them to
/// the file (`MemoryStore::issue_decided_pair`): whether the binding's
/// canary decided the pair ([`FiledDecode::canary`]), and the value for the
/// pair's prefill row ([`FiledDecode::prefill_row`]). The file keeps both
/// beside the decode side, and in what it remembers of a pair.
pub(crate) type FirstSaid = (bool, u64);

/// A pair's first-decision values where no decision is in hand: no canary,
/// no prefill row.
pub(crate) const UNSAID: FirstSaid = (false, 0);

impl FiledDecode {
    /// `side` as filed with `booked`, its worker's count handle, under
    /// `said`, its pair's first-decision values ([`Self::canary`],
    /// [`Self::prefill_row`]). Only a live side books a count at filing.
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

    /// The decode, with its rank, of the target the prefill's dispatch took
    /// ([`Self::taken`]): where a decode decided again after that prefill
    /// starts. Every target of a pair's pick names the one prefill, so the
    /// index its dispatch names says which decode its host took.
    #[cfg(feature = "controller")]
    fn taken_decode(&self) -> Option<(WorkerId, u16)> {
        self.side.target_at(self.taken)
    }

    /// The claim the side's decision made for its session: the key, and
    /// the worker its verdict claimed (`WorkerId(0)` for none). The verdict
    /// is of the pick's first target, whichever target the prefill's
    /// dispatch took.
    #[cfg(feature = "controller")]
    const fn claimed(&self) -> (Session, WorkerId) {
        match self.side.session_verdict {
            SessionVerdict::Claimed(worker) => (self.side.session, worker),
            _ => (self.side.session, WorkerId(0)),
        }
    }
}

/// The decode sides of the pairs' leases on file, each in a slot its
/// record's entry names: no path looks a decode side up by key. A slot
/// holds its lease's key, so a slot read under another key reads as no
/// side. A freed slot is the next one laid: the list is as long as the most
/// pairs on file at once, and keeps its capacity.
#[derive(Default)]
struct Decodes {
    places: Vec<Option<(Key, FiledDecode)>>,
    free: Vec<u32>,
    /// What the last issue of a chosen side replaced, by slot, under its lease's key. Only a decode
    /// call's issue lays one, so it is empty where no pair asks for its decode later.
    #[cfg(feature = "controller")]
    replaced: Vec<Option<(Key, Replaced)>>,
}

impl Decodes {
    /// Lays `decode` for the lease under `key` in a free slot and returns
    /// the slot. Called only by an issue, so the pair's issue has the lay
    /// inlined; filing a record whole calls [`Self::put`] itself.
    fn lay(&mut self, key: Key, decode: FiledDecode) -> u32 {
        self.put(key, decode)
    }

    /// The lay itself, inlined into each caller: an issue ([`Self::lay`])
    /// and filing a record whole ([`Leases::file_as`]).
    #[inline(always)]
    fn put(&mut self, key: Key, decode: FiledDecode) -> u32 {
        let laid = Some((key, decode));
        if let Some(at) = self.free.pop() {
            if let Some(place) = self.places.get_mut(at as usize) {
                *place = laid;
            }
            return at;
        }
        // A slot past `u32::MAX` is named `u32::MAX`, which reads as no
        // side under this key. No memory holds that many pairs at once.
        let at = u32::try_from(self.places.len()).unwrap_or(u32::MAX);
        self.places.push(laid);
        at
    }

    /// The decode side in slot `at`, where that slot is the lease's under
    /// `key`.
    fn get(&self, at: u32, key: &Key) -> Option<&FiledDecode> {
        match self.places.get(at as usize)? {
            Some((owner, decode)) if owner == key => Some(decode),
            _ => None,
        }
    }

    fn get_mut(&mut self, at: u32, key: &Key) -> Option<&mut FiledDecode> {
        match self.places.get_mut(at as usize)? {
            Some((owner, decode)) if owner == key => Some(decode),
            _ => None,
        }
    }

    /// Takes the decode side out of slot `at`, where that slot is the
    /// lease's under `key`, freeing the slot.
    fn take(&mut self, at: u32, key: &Key) -> Option<FiledDecode> {
        let place = self.places.get_mut(at as usize)?;
        let (_, decode) = place.take_if(|(owner, _)| *owner == *key)?;
        self.free.push(at);
        Some(decode)
    }

    /// Keeps `replaced`, what an issue replaced of the side in slot `at` of
    /// the lease under `key`, until that side is put back. A slot past the
    /// list keeps nothing.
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

    /// The chosen side an issue replaced in slot `at` of the lease under
    /// `key`, while the side that issue laid is issued or dispatched; read,
    /// and still kept. `None` for a side no call issued, and for an issued
    /// side that ended: a slot keeps what an issue replaced past its lease's
    /// end, so the side's own issue count says whether a call laid it.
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

/// A pair's decode side with its worker's count handle, as handed to the
/// filing of a pair; `None` files a single's lease.
type Paired = Option<(DecodeSide, Option<Count>)>;

/// Whether `side` of the lease `found` waits for its dispatch. A single's
/// lease answers for any side.
fn waits(found: &Sides, side: Side) -> bool {
    let side = found.side(side);
    side.is_some_and(|(_, state)| state.is_issued())
}

/// Whether a dispatch moves `side` of the lease `found` ([`Leases::dispatched_side`]): a side
/// that waits for it, or a pair's decode side still chosen, which a dispatch naming a target
/// books. A handed frame's dispatch is judged by this, whatever index it names. A record's own
/// state is never chosen, so only a pair's decode side is asked the second question.
fn takes_dispatch(found: &Sides, side: Side) -> bool {
    waits(found, side)
        || (side == Side::Decode && found.decode.is_some_and(|decode| decode.state.is_chosen()))
}

/// The index of each listed side's target in the pick of `found`, the lease as its file knows it
/// ([`Sides::place_of`]): the record's own side first, then a pair's decode side. `page` is the
/// lease as a gateway's pages state it; a pair whose prefill ended there lists no prefill, which
/// has no index. `None` where the pick holds no target a listed side names, or where one of the
/// two is a single's lease and the other a pair's.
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

/// The lease `found`, both parts, as the dispatch deadline's end left them:
/// each side that waited released as abandoned, every other side as it was.
fn left_whole(found: Sides) -> Sides {
    Sides {
        record: left(found.record),
        decode: found.decode.map(|decode| DecodeSide {
            state: state_after_deadline(decode.state),
            ..decode
        }),
    }
}

/// `record`, of a lease the dispatch deadline's end took, as that end left
/// it: released as abandoned where it waited. A pair's record is its
/// prefill part, which stays as it was where a dispatch had named it.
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

/// The handle of one worker's in-flight count, kept by a lease's file from
/// the side's booking to its end.
type Count = Arc<dyn HostCount>;

/// The host's reader of a worker's count by the worker's id
/// ([`MemoryStore::counted_by`]).
type CountOf = Box<dyn Fn(WorkerId) -> Option<Count> + Send + Sync>;

/// One more lease books the worker of `count`, in one atomic step of the
/// host's count: a file's turn orders only that file's writers, and two
/// files book one worker where it serves two models, yet neither step is
/// lost under the other. `session` is the lease's where it counts for its
/// key, and the count steps the session too; otherwise [`Session::NONE`].
fn book(count: &dyn HostCount, session: Session) {
    count.booked();
    if !session.is_none() {
        count.session_booked(session);
    }
}

/// A lease that booked the worker of `count` books it no longer: the twin of
/// [`book`], on the handle the booking kept, with the booking's `session`.
fn free(count: &dyn HostCount, session: Session) {
    count.freed();
    if !session.is_none() {
        count.session_freed(session);
    }
}

/// Books the counts of a lease's sides as they are laid on file: `record`
/// books `booked`, its worker's count, and `decode`, the side beside it,
/// books its own ([`book_decode`]). Where the lease counts for its key
/// (`counts`) the record books the key's too ([`keyed`]). Each handle is
/// the one the file keeps for its side, which frees on it.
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

/// `decode`, a decode side on its way into its slot, books its worker's
/// count where it is filed live, and the key's where the lease counts for
/// its key (`counts`, [`keyed_decode`]).
fn book_decode(decode: &FiledDecode, counts: bool) {
    if let Some(booked) = &decode.booked {
        book(booked.as_ref(), keyed_decode(counts, &decode.side));
    }
}

/// Moves a side's booking to `to`, another worker's count handle: `to` is
/// booked before the old count is freed, each with `session` where the side
/// counts for its key. A reader of the old worker and then the new one
/// counts the request on one of the two or on both.
fn rebook(booked: &mut Option<Count>, to: Option<Count>, session: Session) {
    if let Some(to) = &to {
        book(to.as_ref(), session);
    }
    if let Some(first) = mem::replace(booked, to) {
        free(first.as_ref(), session);
    }
}

/// The session `record`'s own part books on its worker's count ([`book`]): its key's where its
/// lease counts for its key (`counts`, [`Held::keyed`]), else none; a single's lease while on
/// file, a pair's prefill part while it lives ([`marked`]). The key's pin does not matter: a
/// request placed on a worker at its cap moves no pin and is one more of the key's requests there.
/// Read as at the call, so an end frees what the issue booked, and a dispatch moves the booking.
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
    /// An empty file under `term`, sharing its deadline hint with the file
    /// that owns its turn.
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

    /// Adjusts `gateway`'s count of leases in flight on this file ([`Self::in_flight`]) where a
    /// write changed one lease's in-flight state ([`Self::is_live`]), `was` before and `is` after;
    /// else nothing. Called under the file's turn by the only writes that change the state:
    /// [`Self::file_as`] (for [`Self::file`] and [`Self::filed_again`]), [`Self::dispatched`],
    /// [`MemoryStore::issue_minted`], [`Self::end_side`], [`Self::taken_back`], [`Self::gone`].
    #[cfg(feature = "controller")]
    #[inline(always)]
    fn flown(&mut self, gateway: GatewayId, was: bool, is: bool) {
        if was != is {
            self.turned(gateway, is);
        }
    }

    /// [`Self::flown`] without the controller: no count is kept, and every
    /// path calls the one name.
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

    /// The next id under the store's term: the term in bits 32 to 62 over a counter that starts at
    /// 1 in each term, as the contract bounds a controller's ids, from the block `file` holds of
    /// `blocks` or the next one it claims ([`Minted::mint`]). `None` for a term past 31 bits or
    /// whose counter is spent: an id is never 0, never carries the bit of a gateway's own ids, and
    /// never repeats.
    fn mint(&mut self, blocks: &Blocks, file: u8) -> Option<LeaseId> {
        let term = self.term;
        if term >= 1 << 31 {
            return None;
        }
        let counter = self.minted.mint(blocks, term, file)?;
        Some(LeaseId(term << LeaseId::MINTED_UNDER | u64::from(counter)))
    }

    /// Files `record` under `key` with `booked`, the handle of the count it books: a single's
    /// lease, or with `pair` a pair's prefill part beside its decode side. A record on file under
    /// that key gives its counts back first, and a lease the file remembers under it is forgotten.
    /// A minted id repeats none the store minted and its issue checks nothing, so a lease a host
    /// filed by hand under it can stay remembered beside the minted one ([`Self::filed_again`]).
    fn file(&mut self, key: Key, record: LeaseRecord, booked: Option<Count>, pair: Paired) {
        self.remembered.forget(&key);
        // A record filed whole carries no decision: it counts for its key
        // wherever it has one, and a pair has no canary and no prefill row.
        self.file_as(key, record, booked, pair, true, UNSAID);
    }

    /// [`Self::file`] with its own `keyed` and `said`: whether the lease's
    /// sides book their key's requests in flight ([`Held::keyed`]), and a
    /// pair's first-decision values ([`FirstSaid`]). A lease filed again
    /// counts as its first filing said, and a pair filed again keeps its
    /// first decision's values ([`Self::filed_again`]).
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
        // A record is laid in the states handed: it takes flight here where
        // a side of it is issued or dispatched.
        let decoding = side.as_ref().is_some_and(|side| side.side.state.is_live());
        let flies = record.state.is_live() || decoding;
        // The lay inlined here, so the issue stays the one caller of
        // [`Decodes::lay`].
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
    /// side of it is filed as issued: `record`, or `decode` beside it. A
    /// lease takes one queue entry.
    fn queue_laid(&mut self, key: Key, record: &LeaseRecord, decode: Option<&DecodeSide>) {
        let issued = record.state.is_issued() || decode.is_some_and(|side| side.state.is_issued());
        if issued {
            self.queue(record.dispatch_deadline, key);
        }
    }

    /// The side a decode call can issue into while its prefill is held: one
    /// still chosen, including one a repeat's ending put back. A side whose
    /// issue count is full is refused as `DecodeStands`, so no count
    /// repeats, an undo names one issue for the lease's life, and the first
    /// pick's dispatch still books the side.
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
    /// ([`Decodes::replaced_side`]). A file no decode call issued into does
    /// no lookup.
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
        // held either, the lease leaves flight at this write.
        self.flown(key.0, was, flies);
        Some(found)
    }

    /// Replaces a chosen decode side in its slot while the prefill is held.
    /// What the issue replaced is kept with the slot, for its undo and for a
    /// repeat's ending. Returns the side's lease with the issue's count.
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
        // `chosen_decode` left room for one more: nothing wraps.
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
        // The side books the handle its slot keeps.
        book_decode(&laid, keyed);
        *found = laid;
        #[cfg(feature = "controller")]
        self.decodes.keep(kept.0, key, kept.1);
        self.queue_laid(key, &record, Some(&decode));
        Ok((decode.lease(&record.lease), DecodeIssue(count)))
    }

    fn of(&self, gateway: GatewayId) -> Vec<Key> {
        let keys = self.records.keys();
        keys.filter(|(owner, _)| *owner == gateway)
            .copied()
            .collect()
    }

    /// Takes the lease under `key` off the file and gives its counts back
    /// ([`Self::gone`]): how a record leaves the file by its key, whatever
    /// ends it.
    fn end(&mut self, key: &Key) -> Option<LeaseRecord> {
        self.leave(key, |held, _| held.record)
    }

    /// [`Self::end`], returning both parts as the file held them, for a
    /// notice of the lease. Inline, so the answer is built where it is read.
    #[inline(always)]
    fn taken(&mut self, key: &Key) -> Option<Sides> {
        self.leave(key, |held, decode| {
            let record = held.record;
            Sides { record, decode }
        })
    }

    /// The one end behind [`Self::end`] and [`Self::taken`]: the record
    /// leaves the file and gives its count back, and a pair's decode side
    /// leaves with it under the same hold. `shape` builds the answer from
    /// what the file held. Inline in both, so an end whose caller reads no
    /// decode side builds none.
    #[inline(always)]
    fn leave<T>(
        &mut self,
        key: &Key,
        shape: impl FnOnce(Held, Option<DecodeSide>) -> T,
    ) -> Option<T> {
        let held = self.records.remove(key)?;
        Some(self.gone(held, key, shape))
    }

    /// Gives back what `held`, a lease that just left the file under `key`,
    /// booked: its count and its key's booking, and a pair's decode side,
    /// which leaves with it under the same hold. `shape` builds the answer
    /// from what the file held. Every record that leaves the file passes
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
        // A record that leaves with a side still in flight lands here (a
        // single's end, an end by key, a gateway that goes). A pair whose
        // last side ended landed at that write.
        let decoding = decode.as_ref().is_some_and(|side| side.state.is_live());
        self.flown(key.0, held.record.state.is_live() || decoding, false);
        shape(held, decode)
    }

    /// Takes the decode side of the pair's lease under `key` out of slot
    /// `at` and gives back its count, and its key's booking where the lease
    /// counts for its key (`counts`). Out of line: a single's end does not
    /// carry it.
    #[inline(never)]
    fn unpaired(&mut self, at: u32, key: &Key, counts: bool) -> Option<DecodeSide> {
        let decode = self.decodes.take(at, key)?;
        if let Some(booked) = &decode.booked {
            free(booked.as_ref(), keyed_decode(counts, &decode.side));
        }
        Some(decode.side)
    }

    /// Both parts of the lease `held` under `key`: its record and, where the
    /// record carries a pair's mark, its decode side.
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

    /// Returns the sides before dispatch, so the notice sees the original
    /// target and state even when this report moves the booking. `None`
    /// only for a key with no lease on file: its caller then asks what the
    /// file remembers ([`Self::filed_again`]).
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
            // A dispatch naming a target of a chosen decode side puts that
            // side in flight and checks nothing of the prefill: a pair filed
            // with its prefill ended takes flight at this write.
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
        // A dispatch on another target of the pick: the record names its index from now on.
        // Another worker is booked before the first one's count is freed; another rank of the
        // lease's own worker moves no count.
        let Some((target, _)) = held.record.target_at(dispatch.target_index) else {
            // No target of the pick: the file's notice gets nothing of this
            // dispatch, and the record says no count took the send.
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

    /// Files again a remembered lease ([`Remembered`]) a dispatch names, none being on file under
    /// `key`, as the deadline's end found it: waiting sides issued again under a deadline from
    /// `at`, booking their counts; chosen and ended sides as they were; a pair's first-decision
    /// values kept. Answers the lease as that end left it ([`left_whole`]).
    ///
    /// # Invariants
    /// - The dispatch must name the first side that waited: the record's own where it waited, else
    ///   a pair's decode. A host sends a pair's prefill first, so a decode sent first meets none.
    /// - `None`, nothing written, where nothing is remembered or the dispatch is on another side or
    ///   an index with no target, the lease staying remembered; an aged lease is forgotten.
    /// - With a lease on file under `key`, only a side the deadline pass ended beside one in flight
    ///   is taken up ([`Self::taken_up`]); nothing is filed over any other lease on file.
    /// - A remembered side that reads dispatched left the file whole since ([`Self::left_due`]):
    ///   no send is owed, nothing is filed, and the file forgets the lease.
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
        // A side that reads dispatched was in flight on file when the pass
        // kept the lease, and no end of it was written since: the lease
        // left the file whole, and no send of it is owed.
        let sent = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
        if sent(found.record.state) || found.decode.is_some_and(|side| sent(side.state)) {
            self.remembered.forget(key);
            return None;
        }
        // The first side that waited: a pair's prefill, or its decode where
        // that prefill had ended. A single's lease reads no side.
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

    /// Takes up the side the deadline pass ended beside one in flight ([`FiledDecode::due_ended`])
    /// on the pair under `key`, as `found`, the remembered lease, reads it: issued again, booking
    /// its count; the mark and the remembered lease leave; a call's issue count and replaced side
    /// stay. Answers the lease as on file before the frame (`Sides::filed_again_by`). `None`,
    /// nothing written, without the mark, for the other side, or at an index its pick lacks.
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

    /// The side a dispatch read at `now` takes up again on the pair's lease
    /// on file under `key` ([`Self::taken_up`]): the one the deadline pass
    /// ended beside its other side in flight. The lease bears that pass's
    /// mark, and the file remembers it within its age, with that side read
    /// as issued. `None` for any other lease.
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

    /// The pair under `key`, bearing the deadline's mark ([`FiledDecode::due_ended`]), left the
    /// file at the end (`ended`) of `side`, its last in flight. Remembered since the pass that
    /// ended its other side, `side` read as dispatched ([`Self::abandon_due`]), it takes this end
    /// ([`Remembered::settle`]), so the other side's late dispatch files it again. An end reported
    /// as a release for abandonment is not written: the file forgets the pair.
    #[cold]
    #[inline(never)]
    fn left_due(&mut self, key: &Key, side: Side, ended: LeaseState) {
        if ended == LeaseState::Released(ReleaseReason::Abandoned) {
            self.remembered.forget(key);
        } else {
            self.remembered.settle(key, side, ended);
        }
    }

    /// A release or an end found no side to end under `key`: a lease the file remembers under it
    /// will get no send, and is forgotten. The frame ended nothing, as before. Called after such a
    /// miss ([`MemoryStore::missed`], [`MemoryStore::completed`], [`MemoryStore::released`]), and
    /// by [`Self::end_side`] for a frame on a side that bears the deadline pass's mark
    /// ([`FiledDecode::due_ended`]).
    #[cold]
    #[inline(never)]
    fn forgotten(&mut self, key: &Key) {
        self.remembered.forget(key);
    }

    /// Dispatches the named side if it is issued or chosen. Every target of a pair's pick names the
    /// same prefill, so only the decode's booking can move. A chosen decode books its target at a
    /// dispatch naming one, and stays chosen at an index its pick lacks. A dispatch naming the
    /// encode side dispatches neither: met while the prefill waits, it says the encode is out, and
    /// the deadline pass keeps the lease from then on ([`Self::waits_on`]).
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
                // The target the prefill went to stays with the decode side,
                // for a decode decided again after it. An index the pick
                // holds no target at moves nothing.
                if decode.side.target_at(dispatch.target_index).is_some() {
                    decode.taken = dispatch.target_index;
                } else {
                    // The index names no target of the prefill's either:
                    // the file's notice gets nothing of this dispatch, and
                    // the record says no count took the send.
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
                    // No target of the side's pick: the file's notice gets
                    // nothing of this dispatch, and the side's own record
                    // says no count took the send.
                    #[cfg(feature = "controller")]
                    side.untaken_at(dispatch.target_index);
                }
            }
            Side::Decode if decode.side.state.is_chosen() => {
                let side = &mut decode.side;
                // The side has no issue outstanding, and a frame naming no
                // target of its pick names no worker to book: the side waits
                // for a call, or for a frame that names one.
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
            // The request's encode is out before its pair: no side or count
            // moves, and the deadline pass keeps the lease while its
            // prefill waits ([`Self::waits_on`]).
            Side::Encode if held.record.state.is_issued() => decode.encode_out = true,
            _ => {}
        }
    }

    /// Releases the lease under `key` on `side`, or whole with `None`.
    /// Returns `None` where it is not on file, else both parts as found, for
    /// its notice. One side of a pair's lease ends alone; a release with no
    /// side, and any release of a single's lease, ends the lease. Inline at
    /// each caller: a single's release is its end.
    #[inline(always)]
    fn released(&mut self, key: &Key, side: Option<Side>, reason: ReleaseReason) -> Option<Sides> {
        match side {
            Some(side) => self.end_side(key, side, LeaseState::Released(reason)),
            None => self.taken(key),
        }
    }

    /// Returns the prior sides. Any side ends a single. A pair ignores absent or ended sides. Each
    /// side frees its bookings (none for a chosen decode). The last live side removes the pair. On
    /// a pair bearing the deadline pass's mark ([`FiledDecode::due_ended`]), a word naming the side
    /// the pass ended forgets the remembered lease ([`Self::forgotten`]), and the end of the side
    /// in flight is written into it ([`Self::left_due`]).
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
        // The session the side books on its worker's count, read while it
        // lives.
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
            // A frame on the side the deadline pass ended beside one in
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
            // The pass's mark, read before the side's slot leaves: what the
            // file remembers of the lease takes this end.
            let due = decode.due_ended;
            let held = entry.remove();
            self.gone(held, key, |_, _| ());
            if due {
                self.left_due(key, side, ended);
            }
        }
        // The lease lands where its last side in flight ends. A chosen side
        // that ends beside an ended prefill was not in flight.
        self.flown(key.0, was, flies);
        Some(found)
    }

    /// Queues `deadline` in order. Deadlines arrive rising, except from two
    /// deciders whose clock reads are a moment apart and for a record
    /// written with its own deadline: those are placed by a search.
    fn queue(&mut self, deadline: Instant, key: Key) {
        let first = if self.due.back().is_none_or(|&(last, _)| last <= deadline) {
            self.due.push_back((deadline, key));
            self.due.len() == 1
        } else {
            let at = self.due.partition_point(|&(due, _)| due <= deadline);
            self.due.insert(at, (deadline, key));
            at == 0
        };
        // A new first entry asks the sweep once; no clock is read here.
        if first {
            self.next_due.ask();
        }
    }

    /// Shows the sweep the deadline of the queue's first entry, or that the queue is empty: the
    /// file is checked again once that instant is reached. Called by the sweep under the file's
    /// turn, when it takes the turn and after its ends. The first lease the file remembers asks the
    /// sweep too, at its age ([`Remembered::first_leaves`]): the earlier instant is shown.
    fn show_due(&self) {
        let due = self.due.front().map(|&(due, _)| due);
        let aged = self.remembered.first_leaves();
        let next = match (due, aged) {
            (Some(due), Some(aged)) => Some(due.min(aged)),
            (due, aged) => due.or(aged),
        };
        self.next_due.set(next);
    }

    /// Clears the deadline queue, its hint and what the file remembers,
    /// under the file's turn: an emptied file remembers nothing.
    fn clear_due(&mut self) {
        self.due.clear();
        self.remembered.clear();
        self.next_due.set(None);
    }

    /// Ends, as released abandoned, the first queued lease still waiting past its deadline at
    /// `now` (it waits while a side does, [`Leases::abandon`]). Entries whose lease left, was
    /// dispatched or took another deadline are stepped over, at most `steps` across the calls
    /// sharing the count. `None` at a first lease waiting within its deadline, an empty queue, or
    /// steps spent. A pair [`Leases::waits_on`] holds is queued again instead, costing a step.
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

    /// [`Self::abandon`] for the deadline's own pass at `now`, which remembers the lease it ends a
    /// side of, as found, with a pair's first-decision values ([`Remembered::keep`]), for a late
    /// dispatch to file again ([`Self::filed_again`]). The first lease a file remembers asks the
    /// sweep to check the file, as a new first queue entry does; the sweep drops the aged ones.
    ///
    /// # Invariants
    /// - A single's lease, or a pair each side of which waited, was chosen or had ended, leaves the
    ///   file whole.
    /// - A pair with a side in flight stays on file by it; the side the pass ends bears the mark
    ///   ([`FiledDecode::due_ended`]), and its late dispatch takes it up ([`Self::taken_up`]).
    /// - What the file remembers reads the side in flight as dispatched until the pair's last end
    ///   writes the end it took ([`Self::left_due`]).
    /// - A pair with a side an earlier frame released as abandoned leaves the file here, not kept:
    ///   a lease filed again reads that state as this pass's end (`Sides::filed_again_by`).
    #[cold]
    fn abandon_due(&mut self, key: &Key, now: Instant) -> Option<Sides> {
        let held = self.records.get(key);
        let keyed = held.is_some_and(|held| held.keyed);
        // A pair's first-decision values sit beside its decode side, and
        // the end hands back only the sides: read them before the end.
        let said = held
            .and_then(|held| self.decodes.get(held.decode, key))
            .map_or(UNSAID, |decode| (decode.canary, decode.prefill_row));
        let found = self.abandon(key)?;
        let abandoned = |state: LeaseState| state == LeaseState::Released(ReleaseReason::Abandoned);
        if abandoned(found.record.state) || found.decode.is_some_and(|side| abandoned(side.state)) {
            return Some(found);
        }
        // A pair still on file stays by a side in flight: the side this
        // pass ended bears the mark from now on.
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

    /// Whether the pair's lease under `key`, due at `now`, keeps waiting: its deadline is then set
    /// one span after `now` and queued again, and nothing ends. `false` for any other lease, which
    /// the deadline ends: a single's, a pair whose prefill waits with no encode reported out, and a
    /// side a decode call issued, whose deadline the call wrote ([`Leases::issue_decode`]).
    ///
    /// # Invariants
    /// - A decode issued with its prefill waits while that prefill is dispatched, as in a gateway's
    ///   own process, where no deadline runs: it is sent once the prefill answers.
    /// - At the pass's first visit after the prefill's end it gets one deadline of its own, dated
    ///   by that visit ([`FiledDecode::own_deadline`]); the next visit ends it if it still waits.
    /// - A pair whose prefill waits while its encode is out ([`FiledDecode::encode_out`]) keeps the
    ///   prefill's count and a decode issued beside it or still chosen, with no bound of its own.
    /// - That hold ends at the prefill's dispatch (then the first case holds a decode issued with
    ///   it), at a release, and with the lease's gateway.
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
            // The prefill waits: it is held only behind an encode that is
            // out, whatever its decode's state.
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

    /// Ends as abandoned what waits of the lease under `key`: a single's lease whole, or each side
    /// of a pair no dispatch named, while a dispatched side stays. Returns the lease as found, both
    /// parts: the sides it ended are those it holds as issued ([`waits`]). Cold, so the searching
    /// issue's stack frame stays small.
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

    /// Ends what waits of the lease issued for `gateway`'s request whose id fingerprint is
    /// `request`: the first such lease in the deadline queue, which holds every lease waiting for a
    /// dispatch. Returns the lease as [`Self::abandon`] found it, both parts; `None` where no lease
    /// of the request waits.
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

/// Marks `record` for filing, in place so it is not copied, and returns the handle it books: with
/// `pair` the record takes a pair's mark, and a prefill side that ended books none; a record alone
/// is a single's and carries no mark. A pair's record keeps its caller's flag for a request kept
/// from its profile ([`LeaseRecord::untold`]): the prefill side's, as the decode side keeps its
/// own.
fn marked(record: &mut LeaseRecord, booked: Option<Count>, pair: &Paired) -> Option<Count> {
    record.decode = pair.as_ref().map(|_| DecodeMark);
    booked.filter(|_| pair.is_none() || record.state.is_live())
}

impl MemoryStore {
    /// Issues the lease of one decision made under `record.term`, the store's own term: it mints
    /// its id ([`Leases::mint`]), files the record under it and books the count its host keeps of
    /// the record's target ([`Self::counted_by`]). `Ok` is the lease as filed, with its id.
    ///
    /// Everything handed to the file is applied first ([`turn`]), and `issued` is notified of the
    /// lease under the same hold of the turn as its write, before anyone can end it. The call also
    /// ends, as released abandoned, at most [`ABANDONED`] leases at the queue's head that no
    /// gateway named a dispatch for by `record.issued_at`, notifying their engine under the turn as
    /// a frame's end is (for a pair, each side that waited). So a lease past its deadline lasts no
    /// longer than the next issues take: an issue adds one entry and steps over at most
    /// [`DUE_STEPS`].
    ///
    /// # Errors
    ///
    /// The record's term is above the store's, or the store mints no id
    /// under it: the term is no longer the store's own, is past the width an
    /// id carries, or its counter is spent.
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
    /// store mints: [`Self::issue_keyed`] for `record`, the prefill part,
    /// with `side`, the decode side, laid beside it under the same hold of
    /// the turn. `issued` hears the prefill, then the decode if it was
    /// issued. `Ok` is the prefill side's lease.
    ///
    /// Each side books one request of its own session on its worker while it lives, under any
    /// sessions rule or none ([`Self::issue_keyed`]); a side with no session books none, a decode
    /// filed chosen books none until its issue or dispatch, and a decode call's side books the
    /// session its own frame states. `said` holds the decision's values for the pair
    /// ([`FirstSaid`], [`FiledDecode`]), which a decode call reads with it ([`Self::held_pair`]).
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

    /// [`MemoryStore::issue_decode`] for a caller that notifies the issue:
    /// `issued` hears the decode lease under the file's turn. Returns the
    /// lease with the issue's count, for a caller that may undo it
    /// (`Self::unissue_decode`).
    pub(crate) fn issue_decided_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        decode: DecodeSide,
        now: Instant,
        issued: impl FnOnce(&crate::tracking::Lease),
    ) -> Result<(crate::tracking::Lease, DecodeIssue), DecodeRefused> {
        // The side's count handle, asked before the turn is taken.
        let booked = self.counts().of(decode.target);
        let mut leases = self.turn_of(self.file_of(lease));
        let (lease, issue) = leases.issue_decode((gateway, lease), decode, booked, now)?;
        issued(&lease);
        Ok((lease, issue))
    }

    /// [`Self::issue_decided`] for a keyed single decision, under any
    /// sessions rule or none: the lease books one request of its key on its
    /// worker until it leaves the file, whatever the decision did with the
    /// key's pin, and the worker's count of the key's requests steps with
    /// the lease's own ([`book`]). A pair's decision counts for each side's
    /// key (`issue_decided_pair`); any other decision's lease books no key.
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

    /// Takes back the current issue of the decode side of `gateway`'s lease `lease`, where a call
    /// issued it and no dispatch named it: for a gateway that repeats the call with no answer, so
    /// no dispatch will name what that answer carried. The caller is the lease's decider, at work
    /// at its file; an answer that does not leave its stream is given up on the stream's task,
    /// which hands the file a frame instead ([`Self::hand_taken_back`]). Everything handed to the
    /// file is applied first, as at an issue. The issue is released under `reason` with its engine
    /// notified, and the side holds the first pick's targets again: that pick's dispatch books it,
    /// and a later call issues it anew. The prefill keeps its booking. `false` where there is no
    /// current issue (a side still chosen, one a dispatch named, or one that ended), and for a
    /// caller that may not act at the file.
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

    /// Gives up `gateway`'s lease `lease` whole under `reason`, for a decision whose answer does
    /// not leave. The caller is the lease's decider, at work at its file, inside that decision;
    /// `world` is the decision's own load. Everything handed to the file is applied first, as at
    /// an issue. The lease then leaves the file and its engine hears a release naming no side
    /// ([`Self::tell`]), as for a `Released` frame: a decode side filed chosen leaves with its
    /// prefill, for the session table and for no stage, and a panicking stage call is caught there.
    /// The notice goes to the generation in force: where a spec was applied inside the decision,
    /// only the stages it kept hear the release. Where the lease is not on file (ended by another
    /// hand), nothing is given up or notified; a caller that may not act at the file applies,
    /// gives up and notifies nothing.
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

    /// Applies the take-back of `issue` handed to the file at `at`
    /// ([`Self::hand_taken_back`]) or made by its decider
    /// ([`Self::unissue_decode`]). Where that issue of the decode side
    /// under `key` is still current, the side returns to chosen and the
    /// engine hears the decode side's release under `reason`: `true`.
    /// Where the side moved since, nothing moves and nothing is notified.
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
    ) -> bool {
        let Some(found) = leases.taken_back(&key, Some(issue)) else {
            return false;
        };
        let released = Said::Released(Some(Side::Decode), reason);
        self.tell(at, one.world(self), &found, released);
        true
    }

    /// Undoes `issue`, an issue of the decode side of `gateway`'s lease
    /// `lease` whose answer does not leave: the side returns to how the
    /// issue found it, its booking is freed, and the engine hears the
    /// side's release under `reason` as a take-back the stream hands
    /// would tell it. `false`, with nothing moved, where the side moved
    /// since or another thread is at work at the file.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn unissue_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        issue: DecodeIssue,
        reason: ReleaseReason,
    ) -> bool {
        let at = self.file_of(lease);
        let mut leases = self.files[at].take();
        let mut one = turn::OneLoad::default();
        let key = (gateway, lease);
        self.applied(at, &mut leases)
            && self.apply_taken_back(at, &mut leases, key, issue, reason, &mut one)
    }

    /// The pair of the lease a decode call names ([`HeldPair`]), where the lease still takes a
    /// decode side: its prefill is dispatched and held and its decode side is chosen. The call
    /// reads this before it decides, and its issue checks the same again under its own turn. The
    /// decode is the one the first decision chose for the target the prefill's dispatch took (the
    /// pick's first target, or the one that dispatch named). The issue instant is the record's
    /// lease's (`Lease::issued_micros`): every event of the lease is notified under that date, and
    /// a claim the call makes is dated by it.
    ///
    /// # Errors
    ///
    /// Why the lease takes no decode side: the check of an issue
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

    /// Why `gateway`'s lease `lease` takes no decode side now, `None` where
    /// it takes one: the check of an issue ([`Self::issue_decided_decode`]),
    /// run under the turn of the lease's file with nothing issued. For a
    /// decode call's issuer whose pick is no member of the store: it issues
    /// nothing, but still owes the lease's answer first. Cold, out of line
    /// and separate, so the call's first check ([`Self::held_pair`]) keeps
    /// its one caller outside tests.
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

    /// The one issue behind `issue_decided`, `issue_keyed` and `issue_decided_pair`: a single's
    /// lease with no `pair` (no decode part is read or branched on), and with `keyed` a lease that
    /// books its key's requests in flight. A pair's decode side comes with its decision's two
    /// values ([`FirstSaid`]), kept beside the side. Inline in each caller, so a single's issue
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

        // Each side's count handle, asked of the host's reader before the
        // turn is taken. A side filed chosen asks none.
        let counts = self.counts();
        let booked = counts.of(record.target);
        let said = pair.map_or(UNSAID, |(_, said)| said);
        let pair = pair.map(|(side, _)| side);
        let told = pair;
        let pair: Paired = pair.map(|side| (side, counts.of_side(&side)));
        // The issuing decider's file, under its turn: what is handed is
        // applied, and due leases ended and notified, where the caller may
        // act at that file.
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
            // An id already on file is a restored lease's: take the next.
            if let Entry::Vacant(entry) = on_file.records.entry(key) {
                // Each side books the handle the file keeps. The decode side
                // is laid under the lease's key; the record names its slot.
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
        // The lease takes flight where a side is issued or dispatched.
        let decoding = told.as_ref().is_some_and(|side| side.state.is_live());
        leases.flown(key.0, false, record.state.is_live() || decoding);
        // Written and notified under one hold of the turn, so the lease is
        // notified issued before anyone can end it; a decode issued with
        // its prefill is notified after it.
        issued(&record.lease);
        if let Some(side) = told.filter(|side| side.state.is_issued()) {
            issued(&side.lease(&record.lease));
        }
        // Look for a second lease only where a first was ended: a call that
        // ends none stopped at a waiting lease, an empty queue or its last
        // step, and so would the next.
        let (now, mut steps) = (record.issued_at, DUE_STEPS);
        // One issue's ends share one world load, taken at the first; an
        // issue that ends none loads none.
        let mut one = turn::OneLoad::default();
        for _ in 0..if acts { ABANDONED } else { 0 } {
            let Some(found) = leases.end_due(now, &mut steps) else {
                break;
            };
            self.tell_abandoned(at, one.world(self), &found);
        }
        Ok(record.lease)
    }

    /// For a request its gateway repeats because the answer never arrived (`DecideRequest.again`):
    /// ends now the lease issued for the earlier request where it still waits for its dispatch,
    /// since no dispatch will name it, as its deadline would (released as abandoned, engine
    /// notified, [`Self::tell_abandoned`]). `request` is the request id's fingerprint, all a record
    /// keeps: two ids of one gateway that share it read as one request. Of a pair, each waiting
    /// side ends and a dispatched side stays.
    ///
    /// The caller is the decider of the request's model, in request order; all of a model's
    /// requests go to one decider, issuing into its own file, so the earlier lease is there.
    /// Everything handed to the file is applied first, so a lease whose dispatch was reported in
    /// time stays. `false` where no lease of the request waits there, or the caller may not act at
    /// the file.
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

    /// Notifies the engine of each side the dispatch deadline's end took from `found`, the lease as
    /// that end found it on file `at`: a single's lease whole, with its record as the end left it;
    /// of a pair, each side that waited, prefill first, with the lease as found (the notice reads a
    /// side's lease where that side is). Used by an issue's ends and the sweep, each under the one
    /// `world` it loaded ([`turn::OneLoad`]).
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
    /// The store with one lease file per decision slot, for a caller that
    /// decides on `deciders` named threads ([`crate::engine::DecisionSlot`]):
    /// each slot issues into its own file under its own turn, and a lease's
    /// events are notified under its file's decider's name. The new files start empty
    /// under the store's term. The store keeps its notifier and fault count.
    ///
    /// # Panics
    ///
    /// Where a lease is on file: its file would go with it, and the count
    /// it books would stay booked for good.
    #[must_use]
    pub fn with_decision_slots(mut self, deciders: usize) -> Self {
        // Every file is read under its own turn.
        let empty = self.files.iter().all(|file| file.take().records.is_empty());
        assert!(empty, "a store's files are laid before a lease is filed");
        let term = self.files[0].take().term;
        let files = turn::Files::of(deciders, &self.files, || Leases::empty(term, self.origin));
        self.files = files;
        self
    }

    /// How many lease files the store holds: one per decision slot.
    #[must_use]
    pub fn decision_slots(&self) -> usize {
        self.files.len()
    }

    /// Raises the files' term to `term` where it is above theirs, and calls
    /// `rose` with every turn held ([`Self::every_turn`]).
    fn raise(&self, term: u64, rose: impl FnOnce()) {
        if term <= self.files[0].take().term {
            return;
        }
        let mut turns = self.every_turn();
        if self.rise(&mut turns, term) {
            rose();
        }
    }

    /// Every file's turn, taken in file order with nothing applied. Held by
    /// a term's rise, a followed term start ([`Self::follow_term`]) and a
    /// standby's restore ([`Self::restore_from`]); no other path holds two
    /// turns.
    fn every_turn(&self) -> Vec<turn::Turn<'_>> {
        self.files.iter().map(turn::File::take).collect()
    }

    /// Writes `term` on every file where it is above theirs, under their
    /// turns; returns whether it rose.
    fn rise(&self, turns: &mut [turn::Turn<'_>], term: u64) -> bool {
        if !turns.first().is_some_and(|leases| term > leases.term) {
            return false;
        }
        for leases in &mut *turns {
            leases.term = term;
        }
        // The blocks restart under the new term. The old term's table stays while a lease of
        // that term is on some file or remembered by one: a dispatch filing it again finds its
        // file by that table.
        let on_file = turns
            .iter()
            .flat_map(|leases| leases.records.keys().chain(leases.remembered.keys()));
        self.blocks.rise(term, on_file.map(|&(_, lease)| lease));
        true
    }

    /// Takes every lease off its file: a restore's end of the leases this replica filed, under
    /// `turns`, every file's, held since the restore's start. Under them nothing is notified: the
    /// ids on file are read and each deadline queue is cleared, as every end is a removed worker's
    /// release. Then each end is handed to its file with no turn held ([`Self::hand`]), in file
    /// order; a lease filed after the turns were released is not among those read, and stays.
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

/// Where a lease door asks for a worker's count handle: the reader the
/// store's host gave ([`MemoryStore::counted_by`]). One word, the store
/// pointer, which the dispatch arm carries under every taking of a turn.
#[derive(Clone, Copy)]
struct Counts<'a>(&'a MemoryStore);

impl Counts<'_> {
    /// The handle of `target`'s count; none for a worker the host keeps no
    /// count of, or where the host gave no reader. Asked once per booking
    /// side, where it books: the file keeps the answer and frees on it.
    #[inline]
    fn of(self, target: WorkerId) -> Option<Count> {
        self.0.counted.get().and_then(|reader| reader(target))
    }

    /// The handle a pair's decode `side` books at filing, if live. A side
    /// filed chosen books and asks none until its issue or dispatch.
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
    /// The lease doors' count reader ([`Counts::of`]).
    fn counts(&self) -> Counts<'_> {
        Counts(self)
    }

    /// Whether the current world lists `target`, a worker the world a
    /// decision read does not list. A decision in flight can pick a member
    /// whose join landed after the world it read (the objects follow a
    /// registration as its write lands), or a worker a removal took, until
    /// its object ends: the current world does not list that one, and a
    /// decision whose own world does not list it either files no lease for
    /// a side it issues on the pick.
    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn lists(&self, target: WorkerId) -> bool {
        self.world.load().lists(target)
    }

    /// The term of the calling decider's own file ([`Self::acting`]), read
    /// under that file's turn alone with nothing applied: the term its
    /// issues are judged by. For an issuer that files nothing for its pick
    /// but still owes the store's answer on the term.
    #[cfg(feature = "controller")]
    pub(crate) fn acting_term(&self) -> u64 {
        self.files[self.acting()].take().term
    }

    /// Ends the leases past their dispatch deadline at `now` ([`MemoryStore::expire`]). Files take
    /// their turns in order, one at a time, where a file may hold work for a sweep and the caller
    /// may act there ([`Self::sweep_turn`]); a decider at work ends its own file's due leases at
    /// its issues. Each end is notified under the turn, as a frame's end is.
    ///
    /// A file is also skipped where `settled` says no, asked under the file's turn after everything
    /// handed to it: a host that keeps reports on a file's leases beside its ring says no until it
    /// has handed them on, so no lease is ended before a dispatch reported for it. The file's
    /// deadline is shown before that question, so a skipped file is checked again at that instant.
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
            // One file's ends share one world load, taken at the first.
            let (mut steps, mut one) = (usize::MAX, turn::OneLoad::default());
            while let Some(found) = leases.end_due(now, &mut steps) {
                self.tell_abandoned(at, one.world(self), &found);
                ended.push(left_whole(found));
            }
            // Remembered leases past their age leave now, from the front,
            // before the next instant is shown.
            leases.remembered.forget_aged(now);
            leases.show_due();
        }
        ended
    }

    /// Files `record` under its own id, with `booked` and `pair` as for
    /// [`Leases::file`]: behind [`MemoryStore::issue`] and
    /// [`MemoryStore::issue_pair`]. Inline in both, so a single's issue
    /// builds no pair's part.
    #[inline(always)]
    fn issue_filed(
        &self,
        record: LeaseRecord,
        booked: Option<Count>,
        pair: Paired,
    ) -> Result<(), LeaseRefused> {
        // The file the id names for good, asked under a file's turn: a term rise holds every
        // turn, so the answer holds while one is. An answer naming another file is asked again
        // under that file's turn; an id whose file is not settled is filed nowhere.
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

/// Where leases are recorded. A lease carries the term of the leader that issued it. A filed
/// record whose term is above the store's is refused, one below is kept (a lease the old leader
/// issued is learned from the gateway's `Hello` pages; a served controller lays it among the
/// leases its file remembers, `MemoryStore::remember`). A gateway gone past its grace period
/// releases all its leases. No lease or pin is replicated: the journal carries membership,
/// status, generation and term writes only.
impl MemoryStore {
    /// The store's term: the leader's, from the elector; `0` before any.
    pub fn term(&self) -> u64 {
        self.files[0].take().term
    }

    /// The elector's new term; never below the current one.
    pub fn set_term(&self, term: u64) {
        // Taken before the turns, so dropped after them: a rise is journaled
        // under the turns, and its release notified once they are released.
        let _released = self.releasing();
        self.raise(term, || {
            if let Some(journal) = &self.journal {
                journal.term_rose(term);
                // A term's history starts with the current generation, which took no log
                // position if applied under no term; a standby joins here. Read after the rise:
                // an earlier apply is read here, a later one journals itself under the term.
                let standing = self.world.load().spec().generation();
                if standing != 0 {
                    journal.generation(None, standing);
                }
            }
        });
    }

    /// Files `record` as a single's lease, clearing any pair mark on it.
    pub fn issue(&self, record: LeaseRecord) -> Result<(), LeaseRefused> {
        // The target's count handle, asked before the turn is taken.
        let booked = self.counts().of(record.target);
        self.issue_filed(record, booked, None)
    }

    /// Files a pair's lease, `record` (its prefill part, which takes the
    /// pair mark) with `decode`, under one hold. A chosen decode side is
    /// filed with no booking or dispatch deadline of its own. A pair handed
    /// to another store travels through this call, with its decode side.
    pub fn issue_pair(&self, record: LeaseRecord, decode: DecodeSide) -> Result<(), LeaseRefused> {
        // Each side's count handle, asked as for a single.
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

    /// The gateway dispatched the lease as `dispatch` says, at `at`; `false` when the lease is
    /// unknown. A first dispatch naming another target of the pick moves the lease (on a pair, the
    /// side it names) to it: the index and, for another worker, the target and booked count. A
    /// dispatch on a chosen decode side books the target it names; at an index the pick lacks, the
    /// side stays chosen and books none. One naming a pair's encode side moves nothing: met while
    /// the prefill waits, it says the encode is out and keeps the lease past its deadline
    /// ([`Self::expire`]) until the prefill's dispatch, a release, or its gateway's end. A lease
    /// the deadline's end took off its file, or a pair it left on file by a side in flight, is
    /// remembered within `REMEMBERED_FOR` and `REMEMBERED` ends, unless another word released a
    /// side as abandoned (`Leases::abandon_due`): a dispatch within both on its first side that
    /// waited files it again, or on the side the pass ended takes it up (`Leases::filed_again`). A
    /// release or completion finding it off file, or on the side the pass ended, forgets it.
    pub fn dispatched(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        dispatch: Dispatch,
        at: Instant,
    ) -> bool {
        let mut leases = self.turn_of(self.file_of(lease));
        let (counts, key) = (self.counts(), (gateway, lease));
        // A pair needs its decode slot even to dispatch its prefill.
        let placed = |found: Sides| found.record.decode.is_none() || found.decode.is_some();
        match leases.dispatched(counts, &key, dispatch, at) {
            Some(found) => {
                // A dispatch naming a side released as abandoned moved
                // nothing. Where the deadline pass ended that side beside
                // one in flight, it is taken up again here.
                let named = match found.decode {
                    Some(decode) if dispatch.side == Side::Decode => decode.state,
                    _ => found.record.state,
                };
                if named == LeaseState::Released(ReleaseReason::Abandoned) {
                    leases.filed_again(counts, &key, dispatch, at);
                }
                placed(found)
            }
            // No lease on file: a remembered one is filed again.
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
            // No side ended: a remembered lease under the key is forgotten,
            // since no send of it will come.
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
            // Nothing given up: a remembered lease under the key is
            // forgotten, since no send of it will come.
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
    /// abandoned and returns both parts of each lease as left. A pair's
    /// decode side issued with its prefill is not released while that
    /// prefill is dispatched, nor at the first deadline after the prefill's
    /// end: it gets a whole deadline from there. No side of a pair is
    /// released while its prefill waits behind an encode its host reported
    /// out ([`Self::dispatched`]). A file whose decider is at work is left
    /// to that decider, which ends due leases at its issues. The store
    /// notifies the lifecycle of each end itself. No file is held back by a
    /// host here.
    pub fn expire(&self, now: Instant) -> Vec<Sides> {
        self.expire_where(now, |_| true)
    }

    /// Restores what a gateway's `Hello` pages list, releasing what they
    /// omit; a record above the store's term is skipped, as is one whose id
    /// names no file yet ([`LeaseRefused::Unclaimed`]). Returns how many are
    /// on file after. A page lists no decode side, so each record is filed
    /// as a single's, its pair mark cleared.
    ///
    /// A host's own entry: it ends every lease the gateway holds, pairs
    /// included, and notifies no engine. A served controller restores a
    /// gateway's pages another way, which does neither
    /// (`MemoryStore::remember`).
    pub fn restore(&self, gateway: GatewayId, records: &[LeaseRecord]) -> usize {
        // Each listed lease books its worker's host count, asked under the
        // file's turn.
        let counts = self.counts();
        // Each file's turn in order, one at a time: the gateway's leases there go, and the
        // records whose ids name it are filed.
        let files = self.files.len();
        let mut held = 0;
        for at in 0..self.files.len() {
            let mut leases = self.turn_of(at);
            let term = leases.term;
            for key in leases.of(gateway) {
                leases.end(&key);
            }
            // What the file remembers of the gateway goes too: the pages are
            // all it holds.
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

    /// A served controller's restore: lays `page`, a lease a gateway's `Hello` pages list, among
    /// the leases its file remembers, as if its deadline's end took it at `now`
    /// ([`Remembered::keep`]), in the states the page hands and with no canary. A dispatch then
    /// files it as a late dispatch does ([`Leases::filed_again`]): held again, booked, its issue
    /// heard before that dispatch. No engine is notified here and no lease on file is ended.
    /// `sent` says whether the gateway sent each side, the record's own first; the answer says
    /// what was done ([`Listed`]).
    ///
    /// # Invariants
    /// - A lease on file or remembered stays as held, knowing more than a page; but a page listing
    ///   only the decode ends a remembered prefill that still waits (refused if its decode ended).
    /// - A sent side is owed its dispatch at the index the page's target holds in the pick the file
    ///   knows; on file, only where a dispatch still moves it, a deadline-ended side included.
    /// - Until that dispatch, a lease off file, or the remembered copy of a side taken up, is held
    ///   past the bound ([`Remembered::hold`]); a waiting side on file restarts its deadline.
    /// - Among several files, an own-term id from a block no file claimed is another run's: the
    ///   blocks up to its own are claimed first ([`Blocks::claim_to`]); this run mints no id there.
    /// - A lease laid while it waits stays remembered, within the file's bounds, until its own
    ///   `Dispatched`, holding the page's one target as its pick's first: another index files none.
    #[cfg(feature = "controller")]
    pub(crate) fn remember(&self, page: Sides, sent: [bool; 2], now: Instant) -> Listed {
        let (record, [sent_own, sent_decode]) = (page.record, sent);
        // The file the id names for good, asked under a file's turn, as at
        // an issue ([`Self::issue_filed`]).
        let (id, files) = (record.lease.id, self.files.len());
        let mut at = self.file_of(id);
        let (mut leases, settled) = loop {
            let leases = self.turn_of(at);
            // An own-term id from a block no file claimed is another run's:
            // claim the blocks up to its own.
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
            // A side the deadline pass ended beside one in flight reads
            // released on file: its dispatch takes it up again.
            let due = leases.due_side(&key, now);
            let moves = |side| takes_dispatch(&found, side) || due == Some(side);
            let [own, decode] = listed_places(&found, &page).unwrap_or_default();
            let own = own.filter(|_| sent_own && moves(own_side));
            let decode = decode.filter(|_| sent_decode && moves(Side::Decode));
            if own.is_none() && decode.is_none() {
                return Listed::OnFile;
            }
            // A dispatch is owed and handed in this step. A waiting side
            // gets one whole deadline for it from now, so no pass ends it
            // first. A chosen decode waits under none.
            let waiting = waits(&found, own_side) || waits(&found, Side::Decode);
            if let Some(held) = leases.records.get_mut(&key).filter(|_| waiting) {
                let deadline = now + DISPATCH_TTL;
                held.record.dispatch_deadline = deadline;
                leases.queue(deadline, key);
            }
            // The dispatch that takes a side up again reads the remembered
            // lease: hold it outside the bound until the dispatch applies.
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
        // A page carries no canary and no prefill row.
        let (mut found, keyed, said) = known.unwrap_or((page, true, UNSAID));
        let Some([own, decode]) = listed_places(&found, &page) else {
            return Listed::Refused;
        };
        // A page listing only a pair's decode says its prefill ended at the gateway: a remembered
        // prefill that still waits takes that end, so the decode's dispatch files the pair. Where
        // the remembered decode had ended, no dispatch moves the lease: restore nothing.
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

    /// The dispatched sides of `gateway`'s leases on file, which a served controller's restore asks
    /// before its pages' inverse rule. A single's lease is named with no side. With `pairs` (the
    /// gateway's build lists every pair it holds), each dispatched side of a pair is named too;
    /// without it no pair is, since such pages can leave out a pair held. A side waiting for its
    /// dispatch is never named: its deadline ends it. A file with no lease of the gateway in flight
    /// is not walked.
    ///
    /// **This read takes the turn a decision takes**, a file at a time, at most
    /// [`on_file::SIDES_A_TURN`] records a hold. Each hold steps over the records before its
    /// position (a hash table cannot resume), so a file of n records takes n²/8,192 steps. A table
    /// that changes between holds can be read twice or skipped in part: a lease read twice is
    /// notified once more and its second release finds nothing; a skipped one stays on file.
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

    /// The gateways are gone past their grace: every lease of each is
    /// released as expired, its engine notified where the store was given a
    /// notifier (`MemoryStore::tell_through`), and each gateway's vetoes
    /// leave with them. One write per table for
    /// all of them: one pass over the leases, one over the vetoes, and one
    /// publication. Returns how many leases each held, in the order of
    /// `gone`. The store's only entry for a gone gateway.
    pub fn drop_gateways(&self, gone: &[GatewayId]) -> Vec<usize> {
        if gone.is_empty() {
            return Vec::new();
        }
        // Sorted once, so each table's pass looks gateways up by binary
        // search. A gateway named twice is found at one index, so its one
        // count is reported twice.
        let mut sorted = gone.to_vec();
        sorted.sort_unstable();
        let mut released = vec![0_usize; sorted.len()];
        // A lease that leaves with its gateway is released whole, as the
        // stream rule's grace ends it, and its engine is notified.
        let expired = Said::Released(None, ReleaseReason::Expired);
        let mut handed: Vec<Key> = Vec::new();
        // Each file's turn in order, one at a time, with everything handed
        // applied where no thread is at work there.
        for file in 0..self.files.len() {
            let mut leases = self.files[file].take();
            let acts = self.applied(file, &mut leases);
            // What the file remembers of a gone gateway leaves with it,
            // unnotified: its end was notified at its deadline.
            leases.remembered.forget_gateways(&sorted);
            // One pass names the leases of every gateway that goes.
            let ended: Vec<(usize, Key)> = leases
                .records
                .keys()
                .filter_map(|key| sorted.binary_search(&key.0).ok().map(|at| (at, *key)))
                .collect();
            // One file's ends share one world load.
            let mut one = turn::OneLoad::default();
            for (at, key) in ended {
                released[at] += 1;
                if acts {
                    // The lease leaves as by a frame's release: its count is
                    // given back and its engine notified.
                    self.apply_frame(file, &mut leases, key, expired, &mut one);
                } else {
                    handed.push(key);
                }
            }
        }
        // A file whose decider is at work is notified by that thread alone:
        // its leases' ends are handed to it with no turn held, and it
        // applies them at its next turn, as a frame ([`Self::hand`]).
        for (gateway, lease) in handed {
            self.hand(&Hand::new(gateway), lease, expired);
        }
        // A turn is taken first or not at all, so all turns are released
        // by now. The vetoes leave under the health lock, and the published
        // vetoes under the load lock inside it, the order of a veto write.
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

/// A test hook the applying thread runs once inside a generation's apply,
/// between the engine's switch and the publication of its world
/// ([`MemoryStore::apply`]), a point no test reaches from outside. Tests
/// only.
#[cfg(test)]
#[path = "../../tests/unit/store/memory/seam.rs"]
pub(crate) mod seam;
