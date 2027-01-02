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
#[cfg(feature = "controller")]
use tokio::sync::watch;

#[cfg(feature = "worker-host")]
use crate::engine::view::fingerprint;
#[cfg(feature = "controller")]
use crate::engine::{
    explain::shadow::{ShadowCount, ShadowsRead},
    framework::admission::Admitted,
    in_process::RevisionChange,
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
        applied::{Applied, EngineFaults},
        health::VetoWrite,
        journal::{Journal, Position},
        leases::{DecodeMark, DecodeSide, LeaseRecord, LeaseRefused, LeaseState, Sides},
        snapshot::{left_models, micros, StoreSnapshot, Writer},
        workers::{same_worker, MembershipChange, WorkerFacts, WorkerRow, WorkerStatus},
        GatewayId, StaleGeneration,
    },
    sync_barrier::SyncBox,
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

pub(crate) enum RestoredSpec {
    None,
    #[cfg(feature = "controller")]
    Unchanged(u64),
    #[cfg(feature = "controller")]
    Apply(Box<AppliedSpec>),
}

type LaidSnapshot = (Vec<WorkerId>, Option<Arc<Applied>>);

/// The store's counts one scrape reports.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct StoreStats {
    pub lifecycle_faults: u64,
    pub engine_faults: EngineFaults,
}

pub struct MemoryStore {
    workers: SyncBox<Mutex<Workers>>,
    health: SyncBox<Mutex<HealthTables>>,
    /// The world's write side: every world is built and published under it, so deciders see
    /// worlds in build order. Taken last: the workers lock, then health, then this.
    loads: SyncBox<Mutex<Loads>>,
    files: SyncBox<turn::Files>,
    notifier: OnceLock<turn::Notifier<Self, StoreSnapshot>>,
    blocks: SyncBox<Blocks>,
    world: SyncBox<ArcSwap<StoreSnapshot>>,
    counted: OnceLock<CountOf>,
    origin: Instant,
    journal: Option<Arc<dyn Journal>>,
    #[cfg(feature = "controller")]
    list_word: AtomicU64,
    #[cfg(feature = "controller")]
    generations: Arc<watch::Sender<u64>>,
}

/// The replicated rows at one position of the log, cut from a host's worker objects by their holder
/// (`Objects::checkpoint`, `worker-host` feature).
#[derive(Clone, Debug)]
#[expect(clippy::exhaustive_structs, reason = "its mark comes with its call")]
pub struct StoreCheckpoint {
    pub at: Position,
    pub epoch: u64,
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
            workers: SyncBox::new(Mutex::default()),
            health: SyncBox::new(Mutex::default()),
            loads: SyncBox::new(Mutex::new(Loads { writer })),
            files: SyncBox::new(turn::Files::one(leases)),
            notifier: OnceLock::new(),
            blocks: SyncBox::new(Blocks::default()),
            world: SyncBox::new(world),
            counted: OnceLock::new(),
            origin,
            journal: None,
            #[cfg(feature = "controller")]
            list_word: AtomicU64::new(0),
            #[cfg(feature = "controller")]
            generations: Arc::new(watch::Sender::new(0)),
        }
    }

    /// A store that writes its membership, status and term changes to `journal`, so a standby or
    /// a watcher of its rows can follow it.
    pub fn journaled(journal: Arc<dyn Journal>) -> Self {
        Self::default().telling(journal)
    }

    fn telling(mut self, journal: Arc<dyn Journal>) -> Self {
        self.workers.get_mut().journal = Some(Arc::clone(&journal));
        self.journal = Some(journal);
        self
    }

    /// `None` while the store leads the journal's term, and for a store with no journal.
    pub fn followed(&self) -> Option<u64> {
        self.journal.as_ref().and_then(|journal| journal.followed())
    }

    /// `0` where none is tracked: a restore's loss then stands.
    pub fn led(&self) -> u64 {
        self.journal
            .as_ref()
            .and_then(|journal| journal.led())
            .unwrap_or(0)
    }

    /// `false`, with nothing changed, where the journal refuses the position
    /// ([`Journal::restart`]).
    pub fn restore_from(&self, cut: StoreCheckpoint) -> bool {
        self.restored(cut, Vec::new(), Door::Bare, RestoredSpec::None, || {})
            .unwrap_or(false)
    }

    /// `after` runs while every lease turn, `restoring_leases`, and the holder turn are held, so it
    /// must take no lease turn, holder turn, or notifying store write. A caller passing
    /// `RestoredSpec::Apply` calls `announce_generation` after reconciling and draining keepers.
    #[cfg(any(all(test, feature = "worker-host"), feature = "controller"))]
    pub(crate) fn restore_handed(
        &self,
        cut: StoreCheckpoint,
        dropped: Vec<WorkerRow>,
        spec: RestoredSpec,
        after: impl FnOnce(),
    ) -> Result<bool, StaleGeneration> {
        self.restored(cut, dropped, Door::Handed, spec, after)
    }

    fn restored(
        &self,
        cut: StoreCheckpoint,
        dropped: Vec<WorkerRow>,
        door: Door,
        spec: RestoredSpec,
        after: impl FnOnce(),
    ) -> Result<bool, StaleGeneration> {
        // Taken before the first lock, so dropped after the last: the journal
        // restarts inside the locks, and its listener is notified after them.
        let _released = self.releasing();
        let _restoring = self.restoring_leases();
        let mut turns = self.every_turn();
        let term = cut.at.term;
        let Some((ended, before)) = self.lay_snapshot(cut, false, dropped, door, spec)? else {
            return Ok(false);
        };
        self.rise(&mut turns, term);
        after();
        self.empty(turns);
        drop(before);
        self.forget_gone(&ended);
        #[cfg(feature = "controller")]
        self.leader_followed(term);
        #[cfg(feature = "controller")]
        if matches!(door, Door::Bare) {
            self.drain_keepers();
        }
        Ok(true)
    }

    /// `false`, with the store as it was, if the journal refuses the snapshot's position.
    pub fn watch_from(&self, cut: StoreCheckpoint) -> bool {
        self.watched(cut, Vec::new(), Door::Bare)
    }

    #[cfg(feature = "worker-host")]
    pub(crate) fn watch_handed(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>) -> bool {
        self.watched(cut, dropped, Door::Handed)
    }

    fn watched(&self, cut: StoreCheckpoint, dropped: Vec<WorkerRow>, door: Door) -> bool {
        let _released = self.releasing();
        let Ok(Some((ended, _))) = self.lay_snapshot(cut, true, dropped, door, RestoredSpec::None)
        else {
            return false;
        };
        self.forget_gone(&ended);
        #[cfg(feature = "controller")]
        if matches!(door, Door::Bare) {
            self.drain_keepers();
        }
        true
    }

    #[cfg_attr(
        not(feature = "controller"),
        expect(
            clippy::unnecessary_wraps,
            reason = "controller builds validate and publish the snapshot generation"
        )
    )]
    fn lay_snapshot(
        &self,
        cut: StoreCheckpoint,
        keep_local: bool,
        mut dropped: Vec<WorkerRow>,
        door: Door,
        spec: RestoredSpec,
    ) -> Result<Option<LaidSnapshot>, StaleGeneration> {
        let mut workers = self.workers.lock();
        let mut previous;
        let mut handed: FxHashMap<WorkerId, &WorkerRow> = FxHashMap::default();
        let mut twice = false;
        {
            let mut health = self.health.lock();
            let mut loads = self.loads.lock();
            #[cfg(feature = "controller")]
            {
                let standing = self.world.load().spec().generation();
                let offered = match &spec {
                    RestoredSpec::Unchanged(g) if standing > *g => Some(*g),
                    RestoredSpec::Apply(n) if n.generation() <= standing => Some(n.generation()),
                    _ => None,
                };
                if let Some(offered) = offered {
                    return Err(StaleGeneration { standing, offered });
                }
            }
            if let Some(journal) = &self.journal {
                if !journal.restart(cut.at) {
                    return Ok(None);
                }
            }
            // Checked before the lay replaces the index it is checked against.
            dropped.retain(|row| workers.stands_as(row.id, row));
            previous = mem::take(&mut workers.rows);
            if !keep_local {
                health.vetoes.clear();
                // An empty world, never published, drops the restore's old vetoes and member ids.
                drop(loads.writer.lay(std::iter::empty()));
            }
            workers.by_key.clear();
            workers.epoch = cut.epoch;
            workers.list_epoch += 1;
            workers.rows.reserve(cut.rows.len());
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
                let stays = |id: &WorkerId| workers.rows.contains_key(id);
                health.vetoes.retain(|(_, id), _| stays(id));
            }
        }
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
        // before its pins are under its id.
        let (follows, mut ended) = workers.lay_gone(
            &handed,
            left.into_iter(),
            Instant::now(),
            self.pins_absence(),
        );
        ended.extend(unfiled);
        if twice {
            // The key of an earlier row of a twice-named id leaves the index, so a key the index
            // holds names the member whose row holds that key.
            let Workers { rows, by_key, .. } = &mut *workers;
            by_key.retain(|key, id| {
                laid_row(rows, &handed, *id).is_some_and(|laid| laid.facts.key == *key)
            });
        }
        for (old, new) in follows {
            self.pins_follow(old, new);
        }
        #[cfg(feature = "controller")]
        let (before, journaled) = match spec {
            RestoredSpec::Apply(next) => {
                let generation = next.generation();
                let mut loads = self.loads.lock();
                drop(loads.writer.lay(workers.rows.keys().copied()));
                let (world, before) = loads.writer.apply(*next)?;
                #[cfg(test)]
                seam::turned();
                loads.writer.replaced(self.world.swap(world));
                (before, Some(generation))
            }
            RestoredSpec::None | RestoredSpec::Unchanged(_) => {
                self.swap_world(&workers);
                (None, None)
            }
        };
        #[cfg(not(feature = "controller"))]
        let before = {
            let RestoredSpec::None = spec;
            self.swap_world(&workers);
            None
        };
        #[cfg(feature = "controller")]
        {
            let revs = if self.world.load().applied().keeps_loads() {
                workers
                    .rows
                    .iter()
                    .map(|(&id, row)| (id, row.revision()))
                    .collect()
            } else {
                Vec::new()
            };
            Self::tell_members(&workers, |list| {
                self.tell_engine_revised(list, RevisionChange::Snapshot(revs));
            });
            if let (Some(generation), Some(journal)) = (journaled, &self.journal) {
                journal.generation(None, generation);
            }
        }
        #[cfg(not(feature = "controller"))]
        Self::tell_members(&workers, |list| self.tell_engine(list));
        Ok(Some((ended, before)))
    }

    /// A change that does not fit writes nothing and notifies the journal of nothing, so the caller
    /// starts again from a snapshot.
    pub fn follow(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
    ) {
        if let (Some((id, from, to, overloaded)), None) = (change.status_change(), &row) {
            self.status_followed(at, epoch, id, from, (to, overloaded), None);
        } else {
            self.landed(at, epoch, change, row, None, Door::Bare);
        }
    }

    /// [`Self::follow`] for a host that keeps its own rows and passes the changed row as it stood
    /// in `before`.
    pub fn follow_handed(
        &self,
        at: Position,
        epoch: u64,
        change: MembershipChange,
        row: Option<WorkerRow>,
        before: Option<&mut WorkerRow>,
    ) {
        if let (Some((id, from, to, overloaded)), None) = (change.status_change(), &row) {
            let mut workers = self.writing_at(Some(at));
            let before = before.as_deref();
            let told = workers.journal.is_some();
            if epoch != workers.epoch + 1
                || !before.is_none_or(|row| workers.stands_as(id, row))
                || (told && before.is_none())
            {
                return;
            }
            let models = before.filter(|_| told);
            let models = models.map(|before| before.facts.models.as_slice().into());
            workers.write_status(id, from, (to, overloaded), models);
        } else if before.is_some() || matches!(change, MembershipChange::Registered { .. }) {
            self.follow_landed(at, epoch, change, row, before);
        }
    }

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
        let landed = epoch == workers.epoch + 1
            && self.decided(workers, Instant::now(), change, row, before, door);
        #[cfg(feature = "controller")]
        if landed {
            self.leader_followed(at.term);
        }
        landed
    }

    pub(crate) fn status_followed(
        &self,
        at: Position,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: (WorkerStatus, bool),
        models: Option<Arc<[String]>>,
    ) -> bool {
        let mut workers = self.writing_at(Some(at));
        epoch == workers.epoch + 1 && workers.write_status(id, from, to, models)
    }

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

        let mut follows = None;
        let mut ended = Vec::new();
        // Reads only: nothing moves before the journal's answer.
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
            _ => return false,
        };
        let told = over.and_then(|id| workers.rows.get(&id));
        let mut handed = match (over, before) {
            (None, None) => None,
            (Some(id), Some(before)) if workers.stands_as(id, before) => Some(before),
            (Some(_), None) if told.is_some_and(|told| told.kept().is_some()) => None,
            _ => return false,
        };
        if let (Some(handed), Some(told)) = (handed.as_deref_mut(), told) {
            (handed.status, handed.overloaded) = told.health();
        }
        let before = match &handed {
            Some(handed) => Some(&**handed),
            None => told.and_then(Row::kept),
        };
        let keeps_key =
            |row: &WorkerRow| before.is_none_or(|before| before.facts.key == row.facts.key);
        if !laid.as_ref().is_none_or(keeps_key) {
            return false;
        }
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
        let out = matches!(
            change,
            MembershipChange::Replaced { .. } | MembershipChange::Removed { .. }
        );
        let left = before.filter(|_| out);
        if !workers.tell(change, laid.as_ref(), left) {
            return false;
        }
        workers.step(true);
        // After the journal's yes only moves follow, and none refuses.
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
        if let Some(id) = over.filter(|_| out) {
            workers.rows.remove(&id);
            self.forget_worker(id);
        }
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
                if let Some(facts) = &gone {
                    workers.by_key.remove(&facts.key);
                }
            }
            _ => {}
        }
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
        // The world each write leaves is published under the workers lock, before the engine is
        // notified: a join lists its member and a removal takes it out.
        match change {
            MembershipChange::Registered { .. } => {
                #[cfg(feature = "controller")]
                {
                    let id = change.id();
                    self.show_members(|writer| writer.join(id));
                    let rev = workers.rows.get(&id).map_or(0, Row::revision);
                    self.tell_membership_revised(change, RevisionChange::Set(id, rev));
                }
                #[cfg(not(feature = "controller"))]
                self.tell_membership(change);
            }
            MembershipChange::Replaced { old, new } => {
                #[cfg(feature = "controller")]
                {
                    self.show_members(|writer| writer.replace(old, new, now));
                    let rev = workers.rows.get(&new).map_or(0, Row::revision);
                    self.tell_membership_revised(change, RevisionChange::Replace { old, new, rev });
                    self.tell_left_revised(new, &off, RevisionChange::None);
                }
                #[cfg(not(feature = "controller"))]
                {
                    self.show_members(|writer| writer.leave(old, now));
                    self.tell_membership(change);
                    self.tell_left(new, &off);
                }
            }
            MembershipChange::Relabelled { id } | MembershipChange::Resized { id } => {
                #[cfg(feature = "controller")]
                {
                    let rev = workers.rows.get(&id).map_or(0, Row::revision);
                    self.tell_left_revised(id, &off, RevisionChange::Set(id, rev));
                    self.tell_membership_revised(change, RevisionChange::Set(id, rev));
                }
                #[cfg(not(feature = "controller"))]
                {
                    self.tell_left(id, &off);
                    self.tell_membership(change);
                }
            }
            MembershipChange::StatusChanged { .. } => {}
            MembershipChange::Removed { id } => {
                self.show_members(|writer| writer.leave(id, now));
                #[cfg(feature = "controller")]
                self.tell_membership_revised(change, RevisionChange::Remove(id));
                #[cfg(not(feature = "controller"))]
                self.tell_membership(change);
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
        #[cfg(feature = "controller")]
        if matches!(door, Door::Bare) {
            self.drain_keepers();
        }
        true
    }

    /// Applies the start of a leader's term from the replication stream; it writes no row.
    pub fn follow_term(&self, at: Position) {
        // Taken before the turns, so dropped after them, as at a take.
        let _released = self.releasing();
        let mut turns = self.every_turn();
        if let Some(journal) = &self.journal {
            journal.term_followed(at);
        }
        if self.rise(&mut turns, at.term) {
            // Under every turn, which a take's rise waits for: no lead of
            // this store's own starts ahead of the read.
            #[cfg(feature = "controller")]
            self.leader_followed(at.term);
        }
    }

    /// A number not above the current one is refused with [`StaleGeneration`]; takes the workers
    /// lock, then the load lock.
    pub fn apply(&self, spec: AppliedSpec) -> Result<(), StaleGeneration> {
        self.apply_at(None, spec, || true, true).map(drop)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn apply_deferred(&self, spec: AppliedSpec) -> Result<(), StaleGeneration> {
        self.apply_at(None, spec, || true, false).map(drop)
    }

    /// `admit` is asked under both publication locks, after the last wait and before publication;
    /// where it refuses, nothing is published and the answer is `false`.
    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn apply_admitted(
        &self,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        self.apply_at(None, spec, admit, true)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn apply_admitted_deferred(
        &self,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
    ) -> Result<bool, StaleGeneration> {
        self.apply_at(None, spec, admit, false)
    }

    /// A leader's generation from the replication stream: [`MemoryStore::apply`] with `at`, the
    /// leader's event position, which the journal keeps for this write where the applier holds it.
    pub fn follow_generation(
        &self,
        at: Position,
        spec: AppliedSpec,
    ) -> Result<(), StaleGeneration> {
        self.apply_at(Some(at), spec, || true, true).map(drop)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn follow_generation_deferred(
        &self,
        at: Position,
        spec: AppliedSpec,
    ) -> Result<(), StaleGeneration> {
        self.apply_at(Some(at), spec, || true, false).map(drop)
    }

    /// Records a leader's generation event at `at` in the journal without applying it; the store's
    /// rows and generation stay as they are.
    pub fn follow_generation_place(&self, at: Position, generation: u64) {
        let _released = self.releasing();
        let _workers = self.workers.lock();
        if let Some(journal) = &self.journal {
            journal.generation(Some(at), generation);
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lend_cache_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        self.world.load().front().affinity().set_indexes(indexes);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lend_copy_cache_indexes(&self, indexes: Arc<dyn CacheIndexes>) {
        self.loads.lock().writer.set_copy_indexes(indexes);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn generations(&self) -> watch::Receiver<u64> {
        self.generations.subscribe()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn drain_keepers(&self) {
        self.world.load().applied().drain_keepers();
    }

    #[cfg(feature = "controller")]
    pub(crate) fn announce_generation(&self, generation: u64) {
        self.generations
            .send_if_modified(|cur| (generation > *cur).then(|| *cur = generation).is_some());
    }

    fn apply_at(
        &self,
        at: Option<Position>,
        spec: AppliedSpec,
        admit: impl FnOnce() -> bool,
        drain: bool,
    ) -> Result<bool, StaleGeneration> {
        let generation = spec.generation();
        let before = {
            // Taken before the lock, so dropped after it: the journal
            // wakes its readers with the membership lock released.
            let _released = self.releasing();
            let workers = self.workers.lock();
            let mut loads = self.loads.lock();
            // Asked after every lock this call waits for; the engine takes the generation only
            // after it and the number's check, since it takes none back.
            if !admit() {
                return Ok(false);
            }
            // Under the workers lock no other apply moves the current generation.
            let standing = self.world.load().spec().generation();
            if generation <= standing {
                return Err(StaleGeneration {
                    standing,
                    offered: generation,
                });
            }
            let writer = &mut loads.writer;
            let (world, before) = writer.apply(spec)?;
            #[cfg(test)]
            seam::turned();
            writer.replaced(self.world.swap(world));
            drop(loads);
            #[cfg(test)]
            seam::swapped();
            let shown = self.world.load();
            #[cfg(feature = "controller")]
            {
                let revs = if shown.applied().keeps_loads() {
                    workers
                        .rows
                        .iter()
                        .map(|(&id, row)| (id, row.revision()))
                        .collect()
                } else {
                    Vec::new()
                };
                Self::tell_members(&workers, |list| {
                    shown.applied().tell_built_new_controller(
                        list,
                        revs,
                        generation,
                        Arc::clone(&self.generations),
                    );
                });
            }
            #[cfg(not(feature = "controller"))]
            Self::tell_members(&workers, |list| shown.applied().tell_built_new(list));
            if let Some(journal) = &self.journal {
                journal.generation(at, generation);
            }
            before
        };
        drop(before);
        #[cfg(feature = "controller")]
        if drain {
            self.drain_keepers();
        }
        #[cfg(not(feature = "controller"))]
        let _ = drain;
        Ok(true)
    }

    /// Taking and dropping it writes the reference count every holder shares, so a decision reads
    /// through [`deciding`](Self::deciding) instead.
    pub fn snapshot(&self) -> Arc<StoreSnapshot> {
        self.world.load_full()
    }

    /// Reads the current snapshot under one load, held until `read` returns: the vetoes, the
    /// generation and its engine ([`StoreSnapshot::spec`]) are of one publication.
    pub fn with_snapshot<R>(&self, read: impl FnOnce(&StoreSnapshot) -> R) -> R {
        let world = self.world.load();
        read(&world)
    }

    /// Runs `decide` on the current world, whose engine and generation
    /// ([`StoreSnapshot::spec`]) come from the same publication as its rows.
    pub fn deciding<R>(&self, decide: impl FnOnce(&StoreSnapshot) -> R) -> R {
        decide(&self.world.load())
    }

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// The caller holds the workers lock.
    fn swap_world(&self, workers: &Workers) {
        let mut loads = self.loads.lock();
        let writer = &mut loads.writer;
        let world = writer.lay(workers.rows.keys().copied());
        writer.replaced(self.world.swap(world));
    }

    fn show_members(&self, write: impl FnOnce(&mut Writer) -> Option<Arc<StoreSnapshot>>) {
        let mut loads = self.loads.lock();
        let world = write(&mut loads.writer);
        self.show(&mut loads.writer, world);
    }

    fn tell_members(workers: &Workers, tell: impl FnOnce(&Membership<'_>)) {
        let mut members: Vec<WorkerId> = workers.rows.keys().copied().collect();
        members.sort_unstable();
        tell(&Membership::Snapshot(&members));
    }

    #[cfg(not(feature = "controller"))]
    fn tell_engine(&self, word: &Membership<'_>) {
        self.world.load().applied().on_membership(word);
    }

    #[cfg(feature = "controller")]
    fn tell_engine_revised(&self, word: &Membership<'_>, rev: RevisionChange) {
        self.world.load().applied().on_membership_revised(word, rev);
    }

    #[cfg(not(feature = "controller"))]
    fn tell_membership(&self, change: MembershipChange) {
        if let Some(change) = change.as_lifecycle() {
            self.tell_engine(&change);
        }
    }

    #[cfg(feature = "controller")]
    fn tell_membership_revised(&self, change: MembershipChange, rev: RevisionChange) {
        if let Some(change) = change.as_lifecycle() {
            self.tell_engine_revised(&change, rev);
        }
    }

    #[cfg(not(feature = "controller"))]
    fn tell_left(&self, id: WorkerId, models: &[String]) {
        if !models.is_empty() {
            self.tell_engine(&Membership::Left { id, models });
        }
    }

    #[cfg(feature = "controller")]
    fn tell_left_revised(&self, id: WorkerId, models: &[String], rev: RevisionChange) {
        if !models.is_empty() {
            self.tell_engine_revised(&Membership::Left { id, models }, rev);
        }
    }

    fn show(&self, writer: &mut Writer, world: Option<Arc<StoreSnapshot>>) {
        if let Some(world) = world {
            writer.replaced(self.world.swap(world));
        }
    }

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

    #[cfg(feature = "controller")]
    pub(crate) fn copies_faults(&self) -> EngineFaults {
        self.world.load().applied().copies_faults()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn shadow_growth(&self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.world.load().front().shadow_growth(last, each);
    }

    /// Under the workers lock, which health writers take first: a racing write finds the row gone
    /// or lands first.
    #[inline(never)]
    fn forget_worker(&self, id: WorkerId) {
        let mut health = self.health.lock();
        health.forget(id);
    }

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

    /// Called with the workers lock released: the walk is as long as the pin table.
    fn forget_gone(&self, ids: &[WorkerId]) {
        if ids.is_empty() {
            return;
        }
        self.world
            .load()
            .each_world(|w| w.spec().engine().pins_forget(ids));
    }

    fn pins_follow(&self, old: WorkerId, new: WorkerId) {
        self.world
            .load()
            .each_world(|w| w.spec().engine().pins_follow(old, new));
    }

    fn pins_absence(&self) -> Duration {
        Duration::from_micros(self.world.load().spec().engine().pins_absence_micros())
    }

    /// How many worlds the store published since it was made.
    pub fn publications(&self) -> u64 {
        self.loads.lock().writer.publications()
    }
}

/// The most keys the store files as gone ([`Workers::gone`]). Past it a removal forgets the key
/// that left first; a snapshot keeps the list and drops the pins of the keys it would add.
pub(super) const GONE_KEYS: usize = 4_096;

struct Gone {
    id: WorkerId,
    left: Instant,
    facts: WorkerFacts,
}

/// `gone` is in no journal and no snapshot: a follower files its own by its own clock.
#[derive(Default)]
struct Workers {
    rows: FxHashMap<WorkerId, Row>,
    #[cfg(feature = "controller")]
    clear_version: (u64, u64),
    by_key: HashMap<String, WorkerId>,
    gone: HashMap<String, Gone>,
    epoch: u64,
    list_epoch: u64,
    #[cfg(feature = "controller")]
    unsynced_term: u64,
    journal: Option<Arc<dyn Journal>>,
}

enum Row {
    Kept(Box<WorkerRow>),
    Handed {
        revision: u64,
        health: (WorkerStatus, bool),
        #[cfg(feature = "controller")]
        first_clear: bool,
    },
}

#[derive(Clone, Copy)]
enum Door {
    Bare,
    Handed,
}

impl Row {
    fn laid(row: WorkerRow, door: Door) -> Self {
        match door {
            Door::Bare => Self::Kept(Box::new(row)),
            Door::Handed => Self::handed(&row),
        }
    }

    fn lay(&mut self, row: WorkerRow, door: Door) {
        match (self, door) {
            (Self::Kept(kept), Door::Bare) => **kept = row,
            (
                Self::Handed {
                    revision, health, ..
                },
                Door::Handed,
            ) => {
                *revision = row.revision;
                *health = (row.status, row.overloaded);
            }
            (entry, _) => *entry = Self::laid(row, door),
        }
    }

    fn handed(row: &WorkerRow) -> Self {
        Self::Handed {
            revision: row.revision,
            health: (row.status, row.overloaded),
            #[cfg(feature = "controller")]
            first_clear: false,
        }
    }

    fn revision(&self) -> u64 {
        match self {
            Self::Kept(row) => row.revision,
            Self::Handed { revision, .. } => *revision,
        }
    }

    fn status(&self) -> WorkerStatus {
        self.health().0
    }

    fn health(&self) -> (WorkerStatus, bool) {
        match self {
            Self::Kept(row) => (row.status, row.overloaded),
            Self::Handed { health, .. } => *health,
        }
    }

    fn set_health(&mut self, (status, overloaded): (WorkerStatus, bool)) {
        // A status change keeps the first clear until a withdrawal commits.
        #[cfg(feature = "controller")]
        if let Self::Handed { first_clear, .. } = self {
            *first_clear &= overloaded;
        }
        match self {
            Self::Kept(row) => (row.status, row.overloaded) = (status, overloaded),
            Self::Handed { health, .. } => *health = (status, overloaded),
        }
    }

    fn kept(&self) -> Option<&WorkerRow> {
        match self {
            Self::Kept(row) => Some(row),
            Self::Handed { .. } => None,
        }
    }

    fn kept_mut(&mut self) -> Option<&mut WorkerRow> {
        match self {
            Self::Kept(row) => Some(row),
            Self::Handed { .. } => None,
        }
    }

    fn into_kept(self) -> Option<WorkerRow> {
        match self {
            Self::Kept(row) => Some(*row),
            Self::Handed { .. } => None,
        }
    }
}

impl Workers {
    fn stands_as(&self, id: WorkerId, before: &WorkerRow) -> bool {
        let held = self.rows.get(&id);
        before.id == id
            && self.by_key.get(&before.facts.key) == Some(&id)
            && held.is_some_and(|held| held.revision() == before.revision)
    }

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

    #[cfg(any(test, feature = "worker-host"))]
    fn guarded(&mut self, id: WorkerId, revision: u64) -> Option<&mut Row> {
        self.rows
            .get_mut(&id)
            .filter(|row| row.revision() == revision)
    }
}

struct Released<'a>(Option<&'a dyn Journal>);

impl Drop for Released<'_> {
    fn drop(&mut self) {
        if let Some(journal) = self.0 {
            journal.released();
        }
    }
}

/// Fields drop in order: the lock, then the journal's release notice, so what the journal wakes
/// finds this write's lock released.
struct Writing<'a> {
    workers: MutexGuard<'a, Workers>,
    at: Option<Position>,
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

fn laid_row<'a>(
    rows: &'a FxHashMap<WorkerId, Row>,
    handed: &FxHashMap<WorkerId, &'a WorkerRow>,
    id: WorkerId,
) -> Option<&'a WorkerRow> {
    let kept = rows.get(&id).and_then(Row::kept);
    kept.or_else(|| handed.get(&id).copied())
}

fn table_models(row: &WorkerRow) -> Arc<[String]> {
    row.facts.models.as_slice().into()
}

impl Writing<'_> {
    fn step(&mut self, list_changed: bool) {
        self.workers.epoch += 1;
        self.workers.list_epoch += u64::from(list_changed);
    }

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

    /// A status and its overload bit take one position. A follower advances
    /// even when both values stand. Neither changes the facts revision.
    fn write_status(
        &mut self,
        id: WorkerId,
        from: WorkerStatus,
        (to, overloaded): (WorkerStatus, bool),
        models: Option<Arc<[String]>>,
    ) -> bool {
        let (at, term) = (self.at, self.term);
        let workers = &mut *self.workers;
        let held = workers.rows.get_mut(&id);
        let Some(held) = held.filter(|held| held.status() == from) else {
            return false;
        };
        if let Some(journal) = &workers.journal {
            let Some(models) = models.or_else(|| held.kept().map(table_models)) else {
                return false;
            };
            let epoch = workers.epoch + 1;
            if !journal.status(at, term, epoch, id, from, to, overloaded, models) {
                return false;
            }
        }
        held.set_health((to, overloaded));
        self.step(from != to);
        true
    }
}

impl MemoryStore {
    fn releasing(&self) -> Released<'_> {
        Released(self.journal.as_deref())
    }

    fn writing_at(&self, at: Option<Position>) -> Writing<'_> {
        self.hold(at, None)
    }

    #[cfg(any(test, feature = "worker-host"))]
    fn writing_under(&self, term: Option<u64>) -> Writing<'_> {
        self.hold(None, term)
    }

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

#[cfg(feature = "worker-host")]
#[derive(Debug)]
pub(crate) struct Told {
    pub(crate) at: Position,
    pub(crate) epoch: u64,
    statuses: FxHashMap<WorkerId, (WorkerStatus, bool)>,
}

#[cfg(feature = "worker-host")]
impl Told {
    #[cfg(test)]
    pub(crate) fn status(&self, id: WorkerId) -> Option<WorkerStatus> {
        self.health(id).map(|(status, _)| status)
    }

    pub(crate) fn health(&self, id: WorkerId) -> Option<(WorkerStatus, bool)> {
        self.statuses.get(&id).copied()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn overloads(self) -> impl Iterator<Item = (WorkerId, bool)> {
        self.statuses.into_iter().map(|(id, (_, veto))| (id, veto))
    }
}

#[cfg(feature = "worker-host")]
impl MemoryStore {
    pub(crate) fn journals(&self) -> bool {
        self.journal.is_some()
    }

    fn position(&self) -> Position {
        self.journal
            .as_ref()
            .map_or_else(Position::default, |journal| journal.head())
    }

    #[cfg(feature = "controller")]
    pub(crate) fn published_health<'a>(
        &self,
        rows: impl IntoIterator<Item = &'a mut WorkerRow>,
        keep_status: impl Fn(&WorkerRow) -> bool,
    ) -> Option<(u64, Position)> {
        let workers = self.workers.lock();
        for row in rows {
            let (status, veto) = workers.rows.get(&row.id)?.health();
            if !keep_status(row) {
                row.status = status;
            }
            row.overloaded = veto;
        }
        Some((workers.epoch, self.position()))
    }

    pub(crate) fn told(&self) -> Told {
        let workers = self.workers.lock();
        let statuses = workers.rows.iter().map(|(id, held)| (*id, held.health()));
        Told {
            at: self.position(),
            epoch: workers.epoch,
            statuses: statuses.collect(),
        }
    }

    pub(crate) fn told_status(&self, id: WorkerId, revision: u64) -> Option<WorkerStatus> {
        self.told_health(id, revision).map(|(status, _)| status)
    }

    pub(crate) fn told_health(&self, id: WorkerId, revision: u64) -> Option<(WorkerStatus, bool)> {
        Some(self.workers.lock().guarded(id, revision)?.health())
    }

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

    pub(crate) fn holds(&self, id: WorkerId) -> bool {
        self.workers.lock().rows.contains_key(&id)
    }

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

    /// `leads` is asked under the membership lock, after any wait for it, so nothing is journaled
    /// behind a fence that closed meanwhile.
    pub(crate) fn follow_objects(
        &self,
        change: MembershipChange,
        mut row: Option<WorkerRow>,
        seen: Option<u64>,
        before: Option<&mut WorkerRow>,
        term: Option<u64>,
        leads: &dyn Fn() -> bool,
    ) -> bool {
        let workers = self.writing_under(term);
        let table = |id: WorkerId| workers.rows.get(&id);
        let over = match change {
            MembershipChange::Registered { .. } => None,
            MembershipChange::Replaced { old, .. } => table(old),
            MembershipChange::Relabelled { id }
            | MembershipChange::Resized { id }
            | MembershipChange::Removed { id } => table(id),
            MembershipChange::StatusChanged { .. } => return false,
        };
        if over.map(Row::revision) != seen || !leads() {
            return false;
        }
        if let (Some(row), Some(over)) = (&mut row, over) {
            if !matches!(change, MembershipChange::Replaced { .. }) {
                (row.status, row.overloaded) = over.health();
            }
        }
        self.decided(workers, Instant::now(), change, row, before, Door::Handed)
    }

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
            return if workers.rows.contains_key(&id) {
                HealthWrite::Stale
            } else {
                HealthWrite::NoRow
            };
        };
        if !(word.leads)() {
            return HealthWrite::Stale;
        }
        let (from, overloaded) = row.health();
        if from == status {
            HealthWrite::Stood(from)
        } else if workers.write_status(id, from, (status, overloaded), models) {
            HealthWrite::Moved { from, to: status }
        } else {
            HealthWrite::Stale
        }
    }

    #[cfg(feature = "controller")]
    fn overload_version(&self, word: LeadWord<'_>) -> (u64, u64) {
        let term = word.term.unwrap_or_else(|| self.led());
        (term, self.world.load().spec().generation())
    }

    #[cfg(feature = "controller")]
    pub(crate) fn overload_told(
        &self,
        id: WorkerId,
        revision: u64,
        reading: Option<bool>,
        word: LeadWord<'_>,
        models: impl FnOnce() -> Arc<[String]>,
    ) -> bool {
        let mut table = self.workers.lock();
        if !(word.leads)() {
            return false;
        }
        if reading == Some(false) {
            let version = self.overload_version(word);
            if table.clear_version != version {
                for row in table.rows.values_mut() {
                    if let Row::Handed { first_clear, .. } = row {
                        *first_clear = false;
                    }
                }
                table.clear_version = version;
            }
        }
        let Some(Row::Handed {
            health: (_, overloaded),
            first_clear,
            ..
        }) = table.guarded(id, revision)
        else {
            return false;
        };
        let veto = reading.unwrap_or(false);
        if veto == *overloaded {
            *first_clear = false;
            return true;
        }
        if reading == Some(false) && !*first_clear {
            *first_clear = true;
            return true;
        }
        // Read model cards outside the membership lock, still under the object's lock.
        drop(table);
        let models = self.journals().then(models);
        let mut workers = self.writing_under(word.term);
        let Some(row) = workers.guarded(id, revision) else {
            return false;
        };
        let (status, published) = row.health();
        (word.leads)()
            && (published == veto || workers.write_status(id, status, (status, veto), models))
    }
}

/// A holder of worker objects reads a row under its turn (`Objects::read_row`), so code inside that
/// turn, the journal's calls in a write or a cut included, reads none: it would never return.
impl MemoryStore {
    /// The epoch of the last write.
    pub fn epoch(&self) -> u64 {
        self.workers.lock().epoch
    }

    #[cfg(feature = "controller")]
    pub(crate) fn list_epoch(&self) -> u64 {
        self.workers.lock().list_epoch
    }

    /// The reader is asked under a turn of the lease files or no store lock; it must step no count
    /// and take no door's turn, no spec lock, no object's mutation lock and no store lock.
    #[must_use = "the first reader stays: one the store did not keep is never asked"]
    pub fn counted_by(
        &self,
        reader: impl Fn(WorkerId) -> Option<Arc<dyn HostCount>> + Send + Sync + 'static,
    ) -> bool {
        self.counted.set(Box::new(reader)).is_ok()
    }
}

#[derive(Default)]
struct HealthTables {
    vetoes: FxHashMap<(GatewayId, WorkerId), Instant>,
}

impl HealthTables {
    fn forget(&mut self, id: WorkerId) {
        self.vetoes.retain(|(_, worker), _| *worker != id);
    }

    fn forget_gateways(&mut self, gone: &[GatewayId]) {
        self.vetoes
            .retain(|(owner, _), _| gone.binary_search(owner).is_err());
    }
}

impl MemoryStore {
    /// Sets a gateway's veto on a worker until `until`, or clears it on `None`; a veto on a worker
    /// the store does not list is dropped.
    pub fn gateway_veto(&self, gateway: GatewayId, id: WorkerId, until: Option<Instant>) {
        match until {
            Some(until) => {
                // Under the workers lock, taken before the health lock by every writer: a veto
                // landing after the worker's removal would re-create its entry for good.
                let workers = self.workers.lock();
                if !workers.rows.contains_key(&id) {
                    return;
                }
                let mut health = self.health.lock();
                health.vetoes.insert((gateway, id), until);
                self.show_veto(gateway, id, Some(until), Some(until));
            }
            None => {
                let mut health = self.health.lock();
                health.vetoes.remove(&(gateway, id));
                self.show_veto(gateway, id, None, None);
            }
        }
    }

    /// [`gateway_veto`](Self::gateway_veto) checked against the caller's note under one lock hold:
    /// where the note says a veto `stands` but it has lapsed, it writes nothing and answers `Left`.
    pub fn gateway_veto_noted(
        &self,
        gateway: GatewayId,
        id: WorkerId,
        until: Option<Instant>,
        hold: Option<Instant>,
        stands: bool,
        now: Instant,
    ) -> VetoWrite {
        // The workers lock first, held to the end: a row leaves and comes back under it, so the
        // note's check and the write read one membership.
        let workers = self.workers.lock();
        let mut health = self.health.lock();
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

struct Loads {
    writer: Writer,
}

struct Leases {
    term: u64,
    records: FxHashMap<Key, Held>,
    decodes: Decodes,
    minted: Minted,
    due: VecDeque<(Instant, Key)>,
    next_due: Arc<NextDue>,
    remembered: Remembered,
    #[cfg(feature = "controller")]
    in_flight: FxHashMap<GatewayId, u32>,
}

#[cfg(feature = "controller")]
const GATEWAYS_LAID: usize = 64;

/// Microseconds from the store's origin plus one: zero where the sweep found nothing due, one for a
/// new unread first entry, else the instant the sweep last showed; Relaxed, as every store is made
/// under the file's turn.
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

    fn ask(&self) {
        self.at.store(1, Relaxed);
    }

    fn set(&self, at: Option<Instant>) {
        self.at.store(at.map_or(0, |at| self.word(at)), Relaxed);
    }

    fn reached(&self, now: Instant) -> bool {
        let at = self.at.load(Relaxed);
        at != 0 && at <= self.word(now)
    }
}

type Key = (GatewayId, LeaseId);

pub(crate) const ABANDONED: usize = 2;

const DUE_STEPS: usize = 4;

struct Held {
    record: LeaseRecord,
    /// `None` for a lease on a worker that was no member when written or moved ([`Counts::of`]),
    /// booking no count a decision reads; also for a pair's prefill side that ended.
    booked: Option<Count>,
    decode: u32,
    keyed: bool,
    /// Filed again behind a repeat's end.
    again: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DueEnded {
    /// Ordinary on-file pair: no ended partner tracked in `remembered`.
    No,
    /// Ended side is in `remembered` (`order`/`repeats`); last live `end_side` drops the
    /// record and updates `remembered` via `left_due`.
    Remembered,
    /// `Kind::Held` for a `Hello` dispatch (skips aging sweeps; `get` still checks age);
    /// `released(None)` forgets it and last live `end_side` demotes it via `keep_held`.
    #[cfg(feature = "controller")]
    Held,
    /// `Kind::Held` for a waiting `Hello` (`waits` stays true until `settle_relisted`);
    /// non-abandon `end_side` keeps a zero-live record until deadline, `released`, or drop.
    #[cfg(feature = "controller")]
    Relisted,
}

struct FiledDecode {
    side: DecodeSide,
    booked: Option<Count>,
    filed_chosen: bool,
    issues: u8,
    taken: u8,
    own_deadline: bool,
    encode_out: bool,
    due_ended: DueEnded,
    canary: bool,
    named: bool,
    /// `0` is none, and its decode call takes no worker.
    prefill_row: u64,
    held_tokens: u32,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(feature = "controller"),
    expect(dead_code, reason = "the served door alone undoes an issue")
)]
pub(crate) struct DecodeIssue(u8);

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Listed {
    Laid,
    OnFile,
    Sent([Option<u8>; 2], [u32; 2]),
    Refused,
}

#[cfg(feature = "controller")]
type Replaced = (DecodeSide, Instant);

#[cfg(feature = "controller")]
pub(crate) struct HeldPair {
    pub(crate) prefill: WorkerId,
    pub(crate) decode: Option<(WorkerId, u16)>,
    /// That decision's claim for the decode side: its key and the worker (`WorkerId(0)`: none).
    pub(crate) claimed: (Session, WorkerId),
    pub(crate) issued_micros: u64,
    pub(crate) untold: bool,
    pub(crate) canary: bool,
    pub(crate) named: bool,
    pub(crate) prefill_row: u64,
    pub(crate) held_tokens: u32,
}

pub(crate) type FirstSaid = (bool, u64, u32, bool);

pub(crate) const UNSAID: FirstSaid = (false, 0, 0, false);

impl FiledDecode {
    fn laid(side: DecodeSide, booked: Option<Count>, said: FirstSaid) -> Self {
        let booked = booked.filter(|_| side.state.is_live());
        let filed_chosen = side.state.is_chosen();
        let (canary, prefill_row, held_tokens, named) = said;
        Self {
            side,
            booked,
            filed_chosen,
            issues: 0,
            taken: 0,
            own_deadline: false,
            encode_out: false,
            due_ended: DueEnded::No,
            canary,
            named,
            prefill_row,
            held_tokens,
        }
    }

    const fn said(&self) -> FirstSaid {
        (self.canary, self.prefill_row, self.held_tokens, self.named)
    }

    #[cfg(feature = "controller")]
    fn taken_decode(&self) -> Option<(WorkerId, u16)> {
        self.side.target_at(self.taken)
    }

    #[cfg(feature = "controller")]
    const fn claimed(&self) -> (Session, WorkerId) {
        match self.side.session_verdict {
            SessionVerdict::Claimed(worker) => (self.side.session, worker),
            _ => (self.side.session, WorkerId(0)),
        }
    }
}

#[derive(Default)]
struct Decodes {
    places: Vec<Option<(Key, FiledDecode)>>,
    free: Vec<u32>,
    #[cfg(feature = "controller")]
    replaced: Vec<Option<(Key, Replaced)>>,
}

impl Decodes {
    fn lay(&mut self, key: Key, decode: FiledDecode) -> u32 {
        self.put(key, decode)
    }

    #[inline(always)]
    fn put(&mut self, key: Key, decode: FiledDecode) -> u32 {
        let laid = Some((key, decode));
        if let Some(at) = self.free.pop() {
            if let Some(place) = self.places.get_mut(at as usize) {
                *place = laid;
            }
            return at;
        }
        // A slot past `u32::MAX` is named `u32::MAX`, which reads as no side under this key.
        let at = u32::try_from(self.places.len()).unwrap_or(u32::MAX);
        self.places.push(laid);
        at
    }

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

    fn take(&mut self, at: u32, key: &Key) -> Option<FiledDecode> {
        let place = self.places.get_mut(at as usize)?;
        let (_, decode) = place.take_if(|(owner, _)| *owner == *key)?;
        self.free.push(at);
        Some(decode)
    }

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

    #[cfg(feature = "controller")]
    fn keeps_any(&self) -> bool {
        !self.replaced.is_empty()
    }

    #[cfg(feature = "controller")]
    fn replaced_side(&self, at: u32, key: &Key) -> Option<DecodeSide> {
        let issued = self.get(at, key)?;
        let kept = self.replaced.get(at as usize)?.as_ref();
        let (_, (first, _)) = kept.filter(|(owner, _)| owner == key)?;
        (issued.issues != 0 && issued.side.state.is_live()).then_some(*first)
    }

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

type Paired = Option<(DecodeSide, Option<Count>)>;

fn waits(found: &Sides, side: Side) -> bool {
    let side = found.side(side);
    side.is_some_and(|(_, state)| state.is_issued())
}

fn takes_dispatch(found: &Sides, side: Side) -> bool {
    waits(found, side)
        || (side == Side::Decode && found.decode.is_some_and(|decode| decode.state.is_chosen()))
}

#[cfg(feature = "controller")]
fn elapsed(page: &Sides, found: &Sides) -> [u32; 2] {
    let a = page.record.lease.issued_micros;
    let b = found.record.lease.issued_micros;
    let since = u32::try_from(a.saturating_sub(b)).unwrap_or(u32::MAX);
    let chosen = found.decode.is_some_and(|d| d.state.is_chosen());
    [since, if chosen { 0 } else { since }]
}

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

fn left_whole(found: Sides) -> Sides {
    Sides {
        record: left(found.record),
        decode: found.decode.map(|decode| DecodeSide {
            state: state_after_deadline(decode.state),
            ..decode
        }),
    }
}

fn left(mut record: LeaseRecord) -> LeaseRecord {
    record.state = state_after_deadline(record.state);
    record
}

fn state_after_deadline(state: LeaseState) -> LeaseState {
    if state.is_issued() {
        LeaseState::Released(ReleaseReason::Abandoned)
    } else {
        state
    }
}

type Count = Arc<dyn HostCount>;

type CountOf = Box<dyn Fn(WorkerId) -> Option<Count> + Send + Sync>;

fn book(count: &dyn HostCount, session: Session) {
    count.booked();
    if !session.is_none() {
        count.session_booked(session);
    }
}

fn free(count: &dyn HostCount, session: Session) {
    count.freed();
    if !session.is_none() {
        count.session_freed(session);
    }
}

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

fn book_decode(decode: &FiledDecode, counts: bool) {
    if let Some(booked) = &decode.booked {
        book(booked.as_ref(), keyed_decode(counts, &decode.side));
    }
}

/// `to` is booked before the old count is freed, so a reader of the old worker and then the new one
/// counts the request on one of the two or on both.
fn rebook(booked: &mut Option<Count>, to: Option<Count>, session: Session) {
    if let Some(to) = &to {
        book(to.as_ref(), session);
    }
    if let Some(first) = mem::replace(booked, to) {
        free(first.as_ref(), session);
    }
}

fn keyed(counts: bool, record: &LeaseRecord) -> Session {
    let stands = counts && (record.decode.is_none() || record.state.is_live());
    if stands {
        record.lease.session
    } else {
        Session::NONE
    }
}

fn keyed_decode(counts: bool, decode: &DecodeSide) -> Session {
    let stands = counts && decode.state.is_live();
    if stands {
        decode.session
    } else {
        Session::NONE
    }
}

impl Leases {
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

    #[cfg(feature = "controller")]
    #[inline(always)]
    fn flown(&mut self, gateway: GatewayId, was: bool, is: bool) {
        if was != is {
            self.turned(gateway, is);
        }
    }

    #[cfg(not(feature = "controller"))]
    #[inline(always)]
    #[expect(
        clippy::unused_self,
        reason = "the twin of the controller's body: every door calls one name"
    )]
    fn flown(&mut self, _gateway: GatewayId, _was: bool, _is: bool) {}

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

    /// The term in bits 32 to 62 over a counter starting at 1 per term; `None` for a term past 31
    /// bits or a spent counter.
    fn mint(&mut self, blocks: &Blocks, file: u8) -> Option<LeaseId> {
        let term = self.term;
        if term >= 1 << 31 {
            return None;
        }
        let counter = self.minted.mint(blocks, term, file)?;
        Some(LeaseId(term << LeaseId::MINTED_UNDER | u64::from(counter)))
    }

    fn file(&mut self, key: Key, record: LeaseRecord, booked: Option<Count>, pair: Paired) {
        self.remembered.forget(&key);
        self.file_as(key, record, booked, pair, true, UNSAID);
    }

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
        let decoding = side.as_ref().is_some_and(|side| side.side.state.is_live());
        let flies = record.state.is_live() || decoding;
        let decode = side.map_or(0, |side| self.decodes.put(key, side));
        let held = Held {
            record,
            booked,
            decode,
            keyed,
            again: false,
        };
        self.records.insert(key, held);
        self.flown(key.0, false, flies);
    }

    fn queue_laid(&mut self, key: Key, record: &LeaseRecord, decode: Option<&DecodeSide>) {
        let issued = record.state.is_issued() || decode.is_some_and(|side| side.state.is_issued());
        if issued {
            self.queue(record.dispatch_deadline, key);
        }
    }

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

    #[cfg(feature = "controller")]
    fn replaced_decode(&self, key: &Key) -> Option<DecodeSide> {
        if !self.decodes.keeps_any() {
            return None;
        }
        let at = self.records.get(key)?.decode;
        self.decodes.replaced_side(at, key)
    }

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
        self.flown(key.0, was, flies);
        Some(found)
    }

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
        #[cfg(feature = "controller")]
        decode.picked.set_issued_after(held.record.issued_at, now);
        let laid = FiledDecode {
            side: decode,
            booked,
            issues: count,
            ..*found
        };
        held.record.dispatch_deadline = now + DISPATCH_TTL;
        let (record, keyed) = (held.record, held.keyed);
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

    fn end(&mut self, key: &Key) -> Option<LeaseRecord> {
        self.leave(key, |held, _| held.record)
    }

    #[inline(always)]
    fn taken(&mut self, key: &Key) -> Option<Sides> {
        self.leave(key, |held, decode| {
            let record = held.record;
            Sides { record, decode }
        })
    }

    #[inline(always)]
    fn leave<T>(
        &mut self,
        key: &Key,
        shape: impl FnOnce(Held, Option<DecodeSide>) -> T,
    ) -> Option<T> {
        let held = self.records.remove(key)?;
        Some(self.gone(held, key, shape))
    }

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
        let decoding = decode.as_ref().is_some_and(|side| side.state.is_live());
        self.flown(key.0, held.record.state.is_live() || decoding, false);
        shape(held, decode)
    }

    #[inline(never)]
    fn unpaired(&mut self, at: u32, key: &Key, counts: bool) -> Option<DecodeSide> {
        let decode = self.decodes.take(at, key)?;
        if let Some(booked) = &decode.booked {
            free(booked.as_ref(), keyed_decode(counts, &decode.side));
        }
        Some(decode.side)
    }

    fn sides(&self, key: &Key, held: &Held) -> Sides {
        let record = held.record;
        let decode = if record.decode.is_some() {
            (self.decodes.get(held.decode, key)).map(|decode| decode.side)
        } else {
            None
        };
        Sides { record, decode }
    }

    fn waits(&self, key: &Key, held: &Held) -> bool {
        let issued = |state: LeaseState| state.is_issued();
        let decode = || self.decodes.get(held.decode, key);
        #[cfg(feature = "controller")]
        let d_waits = |d: &FiledDecode| issued(d.side.state) || d.due_ended == DueEnded::Relisted;
        #[cfg(not(feature = "controller"))]
        let d_waits = |d: &FiledDecode| issued(d.side.state);
        issued(held.record.state) || (held.record.decode.is_some() && decode().is_some_and(d_waits))
    }

    fn is_live(&self, key: &Key, held: &Held) -> bool {
        let decode = || self.decodes.get(held.decode, key);
        held.record.state.is_live()
            || (held.record.decode.is_some()
                && decode().is_some_and(|decode| decode.side.state.is_live()))
    }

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
        let Some((target, _)) = held.record.target_at(dispatch.target_index) else {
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

    #[cold]
    #[inline(never)]
    fn filed_again(
        &mut self,
        counts: Counts<'_>,
        key: &Key,
        dispatch: Dispatch,
        at: Instant,
        store: Option<(&MemoryStore, &mut turn::OneLoad)>,
    ) -> Option<Sides> {
        let found = self.remembered.get(key, at)?.sides;
        if self.records.contains_key(key) {
            return self.taken_up(counts, key, found, dispatch, at);
        }
        let sent = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
        if sent(found.record.state) || found.decode.is_some_and(|side| sent(side.state)) {
            self.remembered.forget(key);
            return None;
        }
        let matches = match found.decode {
            Some(decode) => match dispatch.side {
                Side::Prefill => found.record.state.is_issued(),
                Side::Decode => decode.state.is_issued() || decode.state.is_chosen(),
                Side::Single | Side::Encode => false,
            },
            None => true,
        };
        if !matches {
            return None;
        }
        found.target_of(dispatch.side, dispatch.target_index)?;
        #[cfg(feature = "controller")]
        let offer = self.remembered.take_offer(key);
        let kept = self.remembered.take(key)?;
        let mut record = found.record;
        record.dispatch_deadline = at + DISPATCH_TTL;
        #[cfg(feature = "controller")]
        {
            record.picked = record.picked.counting_issue(false);
        }
        let pair = found.decode.map(|side| {
            #[cfg(feature = "controller")]
            let side = side.replayed(dispatch.side, dispatch.target_index, record.issued_at, at);
            (side, counts.of_side(&side))
        });
        let booked = counts.of(record.target);
        let said = kept.said();
        self.file_as(*key, record, booked, pair, kept.keyed, said);
        if let Some(held) = self.records.get_mut(key) {
            held.again = kept.again();
        }
        self.dispatched(counts, key, dispatch, at)?;
        #[cfg(feature = "controller")]
        if let (Some(offer), Some((store, one))) = (offer, store) {
            let ended = found.decode.and_then(|decode| match dispatch.side {
                // The prefill holds no part on the listing until its own dispatch, if one comes.
                Side::Decode => Some(Side::Prefill),
                _ => (!(decode.state.is_issued() && !decode.untold)).then_some(Side::Decode),
            });
            store.offer_admitted(one.world(store), &found.record, |on| {
                on.restore_offer(found.record.lease.id.0, offer, ended);
            });
        }
        #[cfg(not(feature = "controller"))]
        let _ = store;
        Some(left_whole(found))
    }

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
        if decode.due_ended == DueEnded::No {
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
        let was = held.record.state.is_live() || decode.side.state.is_live();
        decode.due_ended = DueEnded::No;
        if side == Side::Prefill {
            held.record.state = LeaseState::ISSUED;
            held.booked = counts.of(held.record.target);
            if let Some(booked) = &held.booked {
                book(booked.as_ref(), keyed(held.keyed, &held.record));
            }
        } else {
            decode.side.state = LeaseState::ISSUED;
            #[cfg(feature = "controller")]
            {
                decode.side = decode.side.replayed(
                    dispatch.side,
                    dispatch.target_index,
                    held.record.issued_at,
                    at,
                );
            }
            decode.booked = counts.of(decode.side.target);
            book_decode(decode, held.keyed);
        }
        if !was {
            self.flown(key.0, false, true);
        }
        self.remembered.forget(key);
        self.dispatched(counts, key, dispatch, at)?;
        Some(stood)
    }

    #[cfg(feature = "controller")]
    fn due_side(&mut self, key: &Key, now: Instant) -> Option<Side> {
        let place = self.records.get(key)?.decode;
        if self.decodes.get(place, key)?.due_ended == DueEnded::No {
            return None;
        }
        let kept = self.remembered.get(key, now)?.sides;
        Some(if kept.record.state.is_issued() {
            Side::Prefill
        } else {
            Side::Decode
        })
    }

    /// Prepares an on-file lease for a `Hello` page: clears an omitted `due_ended` prefill (and
    /// drops it if zero-live); for a repeat-refiled lease, clears `again` unless a waiting side is
    /// listed sent, refreshes an unsent waiting side's deadline, holds a `due_ended` side
    /// (`Relisted`, no remembered place, when waiting), or ends an unsent decode (`Some` if `acts`
    /// and prefill is not live).
    #[cfg(feature = "controller")]
    fn relisted(
        &mut self,
        key: &Key,
        page: &Sides,
        sent: [bool; 2],
        at: (bool, Instant),
    ) -> Option<Sides> {
        let ((acts, now), held) = (at, self.records.get(key)?);
        let (again, old_due) = (held.again, held.record.dispatch_deadline);
        let (keyed, decode_at) = (held.keyed, held.decode);
        let on = self.decodes.get(decode_at, key);
        let due_ended = on.is_some_and(|on| on.due_ended != DueEnded::No);
        if !again && !due_ended {
            return None;
        }
        let current = self.sides(key, held);
        listed_places(&current, page)?;
        let omitted_prefill = page.decode.is_some() && !page.record.state.is_issued();
        let deadline = now + DISPATCH_TTL;
        if due_ended {
            let prefill_ended =
                current.record.state == LeaseState::Released(ReleaseReason::Abandoned);
            if omitted_prefill && prefill_ended {
                self.records.get_mut(key)?.again = false;
                self.decodes.get_mut(decode_at, key)?.due_ended = DueEnded::No;
                self.remembered.forget(key);
                let dead = !current.decode.is_some_and(|s| s.state.is_live());
                return dead.then(|| self.taken(key)).flatten();
            }
            if !again {
                return None;
            }
            let (mut sides, sent_side) = (current, if prefill_ended { sent[0] } else { sent[1] });
            if prefill_ended {
                sides.record.state = LeaseState::ISSUED;
            } else if let Some(side) = &mut sides.decode {
                side.state = LeaseState::ISSUED;
            }
            let held = self.records.get_mut(key)?;
            held.again = false;
            let on = self.decodes.get_mut(decode_at, key)?;
            self.remembered.hold(*key, sides, keyed, on.said(), now);
            if !sent_side {
                on.due_ended = DueEnded::Relisted;
                held.record.dispatch_deadline = deadline;
                self.queue(deadline, *key);
            }
            return None;
        }
        let waits_own = current.record.state.is_issued();
        let waits_decode = current.decode.is_some_and(|side| side.state.is_issued());
        let sent_waiting = (waits_own && sent[0]) || (waits_decode && sent[1]);
        let held = self.records.get_mut(key)?;
        if !sent_waiting {
            held.again = false;
            if waits_own || waits_decode {
                let mut next = deadline;
                if omitted_prefill && waits_decode && !sent[1] {
                    if acts && !current.record.state.is_live() {
                        return self.abandon_due(key, false, now);
                    }
                    if let Some(on) = self.decodes.get_mut(decode_at, key) {
                        on.own_deadline = true;
                    }
                    next = now;
                }
                if let Some(at) = (next == old_due)
                    .then(|| {
                        self.due
                            .iter()
                            .rposition(|&(t, k)| t == old_due && k == *key)
                    })
                    .flatten()
                {
                    self.due.remove(at);
                }
                held.record.dispatch_deadline = next;
                self.queue(next, *key);
            }
        }
        None
    }

    #[cfg(feature = "controller")]
    fn settle_relisted(&mut self, key: &Key, again: bool, now: Instant) -> Option<Sides> {
        let held = self.records.get(key)?;
        let (live, found) = (self.is_live(key, held), self.sides(key, held));
        let decode = self
            .decodes
            .get_mut(held.decode, key)
            .filter(|d| d.due_ended == DueEnded::Relisted)?;
        decode.due_ended = DueEnded::Remembered;
        if !live {
            self.taken(key);
        }
        if self.remembered.keep_held(*key, again, Some(now)) {
            self.next_due.ask();
        }
        Some(found)
    }

    #[cold]
    #[inline(never)]
    fn left_due(&mut self, key: &Key, side: Side, ended: LeaseState) {
        if ended == LeaseState::Released(ReleaseReason::Abandoned) {
            self.remembered.forget(key);
        } else {
            self.remembered.settle(key, side, ended);
        }
    }

    #[cold]
    #[inline(never)]
    fn forgotten(&mut self, key: &Key) {
        self.remembered.forget(key);
    }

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
                if decode.side.target_at(dispatch.target_index).is_some() {
                    decode.taken = dispatch.target_index;
                } else {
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
                    #[cfg(feature = "controller")]
                    side.untaken_at(dispatch.target_index);
                }
            }
            Side::Decode if decode.side.state.is_chosen() => {
                let side = &mut decode.side;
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
            Side::Encode if held.record.state.is_issued() => decode.encode_out = true,
            _ => {}
        }
    }

    #[inline(always)]
    fn released(&mut self, key: &Key, side: Option<Side>, reason: ReleaseReason) -> Option<Sides> {
        match side {
            Some(side) => self.end_side(key, side, LeaseState::Released(reason)),
            None => {
                #[cfg(feature = "controller")]
                if let Some(h) = self.records.get(key) {
                    let due = self.decodes.get(h.decode, key).map(|d| d.due_ended);
                    if matches!(due, Some(DueEnded::Held | DueEnded::Relisted)) {
                        self.forgotten(key);
                    }
                }
                self.taken(key)
            }
        }
    }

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
            if decode.due_ended != DueEnded::No {
                decode.due_ended = DueEnded::No;
                if !was {
                    let held = entry.remove();
                    self.gone(held, key, |_, _| ());
                }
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
            #[cfg(feature = "controller")]
            if due == DueEnded::Relisted && ended != LeaseState::Released(ReleaseReason::Abandoned)
            {
                self.remembered.settle(key, side, ended);
                self.flown(key.0, was, false);
                return Some(found);
            }
            let held = entry.remove();
            self.gone(held, key, |_, _| ());
            if due != DueEnded::No {
                self.left_due(key, side, ended);
                #[cfg(feature = "controller")]
                if due == DueEnded::Held && self.remembered.keep_held(*key, false, None) {
                    self.next_due.ask();
                }
            }
        }
        self.flown(key.0, was, flies);
        Some(found)
    }

    /// Deadlines arrive rising, except from two deciders whose clock reads are a moment apart and
    /// for a record written with its own deadline: those are placed by a search.
    fn queue(&mut self, deadline: Instant, key: Key) {
        let first = if self.due.back().is_none_or(|&(last, _)| last <= deadline) {
            self.due.push_back((deadline, key));
            self.due.len() == 1
        } else {
            let at = self.due.partition_point(|&(due, _)| due <= deadline);
            self.due.insert(at, (deadline, key));
            at == 0
        };
        if first {
            self.next_due.ask();
        }
    }

    fn show_due(&self) {
        let due = self.due.front().map(|&(due, _)| due);
        let aged = self.remembered.first_leaves();
        let next = match (due, aged) {
            (Some(due), Some(aged)) => Some(due.min(aged)),
            (due, aged) => due.or(aged),
        };
        self.next_due.set(next);
    }

    fn collect_for_release(&mut self, keys: &mut Vec<Key>) {
        self.due.clear();
        self.remembered.clear();
        self.next_due.set(None);
        keys.extend(self.records.keys().copied());
    }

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
            if waits {
                #[cfg(feature = "controller")]
                if self.settle_relisted(&key, false, now).is_some() {
                    continue;
                }
                if !self.waits_on(&key, now) {
                    return self.abandon_due(&key, false, now);
                }
            }
        }
        None
    }

    #[cold]
    fn abandon_due(&mut self, key: &Key, again: bool, now: Instant) -> Option<Sides> {
        let held = self.records.get(key);
        let keyed = held.is_some_and(|held| held.keyed);
        let again = again || held.is_some_and(|held| held.again);
        // A pair's first-decision values sit beside its decode side, and
        // the end hands back only the sides: read them before the end.
        let said = held
            .and_then(|held| self.decodes.get(held.decode, key))
            .map_or(UNSAID, FiledDecode::said);
        let found = self.abandon(key)?;
        let abandoned = |state: LeaseState| state == LeaseState::Released(ReleaseReason::Abandoned);
        if abandoned(found.record.state) || found.decode.is_some_and(|side| abandoned(side.state)) {
            return Some(found);
        }
        if let Some(at) = self.records.get(key).map(|held| held.decode) {
            let Some(decode) = self.decodes.get_mut(at, key) else {
                return Some(found);
            };
            decode.due_ended = DueEnded::Remembered;
        }
        let ends = (keyed, again);
        if self.remembered.keep_as(*key, found, ends, said, now) {
            self.next_due.ask();
        }
        Some(found)
    }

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

    #[cfg(feature = "controller")]
    fn end_asked_again(&mut self, gateway: GatewayId, request: u64, now: Instant) -> Option<Sides> {
        let waits = |key: &Key| {
            key.0 == gateway
                && self
                    .records
                    .get(key)
                    .filter(|h| !h.record.picked.is_mirror())
                    .is_some_and(|held| {
                        // One filed again was sent in part, and its other side can still be sent.
                        held.record.request == request && !held.again && self.waits(key, held)
                    })
        };
        let key = self.due.iter().map(|&(_, key)| key).find(waits)?;
        if let Some(found) = self.settle_relisted(&key, true, now) {
            return Some(found);
        }
        self.abandon_due(&key, true, now)
    }
}

fn marked(record: &mut LeaseRecord, booked: Option<Count>, pair: &Paired) -> Option<Count> {
    record.decode = pair.as_ref().map(|_| DecodeMark);
    booked.filter(|_| pair.is_none() || record.state.is_live())
}

impl MemoryStore {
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

    pub(crate) fn issue_decided_decode(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
        decode: DecodeSide,
        now: Instant,
        issued: impl FnOnce(&crate::tracking::Lease),
    ) -> Result<(crate::tracking::Lease, DecodeIssue), DecodeRefused> {
        let booked = self.counts().of(decode.target);
        let mut leases = self.turn_of(self.file_of(lease));
        let (lease, issue) = leases.issue_decode((gateway, lease), decode, booked, now)?;
        issued(&lease);
        Ok((lease, issue))
    }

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

    #[cfg(feature = "controller")]
    pub(crate) fn held_pair(
        &self,
        gateway: GatewayId,
        lease: LeaseId,
    ) -> Result<HeldPair, DecodeRefused> {
        self.turn_of(self.file_of(lease))
            .chosen_decode(&(gateway, lease))
            .map(|(held, decode)| HeldPair {
                prefill: held.record.target,
                decode: decode.taken_decode(),
                claimed: decode.claimed(),
                issued_micros: held.record.lease.issued_micros,
                untold: decode.side.untold,
                canary: decode.canary,
                named: decode.named,
                prefill_row: decode.prefill_row,
                held_tokens: decode.held_tokens,
            })
    }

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

    #[inline(always)]
    fn issue_minted(
        &self,
        mut record: LeaseRecord,
        pair: Option<(DecodeSide, FirstSaid)>,
        keyed: bool,
        issued: impl Fn(&crate::tracking::Lease),
    ) -> Result<crate::tracking::Lease, LeaseRefused> {
        use std::collections::hash_map::Entry;

        let counts = self.counts();
        let booked = counts.of(record.target);
        let said = pair.map_or(UNSAID, |(_, said)| said);
        let pair = pair.map(|(side, _)| side);
        let told = pair;
        let pair: Paired = pair.map(|side| (side, counts.of_side(&side)));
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
                book_laid(&record, booked.as_deref(), side.as_ref(), keyed);
                let decode = side.map_or(0, |side| on_file.decodes.lay(key, side));
                entry.insert(Held {
                    record,
                    booked,
                    decode,
                    keyed,
                    again: false,
                });
                break key;
            }
        };
        leases.queue_laid(key, &record, told.as_ref());
        let decoding = told.as_ref().is_some_and(|side| side.state.is_live());
        leases.flown(key.0, false, record.state.is_live() || decoding);
        // Written and notified under one hold of the turn, so the lease is notified issued before
        // anyone can end it.
        issued(&record.lease);
        if let Some(side) = told.filter(|side| side.state.is_issued()) {
            issued(&side.lease(&record.lease));
        }
        let (now, mut steps) = (record.issued_at, DUE_STEPS);
        let mut one = turn::OneLoad::default();
        for _ in 0..if acts { ABANDONED } else { 0 } {
            let Some(found) = leases.end_due(now, &mut steps) else {
                break;
            };
            #[cfg(feature = "controller")]
            self.remember_offer(&mut leases, one.world(self), &found);
            self.tell_abandoned(at, one.world(self), &found);
        }
        Ok(record.lease)
    }

    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn asked_again(&self, gateway: GatewayId, request: u64, now: Instant) -> bool {
        let at = self.acting();
        let mut leases = self.files[at].take();
        if !self.applied(at, &mut leases) {
            return false;
        }
        #[cfg(test)]
        seam::turned();
        let Some(found) = leases.end_asked_again(gateway, request, now) else {
            return false;
        };
        let mut one = turn::OneLoad::default();
        self.remember_offer(&mut leases, one.world(self), &found);
        self.tell_abandoned(at, one.world(self), &found);
        true
    }

    #[cfg(feature = "controller")]
    #[cold]
    fn offer_admitted(&self, world: &StoreSnapshot, rec: &LeaseRecord, f: impl FnOnce(&Admitted)) {
        if !rec.picked.booked() || self.notifier.get().is_none() {
            return;
        }
        let fresh = (!world.front().still_in_force()).then(|| self.world.load());
        let world = fresh.as_deref().map_or(world, Arc::as_ref);
        if world.front().still_in_force() && world.spec().generation() == rec.lease.generation {
            if let Some(on) = world.spec().engine().admitted().filter(|a| a.puts_out()) {
                f(on);
            }
        }
    }

    #[cfg(feature = "controller")]
    fn remember_offer(&self, leases: &mut Leases, world: &StoreSnapshot, found: &Sides) {
        let id = found.record.lease.id;
        let key = (found.record.gateway, id);
        if !leases.records.contains_key(&key) && leases.remembered.contains(&key) {
            self.offer_admitted(world, &found.record, |on| {
                if let Some(offer) = on.kept_offer(id.0) {
                    leases.remembered.keep_offer(key, offer);
                }
            });
        }
    }

    fn tell_abandoned(&self, at: usize, world: &StoreSnapshot, found: &Sides) {
        let abandoned = |side| Said::Released(side, ReleaseReason::Abandoned);
        if found.decode.is_none() {
            let (record, decode) = (left(found.record), None);
            return self.tell(at, world, &Sides { record, decode }, abandoned(None));
        }
        // Advance prefill before telling decode so decode sees prefill ended
        // and drops the pair's preemption offer instead of leaving it behind.
        let mut told = *found;
        if waits(&told, Side::Prefill) {
            self.tell(at, world, &told, abandoned(Some(Side::Prefill)));
            told.record = left(told.record);
        }
        if waits(&told, Side::Decode) {
            self.tell(at, world, &told, abandoned(Some(Side::Decode)));
        }
    }
}

impl MemoryStore {
    /// Panics where a lease is on file: its file would go and its booked count stay booked for
    /// good.
    #[must_use]
    pub fn with_decision_slots(mut self, deciders: usize) -> Self {
        let empty = self.files.iter().all(|file| file.take().records.is_empty());
        assert!(empty, "a store's files are laid before a lease is filed");
        let term = self.files[0].take().term;
        let files = turn::Files::of(deciders, &self.files, || Leases::empty(term, self.origin));
        self.files = SyncBox::new(files);
        self
    }

    /// How many lease files the store holds: one per decision slot.
    #[must_use]
    pub fn decision_slots(&self) -> usize {
        self.files.len()
    }

    fn raise(&self, term: u64, rose: impl FnOnce()) {
        if term <= self.files[0].take().term {
            return;
        }
        let mut turns = self.every_turn();
        if self.rise(&mut turns, term) {
            rose();
        }
    }

    /// Taken in file order with nothing applied; only a term rise, a followed term start and a
    /// restore hold two turns.
    fn every_turn(&self) -> Vec<turn::Turn<'_>> {
        self.files.iter().map(turn::File::take).collect()
    }

    fn rise(&self, turns: &mut [turn::Turn<'_>], term: u64) -> bool {
        if !turns.first().is_some_and(|leases| term > leases.term) {
            return false;
        }
        for leases in &mut *turns {
            leases.term = term;
        }
        // The old term's table stays while a lease of that term is on some file or remembered: a
        // dispatch filing it again finds its file by that table.
        let on_file = turns
            .iter()
            .flat_map(|leases| leases.records.keys().chain(leases.remembered.keys()));
        self.blocks.rise(term, on_file.map(|&(_, lease)| lease));
        true
    }

    fn empty(&self, mut turns: Vec<turn::Turn<'_>>) {
        let removed = Said::Released(None, ReleaseReason::WorkerRemoved);
        let mut on_file: Vec<Key> = Vec::new();
        for leases in &mut turns {
            leases.collect_for_release(&mut on_file);
        }
        drop(turns);
        for (gateway, lease) in on_file {
            self.hand(&Hand::new(gateway), lease, removed);
        }
    }
}

#[derive(Clone, Copy)]
struct Counts<'a>(&'a MemoryStore);

impl Counts<'_> {
    #[inline]
    fn of(self, target: WorkerId) -> Option<Count> {
        self.0.counted.get().and_then(|reader| reader(target))
    }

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
    fn counts(&self) -> Counts<'_> {
        Counts(self)
    }

    #[cfg(feature = "controller")]
    #[cold]
    pub(crate) fn lists(&self, target: WorkerId) -> bool {
        self.world.load().lists(target)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn acting_term(&self) -> u64 {
        self.files[self.acting()].take().term
    }

    pub(crate) fn expire_where(&self, now: Instant, settled: impl Fn(usize) -> bool) -> Vec<Sides> {
        let mut ended = Vec::new();
        for at in 0..self.files.len() {
            let Some(mut leases) = self.sweep_turn(at, now) else {
                continue;
            };
            if !settled(at) {
                continue;
            }
            let (mut steps, mut one) = (usize::MAX, turn::OneLoad::default());
            while let Some(found) = leases.end_due(now, &mut steps) {
                #[cfg(feature = "controller")]
                self.remember_offer(&mut leases, one.world(self), &found);
                self.tell_abandoned(at, one.world(self), &found);
                ended.push(left_whole(found));
            }
            leases.remembered.forget_aged(now);
            leases.show_due();
        }
        ended
    }

    #[inline(always)]
    fn issue_filed(
        &self,
        record: LeaseRecord,
        booked: Option<Count>,
        pair: Paired,
    ) -> Result<(), LeaseRefused> {
        // A term rise holds every turn, so the answer holds while one is; an answer naming another
        // file is asked again under that file's turn.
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

impl MemoryStore {
    /// The store's term: the leader's, from the elector; `0` before any.
    pub fn term(&self) -> u64 {
        self.files[0].take().term
    }

    /// Raises the store's term to the elector's `term`; a term not above the current one changes
    /// nothing.
    pub fn set_term(&self, term: u64) {
        // Taken before the turns, so dropped after them: a rise is journaled
        // under the turns, and its release notified once they are released.
        let _released = self.releasing();
        self.raise(term, || {
            if let Some(journal) = &self.journal {
                journal.term_rose(term);
                // Read the standing generation after the rise: an earlier apply is read here, a
                // later one journals itself under the term.
                let standing = self.world.load().spec().generation();
                if standing != 0 {
                    journal.generation(None, standing);
                }
            }
        });
    }

    /// Files `record` as a single's lease, clearing any pair mark on it.
    pub fn issue(&self, record: LeaseRecord) -> Result<(), LeaseRefused> {
        let booked = self.counts().of(record.target);
        self.issue_filed(record, booked, None)
    }

    /// Files a pair's lease, `record` (its prefill part, which takes the pair mark) with `decode`,
    /// under one hold.
    pub fn issue_pair(&self, record: LeaseRecord, decode: DecodeSide) -> Result<(), LeaseRefused> {
        let counts = self.counts();
        let booked = counts.of(record.target);
        let pair = (decode, counts.of_side(&decode));
        self.issue_filed(record, booked, Some(pair))
    }

    /// Issues the chosen decode side of a pair's lease, once, while its prefill is dispatched and
    /// still held; otherwise it refuses.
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

    /// Records that the gateway dispatched the lease as `dispatch` says, at `at`; `false` when the
    /// lease is unknown or is a pair's that holds no decode side.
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
                let named = match found.decode {
                    Some(decode) if dispatch.side == Side::Decode => decode.state,
                    _ => found.record.state,
                };
                if named == LeaseState::Released(ReleaseReason::Abandoned) {
                    leases.filed_again(counts, &key, dispatch, at, None);
                }
                placed(found)
            }
            None => leases
                .filed_again(counts, &key, dispatch, at, None)
                .is_some_and(placed),
        }
    }

    pub fn completed(&self, gateway: GatewayId, lease: LeaseId, outcome: &Outcome) -> bool {
        let mut leases = self.turn_of(self.file_of(lease));
        let key = (gateway, lease);
        let ended = leases.end_side(&key, outcome.side, LeaseState::Completed);
        if ended.is_none() {
            leases.forgotten(&key);
        }
        ended.is_some()
    }

    /// The gateway gave the lease up, on `side` or, with `None`, on every side (a pair's leases
    /// share an id); `false` when the lease is unknown.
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
            leases.forgotten(&key);
        }
        released
    }

    /// The lease's record, `None` if the lease is unknown; for a pair, only its prefill part
    /// ([`Self::sides`] reads both parts).
    pub fn get(&self, gateway: GatewayId, lease: LeaseId) -> Option<LeaseRecord> {
        let leases = self.turn_of(self.file_of(lease));
        leases
            .records
            .get(&(gateway, lease))
            .map(|held| held.record)
    }

    /// The lease's record and, for a pair, its decode side, read under one hold; `None` if the
    /// lease is unknown.
    pub fn sides(&self, gateway: GatewayId, lease: LeaseId) -> Option<Sides> {
        let leases = self.turn_of(self.file_of(lease));
        let key = (gateway, lease);
        let held = leases.records.get(&key)?;
        Some(leases.sides(&key, held))
    }

    /// Releases as abandoned every issued side past its dispatch deadline at `now` and returns the
    /// sides of each such lease after the release.
    pub fn expire(&self, now: Instant) -> Vec<Sides> {
        self.expire_where(now, |_| true)
    }

    /// Restores what a gateway's `Hello` pages list, releasing what they omit; a record above the
    /// store's term is skipped, as is one whose id names no file yet ([`LeaseRefused::Unclaimed`]).
    pub fn restore(&self, gateway: GatewayId, records: &[LeaseRecord]) -> usize {
        let counts = self.counts();
        let files = self.files.len();
        let mut held = 0;
        for at in 0..self.files.len() {
            let mut leases = self.turn_of(at);
            let term = leases.term;
            for key in leases.of(gateway) {
                leases.end(&key);
            }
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

    #[cfg(feature = "controller")]
    pub(crate) fn remember(&self, page: Sides, sent: [bool; 2], now: Instant) -> Listed {
        let (record, [sent_own, sent_decode]) = (page.record, sent);
        let (id, files) = (record.lease.id, self.files.len());
        let mut at = self.file_of(id);
        let (mut leases, settled) = loop {
            let leases = self.turn_of(at);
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
        let acts = self.applied(at, &mut leases);
        if leases
            .records
            .get(&key)
            .is_some_and(|held| held.record.picked.is_mirror() != page.record.picked.is_mirror())
        {
            return Listed::Refused;
        }
        if let Some(found) = leases.relisted(&key, &page, sent, (acts, now)) {
            if !waits(&found, Side::Decode) {
                return Listed::Refused;
            }
            self.tell_abandoned(at, turn::OneLoad::default().world(self), &found);
        }
        let on_file = leases.records.get(&key);
        if let Some(found) = on_file.map(|held| leases.sides(&key, held)) {
            let own_side = if found.decode.is_some() {
                Side::Prefill
            } else {
                Side::Single
            };
            let due = leases.due_side(&key, now);
            let moves = |side| takes_dispatch(&found, side) || due == Some(side);
            let [own, decode] = listed_places(&found, &page).unwrap_or_default();
            let own = own.filter(|_| sent_own && moves(own_side));
            let decode = decode.filter(|_| sent_decode && moves(Side::Decode));
            if own.is_none() && decode.is_none() {
                return Listed::OnFile;
            }
            let waiting = waits(&found, own_side) || waits(&found, Side::Decode);
            if let Some(held) = leases.records.get_mut(&key).filter(|_| waiting) {
                let deadline = now + DISPATCH_TTL;
                held.record.dispatch_deadline = deadline;
                leases.queue(deadline, key);
            }
            if due.is_some() {
                if let Some(kept) = leases.remembered.get(&key, now) {
                    let (sides, keyed, said) = (kept.sides, kept.keyed, kept.said());
                    leases.remembered.hold(key, sides, keyed, said, now);
                }
                let at = leases.records.get(&key).map(|held| held.decode);
                if let Some(on) = at.and_then(|at| leases.decodes.get_mut(at, &key)) {
                    on.due_ended = DueEnded::Held;
                }
            }
            return Listed::Sent([own, decode], elapsed(&page, &found));
        }
        let known = leases.remembered.get(&key, now);
        let again = known.is_some_and(|k| k.again());
        let known = known.map(|k| (k.sides, k.keyed, k.said()));
        if known
            .as_ref()
            .is_some_and(|(f, _, _)| f.record.picked.is_mirror() != page.record.picked.is_mirror())
        {
            return Listed::Refused;
        }
        let (mut found, keyed, said) = known.unwrap_or((page, true, UNSAID));
        let Some([own, decode]) = listed_places(&found, &page) else {
            return Listed::Refused;
        };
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
            let own_side = if page.decode.is_some() {
                Side::Prefill
            } else {
                Side::Single
            };
            let own = own.filter(|_| sent_own && takes_dispatch(&found, own_side));
            let decode = decode.filter(|_| sent_decode && takes_dispatch(&found, Side::Decode));
            if own.is_none() && decode.is_none() {
                return Listed::Refused;
            }
            leases.remembered.hold(key, found, keyed, said, now);
            return Listed::Sent([own, decode], elapsed(&page, &found));
        }
        // A page's listing gives a repeat's lease the place and age it has with no repeat.
        if known.is_none() || again {
            let offer = leases.remembered.take_offer(&key);
            if again {
                leases.remembered.forget(&key);
            }
            if leases.remembered.keep(key, found, keyed, said, now) {
                leases.next_due.ask();
            }
            if let Some(offer) = offer {
                leases.remembered.keep_offer(key, offer);
            }
        }
        Listed::Laid
    }

    /// This read takes the turn a decision takes, a file at a time; a table that changes between
    /// holds can be read twice or skipped in part.
    #[cfg(feature = "controller")]
    pub(crate) fn dispatched_sides(
        &self,
        gateway: GatewayId,
        pairs: bool,
    ) -> Vec<(LeaseId, Option<Side>, bool)> {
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
                        let mirror = found.record.picked.is_mirror();
                        sides.extend(sent(found.record.state).then_some((key.1, None, mirror)));
                        continue;
                    };
                    let live = [
                        (Side::Prefill, found.record.state),
                        (Side::Decode, decode.state),
                    ];
                    let live = live.into_iter().filter(|(_, state)| pairs && sent(*state));
                    sides.extend(live.map(|(side, _)| (key.1, Some(side), false)));
                }
            }
        }
        sides
    }

    /// Releases every lease of each `gone` gateway as expired and drops its vetoes; returns how
    /// many leases each gateway lost, in the order given.
    pub fn drop_gateways(&self, gone: &[GatewayId]) -> Vec<usize> {
        if gone.is_empty() {
            return Vec::new();
        }
        // A gateway named twice is found at one index, so its one count is reported twice.
        let mut sorted = gone.to_vec();
        sorted.sort_unstable();
        let mut released = vec![0_usize; sorted.len()];
        let expired = Said::Released(None, ReleaseReason::Expired);
        let mut handed: Vec<Key> = Vec::new();
        for file in 0..self.files.len() {
            let mut leases = self.files[file].take();
            let acts = self.applied(file, &mut leases);
            // What the file remembers of a gone gateway leaves with it,
            // unnotified: its end was notified at its deadline.
            leases.remembered.forget_gateways(&sorted);
            let ended: Vec<(usize, Key)> = leases
                .records
                .keys()
                .filter_map(|key| sorted.binary_search(&key.0).ok().map(|at| (at, *key)))
                .collect();
            let mut one = turn::OneLoad::default();
            for (at, key) in ended {
                let live = |h: &Held| leases.is_live(&key, h);
                if !leases.records.get(&key).is_some_and(live) {
                    leases.taken(&key);
                    continue;
                }
                released[at] += 1;
                if acts {
                    self.apply_frame(file, &mut leases, key, expired, &mut one);
                } else {
                    handed.push(key);
                }
            }
        }
        for (gateway, lease) in handed {
            self.hand(&Hand::new(gateway), lease, expired);
        }
        // A turn is taken first or not at all, so all turns are released here; vetoes leave under
        // the health lock, and the published vetoes under the load lock inside it.
        let mut health = self.health.lock();
        health.forget_gateways(&sorted);
        self.show_gateways_gone(&sorted);
        gone.iter()
            .map(|gateway| sorted.binary_search(gateway).map_or(0, |at| released[at]))
            .collect()
    }

    /// How many of the gateway's leases are issued or dispatched.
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

#[cfg(test)]
#[path = "../../tests/unit/store/memory/seam.rs"]
pub(crate) mod seam;
