//! A gateway is present from its `Welcome` until one grace period after its last session ended.
//! Lock order: the table lock, then any store lock.

use std::{
    collections::BTreeSet,
    future::pending,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use tokio::{
    sync::{watch, Mutex as AsyncMutex, Notify},
    time::{sleep_until, Instant as TokioInstant, MissedTickBehavior},
};
use tracing::{info, warn};

use super::session::{self, HashingSnapshot};
use crate::{
    engine::{view::WorkerId, InProcess},
    service::{elector::Fence, proto::gateway_veto::Kind, protocol::frame_ranges::VETOES_MAX},
    store::{GatewayId, MemoryStore, VetoWrite},
    worker_host::{KvTables, SentTrees},
};

type Ends = Vec<(i32, Instant)>;

fn latest(ends: &[(i32, Instant)]) -> Option<Instant> {
    ends.iter().map(|&(_, end)| end).max()
}

const LIVENESS: i32 = Kind::Liveness as i32;

/// Every kind but [`LIVENESS`] holds, including any kind number this build does not know.
fn hold_of(ends: &[(i32, Instant)]) -> Option<Instant> {
    let holding = ends.iter().filter(|&&(kind, _)| kind != LIVENESS);
    holding.map(|&(_, end)| end).max()
}

/// Kinds are keyed by number, so without a cap a peer would choose how many.
pub(crate) const KINDS_MAX: usize = 8;

pub(crate) const ANSWER_ERROR_MAX: usize = 256;

pub(crate) const ZONE_MAX: usize = 256;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Seen {
    pub(crate) gateway: GatewayId,
    pub(crate) subject: String,
    pub(crate) accepted: u64,
    pub(crate) gone: Option<Instant>,
    pub(crate) protocol: u32,
    pub(crate) zone: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SpecAnswer {
    pub(crate) generation: u64,
    pub(crate) accepted: bool,
    pub(crate) error: String,
}

/// Whether `list` holds more than [`KINDS_MAX`] kinds for one worker; such a `Hello` is refused
/// whole, before anything is applied.
pub(crate) fn over_kinds(list: impl Iterator<Item = (WorkerId, i32)>) -> bool {
    let mut kinds: FxHashMap<WorkerId, Vec<i32>> = FxHashMap::default();
    for (worker, kind) in list {
        let held = kinds.entry(worker).or_default();
        if !held.contains(&kind) {
            if held.len() >= KINDS_MAX {
                return true;
            }
            held.push(kind);
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Vetoed {
    Shown,
    NoWorker,
    Replaced,
    Full,
    Over,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Refused {
    AnotherSubject,
    Exhausted,
    Full { ceiling: usize },
    Replaced,
    Stepped { read: u64, shown: Option<u64> },
}

pub(super) fn check_hello_term(read: u64, shown: Option<u64>) -> Result<(), Refused> {
    if shown != Some(read) {
        return Err(Refused::Stepped { read, shown });
    }
    Ok(())
}

const REPORTS_POLL: Duration = Duration::from_millis(1);

pub(crate) struct Gateways {
    grace: Duration,
    ceiling: usize,
    fence: Arc<Fence>,
    store: Arc<MemoryStore>,
    table: Mutex<Table>,
    trees: Option<Arc<SentTrees>>,
    sizes: Option<Arc<KvTables>>,
    said: Mutex<FxHashMap<String, (u32, u32)>>,
    /// Written under the table lock; read without it.
    stated: AtomicU32,
    /// Counts sweep passes that found the count changed. Sessions whose gateway reads counts
    /// wait on it ([`Self::counts`]); no other session is woken.
    passes: watch::Sender<u64>,
    /// The shared `HashingPush` snapshot from the sweep's last pass ([`Self::resized`]).
    resized: watch::Sender<HashingSnapshot>,
}

#[derive(Default)]
struct Table {
    rows: FxHashMap<GatewayId, Row>,
    deadlines: BTreeSet<(Instant, GatewayId)>,
    led: Option<u64>,
    left: u64,
    took: Option<Instant>,
    moved: bool,
    sessions: u64,
}

struct Row {
    subject: String,
    /// The number of the gateway's latest session, `0` before the first. A stream's end counts
    /// for the row only while this is still that stream's number.
    session: u64,
    /// Set when the first `Welcome` commits and kept through reconnects. The store holds the
    /// gateway as present exactly while this is set; Decide, the count and `seen` read it too.
    welcomed: bool,
    gone: Option<Instant>,
    superseded: Arc<Replaced>,
    /// A reconnect waits for the last batch that passed the previous session's seat check.
    restoring: Arc<AsyncMutex<()>>,
    /// Replaced sessions that have not ended. The gateway is not released while one runs: a
    /// frame past its seat check may still be written.
    replaced: Vec<Weak<Replaced>>,
    vetoes: FxHashMap<WorkerId, Ends>,
    held: usize,
    /// No recorded end is earlier than this; an end that leaves does not raise it. `None` only
    /// while the record holds no end.
    next_end: Option<Instant>,
    answered: Option<SpecAnswer>,
    accepted: u64,
    protocol: Arc<AtomicU32>,
    zone: String,
    deadline: Option<Instant>,
    left_at: Option<u64>,
    ended: watch::Sender<()>,
}

#[derive(Default)]
struct Replaced {
    told: AtomicBool,
    wake: Notify,
}

pub(crate) struct SessionPlace {
    gateways: Arc<Gateways>,
    gateway: GatewayId,
    session: u64,
    superseded: Arc<Replaced>,
    restoring: Arc<AsyncMutex<()>>,
}

impl Row {
    fn prune(&mut self, now: Instant) {
        if self.next_end.is_none_or(|next| next > now) {
            return;
        }
        let mut held = 0;
        let mut next_end = None;
        self.vetoes.retain(|_, ends| {
            ends.retain(|&(_, end)| {
                let stands = end > now;
                if stands && next_end.is_none_or(|next: Instant| end < next) {
                    next_end = Some(end);
                }
                stands
            });
            held += ends.len();
            !ends.is_empty()
        });
        self.held = held;
        self.next_end = next_end;
    }

    fn left(&mut self, store: &MemoryStore, gateway: GatewayId, now: Instant) {
        self.vetoes
            .retain(|worker, _| store.vetoed(gateway, *worker, now));
        self.held = self.vetoes.values().map(Vec::len).sum();
    }
}

impl SessionPlace {
    pub(crate) async fn superseded(&self) {
        self.superseded.wake.notified().await;
    }

    /// Checked before each frame is applied, without a lock.
    pub(crate) fn replaced(&self) -> bool {
        self.superseded.told.load(Ordering::Acquire)
    }

    pub(crate) fn session(&self) -> u64 {
        self.session
    }

    pub(crate) fn grace(&self) -> Duration {
        self.gateways.grace()
    }

    pub(crate) fn veto(
        &self,
        worker: WorkerId,
        kind: i32,
        until: Option<Instant>,
        now: Instant,
    ) -> Vetoed {
        self.gateways
            .veto(self.gateway, self.session, worker, kind, until, now)
    }

    /// Records the gateway's answer to a pushed spec if this session is still current. Returns
    /// whether the row's answer changed.
    pub(crate) fn answered(&self, answer: SpecAnswer) -> bool {
        self.gateways.answer(self.gateway, self.session, answer)
    }

    pub(crate) fn said(&self, protocol: u32, zone: &str) {
        self.gateways
            .say(self.gateway, self.session, protocol, zone);
    }

    pub(super) fn restore_for(
        &self,
        (term, now): (u64, Instant),
        vetoes: &[(WorkerId, i32, Instant)],
    ) -> Result<usize, Refused> {
        self.gateways
            .restore((self.gateway, self.session, Some(term)), vetoes, now)
    }

    pub(super) async fn restore_step<T>(
        &self,
        term: u64,
        step: impl FnOnce() -> T,
    ) -> Result<T, Refused> {
        let _batch = self.restoring.lock().await;
        self.if_current(term, step)
    }

    fn if_current<T>(&self, term: u64, step: impl FnOnce() -> T) -> Result<T, Refused> {
        let _restoring = self
            .gateways
            .store
            .try_restore_leases()
            .ok_or(Refused::Stepped {
                read: term,
                shown: None,
            })?;
        if self.replaced() {
            return Err(Refused::Replaced);
        }
        check_hello_term(term, self.gateways.fence.leader_term(Instant::now()))?;
        Ok(step())
    }

    /// A file's mark may also cover frames handed after the call.
    pub(super) async fn wait_for_reports(&self, term: u64) -> Result<(), Refused> {
        let store = &self.gateways.store;
        let mut marks = Vec::new();
        while !self
            .restore_step(term, || store.applied_through(&mut marks))
            .await?
        {
            tokio::time::sleep(REPORTS_POLL).await;
        }
        Ok(())
    }

    /// Under the lock a reconnect's restore takes, so its wait for reports covers the frame.
    pub(super) async fn if_seated<T>(&self, write: impl FnOnce() -> T) -> Option<T> {
        let _batch = self.restoring.lock().await;
        (!self.replaced()).then(write)
    }

    /// Queue the first frame before another session can take this seat.
    pub(super) fn send_welcome(&self, term: u64, send: impl FnOnce(u32)) -> Result<(), Refused> {
        let now = Instant::now();
        let mut table = self.gateways.lock_drained(Some(term), now)?;
        self.if_current(term, || {
            let (gw, s) = (self.gateway, self.session);
            if Gateways::standing(&mut table, gw, s).is_none_or(|r| r.welcomed) {
                send(self.gateways.stated());
                return Ok(());
            }
            let check = || check_hello_term(term, self.gateways.fence.leader_term(Instant::now()));
            let done = || {
                if let Some(row) = Gateways::standing(&mut table, gw, s) {
                    row.welcomed = true;
                    self.gateways.restate(&mut table, now);
                }
                send(self.gateways.stated());
            };
            self.gateways
                .store
                .commit_newcomer((gw, now), (check, done))
        })?
    }
}

impl Drop for SessionPlace {
    fn drop(&mut self) {
        self.gateways
            .gone(self.gateway, self.session, &self.superseded, Instant::now());
    }
}

#[derive(Clone)]
pub(crate) struct Presence {
    end: watch::Receiver<()>,
    speaks: Arc<AtomicU32>,
}

impl Presence {
    pub(crate) fn is_ended(&self) -> bool {
        self.end.is_closed()
    }

    pub(crate) async fn ended(&mut self) {
        // Nothing is ever sent: the row owns the sender and drops it when presence ends.
        while self.end.changed().await.is_ok() {}
    }

    pub(crate) fn speaks(&self) -> u32 {
        self.speaks.load(Ordering::Acquire)
    }
}

impl Gateways {
    pub(crate) fn new(
        grace: Duration,
        ceiling: usize,
        fence: Arc<Fence>,
        store: Arc<MemoryStore>,
    ) -> Self {
        Self {
            grace,
            ceiling,
            fence,
            store,
            table: Mutex::new(Table::default()),
            trees: None,
            sizes: None,
            said: Mutex::default(),
            stated: AtomicU32::new(0),
            passes: watch::Sender::new(0),
            resized: watch::Sender::new(HashingSnapshot::default()),
        }
    }

    #[must_use]
    pub(crate) fn keeping(mut self, trees: Option<Arc<SentTrees>>) -> Self {
        self.trees = trees;
        self
    }

    #[must_use]
    pub(crate) fn reading(mut self, sizes: Option<Arc<KvTables>>) -> Self {
        self.sizes = sizes;
        self
    }

    pub(crate) fn grace(&self) -> Duration {
        self.grace
    }

    /// `0` states no count, and the gateway keeps its previous one; a non-leader and a new leader
    /// for one grace period state `0`.
    pub(crate) fn stated(&self) -> u32 {
        self.stated.load(Ordering::Acquire)
    }

    pub(crate) fn counts(&self) -> watch::Receiver<u64> {
        self.passes.subscribe()
    }

    /// Receiver of the sweep's shared block-size snapshot, updated once per moved pass.
    pub(crate) fn resized(&self) -> watch::Receiver<HashingSnapshot> {
        self.resized.subscribe()
    }

    /// The count the table states at `now` ([`Self::stated`]).
    fn count(&self, table: &Table, now: Instant) -> u32 {
        let fills = |took: Instant| now.saturating_duration_since(took) < self.grace;
        if table.led.is_none() || table.took.is_some_and(fills) {
            return 0;
        }
        u32::try_from(table.rows.values().filter(|row| row.welcomed).count()).unwrap_or(u32::MAX)
    }

    fn restate(&self, table: &mut Table, now: Instant) {
        let count = self.count(table, now);
        if self.stated.swap(count, Ordering::AcqRel) != count {
            table.moved = true;
        }
    }

    fn deadline(&self, row: &Row, now: Instant) -> Option<Instant> {
        let presence = row.gone.and_then(|gone| {
            let first = gone.checked_add(self.grace)?;
            let runs = row
                .replaced
                .iter()
                .any(|session| session.strong_count() > 0);
            if first <= now && runs {
                gone.checked_add(self.grace.saturating_mul(2))
            } else {
                Some(first)
            }
        });
        presence.into_iter().chain(row.next_end).min()
    }

    fn set_deadline(table: &mut Table, gateway: GatewayId, deadline: Option<Instant>) {
        let Some(row) = table.rows.get_mut(&gateway) else {
            return;
        };
        if row.deadline == deadline {
            return;
        }
        if let Some(old) = std::mem::replace(&mut row.deadline, deadline) {
            table.deadlines.remove(&(old, gateway));
        }
        if let Some(deadline) = deadline {
            table.deadlines.insert((deadline, gateway));
        }
    }

    pub(crate) fn welcome_staged(
        self: &Arc<Self>,
        gateway: GatewayId,
        subject: &str,
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        let mut table = self.lock_drained(Some(term), now)?;
        let Some(session) = table.sessions.checked_add(1) else {
            return Err(Refused::Exhausted);
        };
        let shown = self.observe(&mut table, now);
        // Seat only under the term this read shows: a Hello read under a term the
        // election has left would replace a session of the current term.
        check_hello_term(term, shown)?;
        if table
            .rows
            .get(&gateway)
            .is_some_and(|row| self.over(row, now))
        {
            Self::set_deadline(&mut table, gateway, None);
            if let Some(row) = table.rows.remove(&gateway) {
                self.end(vec![(gateway, row)], now);
            }
        }
        match table.rows.get(&gateway) {
            Some(row) if row.subject != subject => {
                warn!(
                    present = %row.subject,
                    refused = %subject,
                    "a Hello's subject shares its key with a present gateway of another subject: refused"
                );
                return Err(Refused::AnotherSubject);
            }
            None if table.rows.len() >= self.ceiling => {
                warn!(
                    refused = %subject,
                    ceiling = self.ceiling,
                    "a Hello would make a new row past the table's ceiling of present gateways: refused"
                );
                return Err(Refused::Full {
                    ceiling: self.ceiling,
                });
            }
            _ => {}
        }
        table.sessions = session;
        let row = table.rows.entry(gateway).or_insert_with(|| Row {
            subject: subject.to_owned(),
            session: 0,
            welcomed: false,
            gone: None,
            superseded: Arc::new(Replaced::default()),
            restoring: Arc::default(),
            replaced: Vec::new(),
            vetoes: FxHashMap::default(),
            held: 0,
            next_end: None,
            answered: None,
            accepted: 0,
            protocol: Arc::default(),
            zone: String::new(),
            deadline: None,
            left_at: None,
            ended: watch::channel(()).0,
        });
        if row.session > 0 && row.gone.is_none() {
            row.superseded.told.store(true, Ordering::Release);
            row.superseded.wake.notify_one();
            row.replaced.retain(|session| session.strong_count() > 0);
            row.replaced.push(Arc::downgrade(&row.superseded));
        }
        row.session = session;
        row.gone = None;
        row.answered = None;
        row.accepted = 0;
        row.protocol.store(0, Ordering::Release);
        row.zone.clear();
        row.superseded = Arc::new(Replaced::default());
        let superseded = Arc::clone(&row.superseded);
        let restoring = Arc::clone(&row.restoring);
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        self.restate(&mut table, now);
        Ok(SessionPlace {
            gateways: Arc::clone(self),
            gateway,
            session,
            superseded,
            restoring,
        })
    }

    pub(crate) fn presence(&self, gateway: GatewayId, now: Instant) -> Option<Presence> {
        let mut table = self.table.lock();
        self.observe(&mut table, now);
        let row = table.rows.get(&gateway)?;
        (row.welcomed && !self.over(row, now)).then(|| Presence {
            end: row.ended.subscribe(),
            speaks: Arc::clone(&row.protocol),
        })
    }

    pub(crate) fn subject(&self, gateway: GatewayId) -> Option<String> {
        let table = self.table.lock();
        table.rows.get(&gateway).map(|row| row.subject.clone())
    }

    fn pop_due(
        deadlines: &mut BTreeSet<(Instant, GatewayId)>,
        now: Instant,
    ) -> Option<(Instant, GatewayId)> {
        let (earliest, _) = *deadlines.first()?;
        if earliest <= now {
            deadlines.pop_first()
        } else {
            None
        }
    }

    fn lock_drained(
        &self,
        term: Option<u64>,
        now: Instant,
    ) -> Result<MutexGuard<'_, Table>, Refused> {
        loop {
            let mut t = self.table.lock();
            let shown = self.observe(&mut t, now);
            term.map_or(Ok(()), |want| check_hello_term(want, shown))?;
            if shown.is_none() || !t.deadlines.first().is_some_and(|&(at, _)| at <= now) {
                return Ok(t);
            }
            drop(t);
            self.sweep(now);
        }
    }

    /// One sweep pass at `now`: every gateway whose period is over is released, in one store
    /// write for all. Returns how many were released. A replica that does not lead at `now`
    /// releases nothing.
    ///
    /// The pass then restates the count ([`Self::count`]). If it changed since the last pass,
    /// at a `Welcome` or here, the current sessions that read counts are notified once
    /// ([`Self::counts`]).
    ///
    /// The pass also warns, once a model, where the standing document
    /// differs from a model's block size of record ([`Self::unlike_block_sizes`]),
    /// and updates [`Self::resized`] when the block-size change count moved.
    pub(crate) fn sweep(&self, now: Instant) -> usize {
        let mut table = self.table.lock();
        if self.observe(&mut table, now).is_none() {
            return 0;
        }
        let mut gone = Vec::new();
        while let Some((deadline, gateway)) = Self::pop_due(&mut table.deadlines, now) {
            let Some(row) = table.rows.get_mut(&gateway) else {
                continue;
            };
            row.deadline = None;
            row.prune(now);
            if self.over(row, now) {
                if let Some(row) = table.rows.remove(&gateway) {
                    gone.push((gateway, row));
                }
            } else {
                let next = self.deadline(row, now);
                debug_assert_ne!(next, Some(deadline));
                Self::set_deadline(&mut table, gateway, next);
            }
        }
        let let_go = gone.len();
        self.end(gone, now);
        self.restate(&mut table, now);
        let moved = std::mem::take(&mut table.moved);
        if moved {
            if let Some(hosts) = NonZeroU32::new(self.stated()) {
                self.store
                    .with_snapshot(|world| world.front().set_hosts(hosts));
            }
        }
        // The block sizes are read and said with the table's lock let go:
        // no `Hello` waits for the read or for a line.
        let term = table.led.unwrap_or(0);
        drop(table);
        self.store.sync_vetoes(None, &[], now);
        if let Some(sizes) = self.sizes.as_ref() {
            if sizes.block_sizes_epoch() != self.resized.borrow().epoch {
                let snap = session::hashing_snapshot(sizes, term);
                self.resized.send_if_modified(|w| {
                    session::newer(snap.epoch, w.epoch)
                        .then(|| *w = snap)
                        .is_some()
                });
            }
        }
        // Behind the sizes: a session that runs at this wake finds those of the same pass due.
        if moved {
            self.passes.send_modify(|passes| *passes += 1);
        }
        for (model, spec, recorded) in self.unlike_block_sizes() {
            warn!(
                %model,
                spec_block_size = spec,
                recorded_block_size = recorded,
                "the policy spec's `view.block_size` is not this model's block size of record: a prompt's blocks match no block that a worker stores by another size"
            );
        }
        let_go
    }

    /// The models whose block size of record is not the standing
    /// document's explicit `view.block_size`, each with the document's size and its own, where the
    /// sweep has not said those two yet: what a pass of the leader's sweep
    /// warns of, once a model. A model's size of record is the widest
    /// that its workers' stored blocks stated, kept until the model's last
    /// events subscription ends. Until a first block is stored, it is the
    /// widest size that a worker registered with.
    ///
    /// The same two sizes say nothing again. A size that moves on either
    /// side speaks again, and so does a model whose size was gone at a pass
    /// and came back. A model that leaves and returns between two passes,
    /// with the same size, is not seen to leave. A document that omits
    /// `view.block_size` or reads no block says nothing and lets go what
    /// the sweep said. The document is read whole:
    /// where one profile of it reads a block, a model whose own binding
    /// reads none is said too. A table that was handed no KV tables says
    /// nothing ([`Self::reading`]).
    ///
    /// The pass takes no lock of the table. It reads the store's standing
    /// document and the tables' sizes once each, then makes what it said
    /// anew in one walk of those sizes, under the lock of that alone.
    fn unlike_block_sizes(&self) -> Vec<(String, u32, u32)> {
        let Some(sizes) = self.sizes.as_ref() else {
            return Vec::new();
        };
        let spec = self.store.with_snapshot(|world| {
            let spec = world.spec();
            (!spec.reads_no_block())
                .then(|| spec.view_block_size())
                .flatten()
        });
        let Some(spec) = spec else {
            self.said.lock().clear();
            return Vec::new();
        };
        let (_, of_record) = sizes.block_sizes();
        let mut said = self.said.lock();
        let before = std::mem::take(&mut *said);
        let mut unsaid = Vec::new();
        for (model, recorded) in of_record {
            if recorded == spec {
                continue;
            }
            if before.get(&model) != Some(&(spec, recorded)) {
                unsaid.push((model.clone(), spec, recorded));
            }
            said.insert(model, (spec, recorded));
        }
        unsaid
    }

    pub(crate) async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut tick = tokio::time::interval((self.grace / 10).max(Duration::from_millis(1)));
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut recheck = InProcess::recheck_tick();
        let wake_orders = self
            .store
            .with_snapshot(|world| world.applied().ticket_wake());
        // Non-leader sweeps leave due expiries standing; `tried` stops a spin until tick or change.
        let (mut veto_expiry, mut tried) = (self.store.veto_expiry(), None);
        loop {
            let next = *veto_expiry.borrow_and_update();
            let veto_due = async {
                match next.filter(|&at| tried != Some(at)) {
                    Some(at) => sleep_until(TokioInstant::from_std(at)).await,
                    None => pending().await,
                }
            };
            tokio::select! {
                _ = tick.tick() => {
                    tried = None;
                    let now = Instant::now();
                    self.sweep(now);
                    self.store.end_gone(now);
                    drop(self.store.expire(now));
                    let due = self.store.deciding(|world| {
                        world.applied().sweep(now);
                        let trees = self.trees.as_ref()?;
                        let copies = world.copies_world().map(crate::store::StoreSnapshot::spec);
                        trees.due_all(world.spec(), copies, now, || world.front().still_in_force())
                    });
                    if let Some(pass) = due {
                        drop(tokio::task::spawn_blocking(move || pass.run()));
                    }
                }
                () = veto_due => {
                    tried = next;
                    let now = TokioInstant::now().into_std();
                    self.sweep(next.map_or(now, |at| now.max(at)));
                }
                _ = veto_expiry.changed() => tried = None,
                _ = recheck.tick() => self.store.deciding(|world| world.front().recheck()),
                () = wake_orders.notified() => {
                    let now = tokio::time::Instant::now().into_std();
                    self.store.deciding(|world| {
                        world.applied().wake_tickets(now);
                    });
                }
                _ = stop.wait_for(|stop| *stop) => break,
            }
        }
    }

    fn standing(table: &mut Table, gateway: GatewayId, session: u64) -> Option<&mut Row> {
        table
            .rows
            .get_mut(&gateway)
            .filter(|row| row.session == session && row.gone.is_none())
    }

    fn veto(
        &self,
        gateway: GatewayId,
        session: u64,
        worker: WorkerId,
        kind: i32,
        until: Option<Instant>,
        now: Instant,
    ) -> Vetoed {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return Vetoed::Replaced;
        };
        let mut ends = row.vetoes.remove(&worker).unwrap_or_default();
        row.held -= ends.len();
        ends.retain(|&(of, end)| of != kind && end > now);
        let until = until.filter(|until| *until > now);
        // An unexpired end (`stands`) that the store shows no more means the row left, and the
        // ends go. The store checks this under the locks its write takes, so no row leaves and
        // returns between the check and the write.
        let mut stands = !ends.is_empty();
        let vetoed = loop {
            if until.is_some() {
                let kinds = ends.len() >= KINDS_MAX;
                if kinds || row.held + ends.len() >= VETOES_MAX {
                    if stands && !self.store.vetoed(gateway, worker, now) {
                        ends.clear();
                        stands = false;
                        continue;
                    }
                    if kinds {
                        break Vetoed::Full;
                    }
                    row.prune(now);
                    if row.held + ends.len() >= VETOES_MAX {
                        // Rows leave only by membership writes, each of which moves the epoch, so
                        // the store is asked once per epoch.
                        let epoch = self.store.epoch();
                        if row.left_at != Some(epoch) {
                            row.left(&self.store, gateway, now);
                            row.left_at = Some(epoch);
                        }
                    }
                    if row.held + ends.len() >= VETOES_MAX {
                        break Vetoed::Over;
                    }
                }
            }
            let shown = latest(&ends).into_iter().chain(until).max();
            let own = until.filter(|_| kind != LIVENESS);
            let hold = hold_of(&ends).into_iter().chain(own).max();
            match self
                .store
                .gateway_veto_noted(gateway, worker, shown, hold, stands, now)
            {
                VetoWrite::Written => {
                    ends.extend(until.map(|until| (kind, until)));
                    break Vetoed::Shown;
                }
                VetoWrite::Left => {
                    ends.clear();
                    stands = false;
                }
                VetoWrite::NoRow => {
                    ends.clear();
                    break Vetoed::NoWorker;
                }
            }
        };
        if !ends.is_empty() {
            row.held += ends.len();
            // The worker's ends were out of the record while a prune may have reset the
            // earliest end: lower it again with them.
            let first = ends.iter().map(|&(_, end)| end).min();
            row.next_end = first.into_iter().chain(row.next_end).min();
            row.vetoes.insert(worker, ends);
        }
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        let due = table.deadlines.first().is_some_and(|&(at, _)| at <= now);
        drop(table);
        if due {
            self.sweep(now);
        }
        self.store.sync_vetoes(Some(worker), &[], now);
        vetoed
    }

    fn answer(&self, gateway: GatewayId, session: u64, answer: SpecAnswer) -> bool {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return false;
        };
        let changed = row.answered.as_ref() != Some(&answer);
        if changed {
            if answer.accepted {
                row.accepted = answer.generation;
            }
            row.answered = Some(answer);
        }
        changed
    }

    fn say(&self, gateway: GatewayId, session: u64, protocol: u32, zone: &str) {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return;
        };
        row.protocol.store(protocol, Ordering::Release);
        row.zone.clear();
        if zone.len() <= ZONE_MAX {
            row.zone.push_str(zone);
        }
    }

    pub(crate) fn seen(&self, now: Instant) -> Vec<Seen> {
        let mut table = self.table.lock();
        self.observe(&mut table, now);
        let rows = &table.rows;
        let held = rows
            .iter()
            .filter(|(_, r)| r.welcomed && !self.over(r, now));
        held.map(|(&gateway, row)| Seen {
            gateway,
            subject: row.subject.clone(),
            accepted: row.accepted,
            gone: row.gone,
            protocol: row.protocol.load(Ordering::Acquire),
            zone: row.zone.clone(),
        })
        .collect()
    }

    pub(crate) fn answers(&self) -> Vec<(String, SpecAnswer)> {
        let table = self.table.lock();
        let standing = table.rows.values().filter(|row| row.gone.is_none());
        let mut answers: Vec<(String, SpecAnswer)> = standing
            .filter_map(|row| Some((row.subject.clone(), row.answered.clone()?)))
            .collect();
        drop(table);
        answers.sort_unstable_by(|one, other| one.0.cmp(&other.0));
        answers
    }

    fn restore(
        &self,
        (gateway, session, term): (GatewayId, u64, Option<u64>),
        vetoes: &[(WorkerId, i32, Instant)],
        now: Instant,
    ) -> Result<usize, Refused> {
        let mut table = self.lock_drained(term, now)?;
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return term.map_or(Ok(0), |_| Err(Refused::Replaced));
        };
        let mut listed: FxHashMap<WorkerId, Ends> = FxHashMap::default();
        for &(worker, kind, end) in vetoes {
            if end <= now {
                continue;
            }
            let ends = listed.entry(worker).or_default();
            match ends.iter_mut().find(|(of, _)| *of == kind) {
                Some((_, stands)) => *stands = (*stands).max(end),
                None => ends.push((kind, end)),
            }
        }
        let item = |(&w, e): (&WorkerId, &Ends)| Some((w, latest(e)?, hold_of(e)));
        let batch: Vec<_> = listed.iter().filter_map(item).collect();
        let check = || {
            term.map_or(Ok(()), |t| {
                check_hello_term(t, self.fence.leader_term(Instant::now()))
            })
        };
        let sync = row.welcomed.then_some(now);
        let kept = self.store.replace_vetoes((gateway, sync), &batch, check)?;
        listed.retain(|w, _| kept.contains(w));
        row.vetoes = listed;
        // The list replaced the record, so the next capped frame asks the store whatever the epoch.
        row.left_at = None;
        row.held = row.vetoes.values().map(Vec::len).sum();
        row.next_end = row.vetoes.values().flatten().map(|&(_, end)| end).min();
        let held = row.held;
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        Ok(held)
    }

    /// Returns the active leader term if leading. At the first read under a higher term, or after
    /// a closed fence, every absent gateway's grace period restarts at `now`; an explicitly closed
    /// fence drops held admission tickets once per ended term without releasing gateway leases.
    fn observe(&self, table: &mut Table, now: Instant) -> Option<u64> {
        let (term, last, closed) = self.fence.state(now);
        match (term, table.led) {
            // The term the table was last read under, or a read that lost a race to a
            // later one: nothing changes.
            (Some(term), Some(led)) if term <= led => {}
            (Some(_), _) => {
                let mut deadlines = BTreeSet::new();
                for (&gateway, row) in &mut table.rows {
                    if row.gone.is_some() {
                        row.gone = Some(now);
                    }
                    row.deadline = self.deadline(row, now);
                    if let Some(deadline) = row.deadline {
                        deadlines.insert((deadline, gateway));
                    }
                }
                table.deadlines = deadlines;
                table.led = term;
                table.took = Some(now);
                self.restate(table, now);
            }
            (None, Some(_)) => {
                table.led = None;
                self.restate(table, now);
            }
            (None, None) => {}
        }
        if term.is_none() && closed && last > table.left {
            table.left = last;
            self.store
                .with_snapshot(|w| w.each_world(|w| w.front().lead_left(last)));
        }
        term
    }

    fn over(&self, row: &Row, now: Instant) -> bool {
        row.gone.is_some_and(|gone| {
            let silent = now.saturating_duration_since(gone);
            let runs = || {
                row.replaced
                    .iter()
                    .any(|session| session.strong_count() > 0)
            };
            silent >= self.grace.saturating_mul(2) || (silent >= self.grace && !runs())
        })
    }

    /// Call under the table lock, so a gateway is never welcomed and then released.
    fn end(&self, gone: Vec<(GatewayId, Row)>, now: Instant) {
        let gateways: Vec<GatewayId> = gone.iter().map(|(gateway, _)| *gateway).collect();
        (!gateways.is_empty()).then(|| self.store.sync_vetoes(None, &gateways, now));
        let leases = self.store.drop_gateways(&gateways);
        self.store.with_snapshot(|world| {
            let front = world.front();
            for &gateway in &gateways {
                front.let_go(gateway);
            }
        });
        for ((_, row), leases) in gone.iter().zip(leases) {
            if !row.welcomed && leases == 0 {
                continue;
            }
            info!(
                gateway = %row.subject,
                leases,
                vetoed = row.vetoes.len(),
                "a gateway's grace period ended with no new Hello: its leases and its vetoes are released"
            );
        }
        drop(gone);
    }

    fn gone(&self, gateway: GatewayId, session: u64, superseded: &Arc<Replaced>, now: Instant) {
        let mut table = self.table.lock();
        let Some(deadline) = table.rows.get_mut(&gateway).map(|row| {
            // The seat drops its Arc after this call. Removing its weak entry here makes
            // its end and the new deadline one locked step.
            row.replaced
                .retain(|replaced| !std::ptr::eq(replaced.as_ptr(), Arc::as_ptr(superseded)));
            if row.session == session && row.gone.is_none() {
                row.gone = Some(now);
            }
            self.deadline(row, now)
        }) else {
            return;
        };
        Self::set_deadline(&mut table, gateway, deadline);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/gateways/tests.rs"]
pub(crate) mod tests;
