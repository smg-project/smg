//! The door is the process's only membership writer: a call's read, its write and its read back run
//! under the door's one lock, so a mode's test and the answered row are exact.

use std::{
    cell::RefCell,
    sync::{atomic, Arc},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
#[cfg(feature = "discovery")]
use smg_worker::identity::endpoint::EndpointKey;
use smg_worker::identity::{
    basic::{ConnectionMode, Worker},
    builder::rank_url,
};
use tokio::{sync::watch, time};
use tonic::{Code, Status};
use tracing::{info, warn};

use super::{
    super::principal::Principal,
    worker_wire::{self, Refused},
};
use crate::{
    engine::view::WorkerId,
    service::{
        proto::{self, register_worker_request::Mode, worker_event::Event},
        replication::{Entry, Event as Written, Log},
    },
    store::{
        membership::{self, FactPastBound, Incarnations, WorkerFactsChange},
        LeadWord, MembershipChange, MemoryStore, Position, Registrant, WorkerFacts, WorkerPatch,
        WorkerRow, WorkerStatus,
    },
    worker_host::{
        asks_events_under, awaits_connect, dial_address, drain, keep_engine_id, lay, lay_one,
        lay_ready, stated, stating, take, Members, MembershipWriteOutcome, MembershipWriteRefused,
        MembershipWriter, Objects, Over, Precondition, Ready, Remover, RowRevision, Stated, Turn,
    },
};

const LEADS_NO_TERM: &str =
    "this replica's store does not lead the term the call was admitted under";
const INCARNATION_LIMIT: FactPastBound = FactPastBound {
    fact: "incarnation",
    why: "the worker incarnation count is exhausted",
};

pub(crate) const DEFAULT_DRAIN_DEADLINE: Duration =
    Duration::from_secs(smg_worker::worker::HealthCheckConfig::DEFAULT.drain_settle_secs);
const MAX_DRAIN_SLEEP: Duration = Duration::from_secs(86_400);
const DRAIN_RETRY: Duration = Duration::from_millis(100);

type Drains = FxHashMap<WorkerId, PendingDrain>;

#[derive(Clone, Copy)]
struct PendingDrain {
    term: u64,
    deadline: Option<Instant>,
    counted: bool,
}

fn drain_window(settle_secs: Option<u32>) -> Duration {
    settle_secs.map_or(DEFAULT_DRAIN_DEADLINE, |s| Duration::from_secs(s.into()))
}

pub(crate) struct MembershipCalls {
    store: Arc<MemoryStore>,
    /// Each run draws a base below `membership::HALF` in case a term recurs.
    base: u64,
    lives: Incarnations,
    log: Arc<Log>,
    turn: Mutex<()>,
    objects: Arc<Objects<Members>>,
    drains: Mutex<FxHashMap<WorkerId, PendingDrain>>,
}

fn invalid(refused: Refused) -> Status {
    Status::invalid_argument(format!("{}: {}", refused.path, refused.why))
}

const ABSENT: &str = "no worker is registered under the URL";
const MOVED: &str = "the row moved under the call";
const DRAINING: &str = "the worker under the URL is draining";

fn absent() -> Status {
    Status::not_found(ABSENT)
}

/// No call of the door moves another's row, so a second writer did.
fn moved() -> Status {
    Status::aborted(MOVED)
}

/// The words name the row's maker by its provider, never by its key, and never the URL.
fn made_by(row: &WorkerRow, caller: &Registrant) -> Result<(), Status> {
    row.made_by(caller)
        .map_err(|not| Status::permission_denied(not.to_string()))
}

const REGISTER: &str = "RegisterWorker";
const PATCH: &str = "PatchWorker";
const DEREGISTER: &str = "DeregisterWorker";

impl MembershipCalls {
    pub(crate) fn new(
        store: Arc<MemoryStore>,
        log: Arc<Log>,
        objects: Arc<Objects<Members>>,
    ) -> Self {
        Self::based(store, log, membership::base(), objects)
    }

    pub(crate) fn based(
        store: Arc<MemoryStore>,
        log: Arc<Log>,
        base: u64,
        objects: Arc<Objects<Members>>,
    ) -> Self {
        Self {
            store,
            base,
            lives: Incarnations::after(0),
            log,
            turn: Mutex::new(()),
            objects,
            drains: Mutex::new(FxHashMap::default()),
        }
    }

    /// `None`, with nothing written, where another writer moved the row under the turn or the log
    /// has left `term`.
    fn lay_row(
        &self,
        facts: WorkerFacts,
        maker: Registrant,
        term: u64,
    ) -> Option<MembershipChange> {
        self.objects
            .upsert_under(&self.store, facts, maker, Some(term))
            .inspect(|c| {
                if let MembershipChange::Replaced { old, .. } = *c {
                    self.disarm_drain(old, None);
                }
            })
    }

    fn patch_row(
        &self,
        id: WorkerId,
        patch: WorkerPatch,
        revision: u64,
        term: u64,
    ) -> Option<MembershipChange> {
        self.objects
            .patch_under(&self.store, id, patch, revision, Some(term))
    }

    fn take_row(&self, id: WorkerId, revision: u64, term: u64) -> Option<MembershipChange> {
        self.objects
            .remove_under(&self.store, id, revision, Some(term))
            .inspect(|_| self.disarm_drain(id, None))
    }

    fn active_leases(&self, id: WorkerId) -> usize {
        self.objects.load_of(id)
    }

    fn sync_armed(&self, drains: &mut Drains) -> bool {
        let idle = self.objects.idle_wake();
        let mut booked = idle.booked.lock();
        for id in booked.drain() {
            if let Some(d) = drains.get_mut(&id) {
                d.counted = true;
            }
        }
        let armed = drains.values().filter(|d| d.counted).count();
        idle.armed.store(armed, atomic::Ordering::SeqCst);
        idle.uncounted
            .store(drains.len() - armed, atomic::Ordering::SeqCst);
        drains.len() > armed
    }

    fn set_armed(&self, drains: &mut Drains) {
        if !self.sync_armed(drains) {
            return;
        }
        atomic::fence(atomic::Ordering::SeqCst);
        if drains.iter_mut().fold(false, |up, (&id, d)| {
            let hit = !d.counted && self.active_leases(id) > 0;
            d.counted |= hit;
            up || hit
        }) {
            self.sync_armed(drains);
        }
    }

    fn disarm_drain(&self, id: WorkerId, term: Option<u64>) {
        let mut drains = self.drains.lock();
        if drains
            .get(&id)
            .is_some_and(|d| term.is_none_or(|x| d.term == x))
        {
            drains.remove(&id);
            self.sync_armed(&mut drains);
        }
    }

    fn retain_drains(&self, drains: &mut Drains, mut keep: impl FnMut(u64) -> bool) -> bool {
        drains.retain(|_, d| keep(d.term));
        self.sync_armed(drains);
        !drains.is_empty()
    }

    fn rearm_drains(&self, term: u64, at: Instant) {
        self.in_turn(|| {
            let rows = self.objects.draining_control_rows();
            let mut drains = self.drains.lock();
            drains.retain(|_, d| d.term == term);
            for (id, settle, leases) in rows {
                let e = drains.entry(id).or_insert_with(|| PendingDrain {
                    term,
                    deadline: at.checked_add(drain_window(settle)),
                    counted: leases > 0,
                });
                e.counted |= leases > 0;
            }
            self.set_armed(&mut drains);
        });
    }

    fn connect_row(&self, id: WorkerId, revision: u64, term: u64) {
        let leads = || self.log.leads(term).is_ok();
        let word = Self::word(&leads, term);
        self.objects
            .connect_row_under(&self.store, id, revision, word);
    }

    /// Returns whether the row moved: a drain whose term ended by its event's place moves nothing.
    fn drain_row(&self, id: WorkerId, revision: u64, term: u64) -> bool {
        let leads = || self.log.leads(term).is_ok();
        let word = Self::word(&leads, term);
        self.objects
            .drain_row_under(&self.store, id, revision, word)
    }

    fn word(leads: &dyn Fn() -> bool, term: u64) -> LeadWord<'_> {
        LeadWord {
            leads,
            term: Some(term),
        }
    }

    /// Read the object's local status. Replies use published health.
    fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.objects.read_row(id)
    }

    fn row_under(&self, url: &str) -> Option<WorkerRow> {
        self.objects.read_row_under(url)
    }

    fn changed(
        &self,
        call: &'static str,
        by: &Principal,
        admitted: u64,
        write: impl FnOnce() -> bool,
    ) -> Result<proto::WorkerEvent, Status> {
        let ((), entry) = self
            .log
            .recorded(|| write().then_some(()))
            .ok_or_else(|| self.unwritten(admitted))?;
        let (epoch, event) = worker_wire::member_at(&entry, None).ok_or_else(moved)?;
        Ok(told(call, by, event, true, epoch, entry.at))
    }

    fn unchanged(
        &self,
        call: &'static str,
        by: &Principal,
        standing: WorkerRow,
    ) -> Result<proto::WorkerEvent, Status> {
        let (row, epoch, at) = self.published(standing)?;
        Ok(told(
            call,
            by,
            worker_wire::relabelled(&row),
            false,
            epoch,
            at,
        ))
    }

    fn published(&self, mut row: WorkerRow) -> Result<(WorkerRow, u64, Position), Status> {
        let (epoch, at) = self
            .store
            .published_health([&mut row], |_| false)
            .ok_or_else(moved)?;
        Ok((row, epoch, at))
    }

    fn rows_of(&self, engine: &str) -> Vec<WorkerRow> {
        self.objects.records_of(engine)
    }

    #[cfg_attr(
        not(any(test, feature = "discovery")),
        expect(dead_code, reason = "a row is found at the replica's own writer")
    )]
    fn asks_events(&self, facts: &WorkerFacts) -> bool {
        asks_events_under(facts, &self.store)
    }

    fn place(&self) -> Position {
        self.log.head()
    }

    fn audit(
        &self,
        call: &'static str,
        by: &Principal,
        wrote: MembershipWriteOutcome,
        asker: Option<&str>,
    ) {
        let (made, worker) = made(wrote);
        let (epoch, at) = (self.store.epoch(), self.place());
        audit_write(call, by, worker.0, made, epoch, at, asker);
    }

    fn check_writer(&self, term: u64) -> Result<(), MembershipWriteRefused> {
        self.check_term(term)
            .map_err(|status| MembershipWriteRefused::NotLeading(status.message().to_owned()))
    }

    // Count the changes write_row will use. A fresh lookup can see a different model list.
    fn check_registration(&self, term: u64, ready: &[Ready]) -> Result<(), MembershipWriteRefused> {
        self.check_writer(term)?;
        let needed = ready
            .iter()
            .filter(|(_, change)| matches!(change, None | Some((_, WorkerFactsChange::Another))))
            .count() as u64;
        if !self.lives.fits(term, self.base, needed) {
            return Err(MembershipWriteRefused::Past(INCARNATION_LIMIT));
        }
        Ok(())
    }

    // A follower could otherwise mint a number the leader has already used.
    fn next_life(&self, term: u64) -> Result<u64, MembershipWriteRefused> {
        self.check_writer(term)?;
        self.lives
            .next(term, self.base)
            .ok_or(MembershipWriteRefused::Past(INCARNATION_LIMIT))
    }

    fn check_term(&self, admitted: u64) -> Result<(), Status> {
        if self.log.leads(admitted).is_err() {
            return Err(Status::unavailable(LEADS_NO_TERM));
        }
        Ok(())
    }

    /// Where the admitted term has ended, the call says the store does not lead it, whatever
    /// refused the write; otherwise the row is taken as moved by another writer.
    fn unwritten(&self, admitted: u64) -> Status {
        self.check_term(admitted).err().unwrap_or_else(moved)
    }

    fn in_turn<T>(&self, call: impl FnOnce() -> T) -> T {
        let _turn = self.turn.lock();
        call()
    }

    fn call(
        &self,
        call: &'static str,
        by: &Principal,
        leading: impl FnOnce() -> Result<u64, Status>,
        write: impl FnOnce(u64) -> Result<proto::WorkerEvent, Status>,
    ) -> Result<proto::WorkerEvent, Status> {
        let answer = self.in_turn(|| leading().and_then(write));
        if let Err(refusal) = &answer {
            audit_refusal(call, by, refusal.code(), refusal.message(), None);
        }
        answer
    }

    #[cfg_attr(
        not(any(test, feature = "discovery")),
        expect(dead_code, reason = "the replica's own writer makes the call")
    )]
    fn writer_call<T>(
        &self,
        call: &'static str,
        by: &Principal,
        asker: Option<&str>,
        leading: impl FnOnce() -> Result<u64, Status>,
        write: impl FnOnce(u64) -> Result<T, MembershipWriteRefused>,
    ) -> Result<T, MembershipWriteRefused> {
        match self.in_turn(|| leading().map(write)) {
            Ok(Ok(answer)) => Ok(answer),
            Ok(Err(refusal)) => {
                let status = refused(&refusal);
                audit_refusal(call, by, status.code(), status.message(), asker);
                Err(refusal)
            }
            Err(status) => {
                audit_refusal(call, by, status.code(), status.message(), asker);
                Err(MembershipWriteRefused::NotLeading(
                    status.message().to_owned(),
                ))
            }
        }
    }

    pub(crate) fn register(
        &self,
        by: &Principal,
        leading: impl FnOnce() -> Result<u64, Status>,
        request: &proto::RegisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        self.call(REGISTER, by, leading, |term| {
            self.upsert(by, &Registrant::Control, term, request)
        })
    }

    fn upsert(
        &self,
        by: &Principal,
        maker: &Registrant,
        admitted: u64,
        request: &proto::RegisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let Some(spec) = &request.spec else {
            return Err(invalid(Refused {
                path: "spec",
                why: "a registration carries its spec",
            }));
        };
        let mode = match Mode::try_from(request.mode) {
            Ok(Mode::Unspecified | Mode::Add) => Mode::Add,
            Ok(mode) => mode,
            Err(_) => {
                return Err(invalid(Refused {
                    path: "mode",
                    why: "one of add, replace and upsert",
                }));
            }
        };
        if spec.dp_size > 1 {
            return self.upsert_ranks(by, maker, admitted, request, spec, mode);
        }
        // The standing row is read once the URL holds its own rules, and a new row's names are
        // checked after every field's own rule. A REPLACE of a URL that does not stand is not
        // found, whatever it leaves unsaid.
        let read = worker_wire::registration(spec, |url| self.row_under(url));
        let (mut facts, standing) = match read {
            Err(unnamed) if mode == Mode::Replace && worker_wire::of_a_new_row(&unnamed) => {
                return Err(absent());
            }
            read => read.map_err(invalid)?,
        };
        {
            let engine = standing
                .as_ref()
                .map_or(spec.url.as_str(), |row| dial_address(&row.facts));
            let mut ranks = self.rows_of(engine);
            ranks.retain(|row| row.facts.key != engine);
            if !ranks.is_empty() {
                if mode != Mode::Add {
                    for row in &ranks {
                        made_by(row, maker)?;
                    }
                }
                return Err(Status::failed_precondition(AS_RANKS));
            }
        }
        if request.wait_ready && facts.health.probes {
            return Err(invalid(NO_HANDSHAKE));
        }
        let new_life = match (mode, standing) {
            // An add changes no standing row, so it asks no maker: its
            // refusal is the same whoever made the row.
            (Mode::Add, Some(row)) => return Err(stands(&row)),
            (Mode::Replace, None) => return Err(absent()),
            (_, None) => true,
            (mode, Some(row)) => {
                // Ahead of the test of equal facts: a caller that did not
                // make the row is told so, and never that it stands unmoved.
                made_by(&row, maker)?;
                let laid = if mode == Mode::Replace {
                    WorkerFactsChange::Another
                } else {
                    keep_engine_id(&mut facts, &row, maker);
                    row.compare_new_facts(&facts)
                };
                match laid {
                    WorkerFactsChange::Unmoved => {
                        let (mut row, mut epoch, mut at) = self.published(row)?;
                        if awaits_connect(&row) {
                            self.connect_row(row.id, row.revision, admitted);
                            if request.wait_ready {
                                (row, epoch, at) = self.published(self.read(row.id)?)?;
                            }
                        }
                        let unmoved = worker_wire::relabelled(&row);
                        return Ok(told(REGISTER, by, unmoved, false, epoch, at));
                    }
                    WorkerFactsChange::InPlace => false,
                    WorkerFactsChange::Another => true,
                }
            }
        };
        worker_wire::room(&facts, &facts.labels, maker, "spec").map_err(invalid)?;
        if new_life {
            facts.incarnation = self.next_life(admitted).map_err(|why| refused(&why))?;
        }
        let (_, entry) = self
            .log
            .recorded(|| self.lay_row(facts, maker.clone(), admitted))
            .ok_or_else(|| self.unwritten(admitted))?;
        let row = registered_row(&entry)?;
        if !row.facts.health.probes {
            self.connect_row(row.id, row.revision, admitted);
        }
        if request.wait_ready {
            let (now, epoch, at) = self.published(row.clone())?;
            let (_, event) = worker_wire::member_at(&entry, Some(&now)).ok_or_else(moved)?;
            return Ok(told(REGISTER, by, event, true, epoch, at));
        }
        let (epoch, event) = worker_wire::member_at(&entry, None).ok_or_else(moved)?;
        Ok(told(REGISTER, by, event, true, epoch, entry.at))
    }

    pub(crate) fn patch(
        &self,
        by: &Principal,
        leading: impl FnOnce() -> Result<u64, Status>,
        request: &proto::PatchWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        self.call(PATCH, by, leading, |term| {
            self.relabel(by, &Registrant::Control, term, request)
        })
    }

    fn relabel(
        &self,
        by: &Principal,
        maker: &Registrant,
        admitted: u64,
        request: &proto::PatchWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let standing = self.guarded(maker, request.worker_id, request.revision)?;
        let Some(patch) = worker_wire::patch(request, &standing.facts).map_err(invalid)? else {
            return self.unchanged(PATCH, by, standing);
        };
        if let Some(labels) = &patch.labels {
            worker_wire::room(&standing.facts, labels, &standing.maker, "labels")
                .map_err(invalid)?;
        }
        self.changed(PATCH, by, admitted, || {
            self.patch_row(standing.id, patch, standing.revision, admitted)
                .is_some()
        })
    }

    pub(crate) fn deregister(
        &self,
        by: &Principal,
        leading: impl FnOnce() -> Result<u64, Status>,
        request: &proto::DeregisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        self.call(DEREGISTER, by, leading, |term| {
            self.remove(by, &Registrant::Control, term, request)
        })
    }

    fn remove(
        &self,
        by: &Principal,
        maker: &Registrant,
        admitted: u64,
        request: &proto::DeregisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let standing = self.guarded(maker, request.worker_id, request.revision)?;
        let (id, rev) = (standing.id, standing.revision);
        let window = drain_window(standing.facts.drain_settle_secs);
        if !request.drain || window.is_zero() {
            return self.changed(DEREGISTER, by, admitted, || {
                self.take_row(id, rev, admitted).is_some()
            });
        }
        let had_leases = self.active_leases(id) > 0;
        let at = time::Instant::now().into_std();
        let event = if standing.status == WorkerStatus::Draining {
            self.unchanged(DEREGISTER, by, standing)?
        } else {
            self.changed(DEREGISTER, by, admitted, || {
                self.drain_row(id, rev, admitted)
            })?
        };
        let drain = PendingDrain {
            term: admitted,
            deadline: at.checked_add(window),
            counted: had_leases || self.active_leases(id) > 0,
        };
        {
            let mut drains = self.drains.lock();
            let e = drains.entry(id).or_insert(drain);
            if e.term == admitted {
                e.counted |= drain.counted;
            } else {
                *e = drain;
            }
            self.set_armed(&mut drains);
        }
        self.objects.idle_wake().wake.notify_one();
        Ok(event)
    }

    pub(crate) fn sweep_drains(
        &self,
        by: &Principal,
        leading: &impl Fn() -> Result<u64, Status>,
        at: Instant,
    ) -> Option<Instant> {
        let ready = {
            let mut drains = self.drains.lock();
            if drains.is_empty() {
                return None;
            }
            self.sync_armed(&mut drains);
            let mut ready: Vec<_> = drains
                .iter()
                .filter_map(|(&id, &d)| {
                    let due = d.deadline.is_some_and(|x| at >= x)
                        || (d.counted && self.active_leases(id) == 0);
                    due.then_some((id, d))
                })
                .collect();
            if ready.is_empty() {
                return drains.values().filter_map(|d| d.deadline).min();
            }
            let Ok(term) = leading() else {
                let left = self.retain_drains(&mut drains, |t| self.log.leads(t).is_ok());
                return left.then(|| at + DRAIN_RETRY);
            };
            self.retain_drains(&mut drains, |t| t == term);
            ready.retain(|&(_, d)| d.term == term);
            ready
        };
        let mut retry = false;
        for (id, d) in ready {
            retry |= self.in_turn(|| {
                let live = leading();
                if live.as_ref().ok().copied() != Some(d.term) {
                    let dead = live.is_ok() || self.log.leads(d.term).is_err();
                    return dead.then(|| self.disarm_drain(id, Some(d.term))).is_none();
                }
                let Some(row) = self.row(id).filter(|r| r.status == WorkerStatus::Draining && r.maker == Registrant::Control) else {
                    self.disarm_drain(id, None);
                    return false;
                };
                let (active, expired) = (self.active_leases(id), d.deadline.is_some_and(|x| at >= x));
                if !expired && (!d.counted || active > 0) {
                    return false;
                }
                if self.changed(DEREGISTER, by, d.term, || self.take_row(row.id, row.revision, d.term).is_some()).is_ok() {
                    if expired && active > 0 {
                        let secs = drain_window(row.facts.drain_settle_secs).as_secs();
                        warn!(worker = %format_args!("{:016x}", row.id.0), active_leases = active, drain_window_secs = secs, "drain deadline elapsed with active leases still held; removing worker");
                    }
                    return false;
                }
                let gone = self.log.leads(d.term).is_err() || self.row(id).is_none();
                gone.then(|| self.disarm_drain(id, Some(d.term))).is_none()
            });
        }
        retry
            .then(|| at + DRAIN_RETRY)
            .or_else(|| self.drains.lock().values().filter_map(|d| d.deadline).min())
    }

    pub(crate) async fn run_drains(
        self: Arc<Self>,
        by: Principal,
        leading: impl Fn() -> Result<u64, Status>,
        mut led: watch::Receiver<Option<u64>>,
        mut stop: watch::Receiver<bool>,
    ) {
        let wake = Arc::clone(self.objects.idle_wake());
        let (mut seen_term, mut led_open) = (None, true);
        while !*stop.borrow() {
            let notified = wake.wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let now = time::Instant::now().into_std();
            let told = *led.borrow_and_update();
            let next = match told {
                Some(term) => {
                    let mut retry = None;
                    if seen_term != Some(term) || wake.rescan.load(atomic::Ordering::SeqCst) {
                        if leading().ok() == Some(term) {
                            wake.rescan.store(false, atomic::Ordering::SeqCst);
                            seen_term = Some(term);
                            self.rearm_drains(term, now);
                        } else {
                            retry = Some(now + DRAIN_RETRY);
                        }
                    }
                    self.sweep_drains(&by, &leading, now)
                        .into_iter()
                        .chain(retry)
                        .min()
                }
                None => {
                    seen_term = None;
                    self.retain_drains(&mut self.drains.lock(), |t| self.log.leads(t).is_ok());
                    None
                }
            };
            let cap = next.map(|d| now.checked_add(MAX_DRAIN_SLEEP).map_or(d, |c| d.min(c)));
            tokio::select! {
                () = &mut notified => {}
                () = time::sleep_until(time::Instant::from_std(cap.unwrap_or(now))), if cap.is_some() => {}
                res = led.changed(), if led_open => led_open = res.is_ok(),
                _ = stop.wait_for(|stop| *stop) => break,
            }
        }
    }

    /// The maker is tested first: a caller that did not make the row is told so whatever revision
    /// it read.
    fn guarded(&self, maker: &Registrant, id: u64, revision: u64) -> Result<WorkerRow, Status> {
        let row = self
            .row(WorkerId(id))
            .ok_or_else(|| Status::not_found("no worker has the id"))?;
        made_by(&row, maker)?;
        if row.revision == revision {
            Ok(row)
        } else {
            Err(Status::failed_precondition(format!(
                "the row is at revision {}",
                row.revision
            )))
        }
    }

    fn read(&self, id: WorkerId) -> Result<WorkerRow, Status> {
        self.row(id).ok_or_else(moved)
    }
}

const NO_HANDSHAKE: Refused = Refused {
    path: "wait_ready",
    why: "no handshake runs in this build: only a worker whose checks are off is ready at once",
};

fn stands(row: &WorkerRow) -> Status {
    Status::already_exists(format!(
        "the URL is registered as worker {:016x} at revision {}",
        row.id.0, row.revision
    ))
}

const AS_RANKS: &str =
    "the worker stands as ranks: a registration states its width, or its ranks are removed first";

fn refused(refusal: &MembershipWriteRefused) -> Status {
    match refusal {
        MembershipWriteRefused::NotRegistrant(why) => Status::permission_denied(why.as_str()),
        MembershipWriteRefused::Past(INCARNATION_LIMIT) => {
            Status::resource_exhausted(INCARNATION_LIMIT.why)
        }
        MembershipWriteRefused::Past(past) => {
            Status::invalid_argument(format!("{}: {}", past.fact, past.why))
        }
        MembershipWriteRefused::Absent => absent(),
        MembershipWriteRefused::NotLeading(why) => Status::unavailable(why.as_str()),
        MembershipWriteRefused::Moved => moved(),
        MembershipWriteRefused::Stands => {
            Status::already_exists("a worker is registered under the URL")
        }
        MembershipWriteRefused::Draining => Status::failed_precondition(DRAINING),
        MembershipWriteRefused::OutOfScope => {
            Status::permission_denied(MembershipWriteRefused::OUT_OF_SCOPE)
        }
    }
}

fn made(wrote: MembershipWriteOutcome) -> (&'static str, WorkerId) {
    match wrote {
        MembershipWriteOutcome::Registered(id) => ("registered", id),
        MembershipWriteOutcome::InPlace(id) => ("relabelled", id),
        MembershipWriteOutcome::Another { new, .. } => ("replaced", new),
        MembershipWriteOutcome::Unmoved(id) => ("nothing", id),
        MembershipWriteOutcome::Draining(id) => ("status", id),
        MembershipWriteOutcome::Removed(id) => ("removed", id),
    }
}

struct CallTurn<'a> {
    door: &'a MembershipCalls,
    by: &'a Principal,
    term: u64,
    laid: RefCell<Vec<Entry>>,
}

fn registered_row(entry: &Entry) -> Result<&WorkerRow, Status> {
    match &entry.event {
        Written::Member { row: Some(row), .. } => Ok(row),
        _ => Err(moved()),
    }
}

impl CallTurn<'_> {
    fn record(&self, write: impl FnOnce() -> Option<MembershipChange>) -> Option<MembershipChange> {
        let (change, entry) = self.door.log.recorded(write)?;
        self.laid.borrow_mut().push(entry);
        Some(change)
    }
}

impl Turn for CallTurn<'_> {
    fn asks_events(&self, facts: &WorkerFacts) -> bool {
        self.door.asks_events(facts)
    }

    fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.door.row(id)
    }

    fn row_under(&self, url: &str) -> Option<WorkerRow> {
        self.door.row_under(url)
    }

    fn rows_of(&self, engine: &str) -> Vec<WorkerRow> {
        self.door.rows_of(engine)
    }

    fn upsert(&self, facts: WorkerFacts, maker: Registrant) -> Option<MembershipChange> {
        self.record(|| self.door.lay_row(facts, maker, self.term))
    }

    fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange> {
        self.record(|| self.door.take_row(id, revision, self.term))
    }

    fn connect(&self, id: WorkerId, revision: u64) {
        self.door.connect_row(id, revision, self.term);
    }

    fn drain(&self, id: WorkerId, revision: u64) -> bool {
        self.door.drain_row(id, revision, self.term)
    }

    fn check_term(&self) -> Result<(), MembershipWriteRefused> {
        self.door.check_writer(self.term)
    }

    fn life(&self) -> Result<u64, MembershipWriteRefused> {
        self.door.next_life(self.term)
    }

    /// The call's own rules spoke where each rank's facts were read.
    fn room(&self, _: &WorkerFacts, _: &Registrant) -> Result<(), MembershipWriteRefused> {
        Ok(())
    }

    fn told(&self, wrote: MembershipWriteOutcome) {
        self.door.audit(REGISTER, self.by, wrote, None);
    }
}

impl MembershipCalls {
    fn upsert_ranks(
        &self,
        by: &Principal,
        maker: &Registrant,
        admitted: u64,
        request: &proto::RegisterWorkerRequest,
        spec: &proto::WorkerSpec,
        mode: Mode,
    ) -> Result<proto::WorkerEvent, Status> {
        let width = worker_wire::width(spec).map_err(invalid)?;
        let mut ready: Vec<Ready> = Vec::with_capacity(usize::from(width));
        let mut stood = Vec::with_capacity(usize::from(width));
        for rank in 0..width {
            let url = rank_url(&spec.url, usize::from(rank));
            let read = worker_wire::rank_registration(spec, (&url, rank, width), |url| {
                self.row_under(url)
            });
            let (mut facts, standing) = match read {
                Err(unnamed) if mode == Mode::Replace && worker_wire::of_a_new_row(&unnamed) => {
                    return Err(absent());
                }
                read => read.map_err(invalid)?,
            };
            if request.wait_ready && facts.health.probes {
                return Err(invalid(NO_HANDSHAKE));
            }
            let laid = match (mode, &standing) {
                (Mode::Replace, None) => return Err(absent()),
                (_, None) => None,
                (Mode::Add, Some(row)) => {
                    // A probe may have written the engine's id onto a rank an add laid before it
                    // lost its lead; the same add called again is silent of it, and the rank keeps
                    // it.
                    keep_engine_id(&mut facts, row, maker);
                    Some((row.id, row.compare_new_facts(&facts)))
                }
                (mode, Some(row)) => {
                    made_by(row, maker)?;
                    let laid = if mode == Mode::Replace {
                        WorkerFactsChange::Another
                    } else {
                        keep_engine_id(&mut facts, row, maker);
                        row.compare_new_facts(&facts)
                    };
                    Some((row.id, laid))
                }
            };
            worker_wire::room(&facts, &facts.labels, maker, "spec").map_err(invalid)?;
            ready.push((facts, laid));
            stood.push(standing);
        }
        let turn = CallTurn {
            door: self,
            by,
            term: admitted,
            laid: RefCell::new(Vec::new()),
        };
        let fits = |ready: &[Ready]| self.check_registration(admitted, ready);
        let wrote = lay_ready(&turn, maker, mode == Mode::Add, ready, fits).map_err(|refusal| {
            match (&refusal, stood.iter().flatten().next()) {
                (MembershipWriteRefused::Stands, Some(row)) => stands(row),
                _ => refused(&refusal),
            }
        })?;
        let laid = turn.laid.into_inner();
        let mut entries = laid.iter();
        for (row, outcome) in stood.iter_mut().zip(&wrote) {
            if !matches!(outcome, MembershipWriteOutcome::Unmoved(_)) {
                let entry = entries.next().ok_or_else(moved)?;
                *row = if request.wait_ready {
                    Some(registered_row(entry)?.clone())
                } else {
                    None
                };
            }
        }
        let (epoch, at) = self
            .store
            .published_health(stood.iter_mut().flatten(), |row| {
                !request.wait_ready && awaits_connect(row)
            })
            .ok_or_else(moved)?;
        let mut entries = laid.iter();
        let mut rows = Vec::with_capacity(wrote.len());
        for (rank, wrote) in wrote.into_iter().enumerate() {
            let now = stood.get(rank).and_then(Option::as_ref);
            let event = if matches!(wrote, MembershipWriteOutcome::Unmoved(_)) {
                worker_wire::relabelled(now.ok_or_else(moved)?)
            } else {
                let entry = entries.next().ok_or_else(moved)?;
                worker_wire::member_at(entry, now).ok_or_else(moved)?.1
            };
            rows.push(worker_wire::rank_row(event).ok_or_else(moved)?);
        }
        Ok(worker_wire::event(
            Event::Ranks(proto::RankRows { rows }),
            at.seq,
            epoch,
            at.term,
        ))
    }
}

#[cfg_attr(
    not(any(test, feature = "discovery")),
    expect(dead_code, reason = "the replica's discovery owns the door")
)]
pub(crate) struct ReplicaMembershipWriter {
    door: Arc<MembershipCalls>,
    by: Principal,
    leading: Box<dyn Fn() -> Result<u64, Status> + Send + Sync>,
}

#[cfg_attr(
    not(any(test, feature = "discovery")),
    expect(dead_code, reason = "the host supplies the principal and fence")
)]
impl ReplicaMembershipWriter {
    const REGISTRATION: &str = "worker registration";

    pub(crate) fn new(
        door: Arc<MembershipCalls>,
        by: Principal,
        leading: impl Fn() -> Result<u64, Status> + Send + Sync + 'static,
    ) -> Self {
        Self {
            door,
            by,
            leading: Box::new(leading),
        }
    }

    fn call<T>(
        &self,
        call: &'static str,
        asker: Option<&str>,
        write: impl FnOnce(u64) -> Result<T, MembershipWriteRefused>,
    ) -> Result<T, MembershipWriteRefused> {
        self.door
            .writer_call(call, &self.by, asker, || (self.leading)(), write)
    }

    /// A row the write registered or gave its URL's next life is sent the connect signal, checked
    /// or not; a host-local (ZMQ) one waits for its handshake.
    fn lay_rows(
        &self,
        maker: &Registrant,
        expect: Precondition,
        rows: &[Stated<'_>],
        built: &[Arc<dyn Worker>],
    ) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
        self.call(Self::REGISTRATION, None, |term| {
            let turn = self.turn(term);
            let wrote = lay(&turn, maker, expect, rows, |ready| {
                self.door.check_registration(term, ready)
            })?;
            // The outcomes start with one a stated row, in the rows' order.
            for (worker, made) in built.iter().zip(&wrote) {
                let id = match *made {
                    MembershipWriteOutcome::Registered(id) => id,
                    MembershipWriteOutcome::Another { new, .. } => new,
                    MembershipWriteOutcome::InPlace(_)
                    | MembershipWriteOutcome::Unmoved(_)
                    | MembershipWriteOutcome::Draining(_)
                    | MembershipWriteOutcome::Removed(_) => continue,
                };
                if *worker.connection_mode() == ConnectionMode::Zmq {
                    continue;
                }
                if let Some(row) = turn.row(id) {
                    turn.connect(row.id, row.revision);
                }
            }
            Ok(wrote)
        })
    }

    fn audit(&self, call: &'static str, wrote: MembershipWriteOutcome, asker: Option<&str>) {
        self.door.audit(call, &self.by, wrote, asker);
    }

    fn turn(&self, term: u64) -> ReplicaTurn<'_> {
        ReplicaTurn { host: self, term }
    }

    fn removal(
        &self,
        call: &'static str,
        by: Remover<'_>,
        write: impl FnOnce(u64) -> Result<MembershipWriteOutcome, MembershipWriteRefused>,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        let asker = Some(match by {
            Remover::Registrant(Registrant::Control) => "control call",
            Remover::Registrant(Registrant::Provider(provider)) => provider.provider(),
            Remover::Provider(name) => name,
            Remover::Health(_) => "health",
        });
        self.call(call, asker, |term| {
            write(term).inspect(|wrote| self.audit(call, *wrote, asker))
        })
    }
}

#[cfg_attr(
    not(any(test, feature = "discovery")),
    expect(dead_code, reason = "the host reads the term for each registration")
)]
struct ReplicaTurn<'a> {
    host: &'a ReplicaMembershipWriter,
    term: u64,
}

impl Turn for ReplicaTurn<'_> {
    fn asks_events(&self, facts: &WorkerFacts) -> bool {
        self.host.door.asks_events(facts)
    }

    fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.host.door.row(id)
    }

    fn row_under(&self, url: &str) -> Option<WorkerRow> {
        self.host.door.row_under(url)
    }

    fn rows_of(&self, engine: &str) -> Vec<WorkerRow> {
        self.host.door.rows_of(engine)
    }

    #[cfg(feature = "discovery")]
    fn discovery_rows_at(&self, endpoint: &EndpointKey) -> Vec<WorkerRow> {
        self.host.door.objects.discovery_records_at(endpoint)
    }

    fn upsert(&self, facts: WorkerFacts, maker: Registrant) -> Option<MembershipChange> {
        self.host.door.lay_row(facts, maker, self.term)
    }

    fn remove(&self, id: WorkerId, revision: u64) -> Option<MembershipChange> {
        self.host.door.take_row(id, revision, self.term)
    }

    fn connect(&self, id: WorkerId, revision: u64) {
        self.host.door.connect_row(id, revision, self.term);
    }

    fn drain(&self, id: WorkerId, revision: u64) -> bool {
        self.host.door.drain_row(id, revision, self.term)
    }

    fn check_term(&self) -> Result<(), MembershipWriteRefused> {
        self.host.door.check_writer(self.term)
    }

    fn life(&self) -> Result<u64, MembershipWriteRefused> {
        self.host.door.next_life(self.term)
    }

    fn room(&self, facts: &WorkerFacts, maker: &Registrant) -> Result<(), MembershipWriteRefused> {
        worker_wire::wire_reach(facts.wire_modes, facts.reachable_from, "row.wire")
            .and_then(|()| worker_wire::carried(facts))
            .and_then(|()| worker_wire::room(facts, &facts.labels, maker, "row"))
            .map_err(|refusal| {
                MembershipWriteRefused::Past(FactPastBound {
                    fact: refusal.path,
                    why: refusal.why,
                })
            })
    }

    fn told(&self, wrote: MembershipWriteOutcome) {
        self.host
            .audit(ReplicaMembershipWriter::REGISTRATION, wrote, None);
    }
}

impl MembershipWriter for ReplicaMembershipWriter {
    fn found(
        &self,
        maker: &Registrant,
        expect: Precondition,
        url: &str,
        state: &dyn Fn(Option<&WorkerFacts>) -> WorkerFacts,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.call(Self::REGISTRATION, None, |term| {
            lay_one(&self.turn(term), maker, expect, url, state)
        })
    }

    fn found_rows(
        &self,
        maker: &Registrant,
        expect: Precondition,
        built: &[Arc<dyn Worker>],
        over: Option<Over<'_>>,
    ) -> Result<Vec<MembershipWriteOutcome>, MembershipWriteRefused> {
        stating(built, over, stated, |rows| {
            self.lay_rows(maker, expect, rows, built)
        })
    }

    fn drained(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.removal("worker drain", by, |term| {
            drain(&self.turn(term), by, url, seen)
        })
    }

    fn gone(
        &self,
        by: Remover<'_>,
        url: &str,
        seen: RowRevision,
    ) -> Result<MembershipWriteOutcome, MembershipWriteRefused> {
        self.removal("worker removal", by, |term| {
            take(&self.turn(term), by, url, seen)
        })
    }
}

/// Never log the URL: it may carry a credential.
fn told(
    call: &'static str,
    by: &Principal,
    event: Event,
    wrote: bool,
    membership_epoch: u64,
    at: Position,
) -> proto::WorkerEvent {
    let (made, worker) = match &event {
        Event::Registered(row) => ("registered", row.id),
        Event::Relabelled(row) => ("relabelled", row.id),
        Event::Replaced(replaced) => ("replaced", replaced.new.as_ref().map_or(0, |row| row.id)),
        Event::Removed(removed) => ("removed", removed.worker_id),
        Event::Status(status) => ("status", status.worker_id),
        Event::Snapshot(_) | Event::Needs(_) | Event::SnapshotRequired(_) | Event::Ranks(_) => {
            ("", 0)
        }
    };
    let made = if wrote { made } else { "nothing" };
    audit_write(call, by, worker, made, membership_epoch, at, None);
    worker_wire::event(event, at.seq, membership_epoch, at.term)
}

fn audit_write(
    call: &'static str,
    by: &Principal,
    worker: u64,
    made: &str,
    membership_epoch: u64,
    at: Position,
    asker: Option<&str>,
) {
    info!(
        call,
        by = %by.subject,
        worker = %format_args!("{worker:016x}"),
        made,
        membership_epoch,
        seq = at.seq,
        term = at.term,
        asker,
        "membership write"
    );
}

fn audit_refusal(call: &'static str, by: &Principal, code: Code, why: &str, asker: Option<&str>) {
    info!(call, by = %by.subject, ?code, why, asker, "membership call refused");
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/membership/tests.rs"]
pub(crate) mod tests;
