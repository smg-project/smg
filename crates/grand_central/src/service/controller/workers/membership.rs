//! Control calls and [`ReplicaMembershipWriter`] share one turn. Each write answers with its
//! watch event. Waiting calls can refresh health. A ranked reply covers all its writes at
//! one final position. A call that wrote nothing reports the current position. A watcher
//! past the reported position has seen the call's own row or status entry; an overload
//! clear the call's rebuild journals can land after it.
//!
//! A registered row is pending. One whose checks are off is sent the store's connect signal at
//! once: the registrant says "do not check", never "healthy", and says it of its own registration
//! alone (one that states no policy is checked, whatever stood under its URL). A row the replica's
//! writer built from a worker it dialed is sent it too ([`ReplicaMembershipWriter::lay_rows`]). A
//! signal that was not written is sent again by a registration of equal facts: an upsert, or the
//! same add of several rows tried again ([`awaits_connect`]). An add refused over a standing row
//! or a whole standing engine, and a term's start, send none.
//!
//! A registration that states several ranks is one write: every rule holds before its first
//! write, so a refusal writes nothing, except that a lead lost between two ranks leaves the
//! ranks written before it ([`Precondition::Absent`]). A registration of one rank for an
//! engine that stands as ranks is refused: a plain row beside its ranks is the engine twice.
//!
//! A control call's upsert, replacement, patch or removal checks the row's maker
//! ([`Registrant`]) whole before its revision. A second writer (discovery, a standby's apply on
//! a replica that also serves) breaks a mode's test: it and the door then go through the
//! store's compare-and-write.
//!
//! # Invariants
//! - The door is the process's only membership writer: a call's read, its write and its read
//!   back run under the door's one lock, so a mode's test and the answered row are exact.
//! - A call reads its term under the lock, first: one that waited its turn writes under the
//!   term of its own minute or is refused, never under a term read before the wait.
//! - A call reads rows off the worker objects and writes through them ([`Objects`]), which
//!   decisions read: one behind an acknowledged registration, drain or removal sees its write.
//! - A row or a status is written under its call's admitted term or not at all ([`Log::leads`]
//!   has the lock order); a row write or drain not taken answers [`MembershipCalls::unwritten`].
//! - Each life of a URL has its own number ([`membership::life`]): a patch's or removal's guard
//!   names one registration, never a later one (at a later run under one term, by the draw only).

use std::{cell::RefCell, sync::Arc};

use parking_lot::Mutex;
use smg_worker::identity::{
    basic::{ConnectionMode, Worker},
    builder::rank_url,
};
use tonic::{Code, Status};
use tracing::info;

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

/// A registration's refusal where the store's log does not lead the term the
/// call was admitted under.
const LEADS_NO_TERM: &str =
    "this replica's store does not lead the term the call was admitted under";
const INCARNATION_LIMIT: FactPastBound = FactPastBound {
    fact: "incarnation",
    why: "the worker incarnation count is exhausted",
};

/// The control calls that write worker membership, over one store.
pub(crate) struct MembershipCalls {
    store: Arc<MemoryStore>,
    /// Each run draws a base below `membership::HALF` in case a term recurs.
    base: u64,
    lives: Incarnations,
    /// The log the store journals to: where an answer reads its place.
    log: Arc<Log>,
    /// One call at a time, from its read to its read back.
    turn: Mutex<()>,
    /// The replica's worker objects: a call's write of a row is decided over them, and its
    /// write of a status goes through them ([`Self::connect_row`], [`Self::drain_row`]).
    objects: Arc<Objects<Members>>,
}

fn invalid(refused: Refused) -> Status {
    Status::invalid_argument(format!("{}: {}", refused.path, refused.why))
}

const ABSENT: &str = "no worker is registered under the URL";
const MOVED: &str = "the row moved under the call";
const DRAINING: &str = "the worker under the URL is draining";

/// A `REPLACE` of a URL no row stands under.
fn absent() -> Status {
    Status::not_found(ABSENT)
}

/// A row that left or moved between a call's read and its write: no call of
/// the door does that to another, so a second writer did.
fn moved() -> Status {
    Status::aborted(MOVED)
}

/// A write of a row by a caller that did not make it. The words name the
/// row's maker by its provider, never by its key, and never the URL. A
/// caller of that provider under another key is told so: where a new worker
/// took an address, its provider takes the old one away by the old key.
fn made_by(row: &WorkerRow, caller: &Registrant) -> Result<(), Status> {
    row.made_by(caller)
        .map_err(|not| Status::permission_denied(not.to_string()))
}

/// The contract's names of the door's three calls, as an audit line says
/// them.
const REGISTER: &str = "RegisterWorker";
const PATCH: &str = "PatchWorker";
const DEREGISTER: &str = "DeregisterWorker";

impl MembershipCalls {
    /// The door over `store`, the log it journals to and `objects`, the
    /// holder of the replica's worker objects, which its decisions read.
    /// The count of lives starts at a draw for this run.
    pub(crate) fn new(
        store: Arc<MemoryStore>,
        log: Arc<Log>,
        objects: Arc<Objects<Members>>,
    ) -> Self {
        Self::based(store, log, membership::base(), objects)
    }

    /// The door over `store`, its log and `objects`, its count starting at
    /// `base`, below `membership::HALF`. A run draws it, a case fixes it.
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
        }
    }

    /// The door's write of a registration's facts, in its turn, decided over the worker objects
    /// ([`Objects::upsert_under`]) under `term`, the term the call was admitted under: the
    /// store's journal takes the row's event only while the log leads it. `None`, with nothing
    /// written, where another writer moved the row under the turn or the log has left `term`
    /// ([`Self::unwritten`]).
    fn lay_row(
        &self,
        facts: WorkerFacts,
        maker: Registrant,
        term: u64,
    ) -> Option<MembershipChange> {
        self.objects
            .upsert_under(&self.store, facts, maker, Some(term))
    }

    /// The door's write of a patch, as [`Self::lay_row`] writes a
    /// registration.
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

    /// The door's removal of a row, as [`Self::lay_row`] writes a
    /// registration.
    fn take_row(&self, id: WorkerId, revision: u64, term: u64) -> Option<MembershipChange> {
        self.objects
            .remove_under(&self.store, id, revision, Some(term))
    }

    /// The door's connect signal for a row whose checks are off, in its turn: written on the
    /// row's worker object, and the store is told ([`Objects::connect_row_under`]), with the word
    /// of `term`, the term the call was admitted under, and the term itself. A call whose term
    /// ended while the write waited for a lock writes nothing, and the store's journal takes the
    /// status only while the log leads `term`.
    fn connect_row(&self, id: WorkerId, revision: u64, term: u64) {
        let leads = || self.log.leads(term).is_ok();
        let word = Self::word(&leads, term);
        self.objects
            .connect_row_under(&self.store, id, revision, word);
    }

    /// The door's drain of a row, as [`Self::connect_row`] writes a
    /// status, with the word of `term` and the term. Whether the row
    /// moved: a drain whose term ended by its event's place moves nothing,
    /// as one whose row left the revision.
    fn drain_row(&self, id: WorkerId, revision: u64, term: u64) -> bool {
        let leads = || self.log.leads(term).is_ok();
        let word = Self::word(&leads, term);
        self.objects
            .drain_row_under(&self.store, id, revision, word)
    }

    /// The door's word for a status it writes under `term`: `leads`, its
    /// read of the log, and the term for the store's journal.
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

    /// The door's read of the rows that name `engine`, as [`Self::row`]
    /// reads one.
    fn rows_of(&self, engine: &str) -> Vec<WorkerRow> {
        self.objects.records_of(engine)
    }

    /// Whether a found row of `facts` asks for its engine's cache events,
    /// under the generation in force at the door's store
    /// ([`asks_events_under`]).
    #[cfg_attr(
        not(any(test, feature = "discovery")),
        expect(dead_code, reason = "a row is found at the replica's own writer")
    )]
    fn asks_events(&self, facts: &WorkerFacts) -> bool {
        asks_events_under(facts, &self.store)
    }

    /// The log's place: read after a call's write, that write's own or one
    /// past it.
    fn place(&self) -> Position {
        self.log.head()
    }

    /// The audit line of what `call`, from `by`, made of a row: `wrote`
    /// names the row and what was made of it. The line carries the store's
    /// epoch and the log's place ([`Self::place`]), both read here.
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

    /// The refusal of a call whose write the store did not take, asked behind that write. Where
    /// the term the call was admitted under has ended by this ask, the call says the store does
    /// not lead it, whatever refused the write: the row need not have moved. Otherwise it is
    /// refused as one whose row another writer moved: the table did not hold what the holder read.
    fn unwritten(&self, admitted: u64) -> Status {
        self.check_term(admitted).err().unwrap_or_else(moved)
    }

    /// Run `call` in the door's turn: one call at a time, from its read to
    /// its read back. The turn is let go when `call` returns.
    fn in_turn<T>(&self, call: impl FnOnce() -> T) -> T {
        let _turn = self.turn.lock();
        call()
    }

    /// One call of the door, admitted from `by`: its turn, the term `leading` (the service's read
    /// of the fence) tells once the turn is held, its write under that term, and the audit line
    /// of a refusal. Every call leaves a line with its caller: a write's is [`told`]'s, a
    /// refusal's says its code and its words, which hold no URL. The replica's worker objects
    /// hold the write when the call answers.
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

    /// One call of the replica's own writer ([`ReplicaMembershipWriter`]),
    /// from `by`: its turn, the term `leading` (the replica's read of the
    /// fence) tells once the turn is held, and its write under that term.
    /// A refusal, the fence's or the write's, leaves its audit line once
    /// the turn is let go, with `asker` where the write was asked for.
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
            // The worker objects hold the write when the call answers, as
            // behind a control call's ([`Self::call`]).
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

    /// `RegisterWorker`, admitted from `by` under the term `leading` reads.
    ///
    /// `ADD` (and no mode) wants the URL absent; `REPLACE` wants it standing and makes its next
    /// incarnation; `UPSERT` registers an absent URL and lays the registration over a standing
    /// row: equal facts write no row and answer the row unmoved, a change of role, wire or models
    /// is a new incarnation, any other change is made in place. Over a draining row an `UPSERT`
    /// is the URL's next incarnation, whatever its facts.
    ///
    /// A registration whose checks are off ends with its row's connect signal, and so does an
    /// `UPSERT` of equal facts where the row waits for that signal still ([`awaits_connect`]).
    /// `wait_ready` is honoured where the checks are off (the answer is the row read after its
    /// connect signal, written or not) and refused otherwise: no handshake runs here.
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

    /// The write of [`Self::register`], in the door's turn, from `maker`.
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
        if let Some(expected) = request.expected_revision {
            if expected == 0 {
                return Err(invalid(Refused {
                    path: "expected_revision",
                    why: "a revision is at least 1",
                }));
            }
            if mode == Mode::Add {
                return Err(invalid(Refused {
                    path: "expected_revision",
                    why: "a revision precondition applies only to replace and upsert",
                }));
            }
            if spec.dp_size > 1 {
                return Err(invalid(Refused {
                    path: "expected_revision",
                    why: "a revision precondition applies to one row, not ranks",
                }));
            }
        }
        if spec.dp_size > 1 {
            return self.upsert_ranks(by, maker, admitted, request, spec, mode);
        }
        // The standing row is read once the URL holds its own rules, and a new row's names are
        // checked after every field's own rule. A REPLACE or revision-guarded UPSERT of an absent
        // URL is not found, whatever it leaves unsaid.
        let expects_row = mode == Mode::Replace || request.expected_revision.is_some();
        let read = worker_wire::registration(spec, |url| self.row_under(url));
        let (mut facts, standing) = match read {
            Err(unnamed) if expects_row && worker_wire::of_a_new_row(&unnamed) => {
                return Err(absent());
            }
            read => read.map_err(invalid)?,
        };
        // An engine that stands as ranks refuses a registration of one row. The ranks are asked
        // under the address the standing row dials, its key where it names no engine. A caller
        // that did not make the ranks is told so first, unless it adds: an add asks no maker.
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
            (_, None) if request.expected_revision.is_some() => return Err(absent()),
            (_, None) => true,
            (mode, Some(row)) => {
                // Ahead of the revision and equal-facts tests: a caller that did not
                // make the row is told so, whatever revision it read.
                made_by(&row, maker)?;
                if request
                    .expected_revision
                    .is_some_and(|expected| row.revision != expected)
                {
                    return Err(Status::failed_precondition(format!(
                        "the row is at revision {}",
                        row.revision
                    )));
                }
                let laid = if mode == Mode::Replace {
                    WorkerFactsChange::Another
                } else {
                    // The row keeps its engine's KV transfer id where the
                    // registration is silent of it: equal facts then
                    // answer the row unmoved.
                    keep_engine_id(&mut facts, &row, maker);
                    row.compare_new_facts(&facts)
                };
                match laid {
                    WorkerFactsChange::Unmoved => {
                        // Equal facts write no row. A row that waits for its connect signal
                        // still is sent it again under this call's term; a call that waits
                        // answers the row read behind it, as a registration that wrote does.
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
        // The row's bound holds with its maker: the facts' own was told
        // where they were read.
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

    /// `PatchWorker`, admitted from `by` under the term `leading` reads: the
    /// labels merged, the overload block replaced when present, under the
    /// revision the caller read. A patch that changes nothing writes nothing.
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

    /// The write of [`Self::patch`], in the door's turn, from `maker`,
    /// under `admitted`, the term the call was admitted under.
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

    /// `DeregisterWorker`, admitted from `by` under the term `leading`
    /// reads, under the revision the caller read. A drain moves the row to
    /// draining and answers the status change; no lease is counted here, so
    /// the row leaves by a later call without the flag. A drain of a
    /// draining row writes nothing and answers the row unmoved.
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

    /// The write of [`Self::deregister`], in the door's turn, from `maker`.
    /// A drain is no exception: it is a write of the row, and it goes
    /// with the word of `admitted`, the term the call was admitted under.
    fn remove(
        &self,
        by: &Principal,
        maker: &Registrant,
        admitted: u64,
        request: &proto::DeregisterWorkerRequest,
    ) -> Result<proto::WorkerEvent, Status> {
        let standing = self.guarded(maker, request.worker_id, request.revision)?;
        if request.drain && standing.status == WorkerStatus::Draining {
            return self.unchanged(DEREGISTER, by, standing);
        }
        self.changed(DEREGISTER, by, admitted, || {
            if request.drain {
                self.drain_row(standing.id, standing.revision, admitted)
            } else {
                self.take_row(standing.id, standing.revision, admitted)
                    .is_some()
            }
        })
    }

    /// The row under `id` when `maker` made it and `revision` is the one it
    /// stands at. The maker is tested first: a caller that did not make the
    /// row is told so whatever revision it read.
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

/// A `wait_ready` where no handshake ends the wait.
const NO_HANDSHAKE: Refused = Refused {
    path: "wait_ready",
    why: "no handshake runs in this build: only a worker whose checks are off is ready at once",
};

/// An add of a URL a row stands under, whoever made the row.
fn stands(row: &WorkerRow) -> Status {
    Status::already_exists(format!(
        "the URL is registered as worker {:016x} at revision {}",
        row.id.0, row.revision
    ))
}

/// A registration of one row for an engine that stands as ranks.
const AS_RANKS: &str =
    "the worker stands as ranks: a registration states its width, or its ranks are removed first";

/// The host door's refusal as a call's answer and an audit line's words.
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

/// What a write made of its row, as its audit line names it, and the row.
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

/// A control call that states several ranks keeps the term of the call,
/// each row as its write left it for the call's answer,
/// and each write's audit line as it lands. A call refused behind its
/// first write leaves the lines of the writes that stand.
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
    /// The write of a registration that states more than one rank, in the door's turn, from
    /// `maker`: each rank's row is stated by the call's own rules, then the host door's routine
    /// ([`lay_ready`]) runs the group's rule, the rows that leave and the writes. The answer tells
    /// each rank in rank order, then each of the engine's rows that left, under the one place read
    /// after the call's last write. A call that waits answers each row after its connect signal.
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
                // An add asks its maker of no row: the group's rule says
                // which standing ranks are the same add's.
                (Mode::Add, Some(row)) => {
                    // A probe may have written the engine's id onto a rank
                    // an add laid before it lost its lead. The same add
                    // called again is silent of it, and the rank keeps it.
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
            // An add refused where a rank it states stands names that row,
            // as a call of one row does.
            match (&refusal, stood.iter().flatten().next()) {
                (MembershipWriteRefused::Stands, Some(row)) => stands(row),
                _ => refused(&refusal),
            }
        })?;
        let laid = turn.laid.into_inner();
        let mut entries = laid.iter();
        // An unchanged rank has no write. Only a waiting call needs to
        // refresh the health of a rank it wrote.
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

/// A controller replica's own membership writer: the same calls for the
/// program's own writers, sharing the turn of its control calls.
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

    /// Open the host's door with the principal its calls name and the
    /// replica's read of the leading term.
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
        // The door reads the term and makes the write in its own turn, and
        // writes a refusal's audit line ([`MembershipCalls::writer_call`]).
        self.door
            .writer_call(call, &self.by, asker, || (self.leading)(), write)
    }

    /// The registration's write of `rows`, in the door's turn, under the term read there. `built`
    /// holds the dialed workers of the rows, one per row in order, or none where the caller states
    /// facts alone. A row the write registered or gave its URL's next life is sent the connect
    /// signal under that term, checked or not, as a gateway's registration leaves its worker; a
    /// host-local (ZMQ) one waits for its handshake. An unmoved or in-place row keeps its status.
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

    // The controller builds each object from its row: the facts alone. The
    // built workers say which rows the registration dialed ([`Self::lay_rows`]).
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

/// The call's answer at `at`, the log's place after the call, and its audit
/// line: the call, who it was from, the worker, what the call made of it
/// (`nothing` where it wrote no row: a connect signal has no line of its
/// own) and that place. Never the URL: it may carry a credential.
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
