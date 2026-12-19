//! Which gateways are present, as the controller sees them.
//!
//! A gateway is present from its `Welcome` until one grace period after its last session
//! ended, extended by at most one more period while a session it replaced still runs. When
//! presence ends, the store drops the gateway's leases and vetoes in one call, and the
//! engine drops its tickets ([`Gateways::sweep`]).
//!
//! Terms: a gateway's *row* is its entry in the table; a session's *seat* is its place in
//! the row ([`SessionPlace`]). A gateway's *current* session is its newest one, for as long
//! as that one has not ended (`standing` in the code); a replaced session is never current
//! again. To *release* a gateway is to end its presence and drop its leases, vetoes and
//! tickets ([`Gateways::end`]). A veto's *hold* is the part of it no rule lifts
//! ([`hold_of`]).
//!
//! Invariants:
//! - Presence is computed from the clock at each query; no task notifies readers. The
//!   sweep only releases, so a late sweep changes no answer.
//! - Leadership ([`Fence`]): this table releases no gateway while the fence is closed. On taking
//!   the lead, every absent gateway's grace period restarts, since none could reconnect
//!   here meanwhile. A `Hello` is seated only under the term the table's own fence read
//!   shows under its lock ([`Refused::Stepped`]).
//! - Lock order: the table lock, then any store lock. The table lock is held across the
//!   store release, so a gateway is never welcomed and then released.
//! - A replaced session checks its seat before each frame, without a lock, and applies no
//!   frame after it is notified. A frame already past the check may still be written, so
//!   the gateway is not released while that session runs. A session that never ends holds
//!   the row one extra period; what it writes after that stays in the store until the
//!   gateway is welcomed and released again.
//! - Vetoes are recorded per kind. The store shows one veto per gateway and worker, with
//!   two expiry times: the latest across the unexpired kinds (so one kind clearing never
//!   lifts another), and the hold, the latest across the kinds no rule lifts. Vetoes are
//!   written through the seat under the table lock, so a replaced session writes none. A
//!   veto leaves with its worker's row and with the gateway's presence.
//! - Bounds: a ceiling of rows ([`Refused::Full`]; a present gateway's `Hello` always
//!   fits) and one subject per key ([`Refused::AnotherSubject`]).
//! - The count of present gateways ([`Gateways::stated`]) goes in every session frame; a
//!   gateway divides each `share: auto` limit by it. It changes at a `Welcome` and at
//!   sweep passes, and sessions that read counts are notified once per pass
//!   ([`Gateways::counts`]). No count is stated while not leading, or for one grace period
//!   after taking the lead.

use std::{
    collections::BTreeSet,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::{
    sync::{watch, Mutex as AsyncMutex, Notify},
    time::MissedTickBehavior,
};
use tracing::{info, warn};

use crate::{
    engine::view::WorkerId,
    service::{elector::Fence, proto::gateway_veto::Kind, protocol::frame_ranges::VETOES_MAX},
    store::{GatewayId, MemoryStore, VetoWrite},
    worker_host::{KvTables, SentTrees},
};

/// A worker's veto ends, one per kind number; usually one or two.
type Ends = Vec<(i32, Instant)>;

/// The latest of a worker's ends: the end the store shows.
fn latest(ends: &[(i32, Instant)]) -> Option<Instant> {
    ends.iter().map(|&(_, end)| end).max()
}

/// The one kind the rule for when every worker is vetoed (`shed_when_all_vetoed`) may lift
/// as a last resort: `KIND_LIVENESS`, a doubt about the worker's liveness.
const LIVENESS: i32 = Kind::Liveness as i32;

/// The veto's hold, which the store shows beside the latest end: the latest end of the kinds
/// no rule lifts. Every kind but [`LIVENESS`] holds, including a breaker's open window and any
/// kind number this build does not know.
fn hold_of(ends: &[(i32, Instant)]) -> Option<Instant> {
    let holding = ends.iter().filter(|&&(kind, _)| kind != LIVENESS);
    holding.map(|&(_, end)| end).max()
}

/// Most veto kinds one worker holds for one gateway. Kinds are keyed by number, so without a
/// cap a peer would choose how many. The contract defines two.
pub(crate) const KINDS_MAX: usize = 8;

/// Bytes kept of a gateway's reason for refusing a pushed spec, so a peer's text uses no more
/// controller memory.
pub(crate) const ANSWER_ERROR_MAX: usize = 256;

/// Bytes kept of a `Hello`'s zone, the same bound as a worker's zone. A longer zone is kept
/// as none.
pub(crate) const ZONE_MAX: usize = 256;

/// A row as an operator snapshot reads it: its plain fields, copied under the table lock
/// ([`Gateways::seen`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Seen {
    pub(crate) gateway: GatewayId,
    /// The verified subject.
    pub(crate) subject: String,
    /// The generation of the latest session's last accepting answer to a pushed spec; `0`
    /// before the first.
    pub(crate) accepted: u64,
    /// When the last session ended; `None` while one is current.
    pub(crate) gone: Option<Instant>,
    /// From the latest session's `Hello`; zero and empty until it is recorded.
    pub(crate) protocol: u32,
    pub(crate) zone: String,
}

/// A gateway's answer (`SpecAck`) to a spec its session pushed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SpecAnswer {
    pub(crate) generation: u64,
    pub(crate) accepted: bool,
    /// The gateway's reason for a refusal, at most [`ANSWER_ERROR_MAX`] bytes.
    pub(crate) error: String,
}

/// Whether `list` holds more than [`KINDS_MAX`] kinds for one worker. Such a `Hello` is
/// refused whole, before anything is applied.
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

/// What became of a veto a session sent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Vetoed {
    /// Written: the store shows the latest unexpired end of the worker's kinds, or no veto
    /// if none is unexpired.
    Shown,
    /// The store has no row for the worker: the veto is dropped.
    NoWorker,
    /// The session is no longer its gateway's current one: nothing is written.
    Replaced,
    /// The worker already holds [`KINDS_MAX`] kinds and the veto would add one: nothing changes.
    Full,
    /// The gateway already holds [`VETOES_MAX`] vetoes and the veto would add one: nothing
    /// changes.
    Over,
}

/// Why a `Hello` cannot take a seat or finish restoring its pages.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Refused {
    /// A gateway of another subject is present under the same key.
    AnotherSubject,
    /// The session counter is exhausted.
    Exhausted,
    /// The table is at its ceiling and this `Hello` would add a row.
    Full { ceiling: usize },
    /// Another session took this gateway's place before its `Welcome`.
    Replaced,
    /// The fence closed (`None`) or opened under a later term after the session read its `Hello`.
    Stepped { read: u64, shown: Option<u64> },
}

pub(super) fn check_hello_term(read: u64, shown: Option<u64>) -> Result<(), Refused> {
    if shown != Some(read) {
        return Err(Refused::Stepped { read, shown });
    }
    Ok(())
}

/// How long a reconnect waits between looks at the frames it waits for.
const REPORTS_POLL: Duration = Duration::from_millis(1);

/// The presence table.
pub(crate) struct Gateways {
    /// How long a gateway stays present after its last session ended.
    grace: Duration,
    ceiling: usize,
    fence: Arc<Fence>,
    store: Arc<MemoryStore>,
    table: Mutex<Table>,
    /// The replica's trees of sent prefixes, if its worker objects keep any
    /// ([`Self::keeping`]). Their pass runs on the sweep's clock.
    trees: Option<Arc<SentTrees>>,
    /// The replica's KV tables, where its worker objects keep any
    /// ([`Self::reading`]): the sweep holds the standing document's block
    /// size against each model's block size of record there
    /// ([`Self::unlike_block_sizes`]).
    sizes: Option<Arc<KvTables>>,
    /// What the sweep said last of each model whose block size of record
    /// is not the standing document's: the document's size, then the
    /// model's ([`Self::unlike_block_sizes`]). The same two say nothing
    /// again. A lock of its own, which the sweep alone takes: no `Hello`
    /// and no session's word of its presence waits for a pass's read.
    said: Mutex<FxHashMap<String, (u32, u32)>>,
    /// The count of present gateways that frames state ([`Self::stated`]). Written under the
    /// table lock whenever a row comes or goes and at each sweep pass; read without it.
    stated: AtomicU32,
    /// Counts sweep passes that found the count changed. Sessions whose gateway reads counts
    /// wait on it ([`Self::counts`]); no other session is woken.
    passes: watch::Sender<u64>,
    /// The tables' count of block-size changes ([`KvTables::block_sizes_epoch`]) as the sweep's
    /// last pass read it. The same sessions wait on it ([`Self::resized`]).
    resized: watch::Sender<u32>,
}

#[derive(Default)]
struct Table {
    rows: FxHashMap<GatewayId, Row>,
    /// The next instant each row needs a sweep visit, ordered by instant.
    /// A row has at most one entry, kept in step with [`Row::deadline`].
    deadlines: BTreeSet<(Instant, GatewayId)>,
    /// The highest term the table was read under since this replica last led. `None` after a
    /// read that found the fence closed, and before the first read.
    led: Option<u64>,
    /// When this replica last took the lead, by the table's fence read ([`Gateways::observe`]);
    /// `None` before the first time. No count is stated for one grace period after it
    /// ([`Gateways::count`]).
    took: Option<Instant>,
    /// Whether the stated count changed since the last sweep pass ([`Gateways::restate`]). That
    /// pass notifies the sessions.
    moved: bool,
    /// Numbers every welcomed session and is never reset, so a session's number is unique
    /// whatever happens to its gateway's row.
    sessions: u64,
}

struct Row {
    /// The verified subject. A key holds one ([`Refused::AnotherSubject`]).
    subject: String,
    /// The number of the gateway's latest session, `0` before the first. A stream's end counts
    /// for the row only while this is still that stream's number.
    session: u64,
    /// When the last session ended; `None` while one is current.
    gone: Option<Instant>,
    /// Notifies the current session when a newer one replaces it.
    superseded: Arc<Replaced>,
    /// A reconnect waits for the last batch that passed the previous session's seat check.
    restoring: Arc<AsyncMutex<()>>,
    /// Replaced sessions that have not ended. The gateway is not released while one runs: a
    /// frame past its seat check may still be written.
    replaced: Vec<Weak<Replaced>>,
    /// This gateway's vetoes per worker, kind by kind: a record of what was written to the store.
    /// An end in the past is no veto.
    vetoes: FxHashMap<WorkerId, Ends>,
    /// How many ends the record holds, over all workers.
    held: usize,
    /// No recorded end is earlier than this. Writing an end lowers it; an end that leaves does
    /// not raise it; [`Row::prune`] resets it to the earliest end left. `None` only while the
    /// record holds no end.
    next_end: Option<Instant>,
    /// The current session's last answer to a pushed spec; `None` from each `Welcome` until the
    /// first.
    answered: Option<SpecAnswer>,
    /// The generation of that session's last accepting answer; `0` from each `Welcome` until
    /// the first. A refusal changes nothing. After the session ends it stays.
    accepted: u64,
    /// From the latest session's `Hello`: its protocol version, and the gateway's zone (empty if
    /// it stated none or one over [`ZONE_MAX`] bytes). Zero and empty from a `Welcome` until
    /// [`SessionPlace::said`]. The version is shared with every [`Presence`] of the gateway:
    /// written under the table lock, read without it ([`Presence::speaks`]).
    protocol: Arc<AtomicU32>,
    zone: String,
    /// This row's entry in [`Table::deadlines`].
    deadline: Option<Instant>,
    /// The membership epoch at the last check for workers whose rows left ([`Row::left`]);
    /// `None` before the first. Rows leave only by membership writes, so one check per epoch
    /// finds them all.
    left_at: Option<u64>,
    /// Dropped with the row, which ends every [`Presence`] of the gateway.
    ended: watch::Sender<()>,
}

/// How a session learns that a newer one replaced it: the `told` flag is checked before
/// every frame without a lock, and the notification ends a stream that waits.
#[derive(Default)]
struct Replaced {
    told: AtomicBool,
    wake: Notify,
}

/// A current session's seat in the table. Dropping it ends the session.
pub(crate) struct SessionPlace {
    gateways: Arc<Gateways>,
    gateway: GatewayId,
    session: u64,
    superseded: Arc<Replaced>,
    restoring: Arc<AsyncMutex<()>>,
}

impl Row {
    /// Drops the ends in the past and recounts. Walks the record only once its earliest end may
    /// have passed.
    fn prune(&mut self, now: Instant) {
        if self.next_end.is_none_or(|next| next > now) {
            return;
        }
        let mut held = 0;
        let mut next_end = None;
        self.vetoes.retain(|_, ends| {
            // One pass drops the past ends and finds the earliest end left.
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

    /// Drops the ends of workers whose rows left since they were recorded: the store shows no
    /// veto of `gateway` on them. Called only when the gateway's cap blocks a frame, at most
    /// once per membership epoch.
    fn left(&mut self, store: &MemoryStore, gateway: GatewayId, now: Instant) {
        self.vetoes
            .retain(|worker, _| store.vetoed(gateway, *worker, now));
        self.held = self.vetoes.values().map(Vec::len).sum();
    }
}

impl SessionPlace {
    /// Resolves when a newer session of the gateway replaces this one.
    pub(crate) async fn superseded(&self) {
        self.superseded.wake.notified().await;
    }

    /// Whether a newer session of the gateway replaced this one. Checked before each frame is
    /// applied, without a lock.
    pub(crate) fn replaced(&self) -> bool {
        self.superseded.told.load(Ordering::Acquire)
    }

    /// The table's grace period, which the session's `Welcome` states.
    pub(crate) fn grace(&self) -> Duration {
        self.gateways.grace()
    }

    /// Sets one kind's veto on `worker` until `until`, or lifts it, at `now`. The other kinds'
    /// ends stay; the store shows their latest end and their hold ([`hold_of`]).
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

    /// Records this session's `Hello` (protocol version and zone, empty if none) if it is still
    /// current. An operator snapshot shows both.
    pub(crate) fn said(&self, protocol: u32, zone: &str) {
        self.gateways
            .say(self.gateway, self.session, protocol, zone);
    }

    /// Replaces the gateway's vetoes with the `Hello`'s full list: a veto missing from it is
    /// lifted. Returns how many ends are kept.
    pub(crate) fn restore(&self, vetoes: &[(WorkerId, i32, Instant)], now: Instant) -> usize {
        self.gateways
            .restore(self.gateway, self.session, vetoes, now)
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

    /// Waits until every frame handed before the call is applied. A file's mark may also cover
    /// frames handed after the call.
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

    /// Runs `write`, a frame's change to the gateway's leases, unless a newer session took the
    /// seat. Under the lock a reconnect's restore takes, so its wait for reports covers the frame.
    pub(super) async fn if_seated<T>(&self, write: impl FnOnce() -> T) -> Option<T> {
        let _batch = self.restoring.lock().await;
        (!self.replaced()).then(write)
    }

    /// Queue the first frame before another session can take this seat.
    pub(super) fn send_welcome(&self, term: u64, send: impl FnOnce(u32)) -> Result<(), Refused> {
        let _seat = self.gateways.table.lock();
        self.if_current(term, || send(self.gateways.stated()))
    }
}

impl Drop for SessionPlace {
    fn drop(&mut self) {
        // The session ended. No grace period starts if a newer session is current, the
        // period already runs, or the row was released.
        self.gateways
            .gone(self.gateway, self.session, &self.superseded, Instant::now());
    }
}

/// A gateway's presence as a decide stream holds it: its end, and the protocol version of
/// the gateway's current session.
#[derive(Clone)]
pub(crate) struct Presence {
    end: watch::Receiver<()>,
    speaks: Arc<AtomicU32>,
}

impl Presence {
    /// Whether the presence ended: one atomic load, where polling [`Presence::ended`] takes the
    /// watch's lock.
    pub(crate) fn is_ended(&self) -> bool {
        self.end.is_closed()
    }

    /// Resolves when the presence ended.
    pub(crate) async fn ended(&mut self) {
        // Nothing is ever sent: the row owns the sender and drops it when presence ends.
        while self.end.changed().await.is_ok() {}
    }

    /// The protocol version the gateway's current session stated in its `Hello`; `0` until then.
    /// One load, without a lock: a replacing session writes the shared value, and every stream
    /// of the gateway reads it at its next frame.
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
            resized: watch::Sender::new(0),
        }
    }

    /// Makes the sweep also run the pass of `trees`, the replica's trees of sent prefixes
    /// ([`Self::run`]).
    #[must_use]
    pub(crate) fn keeping(mut self, trees: Option<Arc<SentTrees>>) -> Self {
        self.trees = trees;
        self
    }

    /// The table whose sweep also holds the standing document's block size
    /// against the block sizes of record in `sizes`, the replica's KV
    /// tables ([`Self::unlike_block_sizes`]).
    #[must_use]
    pub(crate) fn reading(mut self, sizes: Option<Arc<KvTables>>) -> Self {
        self.sizes = sizes;
        self
    }

    pub(crate) fn grace(&self) -> Duration {
        self.grace
    }

    /// The gateway count this replica's frames state (`ControllerFrame.gateways`): its rows. A
    /// gateway counts from its `Welcome` until the sweep releases it, up to a tenth of the
    /// grace period after its period ended; the count a gateway reads includes itself.
    ///
    /// `0` states no count, and the gateway keeps its previous one. A replica that does not
    /// lead states `0`, and so does a new leader for one grace period: its table refills one
    /// `Hello` at a time, and an early count of one or two would give each early gateway the
    /// whole of what the count divides. Read without a lock.
    pub(crate) fn stated(&self) -> u32 {
        self.stated.load(Ordering::Acquire)
    }

    /// A receiver of the sweep passes that found the count changed ([`Self::sweep`]). A session
    /// whose gateway reads counts waits on it and restates the count if its last frame stated
    /// another ([`Self::stated`]): one frame per session per pass. Notifying at each change
    /// instead would wake every such session at each `Hello` of a wave of gateways.
    pub(crate) fn counts(&self) -> watch::Receiver<u64> {
        self.passes.subscribe()
    }

    /// A receiver of the sweep passes that found a block size of record moved ([`Self::sweep`]),
    /// each with the tables' count of such moves. A session whose gateway reads its frames waits
    /// on it and tells the sizes anew where it stated them under another count: one frame per
    /// session per pass, however many sizes moved.
    pub(crate) fn resized(&self) -> watch::Receiver<u32> {
        self.resized.subscribe()
    }

    /// The count the table states at `now` ([`Self::stated`]).
    fn count(&self, table: &Table, now: Instant) -> u32 {
        let fills = |took: Instant| now.saturating_duration_since(took) < self.grace;
        if table.led.is_none() || table.took.is_some_and(fills) {
            return 0;
        }
        u32::try_from(table.rows.len()).unwrap_or(u32::MAX)
    }

    /// Writes the count at `now` ([`Self::count`]) under the table lock, and marks it moved if
    /// it changed: the next sweep pass notifies the sessions ([`Self::counts`]).
    fn restate(&self, table: &mut Table, now: Instant) {
        let count = self.count(table, now);
        if self.stated.swap(count, Ordering::AcqRel) != count {
            table.moved = true;
        }
    }

    /// The next instant a row needs pruning or may be over. A gone row is
    /// first asked at one grace period; if a replaced session still runs,
    /// it is asked once more at the hard two-period limit.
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

    /// Replaces one row's scheduled instant, keeping one index entry per row.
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

    /// Seats a session of `gateway` at `now` under `term`, the session's own fence read, which
    /// the table's read under its lock must also show. A current session of the gateway is
    /// replaced. A gateway whose period ended before this `Hello` but was not swept yet is
    /// released first, so the new presence starts with nothing of the old one.
    ///
    /// # Errors
    ///
    /// - [`Refused::Exhausted`]: checked first; nothing is read or changed.
    /// - [`Refused::Stepped`]: the fence no longer shows `term`. Nothing is seated, replaced
    ///   or released.
    /// - [`Refused::AnotherSubject`]: a gateway of another subject is present under the key.
    /// - [`Refused::Full`]: a new row would pass the ceiling. A row whose period is over counts
    ///   until the next sweep pass.
    pub(crate) fn welcome(
        self: &Arc<Self>,
        gateway: GatewayId,
        subject: &str,
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        let mut table = self.table.lock();
        let Some(session) = table.sessions.checked_add(1) else {
            return Err(Refused::Exhausted);
        };
        let shown = self.fence.leader_term(now);
        self.observe(&mut table, shown, now);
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
                self.end(vec![(gateway, row)]);
            }
        }
        match table.rows.get(&gateway) {
            // One key, one subject: two subjects with one fingerprint are never one
            // gateway. The present gateway is not touched.
            Some(row) if row.subject != subject => {
                warn!(
                    present = %row.subject,
                    refused = %subject,
                    "a Hello's subject shares its key with a present gateway of another subject: refused"
                );
                return Err(Refused::AnotherSubject);
            }
            // A new row past the ceiling. The table has no gauge: this log line and the
            // refusal are the only signal.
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
            // The replaced session runs until it reads the flag: the row waits for its end.
            row.replaced.retain(|session| session.strong_count() > 0);
            row.replaced.push(Arc::downgrade(&row.superseded));
        }
        row.session = session;
        row.gone = None;
        // The new session is pushed the spec again and answers for itself: nothing the
        // previous session said carries over.
        row.answered = None;
        row.accepted = 0;
        row.protocol.store(0, Ordering::Release);
        row.zone.clear();
        row.superseded = Arc::new(Replaced::default());
        let superseded = Arc::clone(&row.superseded);
        let restoring = Arc::clone(&row.restoring);
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        // The count includes the gateway from its `Welcome`.
        self.restate(&mut table, now);
        Ok(SessionPlace {
            gateways: Arc::clone(self),
            gateway,
            session,
            superseded,
            restoring,
        })
    }

    /// The gateway's presence at `now` for a decide stream; `None` if it is not present.
    pub(crate) fn presence(&self, gateway: GatewayId, now: Instant) -> Option<Presence> {
        let mut table = self.table.lock();
        self.observe(&mut table, self.fence.leader_term(now), now);
        let row = table.rows.get(&gateway)?;
        (!self.over(row, now)).then(|| Presence {
            end: row.ended.subscribe(),
            speaks: Arc::clone(&row.protocol),
        })
    }

    /// The subject of `gateway` if the table holds its row: current, in its grace period, or
    /// over but not yet swept. An operator snapshot names a lease's gateway by it.
    pub(crate) fn subject(&self, gateway: GatewayId) -> Option<String> {
        let table = self.table.lock();
        table.rows.get(&gateway).map(|row| row.subject.clone())
    }

    /// Removes and returns the earliest of `deadlines` if it is due at `now`; otherwise leaves
    /// the set as it is.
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

    /// One sweep pass at `now`: every gateway whose period is over is released, in one store
    /// write for all. Returns how many were released. A replica that does not lead at `now`
    /// releases nothing.
    ///
    /// The pass then restates the count ([`Self::count`]). If it changed since the last pass,
    /// at a `Welcome` or here, the current sessions that read counts are notified once
    /// ([`Self::counts`]).
    ///
    /// The pass also warns, once a model, where the standing document
    /// counts a prompt's blocks by another size than the model's block
    /// size of record ([`Self::unlike_block_sizes`]). Where a size of record moved since the
    /// last pass, the sessions that tell the sizes are notified once ([`Self::resized`]).
    pub(crate) fn sweep(&self, now: Instant) -> usize {
        let mut table = self.table.lock();
        if !self.observe(&mut table, self.fence.leader_term(now), now) {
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
        self.end(gone);
        self.restate(&mut table, now);
        if std::mem::take(&mut table.moved) {
            self.passes.send_modify(|passes| *passes += 1);
            // The engine of this replica's store gets the same count, for the series
            // that shows it (`smg_policy_hosts`); that engine still applies each limit
            // whole. It gets none while frames state none.
            if let Some(hosts) = NonZeroU32::new(self.stated()) {
                self.store
                    .with_snapshot(|world| world.front().set_hosts(hosts));
            }
        }
        // The block sizes are read and said with the table's lock let go:
        // no `Hello` waits for the read or for a line.
        drop(table);
        if let Some(sizes) = self.sizes.as_ref() {
            let moves = sizes.block_sizes_epoch();
            self.resized
                .send_if_modified(|last| std::mem::replace(last, moves) != moves);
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
    /// with the same size, is not seen to leave. A document that omits `view.block_size` or reads no
    /// block says nothing and lets go what the sweep said, so the next one
    /// that reads a block says its sizes anew. The document is read whole:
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
        let of_record = sizes.block_sizes();
        let mut said = self.said.lock();
        // What was said goes whole, and the walk keeps anew each model that
        // differs now: one that left the tables, or whose size is the
        // document's, is kept no more.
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

    /// The sweep task: a pass every tenth of the grace period until `stop`, off every stream's
    /// path. The same tick ends workers absent past their time, with their session pins
    /// ([`MemoryStore::end_gone`]), and expires the due leases of files whose decider waits for a
    /// job ([`MemoryStore::expire`]). It runs the upkeep of the engine of the store's current
    /// spec, which has no task of its own here, and hands the due pass of the sent-prefix trees
    /// to a blocking thread, so no tick waits for it.
    pub(crate) async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut tick = tokio::time::interval((self.grace / 10).max(Duration::from_millis(1)));
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    let now = Instant::now();
                    self.sweep(now);
                    // Workers absent past their time end here, with their session pins.
                    self.store.end_gone(now);
                    // So do leases past their dispatch deadline in a lease file whose
                    // decider waits for a job; a working decider ends its own file's leases.
                    drop(self.store.expire(now));
                    // The upkeep of the current spec's engine, which a gateway runs on that
                    // engine's own task: expired session keys leave, and so do sent-prefix
                    // records of models with no worker left. Every replica runs it, leading
                    // or not. The sent-prefix trees report their due work (departed workers,
                    // trees past their cadence) under the same spec.
                    let due = self.store.deciding(|world| {
                        world.applied().sweep(now);
                        let trees = self.trees.as_ref()?;
                        trees.due(world.spec(), now)
                    });
                    if let Some(pass) = due {
                        drop(tokio::task::spawn_blocking(move || pass.run()));
                    }
                }
                _ = stop.wait_for(|stop| *stop) => break,
            }
        }
    }

    /// The row of `gateway` while `session` is its standing (current) session; `None` for a
    /// session that was replaced or has ended.
    fn standing(table: &mut Table, gateway: GatewayId, session: u64) -> Option<&mut Row> {
        table
            .rows
            .get_mut(&gateway)
            .filter(|row| row.session == session && row.gone.is_none())
    }

    /// A veto frame of session `session` of `gateway`, under the table lock: one kind's end on
    /// `worker` set or lifted, then one store write of what the store shows.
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
        // A worker removed since the last write took its vetoes with its row, and one
        // registered again starts clean: where the record holds an unexpired end (`stands`)
        // and the store shows none, the record's ends go. The store checks this under the locks its
        // write takes, so no row leaves and returns between the check and the write.
        let mut stands = !ends.is_empty();
        let vetoed = loop {
            if until.is_some() {
                let kinds = ends.len() >= KINDS_MAX;
                if kinds || row.held + ends.len() >= VETOES_MAX {
                    // A cap blocks only while the recorded ends are unexpired (`stands`):
                    // checked without writing.
                    if stands && !self.store.vetoed(gateway, worker, now) {
                        ends.clear();
                        stands = false;
                        continue;
                    }
                    // One kind more than a worker may hold: the unexpired ends stay, and the
                    // store is not written.
                    if kinds {
                        break Vetoed::Full;
                    }
                    // One veto more than the gateway may hold, after dropping the past ends
                    // and then the ends of rows that left: the cap counts the vetoes the
                    // store shows.
                    row.prune(now);
                    if row.held + ends.len() >= VETOES_MAX {
                        // Rows leave only by membership writes, each of which moves the
                        // epoch, read here before the walk: the store is asked once per
                        // epoch, and a frame refused again under it asks nothing. The prune
                        // above walks the record only past its earliest end.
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
            // The frame's own end counts toward the hold unless its kind is the one a
            // rule lifts.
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
                // The row left since the record was written: its ends went with it, and
                // the frame is written again on its own.
                VetoWrite::Left => {
                    ends.clear();
                    stands = false;
                }
                // No worker row: the veto is dropped and nothing of it is kept.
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
        vetoed
    }

    /// Records session `session`'s answer to a pushed spec under the table lock, if that
    /// session is current. Returns whether the row's answer changed: never for a replaced
    /// session or an answer the row already holds.
    fn answer(&self, gateway: GatewayId, session: u64, answer: SpecAnswer) -> bool {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return false;
        };
        let changed = row.answered.as_ref() != Some(&answer);
        if changed {
            // A refusal changes nothing: the gateway runs the spec it last accepted.
            if answer.accepted {
                row.accepted = answer.generation;
            }
            row.answered = Some(answer);
        }
        changed
    }

    /// Records what session `session`'s `Hello` said, under the table lock, if that session is
    /// current. A zone over [`ZONE_MAX`] bytes is kept as none.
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

    /// Every row at `now`, current or in its grace period, as an operator snapshot reads it,
    /// under one hold of the table lock. The leadership rule is applied first
    /// ([`Self::observe`]), as at every fence read of the table. Only plain fields are copied,
    /// in no order. A row whose period is over but not yet swept is left out.
    pub(crate) fn seen(&self, now: Instant) -> Vec<Seen> {
        let mut table = self.table.lock();
        self.observe(&mut table, self.fence.leader_term(now), now);
        let held = table.rows.iter().filter(|(_, row)| !self.over(row, now));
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

    /// The last answer to a pushed spec of each gateway whose session is current and gave one,
    /// sorted by subject. Bounded by the table's ceiling.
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

    /// A `Hello`'s veto list for session `session` of `gateway`, under the table lock: the
    /// record becomes the list, vetoes the list omits are lifted in the store, and each listed
    /// worker's latest end is shown. An end at or before `now` is no veto; of two entries for
    /// one worker and kind, the later end wins. Returns how many ends are kept: none for a
    /// worker the store has no row for.
    fn restore(
        &self,
        gateway: GatewayId,
        session: u64,
        vetoes: &[(WorkerId, i32, Instant)],
        now: Instant,
    ) -> usize {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return 0;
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
        for worker in row.vetoes.keys() {
            if !listed.contains_key(worker) {
                self.store.gateway_veto(gateway, *worker, None);
            }
        }
        // The list is the gateway's whole state: no earlier recorded end survives it, and a
        // worker with no row keeps nothing.
        listed.retain(|worker, ends| {
            let written = self.store.gateway_veto_noted(
                gateway,
                *worker,
                latest(ends),
                hold_of(ends),
                false,
                now,
            );
            written == VetoWrite::Written
        });
        row.vetoes = listed;
        // The list replaced the record, so the epoch of the old record's last check says
        // nothing of this one: the next capped frame asks the store whatever the epoch.
        row.left_at = None;
        row.held = row.vetoes.values().map(Vec::len).sum();
        row.next_end = row.vetoes.values().flatten().map(|&(_, end)| end).min();
        let held = row.held;
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        held
    }

    /// Applies `term`, a fence read at `now`, and returns whether it shows a leader. At the
    /// first read under a higher term than the table's, or after a read that found the fence
    /// closed, every absent gateway's grace period restarts at `now`.
    ///
    /// The stated count follows the read ([`Self::count`]): none for one grace period after
    /// taking the lead, and none while the fence is closed.
    fn observe(&self, table: &mut Table, term: Option<u64>, now: Instant) -> bool {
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
        term.is_some()
    }

    /// Whether the row is over at `now`: its grace period passed and no replaced session still
    /// runs, or twice the period passed regardless.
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

    /// Ends the presence of `gone`, under the table lock: the store drops each gateway's leases
    /// and vetoes in one write ([`MemoryStore::drop_gateways`]), and each lease's stages hear
    /// it as expired. The engine drops their tickets, and dropping the rows ends their decide
    /// streams.
    fn end(&self, gone: Vec<(GatewayId, Row)>) {
        let gateways: Vec<GatewayId> = gone.iter().map(|(gateway, _)| *gateway).collect();
        let leases = self.store.drop_gateways(&gateways);
        // The engine drops the tickets each gateway held.
        self.store.with_snapshot(|world| {
            let front = world.front();
            for &gateway in &gateways {
                front.let_go(gateway);
            }
        });
        for ((_, row), leases) in gone.iter().zip(leases) {
            info!(
                gateway = %row.subject,
                leases,
                vetoed = row.vetoes.len(),
                "a gateway's grace period ended with no new Hello: its leases and its vetoes are released"
            );
        }
        drop(gone);
    }

    /// Session `session` of `gateway` ended at `now`: its grace period starts, unless a newer
    /// session is current or the period already runs.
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
