//! Who is present (the stream rule): a gateway is present from
//! its `Welcome` until its grace period ends with no new `Hello`, one
//! period more at most while a session a newer one replaced still runs,
//! and what the store holds under its key lives exactly that long: its
//! lease records and its vetoes.
//!
//! Presence is read from the clock at the instant of the question, as the
//! fence is: a gateway is present while a session of it stands and for the
//! grace period after the last one ended, or one period more at most while
//! a session it replaced still runs. No task tells a reader who is present.
//! The sweep only lets go what a gateway that ended held, so a late sweep
//! changes no answer.
//!
//! Three rules come from the fence. A replica whose fence is
//! closed lets nothing go: a fenced leader releases nothing. At a take
//! every gone gateway's period starts again: no `Hello` could be welcomed
//! here while this replica did not lead, so that time is not the gateway's
//! silence. And a `Hello` is seated under the term the table's own read of
//! the fence shows, under its lock, or not at all: one read under a term
//! the election has left supersedes no session of the term that stands.
//!
//! A `Welcome` and the letting-go of one gateway are ordered by the table's
//! lock, held across the store's release: a gateway is welcomed with what
//! it held, or let go and welcomed with nothing, never welcomed and then
//! let go. The table's lock is taken before any lock of the store.
//!
//! A session that was replaced applies no frame from the instant it is
//! told: the session asks its seat before each frame, under no lock. A
//! frame already past that question may still be written, so a gateway is
//! not let go while a session it replaced still runs: what that frame
//! writes lands under the row it was read for and leaves with it. A
//! replaced session ends at its next turn; one that never ends holds the
//! row for one period more and no longer. What it writes after that
//! lands under a key no row holds, and stands until the gateway is
//! welcomed and let go again.
//!
//! A gateway's vetoes are noted here by kind. The store shows
//! one veto a gateway and worker, with no kind and two ends. The first is
//! the latest of the kinds' ends that still stand, so a kind that clears
//! never lifts another. The second is the veto's hold: the latest end of
//! the kinds no rule lifts ([`hold_of`]). A session writes a
//! veto through its seat, under the table's lock, where the question is
//! asked again: a replaced session's veto is never written, and no pass
//! reclaims one. The note follows the store: a veto is about a worker's
//! row and leaves with it, and the presence's end lifts every veto with
//! the leases, in the store's one drop.
//!
//! The table holds two bounds of its own. A ceiling of rows: a `Hello` that
//! would make a new row past it is refused, so the names a listener lets in
//! never grow the table without end; a present gateway's `Hello` makes no
//! row and is always taken. And one subject a key: the store keys a gateway
//! by a fingerprint of its subject, so a `Hello` of another subject under a
//! present gateway's key is refused, never merged into that gateway's row.
//!
//! The table states how many gateways are present
//! ([`Gateways::stated`]), and each frame of a session carries the count
//! (`ControllerFrame.gateways`). A gateway's own engine parts by it what a
//! document's `share: auto` leaves to the gateways that decide alone. The
//! count is the table's rows: a gateway counts from its `Welcome` until the
//! sweep lets it go. It moves at a `Welcome` and at a pass of the sweep,
//! and a session whose gateway reads its counts is told at a pass alone,
//! one frame a pass ([`Gateways::counts`]). No count is stated by a
//! replica that does not lead, nor for one grace period behind a take.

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
    sync::{watch, Notify},
    time::MissedTickBehavior,
};
use tracing::{info, warn};

use crate::{
    engine::view::WorkerId,
    service::{elector::Fence, proto::gateway_veto::Kind, protocol::frame_ranges::VETOES_MAX},
    store::{GatewayId, MemoryStore, VetoWrite},
    worker_host::{KvTables, SentTrees},
};

/// A worker's ends, one a kind's number: most hold one or two.
type Ends = Vec<(i32, Instant)>;

/// The latest of a worker's ends: what the store shows.
fn latest(ends: &[(i32, Instant)]) -> Option<Instant> {
    ends.iter().map(|&(_, end)| end).max()
}

/// The kind the all-vetoed rule lifts as its last resort: the contract's
/// `KIND_LIVENESS`, a doubt of the worker's liveness.
const LIVENESS: i32 = Kind::Liveness as i32;

/// The hold among a worker's ends, which the store shows beside the latest:
/// the latest end of the kinds no rule lifts. Every kind but [`LIVENESS`]
/// holds. A breaker's open window does, and so does a number this build
/// has no name for: the rule lifts what it can name.
fn hold_of(ends: &[(i32, Instant)]) -> Option<Instant> {
    let holding = ends.iter().filter(|&&(kind, _)| kind != LIVENESS);
    holding.map(|&(_, end)| end).max()
}

/// How many kinds of veto one worker holds for one gateway at most. A kind
/// is kept by its number, so without a ceiling the kinds a worker holds
/// would be a peer's to choose. The contract names two.
pub(crate) const KINDS_MAX: usize = 8;

/// How many bytes of a gateway's reason the table keeps of an answer that
/// refused a pushed policy spec: a peer's text takes no more of the
/// controller's memory.
pub(crate) const ANSWER_ERROR_MAX: usize = 256;

/// How many bytes of a zone the table keeps of a `Hello`: a worker's zone
/// is held to the same length. A longer zone is kept as none: a peer's
/// text takes no more of the controller's memory.
pub(crate) const ZONE_MAX: usize = 256;

/// A gateway of the table as an operator's snapshot reads it: its row's
/// plain fields, copied under the table's lock ([`Gateways::seen`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Seen {
    pub(crate) gateway: GatewayId,
    /// The verified subject.
    pub(crate) subject: String,
    /// The generation of the latest session's last answer that accepted a
    /// pushed policy spec, and `0` before the first.
    pub(crate) accepted: u64,
    /// When the gateway's last session ended, and `None` while one stands.
    pub(crate) gone: Option<Instant>,
    /// What the latest session's `Hello` said: zero and empty where the
    /// row holds none.
    pub(crate) protocol: u32,
    pub(crate) zone: String,
}

/// A gateway's answer to a policy spec its session pushed, as its `SpecAck`
/// states it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SpecAnswer {
    /// The generation the answer names.
    pub(crate) generation: u64,
    /// Whether the gateway's own engine took the document.
    pub(crate) accepted: bool,
    /// The gateway's reason where it refused, [`ANSWER_ERROR_MAX`] bytes
    /// of it at most.
    pub(crate) error: String,
}

/// Whether a list holds more than [`KINDS_MAX`] kinds for one worker: a
/// `Hello` that lists so is refused whole, before anything is applied.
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

/// What became of a veto a session brought.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Vetoed {
    /// The store shows the latest of the worker's ends that still stand,
    /// or no veto when none does.
    Shown,
    /// The store holds no row for the worker: the veto is dropped and
    /// nothing of it is kept.
    NoWorker,
    /// The session is not its gateway's standing one: nothing is written.
    Replaced,
    /// The worker holds [`KINDS_MAX`] kinds for the gateway and the veto
    /// would set one more: nothing is written, and what stands stays.
    Full,
    /// The gateway holds [`VETOES_MAX`] vetoes and the veto would set one
    /// more: nothing is written, and what stands stays.
    Over,
}

/// Why a `Hello` takes no seat. A refused `Hello` changes nothing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Refused {
    /// A gateway of another subject is present under the same key.
    AnotherSubject,
    /// The table has numbered every session it can.
    Exhausted,
    /// The table holds its ceiling of rows and this `Hello` would make a
    /// new one.
    Full { ceiling: usize },
    /// The table's read of the fence does not show the term the session
    /// read for this `Hello`: the fence is closed (`None`), or open under
    /// a later term.
    Stepped { read: u64, shown: Option<u64> },
}

/// The presence table.
pub(crate) struct Gateways {
    /// How long a gateway stays present after its last session ended.
    grace: Duration,
    /// How many rows the table holds at most: the gateways with a standing
    /// session or inside their grace period.
    ceiling: usize,
    fence: Arc<Fence>,
    store: Arc<MemoryStore>,
    table: Mutex<Table>,
    /// The replica's trees of sent prefixes, where its worker objects keep
    /// any ([`Self::keeping`]): their pass rides the sweep's clock.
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
    /// The count of present gateways as a frame states it
    /// ([`Self::stated`]): written under the table's lock, wherever a row
    /// comes or goes and at each pass of the sweep, and read under none.
    stated: AtomicU32,
    /// How many passes of the sweep found the count moved: a standing
    /// session whose gateway reads its counts waits on the word
    /// ([`Self::counts`]), and states the count anew. A pass wakes no
    /// other session.
    passes: watch::Sender<u64>,
}

#[derive(Default)]
struct Table {
    rows: FxHashMap<GatewayId, Row>,
    /// The next instant each row needs a sweep visit, ordered by instant.
    /// A row has at most one entry, kept in step with [`Row::deadline`].
    deadlines: BTreeSet<(Instant, GatewayId)>,
    /// The highest term the table was read under since this replica last
    /// led; `None` when the last read found the fence closed, and before
    /// the first.
    led: Option<u64>,
    /// When this replica last took the lead, by the table's own read of the
    /// fence ([`Gateways::observe`]): `None` before its first take. No
    /// count is stated for one grace period behind it
    /// ([`Gateways::count`]).
    took: Option<Instant>,
    /// Whether the count that the table states moved since the sweep's
    /// last pass ([`Gateways::restate`]): that pass tells the sessions.
    moved: bool,
    /// Numbers every session the table welcomed and never restarts: a
    /// session's number is its alone, whatever became of its gateway's row.
    sessions: u64,
}

struct Row {
    /// The verified subject, for the log.
    subject: String,
    /// The number of the gateway's latest session, `0` before the first: a
    /// stream's end is the row's only while the number is that stream's own.
    session: u64,
    /// When the last session ended; `None` while one stands.
    gone: Option<Instant>,
    /// Wakes the standing session when a newer one takes its place.
    superseded: Arc<Replaced>,
    /// The sessions a newer one replaced that have not ended yet. The
    /// gateway is not let go under one: a frame past its question of the
    /// seat may still be written.
    replaced: Vec<Weak<Replaced>>,
    /// The gateway's vetoes by worker: a note of what the store was told,
    /// kind by kind. An end past its instant is no veto.
    vetoes: FxHashMap<WorkerId, Ends>,
    /// How many ends the note holds, over every worker.
    held: usize,
    /// No end the note holds is earlier than this instant: a write of an
    /// end lowers it, an end that leaves does not raise it, and a walk for
    /// ends past their instants ([`Row::prune`]) sets it to the earliest
    /// end left. `None` only while the note holds no end.
    next_end: Option<Instant>,
    /// The last answer the gateway's standing session gave to a pushed
    /// policy spec: `None` from each `Welcome` until the first.
    answered: Option<SpecAnswer>,
    /// The generation of the last answer of that session that accepted,
    /// and `0` from each `Welcome` until the first: a refusal moves
    /// nothing. Behind the session's end it stays that session's.
    accepted: u64,
    /// What the latest session's `Hello` said: the protocol version the
    /// session speaks, and the gateway's zone, empty where it stated none
    /// or one over [`ZONE_MAX`] bytes. Zero and empty from a `Welcome`
    /// until the session's word ([`SessionPlace::said`]). The version is
    /// one word that the row shares with each presence a decide stream
    /// holds: written under the table's lock, and read there under none
    /// ([`Presence::speaks`]).
    protocol: Arc<AtomicU32>,
    zone: String,
    /// This row's entry in [`Table::deadlines`].
    deadline: Option<Instant>,
    /// The membership epoch at the note's last walk for rows that left
    /// ([`Row::left`]), `None` before the first: a row leaves by a
    /// membership write alone, so one walk an epoch finds every one.
    left_at: Option<u64>,
    /// Held for as long as this presence lasts: a [`Presence`] waits for
    /// its drop.
    ended: watch::Sender<()>,
}

/// What a session is told when a newer one of its gateway takes its place.
/// The flag is asked before every frame, under no lock; the wake ends a
/// stream that waits.
#[derive(Default)]
struct Replaced {
    told: AtomicBool,
    wake: Notify,
}

/// A standing session's place in the table. Its drop is the session's end.
pub(crate) struct SessionPlace {
    gateways: Arc<Gateways>,
    gateway: GatewayId,
    session: u64,
    superseded: Arc<Replaced>,
}

impl Row {
    /// An end past its instant is no veto: the note keeps none, and the
    /// count is the note's. The note is walked only once the earliest end
    /// it may hold is past: until then no end left it by its instant.
    fn prune(&mut self, now: Instant) {
        if self.next_end.is_none_or(|next| next > now) {
            return;
        }
        let mut held = 0;
        let mut next_end = None;
        self.vetoes.retain(|_, ends| {
            // One pass over a worker's ends drops the ends past and keeps
            // the earliest end left: one more compare an end kept.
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

    /// The ends of workers whose rows left since they were noted go: the
    /// store shows no veto of `gateway` on them. One question a noted
    /// worker, asked where a gateway's ceiling stands in the way of a frame
    /// and nowhere else, once a membership epoch.
    fn left(&mut self, store: &MemoryStore, gateway: GatewayId, now: Instant) {
        self.vetoes
            .retain(|worker, _| store.vetoed(gateway, *worker, now));
        self.held = self.vetoes.values().map(Vec::len).sum();
    }
}

impl SessionPlace {
    /// Resolves when a newer session of the gateway took this one's place.
    pub(crate) async fn superseded(&self) {
        self.superseded.wake.notified().await;
    }

    /// Whether a newer session of the gateway took this one's place: asked
    /// before a frame is applied, under no lock.
    pub(crate) fn replaced(&self) -> bool {
        self.superseded.told.load(Ordering::Acquire)
    }

    /// The grace period of the table this seat stands in: the session's
    /// `Welcome` tells it in whole milliseconds.
    pub(crate) fn grace(&self) -> Duration {
        self.gateways.grace()
    }

    /// One kind's veto on `worker` set until `until`, or lifted, at `now`:
    /// the other kinds' ends stand, and the store shows the latest of them
    /// with the hold among them ([`hold_of`]).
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

    /// Keeps the gateway's answer to a pushed policy spec with its row,
    /// while this session is the gateway's standing one, and says whether
    /// the row's answer changed. A replaced session's answer is not kept,
    /// and an answer the row holds already changes nothing.
    pub(crate) fn answered(&self, answer: SpecAnswer) -> bool {
        self.gateways.answer(self.gateway, self.session, answer)
    }

    /// Keeps what this session's `Hello` said with the gateway's row, while
    /// this session is the gateway's standing one. That is the protocol
    /// version it speaks and the zone it stated, empty where it stated
    /// none. An operator's snapshot tells both.
    pub(crate) fn said(&self, protocol: u32, zone: &str) {
        self.gateways
            .say(self.gateway, self.session, protocol, zone);
    }

    /// The gateway's standing vetoes as its `Hello` lists them, whole: a
    /// veto the list omits is lifted. Returns how many ends are kept.
    pub(crate) fn restore(&self, vetoes: &[(WorkerId, i32, Instant)], now: Instant) -> usize {
        self.gateways
            .restore(self.gateway, self.session, vetoes, now)
    }
}

impl Drop for SessionPlace {
    fn drop(&mut self) {
        // The session's end. It starts no period where a newer session
        // stands, the period runs already, or the row was let go.
        self.gateways
            .gone(self.gateway, self.session, &self.superseded, Instant::now());
    }
}

/// A gateway's presence as a decide stream holds it: its end, and the
/// row's word of the protocol version the gateway's standing session
/// speaks.
#[derive(Clone)]
pub(crate) struct Presence {
    end: watch::Receiver<()>,
    speaks: Arc<AtomicU32>,
}

impl Presence {
    /// Whether the presence ended: one load, where a poll of
    /// [`Presence::ended`] takes the watch's lock.
    pub(crate) fn is_ended(&self) -> bool {
        self.end.is_closed()
    }

    /// Resolves when the presence ended.
    pub(crate) async fn ended(&mut self) {
        // No value is ever sent: the row holds the sender and goes with
        // the presence.
        while self.end.changed().await.is_ok() {}
    }

    /// The protocol version the gateway's standing session speaks, as
    /// its `Hello` said it: `0` from that session's `Welcome` until the
    /// word. A decide stream reads off it whether its gateway takes
    /// tickets, at each frame's receipt. One load, under no lock: a
    /// session that replaces another writes the row's word, and every
    /// stream of the gateway reads that word at its next frame.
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
        }
    }

    /// The table whose sweep also runs the pass of `trees`, the replica's
    /// trees of sent prefixes ([`Self::run`]).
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

    /// The grace period, as a `Welcome` tells it.
    pub(crate) fn grace(&self) -> Duration {
        self.grace
    }

    /// The count of gateways that a frame of this replica states
    /// (`ControllerFrame.gateways`): how many are present here, by the
    /// table's own rule. A gateway counts from its `Welcome` until the
    /// sweep lets it go, so one whose period just ended counts until the
    /// sweep's next pass, a tenth of the period at the most. The count
    /// holds the gateway that reads it: a session takes its seat ahead of
    /// its `Welcome`.
    ///
    /// 0 states no count, and a gateway keeps the one it was stated
    /// before. A replica that does not lead states none. Neither does a
    /// leader for one grace period behind its take: its table fills one
    /// `Hello` at a time, and an early count of one or two would hand each
    /// early gateway the whole of what the count parts. The count that the
    /// leader before it told stands meanwhile.
    ///
    /// One load, under no lock: each frame of a session reads it.
    pub(crate) fn stated(&self) -> u32 {
        self.stated.load(Ordering::Acquire)
    }

    /// A receiver of the passes of the sweep that found the count moved
    /// ([`Self::sweep`]). A standing session whose gateway reads its counts
    /// waits on it, and states the count anew where its last frame stated
    /// another ([`Self::stated`]): one frame a session a pass, whatever
    /// came and went meanwhile. No other session waits on it. A count told
    /// where it moved would wake each such session at each `Hello` of a
    /// wave of gateways.
    pub(crate) fn counts(&self) -> watch::Receiver<u64> {
        self.passes.subscribe()
    }

    /// The count the table states at `now` ([`Self::stated`]), read under
    /// its lock.
    fn count(&self, table: &Table, now: Instant) -> u32 {
        let fills = |took: Instant| now.saturating_duration_since(took) < self.grace;
        if table.led.is_none() || table.took.is_some_and(fills) {
            return 0;
        }
        u32::try_from(table.rows.len()).unwrap_or(u32::MAX)
    }

    /// Writes the count the table states at `now` ([`Self::count`]), under
    /// the table's lock, and notes where it moved: the sweep's next pass
    /// tells the sessions ([`Self::counts`]).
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

    /// Replace one row's scheduled instant. Removing the old entry before
    /// adding the new one keeps the index bounded to one entry per row.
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

    /// A `Welcome` at `now` under `term`, the session's read of the fence,
    /// which the table's own read under its lock must show too: the
    /// gateway is present, and the session takes its seat. A session of
    /// the gateway that still stands is superseded. A gateway whose period
    /// had ended before this `Hello`, the sweep not yet passed, is let go
    /// first: the new presence starts with nothing of the earlier one.
    ///
    /// # Errors
    ///
    /// The table has numbered every session it can: it is asked first, and
    /// nothing is read or changed. The fence no longer shows `term`: no seat
    /// is taken, no session is superseded and nothing is let go. Or a
    /// gateway of another subject is present under the key, or the row
    /// would be a new one past the table's ceiling. A row whose period is
    /// over counts until the sweep's next pass, a tenth of the period at
    /// most.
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
        // The seat is taken under the term this read shows or not at all:
        // a Hello read under a term the election has left would supersede
        // a session of the term that stands.
        if shown != Some(term) {
            return Err(Refused::Stepped { read: term, shown });
        }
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
            // One key, one subject: two names of one fingerprint are never
            // one gateway. Nothing of the present gateway is touched.
            Some(row) if row.subject != subject => {
                warn!(
                    present = %row.subject,
                    refused = %subject,
                    "a Hello's subject shares its key with a present gateway of another subject: refused"
                );
                return Err(Refused::AnotherSubject);
            }
            // A new row past the ceiling: the table's bound that is not time.
            // The table has no gauge yet: this line and the refusal are its
            // signal.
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
            // The replaced session runs until it reads the word: the row
            // waits for its end.
            row.replaced.retain(|session| session.strong_count() > 0);
            row.replaced.push(Arc::downgrade(&row.superseded));
        }
        row.session = session;
        row.gone = None;
        // The new session is pushed the policy spec anew and answers for
        // itself: nothing the session before it said stands.
        row.answered = None;
        row.accepted = 0;
        row.protocol.store(0, Ordering::Release);
        row.zone.clear();
        row.superseded = Arc::new(Replaced::default());
        let superseded = Arc::clone(&row.superseded);
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        // The count holds the gateway from here: its `Welcome` states it.
        self.restate(&mut table, now);
        Ok(SessionPlace {
            gateways: Arc::clone(self),
            gateway,
            session,
            superseded,
        })
    }

    /// The gateway's presence at `now` for a decide stream: `None` when it
    /// is not present. No decision asks: a stream does where it is placed
    /// under a term, at its open or at a request's receipt.
    pub(crate) fn presence(&self, gateway: GatewayId, now: Instant) -> Option<Presence> {
        let mut table = self.table.lock();
        self.observe(&mut table, self.fence.leader_term(now), now);
        let row = table.rows.get(&gateway)?;
        (!self.over(row, now)).then(|| Presence {
            end: row.ended.subscribe(),
            speaks: Arc::clone(&row.protocol),
        })
    }

    /// The subject of `gateway` where the table holds its row: the name an
    /// operator's snapshot tells a lease's gateway by. The row is one whose
    /// session stands or one inside its grace period. It is also one whose
    /// period is over, until the sweep takes it. One hold of the table's
    /// lock, for one row.
    pub(crate) fn subject(&self, gateway: GatewayId) -> Option<String> {
        let table = self.table.lock();
        table.rows.get(&gateway).map(|row| row.subject.clone())
    }

    /// The earliest of `deadlines`, taken out of the set, where it is due
    /// at `now`. `None`, and the set as it stood, where the earliest is
    /// later or the set holds none.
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

    /// One pass of the sweep at `now`: every gateway whose period is over
    /// is let go, in one write of the store for them all. Returns how many
    /// were let go. A replica that does not lead at `now` lets nothing go.
    ///
    /// The pass states the table's count anew ([`Self::count`]): a gateway
    /// that it let go counts no more, and a leader one grace period behind
    /// its take states its count from here. Where the count moved since
    /// the pass before, at a `Welcome` or here, the standing sessions are
    /// told once ([`Self::counts`]).
    ///
    /// The pass also warns, once a model, where the standing document
    /// counts a prompt's blocks by another size than the model's block
    /// size of record ([`Self::unlike_block_sizes`]).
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
            // The engine of this replica's store is stated the count that
            // its frames tell, for the series that shows it: that engine
            // judges at the whole share whatever the count. No count is
            // stated to it while the frames state none.
            if let Some(hosts) = NonZeroU32::new(self.stated()) {
                self.store
                    .with_snapshot(|world| world.front().set_hosts(hosts));
            }
        }
        // The block sizes are read and said with the table's lock let go:
        // no `Hello` waits for the read or for a line.
        drop(table);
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
    /// document's, each with the document's size and its own, where the
    /// sweep has not said those two yet: what a pass of the leader's sweep
    /// warns of, once a model. A model's size of record is the widest
    /// that its workers' stored blocks stated, kept until the model's last
    /// events subscription ends. Until a first block is stored, it is the
    /// widest size that a worker registered with. A request's blocks are
    /// counted by the document's size, so they match no block that a
    /// worker stores by another.
    ///
    /// The same two sizes say nothing again. A size that moves on either
    /// side speaks again, and so does a model whose size was gone at a pass
    /// and came back. A model that leaves and returns between two passes,
    /// with the same size, is not seen to leave. A document that reads no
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
            (!spec.reads_no_block()).then(|| spec.block_size())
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

    /// The sweep's task: a pass every tenth of the grace period until
    /// `stop`, on no stream's path. The leases' due ends ride it too
    /// ([`MemoryStore::expire`]): a file of leases whose decider waits for
    /// a job issues nothing, so nothing else would end its due leases. So
    /// does the upkeep of the engine that decides under the store's
    /// standing document: that engine runs no task of its own. And so does
    /// the pass of the replica's trees of sent prefixes: what is due is
    /// asked here under that document, and its work is handed to a thread
    /// that may block, so no tick waits for a tree.
    pub(crate) async fn run(&self, mut stop: watch::Receiver<bool>) {
        let mut tick = tokio::time::interval((self.grace / 10).max(Duration::from_millis(1)));
        tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = tick.tick() => {
                    let now = Instant::now();
                    self.sweep(now);
                    // The names that left ride this clock: one that stayed
                    // away past its time takes its session pins with it.
                    self.store.end_gone(now);
                    // So do the leases past their dispatch deadline in
                    // a file whose decider waits for a job: one at work
                    // ends its own file's at its issues.
                    drop(self.store.expire(now));
                    // So does the upkeep of the standing document's engine,
                    // which that engine's own task runs in a gateway's
                    // process: a session key past its end leaves its
                    // table, and so does the record of sent prefixes of a
                    // model no worker is left in. A replica runs it
                    // whether it leads or not. Its trees of sent prefixes
                    // are asked what is due under the same document: the
                    // workers that left, and each tree whose cadence is
                    // past.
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

    /// The row of `gateway` while `session` is its standing session:
    /// `None` for a session that was replaced, or whose stream ended.
    fn standing(table: &mut Table, gateway: GatewayId, session: u64) -> Option<&mut Row> {
        table
            .rows
            .get_mut(&gateway)
            .filter(|row| row.session == session && row.gone.is_none())
    }

    /// A veto frame of the session `session` of `gateway`, under the
    /// table's lock: one kind's end on `worker` set or lifted, then one
    /// write of what the store shows.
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
        // A worker removed since the last write took its vetoes with its
        // row, and one registered again starts clean: where the note says
        // an end stands and the store shows none, the note's ends go. The
        // store asks it under the hold its write takes, so no row leaves
        // and comes back between the question and the write.
        let mut stands = !ends.is_empty();
        let vetoed = loop {
            if until.is_some() {
                let kinds = ends.len() >= KINDS_MAX;
                if kinds || row.held + ends.len() >= VETOES_MAX {
                    // A ceiling stands in the way only while the note's
                    // ends stand: asked with nothing written.
                    if stands && !self.store.vetoed(gateway, worker, now) {
                        ends.clear();
                        stands = false;
                        continue;
                    }
                    // One kind more than a worker holds: the ends that
                    // stand are kept as they are and the store is not
                    // written.
                    if kinds {
                        break Vetoed::Full;
                    }
                    // One veto more than a gateway holds, once the ends
                    // past their instants are out of the count, and then
                    // the ends of rows that left: the ceiling counts the
                    // vetoes the store shows.
                    row.prune(now);
                    if row.held + ends.len() >= VETOES_MAX {
                        // A row leaves by a membership write alone and
                        // each moves the epoch, read here before the walk:
                        // the store is asked once an epoch, and a frame
                        // refused again under it asks nothing. The prune
                        // above walks the note only past its earliest end.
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
            // The frame's own end is a hold's unless its kind is the one a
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
                // The row left since the note was written: its ends went
                // with it, and the frame is written again by itself.
                VetoWrite::Left => {
                    ends.clear();
                    stands = false;
                }
                // The veto is dropped and nothing of it is kept.
                VetoWrite::NoRow => {
                    ends.clear();
                    break Vetoed::NoWorker;
                }
            }
        };
        if !ends.is_empty() {
            row.held += ends.len();
            // The worker's ends were out of the note while a walk may have
            // set its earliest end: each of them lowers it again.
            let first = ends.iter().map(|&(_, end)| end).min();
            row.next_end = first.into_iter().chain(row.next_end).min();
            row.vetoes.insert(worker, ends);
        }
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        vetoed
    }

    /// An answer of the session `session` of `gateway` to a pushed policy
    /// spec, under the table's lock: kept with the row where that session
    /// stands. Whether the row's answer changed: not where the session
    /// does not stand, and not where the row held the same answer.
    fn answer(&self, gateway: GatewayId, session: u64, answer: SpecAnswer) -> bool {
        let mut table = self.table.lock();
        let Some(row) = Self::standing(&mut table, gateway, session) else {
            return false;
        };
        let changed = row.answered.as_ref() != Some(&answer);
        if changed {
            // A refusal moves nothing: the gateway runs what it last took.
            if answer.accepted {
                row.accepted = answer.generation;
            }
            row.answered = Some(answer);
        }
        changed
    }

    /// What the `Hello` of the session `session` of `gateway` said, under
    /// the table's lock: kept with the row where that session stands. A
    /// zone over [`ZONE_MAX`] bytes is kept as none.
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

    /// Every gateway the table holds at `now`, standing or inside its
    /// grace period, as an operator's snapshot reads it. One hold of the
    /// table's lock.
    ///
    /// The take's rule is applied first ([`Self::observe`]), as a `Hello`,
    /// a decide stream's read and the sweep apply it. Behind a take, a gone
    /// gateway's period starts at this read, once a term. A read that finds
    /// the fence closed notes it, as a decide stream's read does.
    ///
    /// Then each row's plain fields are copied and nothing else: no order,
    /// no row of the answer. A row whose period is over, the sweep not yet
    /// passed, is not told.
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

    /// Each present gateway's last answer to a pushed policy spec, by its
    /// subject and in the subjects' order: the gateways whose session
    /// stands and gave one. A gateway that answered nothing has no place
    /// in it, and neither has one whose last session ended. The table's
    /// ceiling of rows bounds it.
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

    /// A `Hello`'s list for the session `session` of `gateway`, under the
    /// table's lock: the note becomes the list, a veto the list omits is
    /// lifted in the store and each listed worker's latest end is shown.
    /// An end at or before `now` is no veto; of two entries of one worker
    /// and kind the later end stands. Returns how many ends are kept: none
    /// of a worker the store holds no row for.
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
        // The list is the gateway's word of this instant: no note stands
        // behind it, and a worker with no row keeps nothing.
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
        // The list replaced the note: the epoch kept for the old note's
        // last walk says nothing of this one, and the next frame at the
        // ceiling asks the store whatever the epoch reads by then.
        row.left_at = None;
        row.held = row.vetoes.values().map(Vec::len).sum();
        row.next_end = row.vetoes.values().flatten().map(|&(_, end)| end).min();
        let held = row.held;
        let deadline = self.deadline(row, now);
        Self::set_deadline(&mut table, gateway, deadline);
        held
    }

    /// Whether `term`, a read of the fence at `now`, shows a leader, with
    /// the take's rule applied to the table: at the first read under a term
    /// above the one the table was last read under, or after a read that
    /// found the fence closed, every gone gateway's period starts again at
    /// `now`.
    ///
    /// The count the table states follows that read ([`Self::count`]): a
    /// take states none for one grace period from `now`, and a read that
    /// finds the fence closed states none until the next take.
    fn observe(&self, table: &mut Table, term: Option<u64>, now: Instant) -> bool {
        match (term, table.led) {
            // The term the table was last read under, or a read that lost
            // its race to a later one: nothing moved.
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

    /// Whether the row is over at `now`: its grace period past with no
    /// session a newer one replaced still running, or twice the period
    /// past whatever runs. A replaced session is told at its replacement
    /// and ends at its next turn; one that never ends holds its gateway's
    /// row for one period more and no longer.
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

    /// The end of presences, under the table's lock: what the store holds
    /// for each gateway (its lease records and its vetoes) is let go
    /// through the store's one door for a gone gateway, in one write for
    /// them all, then the rows go and their decide streams are told. Each
    /// lease's stages hear its release there, as the stream rule's grace
    /// ended it.
    fn end(&self, gone: Vec<(GatewayId, Row)>) {
        let gateways: Vec<GatewayId> = gone.iter().map(|(gateway, _)| *gateway).collect();
        let leases = self.store.drop_gateways(&gateways);
        // The tickets each gateway held go with it, in the engine's file.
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

    /// The session `session` of `gateway` ended at `now`: its grace period
    /// starts, unless a newer session stands or the period already runs.
    fn gone(&self, gateway: GatewayId, session: u64, superseded: &Arc<Replaced>, now: Instant) {
        let mut table = self.table.lock();
        let Some(deadline) = table.rows.get_mut(&gateway).map(|row| {
            // The seat releases its Arc after this call. Removing its weak
            // entry here makes its end and the new deadline one locked step.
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
