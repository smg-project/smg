//! A host's link to its controller: a session stream for lifecycle reports, one decide stream
//! for all of the host's asks, and worker watches in streams of their own on the same channel.

use std::{
    collections::{hash_map::Entry, BTreeSet, VecDeque},
    sync::Arc,
    time::Duration,
};

use rustc_hash::FxHashMap;
use smg_worker::health::circuit_breaker::CircuitBreakerConfig;
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::Instant,
};
use tonic::{transport::Endpoint, Code};
use tracing::warn;

use self::{
    records::{ended, Decode, Held, Id, Pins, Unanswered},
    session::{Pending, Shared},
};
use super::{
    dial_leader, fit, kept_alive, Answer, Decide, Error, Session, Stub, VetoRefused, Watch,
    ANSWER_WAIT,
};
use crate::{
    engine::{
        framework::admission::put_out::Mark,
        in_process::{overlap::ModelBlockSizes, DigestInForce, Waiter},
        view::{Phase, WorkerId},
    },
    service::{
        proto::{
            gateway_frame, gateway_veto, Busy, DecideRequest, Decision, Demands, EncodePlaced, Pin,
            Side, SpecPush, WatchWorkersRequest, Welcome,
        },
        protocol::{
            frame_ranges::{self, Refusal, HELLO_LEASES, MAX_FRAME, MAX_REQUEST_ID},
            gateway_id, PAGED_FROM, PAGE_NAMED,
        },
    },
    store::GatewayId,
    tracking::lease::DISPATCH_TTL,
};

mod records;
mod session;

const FRAME_QUEUE: usize = 65_536;

/// Most reports kept with no session open: half a queue, so the next takes all and has room left.
const LINE: usize = FRAME_QUEUE / 2;

/// A report in a session's queue. The end of a single carries the instant it was made: left
/// unread, it goes back to the line.
type Queued = (gateway_frame::Frame, Option<Instant>);

const UNANSWERED: usize = 4_096;

const ID_KEPT: usize = 48;

/// Most leases per hello page; a page also stays under the frame bound, encoded.
const PAGE_LEASES: usize = 512;

/// Room a page keeps for one more lease entry, encoded: up to 256 bytes of request id, and
/// under 170 for the entry's other fields and the frame around the page.
const ENTRY_MAX: usize = MAX_REQUEST_ID + 170;

/// Most two readings of one breaker window's end differ (the worker crate's breaker counts
/// whole milliseconds on its own clock): a window veto within this sends no second frame.
const WINDOW_GRAIN: Duration = Duration::from_millis(2);

const VETO_KINDS: [gateway_veto::Kind; 2] =
    [gateway_veto::Kind::Breaker, gateway_veto::Kind::Liveness];

const PAGE_PINS: usize = 1_024;

/// Bytes one pin at its longest takes of its page: its body, and its entry's tag and length.
const PIN_MAX: usize = 41;

// A full page of pins leaves the room for a lease entry, which covers the frame around a page.
const _: () = assert!(PAGE_PINS * PIN_MAX + ENTRY_MAX <= MAX_FRAME);

const PIN_GENERATION: usize = HELLO_LEASES as usize / 2;

/// Most turns kept for unfiled tickets, let-go tickets remembered, and handed-out unfiled tickets.
const TURNS: usize = 1_024;

/// How long after a ticket's longest wait the link counts a ticket with no waiter filed: as
/// long as its controller can hold it, two dispatch deadlines and the passes that end them.
const TICKET_KEPT: Duration = Duration::from_secs(3 * DISPATCH_TTL.as_secs());

const KEYS_LEFT: usize = 4_096;

const SESSION_ENDED: &str = "the session ended";
const DECIDE_ENDED: &str = "the decide stream ended";

/// A host's session and decide stream, shared by its requests through clones. A redial opens
/// the next session in the same state; a report goes over the session open when it is made, or
/// waits for the next. Each hello states the accepted spec generation and the vetoes in force,
/// and to a controller that reads pages the leases whose end is unreported and the pins.
#[derive(Clone, Debug)]
pub struct Link {
    shared: Arc<Shared>,
}

/// Why an ask has no usable decision; the host can decide the request itself.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecisionUnavailable {
    /// The stream holds no credit. Nothing was sent.
    NoCredit,
    /// The controller's reason for leaving the request to the host, and the wait it names.
    Busy(Busy),
    /// No answer within the budget; a later decision is released, the id taken until then.
    Late,
    /// An ask under this id is in flight or has its answer still due. Nothing was sent.
    InFlight,
    /// No session is open, or the request queue closed ([`Link::ended`] says why).
    Ended,
    /// The request was not sent, or its decision was not read (its leases released as late).
    Unsent(Error),
}

/// The specs a controller pushes over a link, for its holder ([`Link::spec_pushes`]).
#[derive(Debug)]
pub struct SpecPushes {
    last: watch::Receiver<Option<Arc<SpecPush>>>,
}

impl SpecPushes {
    /// Waits for an unread push and returns the last one; a later push replaces an unread one.
    /// `None` once the link's last clone is gone.
    pub async fn next(&mut self) -> Option<Arc<SpecPush>> {
        loop {
            self.last.changed().await.ok()?;
            if let Some(push) = self.last.borrow_and_update().clone() {
                return Some(push);
            }
        }
    }
}

impl Link {
    /// Dials, asks who leads, opens the session and decide stream, and starts their readers on
    /// the calling runtime. Readers wait without a bound, so the link's own keepalive (a ping
    /// every [`KEEPALIVE`](super::KEEPALIVE), idle or not, over any the caller set) ends a
    /// session gone silent.
    pub async fn connect(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
        let link = Self::idle();
        link.redial(endpoint, gateway_id).await?;
        Ok(link)
    }

    /// A link with no session yet: asks return [`DecisionUnavailable::Ended`], reports wait.
    pub(crate) fn idle() -> Self {
        Self {
            shared: Shared::new(),
        }
    }

    /// Names the circuit-breaker settings this host's workers run under, for the settings digest
    /// each later hello states. A hello states no digest until both these settings and the
    /// engine are known ([`apply_pushes`](super::apply_pushes) names the engine).
    pub fn state_breaker_settings(&self, settings: CircuitBreakerConfig) {
        self.shared.state_breaker_settings(settings);
    }

    /// Reads the spec its engine runs, from the engine's digest handle, at each later hello.
    pub(crate) fn read_spec_from(&self, running: Arc<DigestInForce>) {
        self.shared.read_spec_from(running);
    }

    /// Opens the next session at `endpoint`, sending first the reports that waited, in order;
    /// an open one is let go ([`Error::Redialed`]) once the dial and `Leader` ask have answered.
    /// Where the `Leader` answer offers protocol 3, hello pages list the leases and pins held,
    /// for a new leader; pages refused by name (`UNIMPLEMENTED` or `INVALID_ARGUMENT` in words
    /// that begin `HelloPage`) are left out of the next hello only.
    ///
    /// # Errors
    ///
    /// What the dial, the `Leader` ask or a stream's open failed with, or [`Error::FrameQueueFull`]
    /// where a veto sent before the welcome let the session go. The waiting reports still wait.
    pub async fn redial(&self, endpoint: Endpoint, gateway_id: &str) -> Result<(), Error> {
        let shared = &self.shared;
        // One open at a time: a later dial's hello leaves after an earlier one's welcome, so
        // the controller and the link keep the same session.
        let _dialing = shared.dialing().await;
        let endpoint = kept_alive(endpoint);
        let (mut stub, floor, offered) =
            dial_leader(endpoint.connect(), gateway_id, ANSWER_WAIT).await?;
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        let (seat, floor) = shared.seat(stub.clone(), floor, report, request);
        let session = seat.session();
        let first = shared.hello(gateway_id, floor, offered);
        let frames = shared.session_frames(session, first, reports);
        let (controller, welcome, term, gateways) =
            Session::welcomed(&mut stub, frames, floor, ANSWER_WAIT)
                .await
                .inspect_err(|why| shared.refused(why))?;
        // Kept now: a decide stream that fails to open starts no session.
        shared.welcomed(session, term, gateways);
        let requests = shared.decide_requests(session, requests);
        let decisions = Decide::opened(&mut stub, requests, ANSWER_WAIT).await?;
        match shared.start(session, welcome, term, controller, decisions) {
            Some(_) => Ok(()),
            None => Err(shared.unstarted(session)),
        }
    }

    /// The welcome of the open or last session; every field zero on a link never welcomed.
    pub fn welcome(&self) -> Arc<Welcome> {
        self.shared.welcome()
    }

    /// Whether a frame states its request's later decode (`later`): only where the welcome
    /// chose protocol 2 or a later offered version, as an older controller may not know it. Read
    /// outside the lock the frame is queued under, unlike a demand: a controller that predates the
    /// word issues both sides, and the answer is read for either shape.
    pub(crate) fn states_later(&self, later: bool) -> bool {
        later && self.shared.reads_demands()
    }

    /// Whether a session and its decide stream are open.
    pub fn stands(&self) -> bool {
        self.shared.stands()
    }

    /// Why the last session ended: the first cause, with its whole status (a clean end is an
    /// `OK` status naming the stream). `None` while one is open, and before the first.
    pub fn ended(&self) -> Option<Arc<Error>> {
        self.shared.ended()
    }

    /// Waits for the end of the open session, or of one not yet welcomed; returns at once where
    /// there is neither.
    pub async fn closed(&self) {
        self.shared.closed().await;
    }

    /// The reports the line dropped at its bound ([`Self::queue_frame`]).
    pub fn frames_dropped(&self) -> usize {
        self.shared.frames_dropped()
    }

    /// A reader of the specs the controller pushes, starting from the last push already read.
    pub fn spec_pushes(&self) -> SpecPushes {
        let mut last = self.shared.spec_pushes();
        if last.borrow().is_some() {
            last.mark_changed();
        }
        SpecPushes { last }
    }

    /// The count of gateways the controller stated last (`ControllerFrame.gateways`), 0 until
    /// stated, waking its reader on a change. A frame below the term floor, or stating 0 or none,
    /// leaves it, but a welcome stating none sets 1 (warned where that changes it), as does a
    /// grace period after a session's end with no count held and no session since.
    pub(crate) fn gateways(&self) -> watch::Receiver<u32> {
        self.shared.gateways()
    }

    #[inline]
    pub(crate) fn hashing_block_size(&self, model: &str) -> Option<u32> {
        self.shared.hashing_block_size(model)
    }

    pub(crate) fn hashing_snapshot(&self) -> Option<Arc<ModelBlockSizes>> {
        self.shared.hashing_snapshot()
    }

    pub(crate) fn hashing_updates(&self) -> watch::Receiver<Option<Arc<ModelBlockSizes>>> {
        self.shared.hashing_updates()
    }

    /// Answers the push of `generation`: accepted (every later hello states it) or refused. Sent
    /// on the open session only (the next hello states what the holder runs); a full queue ends it.
    pub fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        self.shared.spec_ack(generation, taken);
    }

    /// Opens a watch of the controller's workers in a stream of its own on the link's channel,
    /// within [`ANSWER_WAIT`]. It can outlive the session: wait on [`Self::closed`] beside
    /// [`Watch::next`] to stop then.
    ///
    /// # Errors
    ///
    /// [`Error::LinkEnded`] where no session is open; otherwise what the open answers.
    pub async fn watch_workers(&self, request: WatchWorkersRequest) -> Result<Watch, Error> {
        let mut stub = self.shared.watch_stub()?;
        Watch::open(&mut stub, request, ANSWER_WAIT).await
    }

    /// The highest term an answer carried.
    pub fn term_floor(&self) -> u64 {
        self.shared.term_floor()
    }

    /// The block hashes cut from queued asks to fit a frame, which the contract has a sender count.
    pub fn hashes_cut(&self) -> usize {
        self.shared.hashes_cut()
    }

    /// Sends one ask if the stream holds credit and waits up to `budget` (unbounded past the
    /// clock's range) for the decision and, for a pick with encode items, where they go.
    ///
    /// An id stays taken until its answer arrives, also after its asker left. A taken answer's
    /// lease is kept until its end is reported (a host that does not dispatch reports a release),
    /// or with no dispatch reported until the first hello 120 seconds past its dispatch deadline.
    /// An ask whose session ended with no answer read marks the next ask under its id once
    /// (`DecideRequest.again`, 4,096 ids at most); a frame already stating it is left as is. The
    /// mark is spent with its frame, even where the controller answers it busy before a decider
    /// takes it. Two requests under one id read as one: a mark one left can end the other's lease
    /// while that lease waits for its dispatch.
    ///
    /// # Errors
    ///
    /// Among the [`DecisionUnavailable`] outcomes: an ask that ends `Unsent` keeps the mark. A
    /// request the controller's range check refuses is refused here unsent (`Ended` with no
    /// session open), as it would end the shared stream; so are demands and decode calls outside
    /// a welcome of protocol 2 to the newest offered. A named profile is dropped outside 3 to the
    /// newest, not refused.
    pub async fn ask(
        &self,
        request: DecideRequest,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        self.ask_cut(request, 0, budget, &mut false).await
    }

    /// [`Self::ask`] with `left_out` hashes its maker cut already, counted in [`Self::hashes_cut`].
    /// Only a successful enqueue sets `queued`, before the first wait.
    pub(crate) async fn ask_cut(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        budget: Duration,
        queued: &mut bool,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let deadline = Instant::now().checked_add(budget);
        let pending = self.shared.begin(request, deadline, cut + left_out)?;
        *queued = true;
        if budget.is_zero() {
            return Err(DecisionUnavailable::Late);
        }
        match pending.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }

    /// [`Self::ask_cut`] registered for `keep` but waited for `budget`: with no answer by then it
    /// returns [`DecisionUnavailable::Late`] and writes to `kept` a record ([`Kept`]) that takes
    /// an answer arriving within `keep`. No other outcome writes a record.
    pub(crate) async fn ask_keeping(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        (budget, keep): (Duration, Duration),
        kept: &mut Option<Kept>,
        queued: &mut bool,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let now = Instant::now();
        let (registered, cut) = (now.checked_add(keep), cut + left_out);
        let mut pending = self.shared.begin_kept(request, registered, cut)?;
        *queued = true;
        let answer = pending.answered_by(now.checked_add(budget)).await;
        match answer {
            Ok(Ok(Answer::Decision(decision, encode))) => Ok((decision, encode)),
            Ok(Ok(Answer::Busy(busy))) => Err(DecisionUnavailable::Busy(busy)),
            Ok(Err(_)) => Err(DecisionUnavailable::Ended),
            Err(_) => {
                *kept = Some(Kept(pending));
                Err(DecisionUnavailable::Late)
            }
        }
    }

    /// Queues a report for the open session without waiting, or in the line for the next (oldest
    /// dropped past half a queue, none by age; a completion past the grace period goes as an
    /// `EXPIRED` release). A full queue ends the session, losing its queue but not this report.
    /// A veto frame queued here is lifted by the next hello: use [`Self::veto`].
    pub fn queue_frame(&self, frame: gateway_frame::Frame) {
        self.shared.report(frame, false);
    }

    /// Sends the end of a request the host placed itself, best effort: only into the open
    /// session's queue while it is under half full, else dropped and counted nowhere.
    pub(crate) fn tell(&self, frame: gateway_frame::Frame) {
        self.shared.tell(frame);
    }

    /// The eviction wait of the request under `lease`, taken by a `Preempt` that names the
    /// lease, until the report of the lease's end leaves the link; both sides of a lease share it.
    /// `None` for a lease no longer held, or whose own side is an encoder's.
    pub(crate) fn waits_put_out(&self, lease: u64) -> Option<Arc<Mark>> {
        self.shared.waits_put_out(lease)
    }

    /// Sends the host's veto of `kind` on `worker` for `duration` (about 71 minutes at most), or
    /// lifts it at zero, each kind apart, over the open or unwelcomed session (a full queue ends
    /// it), else only in the next hello. Hellos list the vetoes in force, but no breaker veto
    /// said before their session once [`Self::say_breaker_vetoes`] is on. Under a microsecond is
    /// said as one: zero alone lifts.
    ///
    /// The controller counts a veto from its frame's arrival and keeps none on a worker it has no
    /// row for: a host that follows its workers must say the veto again when the watch shows that
    /// worker. Vetoes past the controller's own count end the session.
    ///
    /// # Errors
    ///
    /// [`VetoRefused::NoKind`] for the kind that is none; [`VetoRefused::Full`], never for a lift,
    /// for a worker and kind not held where the link holds as many as a controller keeps.
    pub fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        duration: Duration,
    ) -> Result<(), VetoRefused> {
        self.shared.veto(worker, kind, duration, None)
    }

    /// Turns breaker vetoes on, for every clone and for good. Where the asked call
    /// ([`Asked::place`](crate::engine::Asked::place)) passes over a target ready by status whose
    /// breaker refuses it in an open window, the link sends a breaker veto for the window's rest,
    /// once a window in a session, only where the list holds another worker the controller can
    /// still offer this host. The controller then sheds the host's requests only that worker
    /// could serve. Breaker vetoes, the host's own too, end with their session at the latest.
    pub fn say_breaker_vetoes(&self) {
        self.shared.say_breaker();
    }

    pub(crate) fn says_breaker_vetoes(&self) -> bool {
        self.shared.says_breaker()
    }

    /// Sends the breaker veto on `worker` for `left` ([`Self::veto`]) unless one is held to a later
    /// end or within [`WINDOW_GRAIN`], a worker of `beside` is vetoed, `session` is not open, or
    /// the table is full, under one lock: of two at once, each beside the other's, one is sent.
    pub(crate) fn veto_window(
        &self,
        worker: WorkerId,
        left: Duration,
        beside: &[WorkerId],
        session: u64,
    ) {
        let breaker = gateway_veto::Kind::Breaker;
        // A full table refuses it; the window's next passed-over target sends it again.
        let _ = self
            .shared
            .veto(worker, breaker, left, Some((beside, session)));
    }

    pub(crate) fn vetoed(&self, worker: WorkerId) -> bool {
        self.shared.vetoed(worker)
    }

    /// The store key ([`gateway_id`]) of the subject the open or last welcome echoes; `None`
    /// where it echoes no subject. Read from the welcome at each call.
    pub(crate) fn gateway(&self) -> Option<GatewayId> {
        self.shared.gateway()
    }

    /// The open session's number and the gateway's key ([`Self::gateway`]), under one lock.
    pub(crate) fn standing_session(&self) -> Option<(u64, Option<GatewayId>)> {
        self.shared.standing_session()
    }

    pub(crate) fn breaker_vetoes(&self) -> Vec<WorkerId> {
        self.shared.breaker_vetoes()
    }

    /// Files `waiter` for the ticket `id` of a controller's answer, to be notified at its turn
    /// and to ask again when a session starts; a notice that came first is given here.
    pub(crate) fn file_waiter(&self, id: u64, waiter: &Arc<Waiter>) {
        self.shared.file_waiter(id, waiter);
    }

    /// [`Self::file_waiter`] for a ticket the host minted after its ask found no credit: the
    /// waiter is notified at the next grant of credit, or here where the stream holds credit
    /// already.
    pub(crate) fn file_waiter_for_credit(&self, id: u64, waiter: &Arc<Waiter>) {
        self.shared.file_waiter_for_credit(id, waiter);
    }

    /// The ticket `id` ended at its host: its turns go, and the link remembers the last
    /// [`TURNS`] such tickets so that a turn crossing the end is not kept.
    pub(crate) fn lets_go(&self, id: u64) {
        self.shared.lets_go(id);
    }

    /// The ticket `id`, minted by no controller, ended at its host: nothing is remembered.
    pub(crate) fn forgets(&self, id: u64) {
        self.shared.forgets(id);
    }

    /// One event the keeper's watch applied: row `left` left, row `laid` entered with its key.
    pub(crate) fn key_row(&self, left: Option<WorkerId>, laid: Option<(WorkerId, u64)>) {
        let left = left.map(|left| left.0);
        let laid = laid.map(|(laid, key)| (laid.0, key));
        self.shared.key_row(left, laid);
    }

    /// A snapshot the keeper's watch applied: its whole list of workers, each with its key.
    pub(crate) fn key_rows(&self, rows: Vec<(WorkerId, u64)>) {
        let listed = rows.into_iter().map(|(row, key)| (row.0, key)).collect();
        self.shared.key_rows(listed);
    }

    pub(crate) fn waited_on(&self, id: u64) -> bool {
        self.shared.waited_on(id)
    }

    /// Gives back the leases of an unread decision, and a queue's ticket that no request waits on.
    pub(crate) fn release_late(&self, decision: Decision) {
        self.shared.release(decision);
    }
}

/// The controller's range check, by its own functions; a request with no facts is a single's.
fn in_range(request: &DecideRequest) -> Result<(), Error> {
    let checked = frame_ranges::asked_decode(request.decode_of).and_then(|decode_of| {
        let phase = match &request.facts {
            Some(facts) => frame_ranges::ranges(facts)?.0,
            None => Phase::Single,
        };
        frame_ranges::asked_ticket(request.ticket, decode_of)?;
        frame_ranges::stated_items(request.encode.as_ref(), phase, decode_of)?;
        if let Some(stated) = &request.demands {
            frame_ranges::stated_demands(stated)?;
        }
        frame_ranges::named_profile(&request.named_profile)
    });
    match checked {
        Ok(()) => Ok(()),
        Err(Refusal::OutOfRange(field)) => Err(Error::OutOfRange(field)),
    }
}

fn states_demand(request: &DecideRequest) -> bool {
    request
        .demands
        .is_some_and(|demands| demands != Demands::default())
}

#[derive(Debug)]
struct State {
    floor: u64,
    // The welcomed session, while neither of its streams has ended.
    open: Option<Open>,
    // The session whose open has not ended; reports wait in the line until it has.
    seated: Option<Open>,
    ended: Option<Arc<Error>>,
    cut: usize,
    // The session seated last: what an ended session left behind acts on nothing of the next.
    session: u64,
    welcome: Arc<Welcome>,
    stopped: watch::Receiver<()>,
    // Each report with the instant it was made and whether it is the end of a single.
    line: VecDeque<(Instant, gateway_frame::Frame, bool)>,
    dropped: usize,
    generation: u64,
    // Whether the last push answered was refused: the host runs its own spec then.
    refused: bool,
    running: Option<Arc<DigestInForce>>,
    breaker: Option<CircuitBreakerConfig>,
    vetoes: FxHashMap<(WorkerId, gateway_veto::Kind), Instant>,
    unanswered: Unanswered,
    // Each lease an asker took, by id: a single's or a pair's prefill side.
    leases: FxHashMap<u64, Held>,
    // Each pair's decode side, by the pair's id; one still chosen leaves with its prefill.
    decodes: FxHashMap<u64, Decode>,
    pins: Pins,
    paged: bool,
    // The last hello's pages were refused by name: the next hello sends none.
    unpaged: bool,
    tickets: FxHashMap<u64, Filed>,
    // Tickets handed to askers with no waiter filed, each with the end of its controller's hold.
    unfiled: VecDeque<(u64, Instant)>,
    unfiled_until: Option<Instant>,
    turned: Vec<(u64, Instant)>,
    gone: VecDeque<u64>,
    roomless: BTreeSet<u64>,
}

/// A ticket's waiter, and whether a notice came after that waiter ended.
#[derive(Debug)]
struct Filed {
    waiter: Arc<Waiter>,
    turned: bool,
}

impl State {
    fn gateway(&self) -> Option<GatewayId> {
        let by = self.welcome.principal.as_ref();
        let subject = by.map(|by| by.subject.as_str());
        subject
            .filter(|subject| !subject.is_empty())
            .map(gateway_id)
    }

    fn vetoed(&self, worker: WorkerId, now: Instant) -> bool {
        let in_force = |kind: &gateway_veto::Kind| {
            let end = self.vetoes.get(&(worker, *kind));
            end.is_some_and(|end| *end > now)
        };
        VETO_KINDS.iter().any(in_force)
    }

    fn observe(&mut self, term: u64) -> Option<&mut Open> {
        let open = self.open.as_mut()?;
        if term < self.floor {
            return None;
        }
        self.floor = term;
        Some(open)
    }

    /// The ticket `id`'s turn came: its waiter is notified (one that ended keeps it for the next
    /// filed). With none filed and the ticket not let go it is kept a dispatch deadline at most,
    /// and `false` where [`TURNS`] are kept already: the reader then ends the session.
    fn turn(&mut self, id: u64, now: Instant) -> bool {
        if let Some(filed) = self.tickets.get_mut(&id) {
            filed.turned |= !filed.waiter.turned();
            return true;
        }
        if self.gone.contains(&id) {
            return true;
        }
        let fresh =
            |(_, came): &(u64, Instant)| now.saturating_duration_since(*came) < DISPATCH_TTL;
        self.turned.retain(fresh);
        let room = self.turned.len() < TURNS;
        if room {
            self.turned.push((id, now));
        }
        room
    }

    /// A session started: each filed waiter (one that ended keeps it for the next) is notified to
    /// ask again with its ticket, lowest first, as a new leader holds no ticket until asked.
    fn asks_again(&mut self) {
        let mut tickets: Vec<_> = self.tickets.iter_mut().collect();
        tickets.sort_unstable_by_key(|(id, _)| **id);
        for (_, filed) in tickets {
            filed.turned |= !filed.waiter.turned();
        }
        self.roomless.clear();
    }

    fn files(&mut self, id: u64, waiter: &Arc<Waiter>) {
        let early = self.turned.iter().position(|(turn, _)| *turn == id);
        if let Some(early) = early {
            self.turned.swap_remove(early);
        }
        let filed = Filed {
            waiter: Arc::clone(waiter),
            turned: false,
        };
        let before = self.tickets.insert(id, filed);
        if early.is_some() || before.is_some_and(|before| before.turned) {
            waiter.turned();
        }
    }

    /// Credit came: waiters waiting for it are notified, the lowest ticket first, one a credit.
    fn has_room(&mut self) {
        let mut room = self.open.as_ref().map_or(0, |open| open.credit);
        while room > 0 {
            let Some(id) = self.roomless.pop_first() else {
                return;
            };
            let notify = |filed: &Filed| filed.waiter.turned();
            room -= u32::from(self.tickets.get(&id).is_some_and(notify));
        }
    }

    /// An asker was handed a queue under the ticket `id`: until `until`, a filed waiter or its
    /// letting go, no hello says it states all, which would have the controller drop the ticket.
    fn answered(&mut self, id: u64, until: Instant, now: Instant) {
        while self.unfiled.front().is_some_and(|(_, end)| *end <= now) {
            self.unfiled.pop_front();
        }
        if self.tickets.contains_key(&id) {
            return;
        }
        if self.unfiled.len() == TURNS {
            let oldest = self.unfiled.pop_front().map(|(_, end)| end);
            self.unfiled_until = self.unfiled_until.max(oldest);
        }
        self.unfiled.push_back((id, until));
    }

    fn is_current(&self, session: u64) -> bool {
        self.session == session && (self.open.is_some() || self.seated.is_some())
    }

    /// Takes the open session's queues and waiters, for the caller to drop outside the lock,
    /// and keeps the ids of asks with no answer read.
    fn close(&mut self, why: Error) -> Option<Open> {
        let mut open = self.open.take()?;
        self.hand_back(open.unread.as_mut());
        self.refused(&why);
        self.ended = Some(Arc::new(why));
        for (id, waiting) in &open.pending {
            if !waiting.answered {
                self.unanswered.keep(id);
            }
        }
        Some(open)
    }

    /// A report joins the line; a dropped end takes its lease out of the table. An end that
    /// joins the line ends its lease's eviction wait.
    fn wait(&mut self, frame: gateway_frame::Frame, single: bool) {
        self.make_room();
        if let Some(wait) = ended(&frame).and_then(|(lease, _)| self.wait_of(lease)) {
            wait.ended();
        }
        self.line.push_back((Instant::now(), frame, single));
    }

    /// Drops the line's oldest report where it is full; a dropped end takes its lease out of the
    /// table.
    fn make_room(&mut self) {
        if self.line.len() == LINE {
            let dropped = self.line.pop_front();
            self.left(dropped.as_ref().and_then(|(_, frame, _)| ended(frame)));
            self.dropped += 1;
        }
        debug_assert!(
            self.line.len() < LINE,
            "the report line holds at most LINE reports"
        );
    }

    /// The ends of singles a session's queue holds unread join the line in their order, each
    /// with the instant it was made; the rest is dropped. None of their leases stands in the
    /// table. Every send to a queue holds the lock, so none is half made here. While a session
    /// stands with its stream, its queue takes every report and the line is empty: these go
    /// ahead of every report made after.
    fn hand_back(&mut self, unread: Option<&mut mpsc::Receiver<Queued>>) {
        let Some(unread) = unread else {
            return;
        };
        while let Ok((frame, made)) = unread.try_recv() {
            if let Some(made) = made {
                self.make_room();
                self.line.push_back((made, frame, true));
            }
        }
    }

    /// The seated or open session `session`, where it is the current one.
    fn current(&mut self, session: u64) -> Option<&mut Open> {
        if self.session != session {
            return None;
        }
        self.open.as_mut().or(self.seated.as_mut())
    }

    /// Enters the sides a taken answer books under `lease`. A decode call's answer brings the
    /// decode alone, which replaces the pair's decode only where that side is still chosen.
    fn enter(&mut self, lease: u64, own: Option<Held>, decode: Option<Held>) {
        let Some(own) = own else {
            if let (Some(called), Some(pair_decode)) = (decode, self.decodes.get_mut(&lease)) {
                pair_decode.called(called);
            }
            return;
        };
        self.leases.insert(lease, own);
        if let Some(side) = decode {
            self.decodes.insert(lease, Decode::of(side));
        }
    }

    fn waits(&mut self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get_mut(&lease).map(Held::waits);
        if self.decodes.is_empty() {
            return own;
        }
        match self.decodes.get_mut(&lease) {
            Some(decode) => Some(decode.waits_as(own)),
            None => own,
        }
    }

    fn wait_of(&self, lease: u64) -> Option<Arc<Mark>> {
        let own = self.leases.get(&lease).and_then(Held::wait);
        own.or_else(|| {
            let decode = self.decodes.get(&lease)?;
            decode.wait()
        })
    }

    /// The report of a side's end left the link: the side is listed no more, a report that
    /// names no side ends both sides of a pair, and the eviction wait ends with the last side.
    fn left(&mut self, ended: Option<(u64, Side)>) {
        let Some((lease, side)) = ended else {
            return;
        };
        let mut wait = None;
        match side {
            Side::Single | Side::Prefill | Side::Unspecified => {
                wait = self.leases.remove(&lease).as_ref().and_then(Held::wait);
            }
            Side::Decode | Side::Encode => {
                if let Entry::Occupied(own) = self.leases.entry(lease) {
                    if own.get().single() {
                        wait = own.remove().wait();
                    }
                }
            }
        }
        if !self.decodes.is_empty() {
            wait = self.decode_left(lease, side).or(wait);
        }
        if let Some(wait) = wait.filter(|_| self.wait_of(lease).is_none()) {
            wait.ended();
        }
    }

    fn decode_left(&mut self, lease: u64, side: Side) -> Option<Arc<Mark>> {
        match side {
            Side::Decode | Side::Unspecified => {
                let decode = self.decodes.remove(&lease)?;
                decode.wait()
            }
            Side::Prefill => {
                if let Entry::Occupied(mut decode) = self.decodes.entry(lease) {
                    if !decode.get_mut().stays_behind_its_prefill() {
                        decode.remove();
                    }
                }
                None
            }
            Side::Single | Side::Encode => None,
        }
    }

    /// Where the last hello sent pages and its session ended refusing them by name
    /// ([`PAGE_NAMED`]), the next hello sends none: the same pages would be refused again.
    fn refused(&mut self, why: &Error) {
        let Error::Status(status) = why else {
            return;
        };
        let named = matches!(status.code(), Code::Unimplemented | Code::InvalidArgument)
            && status.message().starts_with(PAGE_NAMED);
        self.unpaged |= self.paged && named;
    }

    /// The sides and pins a hello lists, and whether it states all the link holds
    /// (`Hello.resume`). It lists nothing rather than a list cut short, which would have the
    /// controller free the sides left out; it states all only with no ticket filed or handed out.
    fn listed(&mut self, offered: u32, now: Instant) -> (Vec<Held>, Vec<Pin>, bool) {
        self.leases.retain(|_, held| !held.lapsed(now));
        let own = &self.leases;
        self.decodes
            .retain(|lease, decode| own.contains_key(lease) || !decode.lapsed(now));
        let sides = u32::try_from(self.leases.len() + self.decodes.len()).unwrap_or(u32::MAX);
        let read = offered >= PAGED_FROM && !self.unpaged;
        if read && sides > HELLO_LEASES {
            warn!(sides, "a hello lists no lease: the link holds too many");
        }
        let whole = read && sides <= HELLO_LEASES;
        let (mut leases, mut pins) = (Vec::new(), Vec::new());
        if whole {
            let decodes = self.decodes.values().map(Decode::listed);
            leases = self.leases.values().cloned().chain(decodes).collect();
            pins = self.pins.listed(now);
        }
        self.paged = !(leases.is_empty() && pins.is_empty());
        self.unfiled.retain(|(_, end)| *end > now);
        self.unfiled_until = self.unfiled_until.filter(|end| *end > now);
        let none_unfiled = self.unfiled.is_empty() && self.unfiled_until.is_none();
        let no_ticket = self.tickets.is_empty() && none_unfiled;
        (leases, pins, whole && no_ticket)
    }
}

#[derive(Debug)]
struct Open {
    stub: Stub,
    reports: mpsc::Sender<Queued>,
    // The queue's reading end, polled by the session's stream: `None` until the stream is made
    // and after it is dropped, when the queue refuses every report. Declared after `reports`:
    // an `Open` dropped whole closes the queue first, which wakes the stream to end.
    unread: Option<mpsc::Receiver<Queued>>,
    // Every queued request has spent credit, so the queue needs no bound of its own.
    requests: mpsc::UnboundedSender<DecideRequest>,
    credit: u32,
    pending: FxHashMap<Id, Waiting>,
    // Dropped with the queues to wake both stream readers.
    _stop: watch::Sender<()>,
}

#[derive(Debug)]
struct Waiting {
    deadline: Option<Instant>,
    answer: Option<oneshot::Sender<Answer>>,
    // The id stays until the answer came and the asker left: no later ask takes that answer.
    answered: bool,
}

impl Waiting {
    fn take(&mut self) -> Option<oneshot::Sender<Answer>> {
        self.answered = true;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return None;
        }
        self.answer.take()
    }

    fn left(&self) -> bool {
        !self.answered && self.answer.is_none()
    }
}

/// An ask that outlived its asker's wait ([`Link::ask_keeping`]): its id is taken and its answer
/// comes here. Dropped first, the id stays taken until the answer, which is released as late.
#[derive(Debug)]
pub(crate) struct Kept(Pending<Arc<Shared>>);

impl Kept {
    /// Ends the kept ask's wait `left` from now, where its deadline is later.
    pub(crate) fn wait_at_most(&mut self, left: Duration) {
        self.0.wait_at_most(left);
    }

    /// Waits for the kept ask's answer until its deadline: [`DecisionUnavailable::Late`] with
    /// none by then, [`DecisionUnavailable::Ended`] where the session ends first.
    pub(crate) async fn wait(
        self,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        match self.0.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/link/tests.rs"]
pub(super) mod tests;
