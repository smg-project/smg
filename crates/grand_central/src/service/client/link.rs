//! A host's link to its controller. The session takes lifecycle reports and
//! one decide stream carries the host's concurrent asks. A watch opens on
//! the same channel in a stream of its own.

use std::{collections::VecDeque, mem, pin::pin, sync::Arc, time::Duration};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::{
    sync::{mpsc, oneshot, watch, Mutex as AsyncMutex},
    task::JoinHandle,
    time::{timeout_at, Instant},
};
use tokio_stream::{
    once,
    wrappers::{ReceiverStream, UnboundedReceiverStream},
    Stream, StreamExt,
};
use tonic::{transport::Endpoint, Status};

use super::{
    dial_leader, fit, hello, numbered, reads_demands, Answer, Decide, Error, Session, Stub,
    VetoRefused, Watch, ANSWER_WAIT, KEEPALIVE,
};
use crate::{
    engine::view::{Phase, WorkerId},
    service::{
        proto::{
            busy, controller_frame, decide_answer, gateway_frame, gateway_veto, released, Busy,
            ControllerFrame, DecideAnswer, DecideRequest, Decision, Demands, EncodePlaced,
            GatewayFrame, GatewayVeto, Released, Side, SpecAck, SpecPush, VetoAssertion,
            WatchWorkersRequest, Welcome,
        },
        protocol::frame_ranges::{self, Refusal, VETOES_MAX},
    },
};

/// About six seconds at ten thousand reports a second, and about three
/// where tells hold the half of the queue they may take ([`Link::tell`]).
const FRAME_QUEUE: usize = 65_536;

/// The reports that wait for a session at most: half of what a session's
/// queue holds, so the next session takes the line whole and keeps room
/// for the reports made while it sends it.
const LINE: usize = FRAME_QUEUE / 2;

/// The ids a link keeps for the word of an ask sent again at most
/// ([`Link::ask`]).
const UNANSWERED: usize = 4_096;

/// A stream's clean end, as the message of the `OK` status the link keeps
/// of it ([`Link::ended`]).
const SESSION_ENDED: &str = "the session ended";
const DECIDE_ENDED: &str = "the decide stream ended";

/// A host's session and one decide stream, shared by its requests.
///
/// A link is dialed again in place ([`Link::redial`]): its next session
/// opens in the state its clones share. A request in flight holds a clone,
/// so what it reports rides the session that stands when it reports,
/// whichever session its decision came over. A report made while no
/// session stands waits for the next one ([`Link::queue_frame`]).
///
/// A controller can push its policy document over the session
/// ([`Link::spec_pushes`]). The link's holder applies a push to its own
/// engine and answers it ([`Link::spec_ack`]). Every hello of the link
/// states the generation the holder took last.
///
/// A host says its vetoes of workers through the link ([`Link::veto`]).
/// The link keeps the ones that stand, and every hello lists them whole.
#[derive(Clone, Debug)]
pub struct Link {
    shared: Arc<Shared>,
}

/// Why an ask has no usable decision from the controller. The host can
/// decide the request itself.
#[derive(Debug)]
#[non_exhaustive]
pub enum DecisionUnavailable {
    /// The stream holds no credit. Nothing was sent.
    NoCredit,
    /// The controller's reason for leaving the request to the host and the
    /// wait it names.
    Busy(Busy),
    /// No answer inside the budget. The link releases a decision that arrives
    /// later, and the ask's id stays taken until then.
    Late,
    /// An ask under this id is in flight already, or one that left has its
    /// answer still due. Nothing was sent.
    InFlight,
    /// No session stands, or the request queue closed. [`Link::ended`]
    /// tells why the last session ended.
    Ended,
    /// The request could not be sent, or a handle could not read the
    /// decision it got back. An unread decision's leases are released as late.
    Unsent(Error),
}

/// The documents a controller pushes over a link, as the link's holder
/// reads them ([`Link::spec_pushes`]).
#[derive(Debug)]
pub struct SpecPushes {
    last: watch::Receiver<Option<Arc<SpecPush>>>,
}

impl SpecPushes {
    /// Waits for a push this reader has not read, and answers the last one
    /// the link read: a later push replaces an earlier one unread. None
    /// once the link's last clone is gone.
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
    /// Dials the endpoint, asks who leads, opens the session and one decide
    /// stream, and starts their readers on the calling runtime.
    ///
    /// The link sets its own keepalive on the endpoint, over any the caller
    /// set: a ping every [`KEEPALIVE`], idle or not, and [`ANSWER_WAIT`]
    /// for its answer. The link's readers wait with no bound of their own,
    /// as a watch does, so the keepalive is what ends a session whose
    /// controller went silent.
    pub async fn connect(endpoint: Endpoint, gateway_id: &str) -> Result<Self, Error> {
        let link = Self::idle();
        link.redial(endpoint, gateway_id).await?;
        Ok(link)
    }

    /// A link that never had a session, for a holder that shares it ahead
    /// of its first dial ([`Self::redial`]). Until a session stands an ask
    /// answers [`DecisionUnavailable::Ended`] and a report waits in the
    /// line ([`Self::queue_frame`]).
    pub(crate) fn idle() -> Self {
        Self {
            shared: Shared::new(),
        }
    }

    /// Opens the link's next session at `endpoint`, as [`Self::connect`]
    /// opened its first, in the state the link's clones share. The reports
    /// that waited for a session are sent first, in their order
    /// ([`Self::queue_frame`]).
    ///
    /// A controller keeps a gateway's leases while it holds the gateway
    /// present: through its sessions, and one grace period past the last
    /// one's end as the controller read it. The gateway's next session
    /// works on them. So a request that outlasts its session still reports
    /// its dispatch and its end where the controller reads them.
    ///
    /// A session that still stands is let go once the dial and its `Leader`
    /// ask have answered, ahead of the next session's welcome
    /// ([`Error::Redialed`]): the controller lets it go at the next
    /// session's hello. Two dials at once open their sessions one after
    /// the other, so the session the controller keeps is the one the link
    /// keeps. A dial dropped ahead of its session's start lets that
    /// session go.
    ///
    /// # Errors
    ///
    /// What the dial, the `Leader` ask, the session's open or the decide
    /// stream's open failed with. [`Error::FrameQueueFull`] where a veto
    /// said ahead of the session's welcome let the session go
    /// ([`Self::veto`]). The link holds no new session then, and the
    /// reports that waited still wait.
    pub async fn redial(&self, endpoint: Endpoint, gateway_id: &str) -> Result<(), Error> {
        let shared = &self.shared;
        // One open at a time: a later dial's hello leaves after an earlier
        // one's welcome, so the controller and the link keep the same
        // session.
        let _turn = shared.dialing.lock().await;
        let endpoint = endpoint
            .http2_keep_alive_interval(KEEPALIVE)
            .keep_alive_timeout(ANSWER_WAIT)
            .keep_alive_while_idle(true);
        let (mut stub, floor) = dial_leader(endpoint.connect(), gateway_id, ANSWER_WAIT).await?;
        let (report, reports) = mpsc::channel(FRAME_QUEUE);
        let (request, requests) = mpsc::unbounded_channel();
        // Dropped ahead of the session's start, by an open that failed or
        // by a caller that left, the seat lets its session go.
        let (seat, floor) = shared.seat(stub.clone(), floor, report, request);
        let session = seat.session;
        let frames = shared.session_frames(session, shared.hello(gateway_id, floor), reports);
        let (controller, welcome, term) =
            Session::welcomed(&mut stub, frames, floor, ANSWER_WAIT).await?;
        let requests = shared.decide_requests(session, requests);
        let decisions = Decide::opened(&mut stub, requests, ANSWER_WAIT).await?;
        match shared.start(session, welcome, term, controller, decisions) {
            Some(_) => Ok(()),
            None => Err(shared.unstarted(session)),
        }
    }

    /// The welcome of the session that stands, or of the last one. A link
    /// that never had a session answers a welcome that states nothing:
    /// every field reads zero, its protocol among them.
    pub fn welcome(&self) -> Arc<Welcome> {
        Arc::clone(&self.shared.state.lock().welcome)
    }

    /// Whether a frame asked over this link states the later decode its
    /// request states (`DecideRequest.decode_later`); `later` is the
    /// request's own word. The two words of a later decode are older than
    /// protocol 2, and a controller of protocol 1 may predate them. So the
    /// frame states the word over a session whose welcome chose protocol 2
    /// or a later version the hello offered. The request's word is read
    /// first: a request that states no later decode takes no lock of the
    /// link here.
    ///
    /// The session can change between this read and the send, and the link
    /// tests no word of a later decode under the lock its frame is queued
    /// under. It need not. A controller that predates the word issues both
    /// sides, and the answer is read for either shape.
    pub(crate) fn states_later(&self, later: bool) -> bool {
        later && reads_demands(self.shared.state.lock().welcome.protocol)
    }

    /// Whether a session and its decide stream stand.
    pub fn stands(&self) -> bool {
        self.shared.stands()
    }

    /// Why the last session ended, and none while one stands. None too
    /// where the link never had a session: a dial that fails writes no
    /// cause. The first cause is kept, including the whole status of the
    /// session or decide stream. A clean end reads as an `OK` status that
    /// names the stream. A frame below the term floor, a replica that
    /// stopped leading, an empty answer, a full report queue or the link's
    /// next dial ([`Error::Redialed`]) can also end a session.
    pub fn ended(&self) -> Option<Arc<Error>> {
        self.shared.state.lock().ended.clone()
    }

    /// Waits for the end of the session that stands, or of one whose
    /// welcome has not come. Returns at once where there is neither.
    pub async fn closed(&self) {
        let mut stopped = self.shared.state.lock().stopped.clone();
        let _ = stopped.changed().await;
    }

    /// The reports the line dropped at its bound, each the oldest of a
    /// full line ([`Self::queue_frame`]).
    pub fn frames_dropped(&self) -> usize {
        self.shared.state.lock().dropped
    }

    /// The documents the controller pushes over this link, for its holder.
    /// The reader's first read answers the last push the link read, where
    /// one came ahead of it. The welcome states the generation that stands
    /// at the controller ([`Self::welcome`]).
    pub fn spec_pushes(&self) -> SpecPushes {
        let mut last = self.shared.spec.subscribe();
        if last.borrow().is_some() {
            last.mark_changed();
        }
        SpecPushes { last }
    }

    /// Answers the push of `generation`: taken, or refused with why. A
    /// generation the holder took is the one every later hello of the link
    /// states. A refused one changes nothing.
    ///
    /// The answer rides the session that stands. With no session it is not
    /// sent and does not wait, also while a dial waits for its welcome: the
    /// next hello built states what the holder runs, and the controller
    /// pushes its document behind that hello's welcome, whatever the hello
    /// states. So the holder can read a push of the generation it already
    /// runs. An answer that meets a full queue ends the session, as a
    /// report does.
    pub fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        self.shared.spec_ack(generation, taken);
    }

    /// Opens a watch of the controller's workers on the link's channel,
    /// within [`ANSWER_WAIT`]. The watch has its own stream, so the session
    /// and asks can proceed while it waits.
    ///
    /// The watch can outlive the session. Wait for [`Self::closed`]
    /// alongside [`Watch::next`] to stop following it when the session
    /// ends.
    ///
    /// # Errors
    ///
    /// [`Error::LinkEnded`] where no session stands: a session lets its
    /// channel go at its end, and nothing is dialed. Otherwise what the
    /// open answers.
    pub async fn watch_workers(&self, request: WatchWorkersRequest) -> Result<Watch, Error> {
        let stub = self
            .shared
            .state
            .lock()
            .open
            .as_ref()
            .map(|open| open.stub.clone());
        let Some(mut stub) = stub else {
            return Err(Error::LinkEnded);
        };
        Watch::open(&mut stub, request, ANSWER_WAIT).await
    }

    /// The highest term an answer carried.
    pub fn term_floor(&self) -> u64 {
        self.shared.state.lock().floor
    }

    /// The block hashes the link cut from the tails of the asks it queued,
    /// each cut to fit its ask in a frame: the count the contract has a
    /// sender keep on its own side.
    pub fn hashes_cut(&self) -> usize {
        self.shared.state.lock().cut
    }

    /// Sends one ask if the stream holds credit and waits up to `budget`
    /// for its answer. A budget past the clock's range waits with no bound.
    /// The answer is the controller's decision and, beside a pick of a
    /// request that stated encode items (`DecideRequest.encode`), where
    /// its items go (`DecideAnswer.encode`).
    ///
    /// An id stays taken until its ask's answer arrives, also where the
    /// asker left or its budget ended. An ask under it in that time is
    /// [`DecisionUnavailable::InFlight`], so no ask takes an answer made for an
    /// earlier one.
    ///
    /// **An ask sent again.** A session's end can leave an ask with no
    /// answer read: its asker read [`DecisionUnavailable::Ended`], or left
    /// ahead of the answer. The link keeps that id, and the next ask it
    /// sends under it says so (`DecideRequest.again`), once: the controller
    /// then ends what the unread answer issued. An ask whose answer the
    /// link delivered, or released as late, leaves no such id, and no ask
    /// says the word over the session that carried the first one. The
    /// link keeps 4,096 such ids at most and drops the ones it kept first
    /// for new ones: an ask under a dropped id goes without the word, and its
    /// earlier lease waits out its dispatch deadline, as every such lease
    /// did before the word. A word the caller's own frame states is left
    /// as it is.
    ///
    /// The word is spent with the frame that says it. Where the controller
    /// answers that frame busy before a decider takes it (no credit, a
    /// full queue, a budget of zero), the word ends nothing and the link
    /// keeps the id no longer: the earlier lease waits out its dispatch
    /// deadline. The word is two bytes of its frame, and the frame is
    /// fitted to the call's size with them: where they take it over the
    /// size it loses a block hash, counted with its cut
    /// ([`Self::hashes_cut`]). With no hash to cut the ask is
    /// [`DecisionUnavailable::Unsent`], and its id keeps the word.
    ///
    /// The word reads the id alone, whatever else the frame carries.
    /// Beside `decode_of` the controller reads it for the one side that
    /// field names. An id a decode call's frame left marks a first frame
    /// too: the word there ends the side the unread call issued, and
    /// leaves the prefill. Two requests a host sends under one id read as
    /// one request: a word one of them left can end the other's lease
    /// while that lease waits for its dispatch.
    ///
    /// A request the controller's check refuses is refused here, by the
    /// same check, and nothing is sent: a frame out of its ranges ends the
    /// stream it is sent on, and the link's stream is every caller's.
    ///
    /// A request that states a hard demand (`DecideRequest.demands`) is
    /// sent only over a session whose welcome chose protocol 2 or later.
    /// Over any other it is refused here by `demands`, and nothing is
    /// sent. A controller of protocol 1 reads no demand, and would decide
    /// the request among the workers its demand rules out.
    ///
    /// A request that names a decode call's lease
    /// (`DecideRequest.decode_of`) is sent over such a session alone too,
    /// and refused over any other by `decode_of`. A controller of protocol
    /// 1 may predate the word, and would decide the frame as a new pair's.
    pub async fn ask(
        &self,
        request: DecideRequest,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        self.ask_cut(request, 0, budget).await
    }

    /// [`Self::ask`] for a request whose maker left `left_out` block hashes
    /// out of it already. They are counted with the frame's own cut once
    /// the ask is queued ([`Self::hashes_cut`]).
    pub(crate) async fn ask_cut(
        &self,
        mut request: DecideRequest,
        left_out: usize,
        budget: Duration,
    ) -> Result<(Decision, Option<EncodePlaced>), DecisionUnavailable> {
        let cut = match fit(&mut request).and_then(|cut| in_range(&request).map(|()| cut)) {
            Ok(cut) => cut,
            Err(_) if !self.stands() => return Err(DecisionUnavailable::Ended),
            Err(error) => return Err(DecisionUnavailable::Unsent(error)),
        };
        let deadline = Instant::now().checked_add(budget);
        let pending = self.shared.begin(request, deadline, cut + left_out)?;
        if budget.is_zero() {
            return Err(DecisionUnavailable::Late);
        }
        match pending.wait().await? {
            Answer::Decision(decision, encode) => Ok((decision, encode)),
            Answer::Busy(busy) => Err(DecisionUnavailable::Busy(busy)),
        }
    }

    /// Queues a report for the session that stands, without waiting for
    /// room. With no session to take it the report waits in the link's
    /// line, and the next session sends the line first, in its order.
    ///
    /// The line is bounded by its length alone: half of what a session's
    /// queue holds. Past that it drops its oldest report for a new one
    /// and counts it ([`Self::frames_dropped`]). The link drops no report
    /// by its age. Whether the controller still holds a lease is the
    /// controller's to know, and a report of a lease it let go is no error
    /// there.
    ///
    /// A completion that waited past the grace period the last welcome
    /// told is said as a release with the reason `EXPIRED`. Its lease
    /// ends, and its outcome is not said: the controller would read it as
    /// one of the instant it arrives.
    ///
    /// A full queue ends the session: it took no report for as long as its
    /// queue covers. The report that met it waits for the next session,
    /// and the reports the queue held are lost with it.
    ///
    /// A veto is no report, and [`Self::veto`] is its door. A veto frame
    /// handed here is in no hello's list, so the link's next hello lifts
    /// it.
    pub fn queue_frame(&self, frame: gateway_frame::Frame) {
        self.shared.report(frame);
    }

    /// Tells the controller the end of a request its host placed itself:
    /// a completion under the host's own id, of no lease the controller
    /// holds. A tell is best effort and no report: it gives way to the
    /// leases' reports in everything. It is handed to the session that
    /// stands, and only where that session's queue holds less than half
    /// its bound. Else it is dropped: with no session, with a queue at half
    /// or more, and with a queue whose stream is gone. A tell never waits
    /// in the line, never ends a session and never pushes a report out: the
    /// reports keep the other half of the queue. A dropped tell is counted
    /// nowhere.
    pub(crate) fn tell(&self, frame: gateway_frame::Frame) {
        self.shared.tell(frame);
    }

    /// Says the host's veto of `kind` on `worker` for `standing` from this
    /// call, about 71 minutes at most, and lifts it where `standing` is
    /// zero. Each kind of a worker stands and lifts apart.
    ///
    /// The link keeps the end of every veto that stands, and each hello of
    /// the link lists them whole with the time each has left. So a
    /// controller holds them behind every dial, a new leader among them,
    /// with no call of the host's. A veto the list leaves out is lifted
    /// there.
    ///
    /// The veto rides the session that stands, or the one whose welcome
    /// has not come: its frame leaves behind that session's hello. With
    /// neither, nothing is sent and nothing waits, and the next hello lists
    /// the veto: a frame's time counts from its arrival, so one that waited
    /// would stand too long. A lift is sent whether or not the link kept
    /// the veto. A full queue ends the session, as it does under a report,
    /// and the next hello lists what stands. A session whose welcome has
    /// not come is let go sooner, where a veto would take of the room its
    /// queue keeps for the reports that waited: its dial then fails with
    /// [`Error::FrameQueueFull`].
    ///
    /// A longer `standing` is said, and kept, as the most the frame's field
    /// holds, so the link and the controller keep one end. One under a
    /// microsecond is said as one microsecond: zero alone lifts. A veto
    /// said again stands until the later call's end.
    ///
    /// **What the controller keeps can differ.** It counts a veto's time
    /// from its frame's arrival. It keeps no veto on a worker it holds no
    /// row for, and nothing of the link says that veto again when the row
    /// comes: its next hello lists it, and no frame ahead of that. A host
    /// that follows the controller's workers says its veto again when its
    /// watch tells the worker. A veto the link took can also end the
    /// session at the controller's own count of them, and the next hello
    /// is inside the bound.
    ///
    /// # Errors
    ///
    /// [`VetoRefused::NoKind`] for the kind that is none.
    /// [`VetoRefused::Full`] where the link holds as many vetoes that stand
    /// as a controller keeps for one gateway, and this one is of a worker
    /// and kind it does not hold: a hello that listed one more would be
    /// refused, and the link would open no session. A veto of a kind that
    /// stands, and a lift, are never refused so.
    pub fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        standing: Duration,
    ) -> Result<(), VetoRefused> {
        self.shared.veto(worker, kind, standing)
    }

    /// Gives back the leases of a decision its host could not read.
    pub(crate) fn release_late(&self, decision: Decision) {
        self.shared.release(decision);
    }
}

/// The ranges the controller's check reads in a request, by that check's
/// own functions: the lease a decode call names, then the facts, then the
/// items of an encode request, then the hard demands it states. A request
/// with no facts reads as one that leaves every field of them unset, a
/// single's.
fn in_range(request: &DecideRequest) -> Result<(), Error> {
    let checked = frame_ranges::asked_decode(request.decode_of).and_then(|decode_of| {
        let phase = match &request.facts {
            Some(facts) => frame_ranges::ranges(facts)?.0,
            None => Phase::Single,
        };
        frame_ranges::stated_items(request.encode.as_ref(), phase, decode_of)?;
        match &request.demands {
            None => Ok(()),
            Some(stated) => frame_ranges::stated_demands(stated).map(|_| ()),
        }
    });
    match checked {
        Ok(()) => Ok(()),
        Err(Refusal::OutOfRange(field)) => Err(Error::OutOfRange(field)),
    }
}

/// Whether `request` states a hard demand: a message with no part states
/// none.
fn states_demand(request: &DecideRequest) -> bool {
    request
        .demands
        .is_some_and(|demands| demands != Demands::default())
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    // Held over a session's open: one dial at a time.
    dialing: AsyncMutex<()>,
    // The document the controller pushed last, for the link's holder.
    spec: watch::Sender<Option<Arc<SpecPush>>>,
}

#[derive(Debug)]
struct State {
    floor: u64,
    // The session that stands: its welcome came, and neither of its
    // streams has ended.
    open: Option<Open>,
    // The session whose open has not ended. A report waits in the line
    // until it has, so an open that fails takes no report with it.
    seated: Option<Open>,
    // Why the last session ended: the first cause, written as the queues
    // are taken. None while a session stands.
    ended: Option<Arc<Error>>,
    // The block hashes cut from the asks the link queued.
    cut: usize,
    // The number of the session seated last. A stream, a reader, an end and
    // a waiting ask act on their own session alone: what an ended session
    // left behind reaches nothing of the next.
    session: u64,
    // The welcome of the session that stands, or of the last one.
    welcome: Arc<Welcome>,
    // Closed at the end of the session seated last, for who waits on it.
    stopped: watch::Receiver<()>,
    // The reports made with no session to take them, in their order, each
    // with the instant it was made.
    line: VecDeque<(Instant, gateway_frame::Frame)>,
    // The reports the line dropped at its bound.
    dropped: usize,
    // The controller's generation whose document the holder took last.
    // Every hello states it.
    generation: u64,
    // The end of each veto the host said, by its worker and kind. One
    // whose end passed leaves at the next hello, or where the table is
    // full. Every hello lists the rest.
    vetoes: FxHashMap<(WorkerId, gateway_veto::Kind), Instant>,
    // The ids the ended sessions' tables held with no answer read. The
    // next ask under one says so.
    unanswered: Unanswered,
}

impl State {
    fn observe(&mut self, term: u64) -> Option<&mut Open> {
        let open = self.open.as_mut()?;
        if term < self.floor {
            return None;
        }
        self.floor = term;
        Some(open)
    }

    /// Whether the session `session` is seated or stands.
    fn holds(&self, session: u64) -> bool {
        self.session == session && (self.open.is_some() || self.seated.is_some())
    }

    /// Takes the queues and waiters of the session that stands, and writes
    /// why it ended. The caller drops them outside the lock.
    fn close(&mut self, why: Error) -> Option<Open> {
        let open = self.open.take()?;
        self.ended = Some(Arc::new(why));
        // An ask this session read no answer for: its asker reads the end,
        // or left ahead of the answer. An answer the link delivered, or
        // released as late, marked its record.
        for (id, waiting) in &open.pending {
            if !waiting.answered {
                self.unanswered.keep(id);
            }
        }
        Some(open)
    }

    /// A report with no session to take it joins the line for the next
    /// one. A line at its bound drops its oldest report for it. No report
    /// is dropped by its age: only the controller knows whether it still
    /// holds the report's lease.
    fn wait(&mut self, frame: gateway_frame::Frame) {
        if self.line.len() == LINE {
            self.line.pop_front();
            self.dropped += 1;
        }
        self.line.push_back((Instant::now(), frame));
    }
}

/// The ids of the asks a session's end left with no answer read, for the
/// word of an ask sent again (`DecideRequest.again`). It holds
/// [`UNANSWERED`] ids at most, and drops the one it kept first for a new
/// one. The ids of one end are kept in no order of their own.
#[derive(Debug, Default)]
struct Unanswered {
    ids: FxHashSet<Arc<[u8]>>,
    // The same ids, the oldest first.
    oldest_first: VecDeque<Arc<[u8]>>,
}

impl Unanswered {
    fn keep(&mut self, id: &Arc<[u8]>) {
        if !self.ids.insert(Arc::clone(id)) {
            return;
        }
        if self.oldest_first.len() == UNANSWERED {
            if let Some(oldest) = self.oldest_first.pop_front() {
                self.ids.remove(&oldest);
            }
        }
        self.oldest_first.push_back(Arc::clone(id));
    }

    /// Lets the id go: an ask under it left with the word.
    fn said(&mut self, id: &[u8]) {
        if self.ids.remove(id) {
            self.oldest_first.retain(|kept| kept.as_ref() != id);
        }
    }
}

#[derive(Debug)]
struct Open {
    // The session's channel, kept for a watch opened on it. It leaves with
    // the queues, so an ended session holds no connection open.
    stub: Stub,
    reports: mpsc::Sender<gateway_frame::Frame>,
    // Every queued request has spent credit. A grant can exceed the
    // welcome's window, so the queue has no separate limit.
    requests: mpsc::UnboundedSender<DecideRequest>,
    credit: u32,
    pending: FxHashMap<Arc<[u8]>, Waiting>,
    // Dropped with the queues and waiters to wake both stream readers.
    _stop: watch::Sender<()>,
}

/// A session's place until its start. Dropped ahead of that, by an open
/// that failed or by a caller that left, it lets the session go.
#[derive(Debug)]
struct SessionPlace<'a> {
    shared: &'a Shared,
    session: u64,
}

impl Drop for SessionPlace<'_> {
    fn drop(&mut self) {
        self.shared.unseat(self.session);
    }
}

/// A length in the microseconds a veto's field holds, and the field's most
/// where it is longer.
fn micros(length: Duration) -> u32 {
    u32::try_from(length.as_micros()).unwrap_or(u32::MAX)
}

/// A report as its session says it after a wait in the line. A completion
/// that waited past the grace period goes as an expired release: its lease
/// ends, and the controller reads no outcome as one of the instant it
/// arrives. Every other report goes as it was made.
fn waited(frame: gateway_frame::Frame, late: bool) -> gateway_frame::Frame {
    match frame {
        gateway_frame::Frame::Completed(completed) if late => {
            gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(completed.lease_id)),
                reason: released::Reason::Expired.into(),
                side: completed.side,
            })
        }
        frame => frame,
    }
}

#[derive(Debug)]
struct Waiting {
    deadline: Option<Instant>,
    // `None` once the asker took the answer, or left ahead of it.
    answer: Option<oneshot::Sender<Answer>>,
    // Whether the answer arrived. The id stays in the table until it has
    // and the asker left: an asker that leaves first keeps the id taken,
    // so no later ask under it takes the answer still due.
    answered: bool,
}

impl Waiting {
    /// The asker's end for the answer that arrived, where the asker
    /// still waits inside its budget.
    fn take(&mut self) -> Option<oneshot::Sender<Answer>> {
        self.answered = true;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return None;
        }
        self.answer.take()
    }

    /// Whether the asker left ahead of its answer.
    fn left(&self) -> bool {
        !self.answered && self.answer.is_none()
    }
}

impl Shared {
    /// A link's state ahead of its first session.
    fn new() -> Arc<Self> {
        // No session is seated: who waits for one's end returns at once.
        let (_, stopped) = watch::channel(());
        Arc::new(Self {
            state: Mutex::new(State {
                floor: 0,
                open: None,
                seated: None,
                ended: None,
                cut: 0,
                session: 0,
                welcome: Arc::default(),
                stopped,
                line: VecDeque::new(),
                dropped: 0,
                generation: 0,
                vetoes: FxHashMap::default(),
                unanswered: Unanswered::default(),
            }),
            dialing: AsyncMutex::new(()),
            spec: watch::Sender::new(None),
        })
    }

    /// Seats the link's next session and lets go the one before it. Answers
    /// the session's seat, and the floor its hello states: the link's
    /// floor never falls. The session stands once its welcome comes
    /// ([`Self::start`]).
    fn seat(
        &self,
        stub: Stub,
        floor: u64,
        reports: mpsc::Sender<gateway_frame::Frame>,
        requests: mpsc::UnboundedSender<DecideRequest>,
    ) -> (SessionPlace<'_>, u64) {
        let (stop, stopped) = watch::channel(());
        let mut state = self.state.lock();
        let before = (state.close(Error::Redialed), state.seated.take());
        state.floor = state.floor.max(floor);
        state.session += 1;
        state.stopped = stopped;
        state.seated = Some(Open {
            stub,
            reports,
            requests,
            credit: 0,
            pending: FxHashMap::default(),
            _stop: stop,
        });
        let (session, floor) = (state.session, state.floor);
        drop(state);
        drop(before);
        let seat = SessionPlace {
            shared: self,
            session,
        };
        (seat, floor)
    }

    /// Lets go the session `session` where it has not started. The line
    /// stands as it was.
    fn unseat(&self, session: u64) {
        let mut state = self.state.lock();
        let seated = if state.session == session {
            state.seated.take()
        } else {
            None
        };
        drop(state);
        drop(seated);
    }

    fn session_frames(
        self: &Arc<Self>,
        session: u64,
        first: GatewayFrame,
        queued: mpsc::Receiver<gateway_frame::Frame>,
    ) -> impl Stream<Item = GatewayFrame> + use<> {
        let shared = Arc::downgrade(self);
        let mut seq = first.seq;
        once(first).chain(ReceiverStream::new(queued).map_while(move |frame| {
            let shared = shared.upgrade()?;
            let state = shared.state.lock();
            state.holds(session).then_some(())?;
            seq += 1;
            Some(numbered(seq, state.floor, frame))
        }))
    }

    fn decide_requests(
        self: &Arc<Self>,
        session: u64,
        queued: mpsc::UnboundedReceiver<DecideRequest>,
    ) -> impl Stream<Item = DecideRequest> + use<> {
        let shared = Arc::downgrade(self);
        UnboundedReceiverStream::new(queued).map_while(move |request| {
            let held = shared.upgrade()?.state.lock().holds(session);
            held.then_some(request)
        })
    }

    /// The welcome of the session `session` came: the session stands from
    /// here with its credit, and its two readers start. The reports that
    /// waited are queued first, in their order. A queue whose stream is
    /// gone takes none of them: they keep their place for the session
    /// after. None where the session was let go meanwhile.
    fn start(
        self: &Arc<Self>,
        session: u64,
        welcome: Welcome,
        term: u64,
        controller: impl Stream<Item = Result<ControllerFrame, Status>> + Send + 'static,
        decisions: impl Stream<Item = Result<DecideAnswer, Status>> + Send + 'static,
    ) -> Option<[JoinHandle<()>; 2]> {
        let (stopped, line) = {
            let mut state = self.state.lock();
            if state.session != session {
                return None;
            }
            let mut open = state.seated.take()?;
            // The grace period the waiting reports' leases lived under.
            let grace = Duration::from_millis(u64::from(state.welcome.grace_period_ms));
            let mut line = mem::take(&mut state.line);
            while let Some((made, frame)) = line.pop_front() {
                let late = made.elapsed() >= grace;
                // The line is no longer than half the session's queue, so
                // only a queue whose stream is gone refuses. What it
                // refuses waits for the next session with the rest, as a
                // report made on this one does.
                if let Err(refused) = open.reports.try_send(waited(frame, late)) {
                    line.push_front((made, refused.into_inner()));
                    state.line = mem::take(&mut line);
                    break;
                }
            }
            if term >= state.floor {
                state.floor = term;
                open.credit = welcome.decide_window;
            }
            state.welcome = Arc::new(welcome);
            state.open = Some(open);
            state.ended = None;
            (state.stopped.clone(), line)
        };
        // The line's buffer is freed outside the lock.
        drop(line);
        Some([
            self.reader(
                session,
                stopped.clone(),
                controller,
                Self::read_session,
                SESSION_ENDED,
            ),
            self.reader(session, stopped, decisions, Self::read_decide, DECIDE_ENDED),
        ])
    }

    fn stands(&self) -> bool {
        self.state.lock().open.is_some()
    }

    /// Takes the queues and waiters of the session `session` together,
    /// then drops them outside the lock. Neither stream can send new
    /// frames past this point. The end that takes them writes why: a later
    /// end finds none, and its cause is dropped. So is the end of a
    /// session that is not the one seated last.
    fn end(mut state: MutexGuard<'_, State>, session: u64, why: Error) {
        let open = if state.session == session {
            state.close(why)
        } else {
            None
        };
        drop(state);
        drop(open);
    }

    /// The hello of the link's next session. It states the generation the
    /// holder took last, and lists the vetoes that stand with the time each
    /// has left. A veto whose end passed leaves the table here.
    fn hello(&self, gateway_id: &str, floor: u64) -> GatewayFrame {
        let now = Instant::now();
        let (generation, vetoes) = {
            let mut state = self.state.lock();
            state.vetoes.retain(|_, end| *end > now);
            let vetoes = state
                .vetoes
                .iter()
                .map(|(&(worker, kind), end)| VetoAssertion {
                    worker_id: worker.0,
                    kind: kind.into(),
                    remaining_micros: micros(end.duration_since(now)),
                })
                .collect();
            (state.generation, vetoes)
        };
        hello(gateway_id, floor, generation, vetoes)
    }

    fn veto(
        &self,
        worker: WorkerId,
        kind: gateway_veto::Kind,
        standing: Duration,
    ) -> Result<(), VetoRefused> {
        if kind == gateway_veto::Kind::Unspecified {
            return Err(VetoRefused::NoKind);
        }
        // Zero alone lifts: a shorter length than the field counts is said
        // as the least it counts.
        let for_micros = if standing.is_zero() {
            0
        } else {
            micros(standing).max(1)
        };
        let key = (worker, kind);
        let now = Instant::now();
        let mut state = self.state.lock();
        // The table first, a queue second. A hello built behind this lists
        // the veto, and a session seated ahead of it takes the frame: the
        // controller is told by one of them, or by both.
        if for_micros == 0 {
            state.vetoes.remove(&key);
        } else {
            if state.vetoes.len() >= VETOES_MAX && !state.vetoes.contains_key(&key) {
                state.vetoes.retain(|_, end| *end > now);
                if state.vetoes.len() >= VETOES_MAX {
                    return Err(VetoRefused::Full);
                }
            }
            let end = now + Duration::from_micros(for_micros.into());
            state.vetoes.insert(key, end);
        }
        let frame = gateway_frame::Frame::Veto(GatewayVeto {
            worker_id: worker.0,
            kind: kind.into(),
            for_micros,
            clear: for_micros == 0,
        });
        // The seated session's queue leaves behind its hello, so a veto
        // said ahead of the welcome is lost by neither. That queue keeps
        // the line's room free: the session's start sends the reports that
        // waited first, and counts on that room. A veto waits for no
        // session: the next hello lists what stands.
        let (queue, spare) = match (state.open.as_ref(), state.seated.as_ref()) {
            (Some(open), _) => (&open.reports, 0),
            (None, Some(seated)) => (&seated.reports, LINE),
            (None, None) => return Ok(()),
        };
        let sent = if queue.capacity() > spare {
            queue.try_send(frame)
        } else {
            Err(mpsc::error::TrySendError::Full(frame))
        };
        if !matches!(sent, Err(mpsc::error::TrySendError::Full(_))) {
            return Ok(());
        }
        // A queue with no room to spare ends the session, as a full one
        // does under a report. One whose welcome has not come is let go.
        let gone = (state.close(Error::FrameQueueFull), state.seated.take());
        drop(state);
        drop(gone);
        Ok(())
    }

    /// Why the session `session` did not start: the link's next dial took
    /// its place, or a veto said ahead of its welcome met a queue with no
    /// room to spare and let it go.
    fn unstarted(&self, session: u64) -> Error {
        if self.state.lock().session == session {
            Error::FrameQueueFull
        } else {
            Error::Redialed
        }
    }

    fn spec_ack(&self, generation: u64, taken: Result<(), String>) {
        let mut state = self.state.lock();
        if taken.is_ok() {
            state.generation = generation;
        }
        let frame = gateway_frame::Frame::SpecAck(SpecAck {
            generation,
            accepted: taken.is_ok(),
            error: taken.err().unwrap_or_default(),
        });
        // An answer waits for no session: the next hello states what the
        // holder runs.
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // A full queue ends the session, as it does under a report.
        if let Err(mpsc::error::TrySendError::Full(_)) = open.reports.try_send(frame) {
            let full = state.close(Error::FrameQueueFull);
            drop(state);
            drop(full);
        }
    }

    fn report(&self, frame: gateway_frame::Frame) {
        let mut state = self.state.lock();
        let Some(open) = state.open.as_ref() else {
            state.wait(frame);
            return;
        };
        match open.reports.try_send(frame) {
            Ok(()) => {}
            // The session took no report for as long as its queue covers:
            // it ends, and this report waits for the next one.
            Err(mpsc::error::TrySendError::Full(frame)) => {
                let full = state.close(Error::FrameQueueFull);
                state.wait(frame);
                drop(state);
                drop(full);
            }
            // The session's stream is gone, and its reader has yet to say
            // so.
            Err(mpsc::error::TrySendError::Closed(frame)) => state.wait(frame),
        }
    }

    /// [`Link::tell`], under the one lock every report is queued under.
    fn tell(&self, frame: gateway_frame::Frame) {
        let state = self.state.lock();
        let Some(open) = state.open.as_ref() else {
            return;
        };
        // The reports keep half of the queue: a tell takes none of it.
        let queue = &open.reports;
        if queue.capacity() > queue.max_capacity() / 2 {
            // A queue whose stream is gone takes nothing.
            let _ = queue.try_send(frame);
        }
    }

    fn begin(
        &self,
        mut request: DecideRequest,
        deadline: Option<Instant>,
        mut cut: usize,
    ) -> Result<Pending<'_>, DecisionUnavailable> {
        let mut state = self.state.lock();
        let state = &mut *state;
        let protocol = state.welcome.protocol;
        let open = state.open.as_mut().ok_or(DecisionUnavailable::Ended)?;
        // A controller on a protocol that reads no demand would decide the
        // request among the workers its demand rules out: it is sent none.
        // Neither is one whose welcome chose a version the hello did not
        // offer. Read under the lock the ask is queued under, so the welcome
        // is the one of the session that takes the frame.
        if !reads_demands(protocol) && states_demand(&request) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("demands")));
        }
        // Such a controller may predate a decode call's word, and would
        // decide the frame that names a lease as a new pair's.
        if !reads_demands(protocol) && request.decode_of.is_some() {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange("decode_of")));
        }
        if open.pending.contains_key(request.request_id.as_slice()) {
            return Err(DecisionUnavailable::InFlight);
        }
        if open.credit == 0 {
            return Err(DecisionUnavailable::NoCredit);
        }
        let id = Arc::<[u8]>::from(request.request_id.as_slice());
        // The word of an ask sent again leaves with the frame queued under
        // its id, once. An ask refused above, or by a queue that is gone,
        // keeps the id for the next one.
        let again = state.unanswered.ids.contains(&id);
        if again && !request.again {
            request.again = true;
            // The frame was fitted without the word. Its two bytes can take
            // a frame at the call's size over it, and a frame over the size
            // ends the stream: the frame is fitted again with them.
            cut += fit(&mut request).map_err(DecisionUnavailable::Unsent)?;
        }
        if open.requests.send(request).is_err() {
            return Err(DecisionUnavailable::Ended);
        }
        if again {
            state.unanswered.said(&id);
        }
        open.credit -= 1;
        // A reader takes this same lock before it can deliver an answer.
        let (sender, answer) = oneshot::channel();
        open.pending.insert(
            Arc::clone(&id),
            Waiting {
                deadline,
                answer: Some(sender),
                answered: false,
            },
        );
        // The cut of an ask is counted once the ask is queued.
        state.cut += cut;
        Ok(Pending {
            shared: self,
            session: state.session,
            id,
            deadline,
            answer,
        })
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "dropping the link closes its streams and wakes both readers"
    )]
    fn reader<T>(
        self: &Arc<Self>,
        session: u64,
        mut stopped: watch::Receiver<()>,
        frames: impl Stream<Item = Result<T, Status>> + Send + 'static,
        read: fn(&Self, u64, T),
        clean_end: &'static str,
    ) -> JoinHandle<()>
    where
        T: Send + 'static,
    {
        // The readers hold the link only while handling a frame. Dropping
        // the last handle drops the queues and wakes both readers.
        let shared = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut frames = pin!(frames);
            loop {
                let next = tokio::select! {
                    biased;
                    _ = stopped.changed() => break,
                    next = frames.next() => next,
                };
                let Some(shared) = shared.upgrade() else {
                    break;
                };
                let status = match next {
                    Some(Ok(frame)) => {
                        read(&shared, session, frame);
                        continue;
                    }
                    Some(Err(status)) => status,
                    None => Status::ok(clean_end),
                };
                Self::end(shared.state.lock(), session, status.into());
                break;
            }
        })
    }

    fn read_session(&self, session: u64, frame: ControllerFrame) {
        let mut state = self.state.lock();
        // A frame its reader held across its session's end.
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        if state.observe(term).is_none() {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        }
        match frame.frame {
            Some(controller_frame::Frame::NotLeader(told)) => {
                Self::end(state, session, Error::NotLeader(told.leader_address));
            }
            // The holder reads the last push: a later one replaces it. The
            // one it replaced is freed outside the lock.
            Some(controller_frame::Frame::Spec(push)) => {
                let before = self.spec.send_replace(Some(Arc::new(push)));
                drop(state);
                drop(before);
            }
            _ => {}
        }
    }

    fn read_decide(&self, session: u64, frame: DecideAnswer) {
        let mut state = self.state.lock();
        // A frame its reader held across its session's end. The next
        // session's credit and asks are none of its.
        if state.session != session {
            return;
        }
        let (term, floor) = (frame.term, state.floor);
        let Some(open) = state.observe(term) else {
            Self::end(state, session, Error::BelowFloor { term, floor });
            return;
        };
        let answer = match frame.answer {
            Some(decide_answer::Answer::Credit(credit)) => {
                open.credit = open.credit.saturating_add(credit.window);
                return;
            }
            Some(decide_answer::Answer::Decision(decision)) => {
                Answer::Decision(decision, frame.encode)
            }
            Some(decide_answer::Answer::Busy(busy)) if busy.reason() != busy::Reason::NotLeader => {
                Answer::Busy(busy)
            }
            Some(decide_answer::Answer::Busy(_)) => {
                Self::end(state, session, Error::NotLeader(String::new()));
                return;
            }
            None => {
                let nothing = "an answer of the decide stream carries nothing";
                Self::end(state, session, Error::NoDecision(nothing.to_owned()));
                return;
            }
        };
        let id = frame.request_id.as_slice();
        let waiting = open.pending.get_mut(id);
        // An asker that left ahead of this answer kept its id for it.
        let left = waiting.as_ref().is_some_and(|waiting| waiting.left());
        let undelivered = match waiting.and_then(Waiting::take) {
            Some(sender) => sender.send(answer).err(),
            None => Some(answer),
        };
        if left {
            open.pending.remove(id);
        }
        drop(state);
        if let Some(Answer::Decision(decision, _)) = undelivered {
            self.release(decision);
        }
    }

    fn release(&self, decision: Decision) {
        let mut leases = decision.leases.iter().peekable();
        while let Some(lease) = leases.next() {
            // A pair's two sides come under one id. One frame that names no
            // side gives back both bookings, whatever label each came
            // under.
            let pair = leases.next_if(|next| next.id == lease.id).is_some();
            let side = if pair {
                Side::Unspecified
            } else {
                lease.side()
            };
            let frame = gateway_frame::Frame::Released(Released {
                what: Some(released::What::LeaseId(lease.id)),
                reason: released::Reason::LateDecision.into(),
                // An unknown side gives back the whole lease.
                side: side.into(),
            });
            self.report(frame);
        }
    }
}

struct Pending<'a> {
    shared: &'a Shared,
    // The session the ask went out on.
    session: u64,
    id: Arc<[u8]>,
    // The deadline the ask was registered under.
    deadline: Option<Instant>,
    answer: oneshot::Receiver<Answer>,
}

impl Pending<'_> {
    /// Waits for the ask's answer, to the deadline it was registered
    /// under. No answer by then is [`DecisionUnavailable::Late`]. A
    /// session's end that the wait sees first is
    /// [`DecisionUnavailable::Ended`].
    ///
    /// The wait takes the record by value. So the asker leaves at every
    /// end of the wait: with its answer, at its deadline, at its session's
    /// end, or where its caller drops the wait. An id it leaves ahead of
    /// its answer stays taken until that answer arrives.
    async fn wait(mut self) -> Result<Answer, DecisionUnavailable> {
        let answer = match self.deadline {
            Some(at) => timeout_at(at, &mut self.answer)
                .await
                .map_err(|_| DecisionUnavailable::Late)?,
            None => (&mut self.answer).await,
        };
        answer.map_err(|_| DecisionUnavailable::Ended)
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.answer.close();
        let mut state = self.shared.state.lock();
        // A later session's table holds nothing of this ask.
        let own = state.session == self.session;
        if let Some(open) = state.open.as_mut().filter(|_| own) {
            match open.pending.get_mut(self.id.as_ref()) {
                // The asker leaves ahead of its answer. The id stays taken
                // until that answer arrives: an ask under it in between
                // would take an answer made for this one.
                Some(waiting) if !waiting.answered => waiting.answer = None,
                _ => {
                    open.pending.remove(self.id.as_ref());
                }
            }
        }
        drop(state);
        // A send that won the race with close may still be in the channel.
        if let Ok(Answer::Decision(decision, _)) = self.answer.try_recv() {
            self.shared.release(decision);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/client/link/tests.rs"]
pub(super) mod tests;
